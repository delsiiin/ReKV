"""Three paired SuPr-KV head-budget experiments on the labelled EgoSchema subset."""
import argparse
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import string

import numpy as np
import torch

from model.suprkv.attention import RetrieveLayer, RotaryCache
from model.suprkv.packed_attention import HeadwiseRotaryCache
from model.suprkv.onevision import OneVisionEngine
from model.suprkv.ragged_cache import RaggedKVCache, from_frames, _range
from model.suprkv.rotary import rotate_at
from model.suprkv.runtime import StreamingConfig
from model.video_backbone import question_prompt
from observation.data import EgoSchemaDataset
from observation.engine import greedy_token_ids
from video_qa.sampling import sampled_frames

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / 'results/head_budget_observation'


def head_probabilities(logits, heads, dim, *, history_count=None, causal_question=0):
    """Full-prompt softmax per Q head (optionally per query token), sliced to history and GQA-averaged."""
    if logits.ndim not in (2, 3) or logits.shape[0] % heads or not logits.shape[-1]:
        raise ValueError('Expected grouped Q heads and nonempty prompt candidates')
    total = logits.shape[-1]
    hist = total if history_count is None else history_count
    if not 0 < hist <= total:
        raise ValueError('history_count must be between 1 and total candidates')
    if causal_question < 0 or causal_question > total - hist:
        raise ValueError('Invalid causal_question count')
    scores = logits.float() / math.sqrt(dim)
    if scores.ndim == 2:
        scores = scores.unsqueeze(1)
    if causal_question:
        nq = scores.shape[1]
        if causal_question != nq:
            raise ValueError('causal_question must match the query length')
        if nq > 1:
            future = torch.triu(torch.ones((nq, nq), dtype=torch.bool, device=scores.device), diagonal=1)
            scores = scores.clone()
            scores[..., -nq:].masked_fill_(future, float('-inf'))
    probabilities = scores.softmax(dim=-1)[..., :hist]
    return probabilities.reshape(heads, -1, scores.shape[1], hist).mean((1, 2)).cpu().numpy()


def allocations(prob, k, alive=None):
    heads, frames = prob.shape
    if k == 0 or frames == 0:
        return np.zeros(heads, dtype=int)
    if alive is not None:
        alive_arr = np.asarray(alive, dtype=bool)
        masked = np.where(alive_arr, prob, -np.inf)
        total = min(heads * k, int(alive_arr.sum()))
        if total == 0:
            return np.zeros(heads, dtype=int)
        winners = np.argsort(-masked.ravel(), kind='stable')[:total]
    else:
        winners = np.argsort(-prob.ravel(), kind='stable')[:heads*k]
    return np.bincount(winners // frames, minlength=heads)


def fixed_allocation(fractions, slots, capacity):
    target = np.asarray(fractions) * slots
    cap = np.broadcast_to(np.asarray(capacity), target.shape)
    counts = np.zeros(len(target), dtype=int)
    limit = min(int(slots), int(cap.sum()))
    for _ in range(limit):
        deficit = np.where(counts < cap, target - counts, -np.inf)
        if not np.isfinite(deficit).any():
            break
        counts[deficit.argmax()] += 1
    return counts


def pick_frames(orders, quotas, candidates, recent, alive=None):
    if alive is None:
        return [sorted([candidates[j] for j in order[:n]] + list(recent))
                for order, n in zip(orders, quotas, strict=True)]
    picked = []
    for h, (order, n) in enumerate(zip(orders, quotas, strict=True)):
        row = []
        for j in order:
            if len(row) >= n:
                break
            if alive[h][j]:
                row.append(candidates[j])
        picked.append(sorted(row + list(recent)))
    return picked


def prefix_lengths(cache):
    if isinstance(cache, HeadwiseRotaryCache):
        return tuple(head.key.shape[-2] for head in cache.heads)
    return cache.host_lengths


class RetrievalProbe:
    """The production retrieval forward supplies the query at each layer."""
    def __init__(self, snapshot, policy, fixed=None):
        self.snapshot = snapshot
        self.frames = snapshot.frames
        self.by_id = {f.frame_id: f for f in self.frames}
        self.policy = policy
        self.fixed = fixed
        self.layers = []
        self.full_queries = []
        self.full_keys = {}
        self.batched = {}

    def materialize(self, layer, ids, rope, dtype):
        sk, sv = self.snapshot.sink[layer]
        device = sk.device
        frames = {}
        for fid in set(itertools.chain.from_iterable(ids)):
            frame = self.by_id[fid]
            if frame.layers[layer].high_indices.device != device:
                entry = frame.layers[layer].to(device)
                frame = replace(frame, layers=frame.layers[:layer] + (entry,) + frame.layers[layer+1:])
            frames[fid] = frame
        sequences = [[frames[fid] for fid in row] for row in ids]
        if self.batched[layer]:
            return from_frames((sk, sv), (), layer, rope, dtype, frames_by_head=sequences)
        heads = []
        for h, sequence in enumerate(sequences):
            keys, values = [sk[h:h+1]], [sv[h:h+1]]
            positions = [torch.arange(sk.shape[1], device=device)]
            for frame in sequence:
                entry = frame.layers[layer]
                if not (_range(entry, True, h)[1] or _range(entry, False, h)[1]):
                    continue
                k, v, indices = entry.materialize_head(h)
                keys.append(k)
                values.append(v)
                positions.append(indices.long() + frame.rope_start)
            heads.append(RotaryCache(torch.cat(keys, 1)[None], torch.cat(values, 1)[None], torch.cat(positions)))
        return HeadwiseRotaryCache(tuple(heads))

    def retrieve_layer(self, layer, query, topk, profiler, *, position_bias, batched=False, question_key=None, **kwargs):
        self.batched[layer] = batched
        max_pos = kwargs.get('max_position_embeddings')
        qa_reserved = kwargs.get('qa_reserved_tokens', 0)
        available, native_order, _ = self.snapshot.rank_history(
            layer, query, position_bias, per_head=False,
            max_position_embeddings=max_pos, topk=topk, qa_reserved_tokens=qa_reserved)
        prob_available, prob_tensor, _ = self.snapshot.history_probabilities(
            layer, query, position_bias, question_key=question_key,
            max_position_embeddings=max_pos, topk=topk, qa_reserved_tokens=qa_reserved)
        if [f.frame_id for f in prob_available] != [f.frame_id for f in available]:
            raise ValueError('History ordering mismatch between native ranking and probability scoring')
        candidates = [f.frame_id for f in available]
        recent = self.snapshot.recent_ids
        heads = self.snapshot.sink[layer][0].shape[0]
        alive = np.array([[f.layers[layer].head_token_counts()[h] > 0 for f in available]
                          for h in range(heads)], dtype=bool)
        alive_counts = alive.sum(axis=1)
        k = min(topk-len(recent), len(candidates))
        prob = prob_tensor.cpu().numpy()
        masked_prob = np.where(alive, prob, -np.inf)
        orders = np.argsort(-masked_prob, axis=1, kind='stable')
        quotas = np.minimum(np.full(heads, k), alive_counts)
        if self.policy == 'native':
            orders = [native_order] * heads
        elif self.policy == 'shared_prob':
            orders = [np.argsort(-prob.mean(axis=0), kind='stable')] * heads
        elif self.policy == 'adaptive':
            quotas = allocations(prob, k, alive=alive)
        elif self.policy == 'fixed':
            quotas = fixed_allocation(self.fixed[layer], heads*k, alive_counts)
        elif self.policy == 'full':
            quotas = alive_counts.copy()
            self.full_queries.append(query.detach())
            if not batched:
                self.full_keys[layer] = question_key.detach()
        elif self.policy != 'equal':
            raise ValueError(f'Unknown policy {self.policy}')
        ids = pick_frames(orders, quotas, candidates, recent, alive=alive)
        past = self.materialize(layer, ids, position_bias, query.dtype)
        sink = self.snapshot.sink[layer][0].shape[1]
        self.layers.append(dict(candidate_ids=candidates, selected=ids, history_quotas=quotas.tolist(),
                                visual_tokens=[n-sink for n in prefix_lengths(past)], prob=prob,
                                alive=alive))
        return past, tuple(sorted(set(itertools.chain.from_iterable(ids))))


def retrieve(engine, snapshot, question_ids, policy, fixed=None):
    probe = RetrievalProbe(snapshot, policy, fixed)
    contexts = [RetrieveLayer(probe, i, engine.config['topk'], set(), observe_headwise=True) for i in range(len(engine.decoder.layers))]
    past = engine.decoder(input_ids=question_ids, past_key_values=contexts, use_cache=True).past_key_values
    return probe, past


def reference_curves(engine, probe, past):
    """Read the exact masked question keys and rebased video keys used by the full retrieval pass."""
    results = []
    for layer, (query, cache, rec) in enumerate(zip(probe.full_queries, past, probe.layers, strict=True)):
        lengths = prefix_lengths(cache)
        heads = len(lengths)
        group = query.shape[1] // heads
        nq, dim = query.shape[-2:]
        sink = probe.snapshot.sink[layer][0].shape[1]
        rows = []
        for h, length in enumerate(lengths):
            positions = torch.arange(nq, device=query.device) + length
            q = rotate_at(query[0, h*group:(h+1)*group], positions, engine.decoder.position_bias)
            # Ragged retrieval writes the current question to scratch without committing it.
            if isinstance(cache, HeadwiseRotaryCache):
                prefix = cache.heads[h]
                keys = torch.cat((rotate_at(prefix.key[0, 0], torch.arange(length, device=query.device) - prefix.positions,
                                            engine.decoder.position_bias),
                                  rotate_at(probe.full_keys[layer][0, h], positions, engine.decoder.position_bias)))
            else:
                base = cache.host_offsets[h]
                keys = cache.key[base:base+length+nq]
            scores = (q.float() @ keys.float().T) / math.sqrt(dim)
            future = torch.arange(length+nq, device=q.device)[None, :] > positions[:, None]
            mass = scores.masked_fill(future, -torch.inf).softmax(-1).mean((0, 1))
            frame_lengths = []
            for fid in rec['selected'][h]:
                entry = probe.by_id[fid].layers[layer]
                frame_lengths.append(_range(entry, True, h)[1] + _range(entry, False, h)[1])
            if sum(frame_lengths) + sink != length:
                raise ValueError('Frame boundaries differ from the attention cache')
            cumulative = torch.nn.functional.pad(mass.cumsum(0), (1, 0))
            boundaries = np.cumsum([sink, *frame_lengths])
            frame_mass = cumulative[torch.as_tensor(boundaries, device=q.device)].diff().tolist()
            by_id = dict(zip(rec['selected'][h], frame_mass, strict=True))
            order = np.argsort(-rec['prob'][h], kind='stable')
            history = np.array([by_id.get(f, 0.0) for f in rec['candidate_ids']])
            rows.append(dict(history_mass=float(history.sum()), mass_by_frame=history.tolist(),
                             rank=order.tolist(), coverage=(history[order].cumsum()/history.sum()).tolist()
                             if history.sum() > 0 else None))
        results.append(dict(layer=layer, candidate_ids=rec['candidate_ids'], heads=rows,
                            retrieval_probabilities=rec['prob'].tolist()))
    return results


def rewind(past):
    for cache in past:
        if isinstance(cache, RaggedKVCache):
            cache.generated = 0


def score_answer(engine, past, prompt_ids, letters, gold, *, generate=False, max_new_tokens=16):
    rewind(past)
    output = engine.decoder(input_ids=prompt_ids, past_key_values=past, use_cache=True)
    # Many single-layer swaps move logits less than an FP16 LM-head output ULP.
    # Use the same learned weights with FP32 accumulation for the five diagnostic scores.
    head = engine.model.lm_head
    bias = None if head.bias is None else head.bias[letters].float()
    logits = torch.nn.functional.linear(output.last_hidden_state[0, -1].float(),
                                        head.weight[letters].float(), bias)
    values = logits.log_softmax(dim=0).tolist()
    prediction = int(np.argmax(values))
    margin = values[gold] - max(v for i, v in enumerate(values) if i != gold)
    result = dict(option_logp=values, margin=margin, choice=prediction, choice_correct=prediction == gold)
    if generate:
        ids, _ = greedy_token_ids(engine.decoder, engine.model.lm_head, output, max_new_tokens,
                                  {engine.tokenizer.eos_token_id}, engine.check_cancel)
        answer = engine.tokenizer.decode(ids, skip_special_tokens=True).strip()
        match = re.match(r'^\(?([A-E])(?:\)|\b)', answer)
        generated_choice = string.ascii_uppercase.index(match[1]) if match else None
        result.update(answer=answer, generated_choice=generated_choice, correct=generated_choice == gold)
    return result


def swap_experiment(engine, probe, equal_past, prompt, letters, gold, layers, amount, rng):
    def score(past):
        return score_answer(engine, past, prompt, letters, gold)
    return score_swaps(engine, probe, equal_past, score, layers, amount, rng)


def score_swaps(engine, probe, equal_past, score, layers, requested, rng):
    results = []
    for layer in layers:
        rec = probe.layers[layer]
        p = rec['prob']
        alive = rec.get('alive')
        masked_p = np.where(alive, p, -np.inf) if alive is not None else p
        orders = np.argsort(-masked_p, axis=1, kind='stable')
        quotas_base = rec['history_quotas']
        alive_counts = alive.sum(axis=1) if alive is not None else np.full(len(p), p.shape[1], dtype=int)
        if len(p) < 2:
            continue
        pairs = []
        for donor, dest in itertools.permutations(range(len(p)), 2):
            amt = min(requested, int(quotas_base[donor]), int(alive_counts[dest]) - int(quotas_base[dest]))
            if amt > 0:
                pairs.append((donor, dest, amt))
        if not pairs:
            continue
        def gain(triple):
            donor, dest, amt = triple
            kd, kr = int(quotas_base[donor]), int(quotas_base[dest])
            return float(p[dest, orders[dest, kr:kr+amt]].sum() - p[donor, orders[donor, kd-amt:kd]].sum())
        best_donor, best_dest, best_amt = max(pairs, key=gain)
        pair_map = {(d, r): a for d, r, a in pairs}
        directions = [('suggested', (best_donor, best_dest, best_amt))]
        if (best_dest, best_donor) in pair_map:
            directions.append(('reverse', (best_dest, best_donor, pair_map[(best_dest, best_donor)])))
        others = [(d, r, a) for d, r, a in pairs if (d, r) not in ((best_donor, best_dest), (best_dest, best_donor))]
        if others:
            directions.append(('random', others[int(rng.randrange(len(others)))]))
        for direction, (donor, dest, amount) in directions:
            quotas = list(quotas_base)
            quotas[donor] -= amount
            quotas[dest] += amount
            ids = pick_frames(orders, quotas, rec['candidate_ids'], probe.snapshot.recent_ids, alive=alive)
            past = list(equal_past)
            past[layer] = probe.materialize(layer, ids, engine.decoder.position_bias, engine.dtype)
            result = score(past)
            results.append(dict(layer=layer, amount=amount, direction=direction, donor=donor, recipient=dest,
                                predicted_mass_gain=gain((donor, dest, amount)), selected=ids,
                                visual_tokens=[n-engine.sink_tokens for n in prefix_lengths(past[layer])], **result))
    return results


def mc_inputs(engine, question, options):
    letters = list(string.ascii_uppercase[:len(options)])
    cleaned = [re.sub(r'^[A-E]\.\s*', '', option) for option in options]
    choices = '\n'.join(f'({letter}) {option}' for letter, option in zip(letters, cleaned, strict=True))
    prompt = question_prompt(engine.family, f'Question: {question}\nOptions:\n{choices}\nOnly give the best option.', mc=True)
    prompt_ids = engine._question_ids(prompt)
    ids = []
    for letter in letters:
        # The prompt is already prefilled; the next token is a standalone continuation.
        continuation = engine.tokenizer.encode(letter, add_special_tokens=False)
        if len(continuation) != 1 or engine.tokenizer.decode(continuation) != letter:
            raise ValueError('Answer letter must be a single decodable token')
        ids.append(continuation[0])
    return prompt_ids.to(engine.device), ids


def serial_layers(probe):
    return [{k: v for k, v in row.items() if k not in ('prob', 'alive')} for row in probe.layers]


def observe_snapshot(engine, snapshot, doc, calibration, fixed, layers, amount, seed, max_new_tokens):
    """Evaluate the same EgoSchema question and policies in the CLI and web observation."""
    q = engine._question_ids(doc['question']).to(engine.device)
    if calibration:
        for layer in engine.decoder.layers:
            layer.self_attn._streaming_n_local = engine.sink_tokens + len(snapshot.frames)*engine.frame_tokens + q.numel()
        probe, _ = retrieve(engine, snapshot, q, 'adaptive')
        return dict(quotas=[x['history_quotas'] for x in probe.layers])
    prompt, letters = mc_inputs(engine, doc['question'], doc['option'])
    gold = int(doc['answer'])
    if not 0 <= gold < len(letters):
        raise ValueError('Missing correct option')
    # Prevent window fallback for a head receiving more than K frames, including the full reference.
    for layer in engine.decoder.layers:
        layer.self_attn._streaming_n_local = engine.sink_tokens + len(snapshot.frames)*engine.frame_tokens + max(q.numel(), prompt.numel()) + max_new_tokens
    result = dict(question_id=doc['question_idx'], question=doc['question'], choices=doc['option'], gold=gold)
    probe, past = retrieve(engine, snapshot, q, 'full')
    result['coverage'] = reference_curves(engine, probe, past)
    del probe, past
    result['policies'] = {}
    for name in ('native', 'shared_prob', 'adaptive', 'fixed', 'equal'):
        engine.check_cancel()
        if name == 'fixed' and fixed is None:
            continue
        probe, past = retrieve(engine, snapshot, q, name, fixed)
        answer = score_answer(engine, past, prompt, letters, gold, generate=True, max_new_tokens=max_new_tokens)
        result['policies'][name] = dict(layers=serial_layers(probe), **answer)
        if name == 'equal':
            swap_seed = f'{seed}/{doc["video_idx"]}'
            result['swaps'] = swap_experiment(engine, probe, past, prompt, letters, gold, layers,
                                              amount, random.Random(swap_seed))
        del probe, past
    return result


@torch.inference_mode()
def observe(engine, doc, args, calibration, fixed):
    engine.reset()
    video = args.data / 'videos' / (doc['video_idx']+'.mp4')
    times = []
    for timestamp, image in sampled_frames(str(video), args.fps):
        engine.append_frame(image, timestamp)
        times.append(timestamp)
    engine.close_segment()
    snapshot = engine.cache.acquire_snapshot(1)
    try:
        history = len(snapshot.frames) - len(snapshot.recent_ids)
        k = engine.config['topk'] - len(snapshot.recent_ids)
        if not 0 < k < history:
            raise ValueError('EgoSchema protocol needs more history than the per-head budget')
        if not calibration and not 0 < args.swap <= min(k, history-k):
            raise ValueError('Requested EgoSchema swap exceeds available history')
        result = observe_snapshot(engine, snapshot, doc, calibration, fixed, args.layers, args.swap, args.seed, 16)
        return dict(result, video_id=doc['video_idx'], question_id=doc['question_idx'], question=doc['question'],
                    choices=doc['option'], gold=int(doc['answer']), calibration=calibration, frame_timestamps=times,
                    recent_ids=snapshot.recent_ids, available_frames=len(snapshot.frames))
    finally:
        engine.cache.release_snapshot(1)


def main():
    from huggingface_hub import hf_hub_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/egoschema')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--model', default=StreamingConfig.model_path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--calibration', type=int, default=4)
    parser.add_argument('--videos', type=int, default=16)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--fps', type=float, default=0.5)
    parser.add_argument('--topk', type=int, default=32)
    parser.add_argument('--recent', type=int, default=2)
    parser.add_argument('--budget-tokens', type=int, default=8192)
    parser.add_argument('--scoring-strategy', choices=('summary', 'frame_mean_query', 'frame_info_nucleus'),
                        default='frame_info_nucleus')
    parser.add_argument('--scoring-scope', choices=('segment', 'frame'), default='frame')
    parser.add_argument('--rate-policy', choices=('legacy', 'info_bottleneck'), default='info_bottleneck')
    parser.add_argument('--swap', type=int, default=4)
    parser.add_argument('--layers', type=int, nargs='+', default=[6, 13, 20])
    args = parser.parse_args()
    dataset = EgoSchemaDataset(args.data)
    if min(args.calibration, args.videos, args.swap) < 1:
        parser.error('Need positive split sizes and swap size')
    records = dataset.records()
    cohort = dataset.cohort(args.videos, args.calibration, args.seed, records=records)
    docs = [records[vid] for vid in cohort['calibration'] + cohort['evaluation']]
    path = Path(args.model)
    if not path.is_dir():
        path = Path(hf_hub_download(args.model, 'config.json', local_files_only=True)).parent
    scope = args.scoring_scope if args.scoring_strategy in ('frame_mean_query', 'frame_info_nucleus') else 'segment'
    config = asdict(StreamingConfig(model_path=str(path), device=args.device, topk=args.topk,
                                    recent_frames=args.recent, budget_tokens=args.budget_tokens,
                                    scoring_strategy=args.scoring_strategy, compression_granularity='head',
                                    scoring_scope=scope, frame_score_batch_size=8 if scope == 'frame' else 1,
                                    rate_policy=args.rate_policy))
    args.output.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(
        Path(__file__).read_bytes() + (ROOT / 'model/suprkv/cache.py').read_bytes()
    ).hexdigest()
    manifest = dict(model=args.model, checkpoint=path.name, config={**config, 'model_path': path.name},
                    dtype='float16', option_readout='float32', greedy_readout='float16', dataset='EgoSchema labelled subset', seed=args.seed, fps=args.fps,
                    layers=args.layers, swap=args.swap, calibration=args.calibration, videos=args.videos,
                    video_ids=[x['video_idx'] for x in docs], code_sha256=code_hash,
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(args.device))
    run = args.output/'run.json'
    if run.exists() and json.loads(run.read_text()) != manifest:
        parser.error('Output contains a different protocol. Choose a distinct output directory.')
    run.write_text(json.dumps(manifest, indent=2)+'\n')
    engine = OneVisionEngine(config)
    if any(i < 0 or i >= len(engine.decoder.layers) for i in args.layers) or len(set(args.layers)) != len(args.layers):
        parser.error('Invalid or repeated swap layers')
    calibration = []
    for i, doc in enumerate(docs):
        target = args.output/(doc['video_idx']+'.json')
        print(f'[{i+1}/{len(docs)}] {doc["video_idx"]}', flush=True)
        if target.exists():
            result = json.loads(target.read_text())
        else:
            fixed = np.mean(calibration, axis=0) if i >= args.calibration else None
            result = observe(engine, doc, args, i < args.calibration, fixed)
            temp = target.with_suffix('.tmp')
            temp.write_text(json.dumps(result, allow_nan=False))
            os.replace(temp, target)
        if i < args.calibration:
            quotas = np.asarray(result['quotas'], dtype=float)
            calibration.append(quotas/quotas.sum(1, keepdims=True))
    from observation.plot_head_budget import plot
    plot(args.output)


if __name__ == '__main__':
    main()
