"""Vision-feature segmentation and Key/hidden-state cosine observations."""
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch


EPSILON = 1e-6
SUMMARY_SYSTEM = (
    'Identify the main participants in a video segment and describe their visible '
    'actions concisely. Base your summary only on the provided frames.'
)
SUMMARY_PROMPT = (
    'Summarize the main entity\'s behavior in this segment in exactly one short sentence. '
    'Focus on the entity or tightly interacting entities most involved in the main action, '
    'prioritizing sustained or repeated participation. State who or what is doing what. '
    'Output only that factual sentence, without analysis, explanation, timestamps, '
    'or background details. If no action is visible, briefly describe the main visible '
    'entity\'s state without inventing an action.'
)


def summary_prompt(frames):
    times = ', '.join(f"{frame['timestamp']:.3f}s" for frame in frames)
    return f'{SUMMARY_PROMPT}\nSampled-frame timestamps, in image order: {times}.'


@contextmanager
def capture_keys(decoder, callback, check_cancel=lambda: None):
    """Capture k_proj output before head reshape/RoPE, without modifying outputs."""
    handles = []
    try:
        for index, layer in enumerate(decoder.layers):
            def hook(module, inputs, output, index=index):
                check_cancel()
                callback(index, output)
            handles.append(layer.self_attn.k_proj.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_hidden_states(decoder, callback, check_cancel=lambda: None):
    """Decoder block outputs, after both residuals and before final model norm."""
    handles = []
    try:
        for index, layer in enumerate(decoder.layers):
            def hook(module, inputs, output, index=index):
                check_cancel()
                callback(index, output[0] if isinstance(output, tuple) else output)
            handles.append(layer.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_queries(decoder, callback, check_cancel=lambda: None):
    """Capture the model's actual q_proj outputs before RoPE."""
    handles = []
    try:
        for index, layer in enumerate(decoder.layers):
            def hook(module, inputs, output, index=index):
                check_cancel()
                callback(index, output)
            handles.append(layer.self_attn.q_proj.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_values(decoder, callback, check_cancel=lambda: None):
    """Capture v_proj output before head reshape, without modifying outputs."""
    handles = []
    try:
        for index, layer in enumerate(decoder.layers):
            def hook(module, inputs, output, index=index):
                check_cancel()
                callback(index, output)
            handles.append(layer.self_attn.v_proj.register_forward_hook(hook))
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_token_states(decoder, callback, check_cancel=lambda: None, *, include_queries=False, include_values=False):
    with capture_keys(decoder, lambda layer, x: callback('key', layer, x), check_cancel), \
            capture_hidden_states(decoder, lambda layer, x: callback('hidden', layer, x), check_cancel), \
            (capture_queries(decoder, lambda layer, x: callback('query', layer, x), check_cancel)
             if include_queries else nullcontext()), \
            (capture_values(decoder, lambda layer, x: callback('value', layer, x), check_cancel)
             if include_values else nullcontext()):
        yield


@contextmanager
def capture_rotary_states(decoder, callback, check_cancel=lambda: None):
    """Observe native post-RoPE Q/K at SDPA dispatch without changing the forward."""
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import AttentionMaskInterface

    name = 'rvs_rotary_state_observer'
    def attention(module, query, key, value, attention_mask, **kwargs):
        check_cancel()
        callback(module.layer_idx, query, key)
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register(name, attention)
    AttentionMaskInterface.register(name, AttentionMaskInterface()['sdpa'])
    previous = decoder.config._attn_implementation
    decoder.config._attn_implementation = name
    try:
        yield
    finally:
        decoder.config._attn_implementation = previous


def selected_vision_features(output, layer, strategy):
    """Same feature-layer selection as OneVision, before projector and pooling."""
    if strategy not in ('full', 'default'):
        raise ValueError('Unsupported vision feature selection strategy')
    features = output.hidden_states[layer] if isinstance(layer, int) else torch.cat(
        [output.hidden_states[index] for index in layer], dim=-1)
    return features[:, 1:] if strategy == 'default' else features


def vision_frame_distances(features, previous=None, epsilon=EPSILON):
    """Aligned raw vision patches; carry the last frame across encoder batches."""
    if features.ndim != 3 or any(size < 1 for size in features.shape):
        raise ValueError('Expected nonempty vision features [frames, patches, dim]')
    distances = []
    for current in features:
        current = current.float()
        if previous is not None:
            if current.shape != previous.shape:
                raise ValueError('Vision patch grids or dimensions changed between frames')
            scale = (current.square().sum(-1).mean() + epsilon).sqrt()
            distances.append(float((current - previous).norm(dim=-1).mean() / scale))
        previous = current
    # A slice would keep the whole encoder batch alive.
    return np.asarray(distances), previous.detach().clone()


def segment_by_ema(distances, frames, alpha=.2, min_frames=1):
    """Use the prior EMA as threshold; first pair bootstraps without a boundary."""
    values = np.asarray(distances, dtype=np.float64)
    if values.shape != (len(frames) - 1,) or not len(frames):
        raise ValueError('Expected one distance per adjacent frame pair')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Distances must be finite and nonnegative')
    if not 0 < alpha <= 1 or type(min_frames) is not int or min_frames < 1:
        raise ValueError('Invalid EMA parameters')
    start, ema, segments, transitions = 0, None, [], []
    for index, distance in enumerate(values, 1):
        threshold = None if ema is None else max(EPSILON, ema)
        exceeds = threshold is not None and distance > threshold
        boundary = bool(exceeds and index - start >= min_frames)
        transitions.append(dict(previous_frame=index - 1, current_frame=index,
                                distance=float(distance), similarity=float(1 / (1 + distance)),
                                ema_before=ema, threshold=threshold, boundary=boundary,
                                reason='warmup' if threshold is None else
                                'boundary' if boundary else 'min_frames' if exceeds else 'below_threshold'))
        if boundary:
            segments.append(dict(start_frame=start, end_frame=index))
            start = index
        ema = float(distance) if ema is None else float((1 - alpha) * ema + alpha * distance)
        transitions[-1]['ema_after'] = ema
    segments.append(dict(start_frame=start, end_frame=len(frames)))
    for index, segment in enumerate(segments):
        selected = frames[segment['start_frame']:segment['end_frame']]
        segment.update(id=index, frame_indices=[f['index'] for f in selected],
                       first_timestamp=selected[0]['timestamp'], last_timestamp=selected[-1]['timestamp'])
    return dict(segments=segments, transitions=transitions,
                alpha=alpha, multiplier=1.0, min_frames=min_frames)


def cosine_matrix(text, visual):
    """Undefined (empty or zero-norm) embeddings are null, never fabricated zeros."""
    text, visual = np.asarray(text, dtype=np.float64), np.asarray(visual, dtype=np.float64)
    numerator = text @ visual.T
    denominator = np.linalg.norm(text, axis=-1)[:, None] * np.linalg.norm(visual, axis=-1)[None, :]
    valid = (denominator > 0) & np.isfinite(denominator) & np.isfinite(numerator)
    output = np.full(numerator.shape, np.nan)
    np.divide(numerator, denominator, out=output, where=valid)
    output = np.clip(output, -1, 1)
    return [[float(x) if np.isfinite(x) else None for x in row] for row in output]


STATE_DIRECTORIES = {'key': 'token_keys', 'value': 'token_values', 'hidden': 'token_hidden', 'query': 'token_queries',
                     'key_rope': 'token_keys_rope', 'query_rope': 'token_queries_rope',
                     'frame_query': 'frame_query_means', 'frame_query_var': 'frame_query_vars'}


class TokenStateStore:
    """Persist unpooled token states one layer at a time."""
    def __init__(self, directory, representation='key'):
        if representation not in STATE_DIRECTORIES:
            raise ValueError('Invalid representation')
        self.root = Path(directory) / STATE_DIRECTORIES[representation]
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, name, keys):
        keys = keys.detach().cpu()
        if keys.dtype == torch.bfloat16:
            keys = keys.float()  # NumPy has no native bfloat16 storage.
        np.save(self.root / name, keys.numpy(), allow_pickle=False)

    def video(self, layer, keys, frames):
        count = frames[0]['token_end'] - frames[0]['token_start']
        selected = keys[0, frames[0]['token_start']:frames[-1]['token_end']]
        self.write(f'video-{layer}.npy', selected.reshape(len(frames), count, -1))

    def summary(self, layer, index, keys):
        self.write(f'summary-{index}-{layer}.npy', keys)

    def frame_queries(self, layer, queries, frames):
        count = frames[0]['token_end'] - frames[0]['token_start']
        selected = queries[0, frames[0]['token_start']:frames[-1]['token_end']]
        means = selected.reshape(len(frames), count, -1).float().mean(dim=1)
        self.write(f'video-{layer}.npy', means)

    def frame_query_vars(self, layer, queries, frames):
        count = frames[0]['token_end'] - frames[0]['token_start']
        selected = queries[0, frames[0]['token_start']:frames[-1]['token_end']].reshape(len(frames), count, -1).float()
        q_ref = selected[:, :1, :]
        dq = selected - q_ref
        dq_mean = dq.mean(dim=1)
        var = ((dq * dq).mean(dim=1) - dq_mean * dq_mean).clamp(min=0.0)
        self.write(f'video-{layer}.npy', var)


def token_similarity(directory, result, summary_index, frame_index, layer, representation='key'):
    """Read just one frame and summary; rows=text tokens, columns=visual tokens."""
    experiment = result.get('segment_experiment', {})
    if 'token_similarity' not in experiment:
        raise ValueError('Token states are unavailable; regenerate the observation')
    available = experiment['token_similarity'].get('representations', ['key'])
    if representation not in ('key', 'hidden'):
        raise ValueError('Invalid representation; expected key or hidden')
    if representation not in available:
        raise ValueError('Requested token states are unavailable; regenerate the observation')
    segments = experiment['segments']
    if type(summary_index) is not int or not 0 <= summary_index < len(segments):
        raise ValueError('Invalid summary index')
    if type(frame_index) is not int or not 0 <= frame_index < len(result['frames']):
        raise ValueError('Invalid frame index')
    layers = result['model']['layers']
    if layer == 'all':
        selected = range(layers)
    elif isinstance(layer, str) and layer.isascii() and layer.isdigit() and 0 <= int(layer) < layers:
        selected = [int(layer)]
    else:
        raise ValueError('Invalid layer')
    tokens = segments[summary_index]['summary']['tokens']
    columns = result['sequence']['tokens_per_frame']
    total = np.zeros((len(tokens), columns), dtype=np.float64)
    root = Path(directory) / STATE_DIRECTORIES[representation]
    if tokens:
        for index in selected:
            visual = np.load(root / f'video-{index}.npy', mmap_mode='r', allow_pickle=False)[frame_index]
            text = np.load(root / f'summary-{summary_index}-{index}.npy', mmap_mode='r', allow_pickle=False)
            if visual.shape != (columns, text.shape[-1]) or text.shape[0] != len(tokens):
                raise ValueError('Stored token state dimensions do not match the result')
            # Nulls propagate to the all-layer mean; no token is dropped or pooled.
            total += np.asarray(cosine_matrix(text, visual), dtype=np.float64)
        total /= len(selected)
    matrix = [[float(v) if np.isfinite(v) else None for v in row] for row in total]
    return dict(summary_index=summary_index, frame_index=frame_index, layer=layer, representation=representation,
                text_tokens=tokens, image_tokens=columns, cosine=matrix,
                frame_token_start=result['frames'][frame_index]['token_start'])


def mean_segment_attention(query, key, heads, kv_heads, query_chunk=32, key_mask=None, head=None):
    """QK diagnostic; apply the explicit key mask before softmax per head/query.

    Return separate means of logits and probabilities. Do not softmax mean logits.
    A single head and a bounded query chunk are materialized at a time.
    With head set, average queries only for that native Query head.
    """
    query, key = np.asarray(query, dtype=np.float64), np.asarray(key, dtype=np.float64)
    if (query.ndim != 2 or key.ndim != 2 or min(query.shape) < 1 or min(key.shape) < 1
            or heads < 1 or kv_heads < 1 or heads % kv_heads or query_chunk < 1
            or query.shape[1] % heads or key.shape[1] % kv_heads
            or query.shape[1] // heads != key.shape[1] // kv_heads):
        raise ValueError('Invalid Q/K dimensions or GQA head configuration')
    if not np.isfinite(query).all() or not np.isfinite(key).all():
        raise ValueError('Attention requires finite Q/K states')
    if head is None:
        selected_heads = range(heads)
    elif type(head) is int:
        if not 0 <= head < heads:
            raise ValueError('Invalid Query head')
        selected_heads = [head]
    elif isinstance(head, (list, tuple, range)):
        selected_heads = list(head)
        if not selected_heads or any(type(h) is not int or not 0 <= h < heads for h in selected_heads):
            raise ValueError('Invalid Query head group')
    else:
        raise ValueError('Invalid Query head')
    if key_mask is None:
        key_mask = np.ones(len(key), dtype=bool)
    key_mask = np.asarray(key_mask)
    if key_mask.shape != (len(key),) or key_mask.dtype != np.bool_ or not key_mask.any():
        raise ValueError('Key mask must be boolean and retain at least one key')
    dim = query.shape[1] // heads
    q, k = query.reshape(-1, heads, dim), key.reshape(-1, kv_heads, dim)
    before, after = np.zeros(len(key)), np.zeros(len(key))
    for head in selected_heads:
        kh = k[:, head // (heads // kv_heads), :]
        for start in range(0, len(query), query_chunk):
            logits = q[start:start + query_chunk, head, :] @ kh.T / np.sqrt(dim)
            logits[:, ~key_mask] = -np.inf
            before += logits.sum(0)
            probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            after += probabilities.sum(0)
    return before / (len(selected_heads) * len(query)), after / (len(selected_heads) * len(query))


def mean_frame_info_nucleus(q_mean, q_var, key, value, heads, kv_heads, *, scope='frame', head_mode='all',
                            selected_head=None, kv_head=None):
    """Tempered Log-MGF attention `pi` and Value-Innovation score `psi = pi * ||v - y_mean||_2`."""
    q_mean = np.asarray(q_mean, dtype=np.float64)
    q_var = np.asarray(q_var, dtype=np.float64)
    key = np.asarray(key, dtype=np.float64)
    value = np.asarray(value, dtype=np.float64)
    if (q_mean.ndim != 2 or q_var.shape != q_mean.shape or key.ndim != 3 or value.shape != key.shape
            or min(q_mean.shape) < 1 or min(key.shape) < 1 or key.shape[0] != q_mean.shape[0]
            or heads < 1 or kv_heads < 1 or heads % kv_heads
            or q_mean.shape[1] % heads or key.shape[2] % kv_heads
            or q_mean.shape[1] // heads != key.shape[2] // kv_heads):
        raise ValueError('Invalid Q/K/V dimensions or GQA head configuration for frame_info_nucleus')
    if not (np.isfinite(q_mean).all() and np.isfinite(q_var).all()
            and np.isfinite(key).all() and np.isfinite(value).all()):
        raise ValueError('Information-nucleus scoring requires finite Q/K/V states')
    frames, count, _ = key.shape
    dim = q_mean.shape[1] // heads
    group = heads // kv_heads
    qm = q_mean.reshape(frames, heads, dim)
    qv = np.maximum(q_var.reshape(frames, heads, dim), 0.0)
    k = key.reshape(frames, count, kv_heads, dim).transpose(0, 2, 1, 3)
    v = value.reshape(frames, count, kv_heads, dim).transpose(0, 2, 1, 3)

    if head_mode == 'query':
        q_idx = int(selected_head)
        kh = q_idx // group
        qm_g = qm[:, q_idx:q_idx + 1, None, :]
        qv_g = qv[:, q_idx:q_idx + 1, None, :]
        k_sub = k[:, kh:kh + 1, :, :]
        v_sub = v[:, kh:kh + 1, :, :]
    elif head_mode == 'kv_group':
        kh = int(kv_head)
        qm_g = qm.reshape(frames, kv_heads, group, dim)[:, kh:kh + 1, :, :]
        qv_g = qv.reshape(frames, kv_heads, group, dim)[:, kh:kh + 1, :, :]
        k_sub = k[:, kh:kh + 1, :, :]
        v_sub = v[:, kh:kh + 1, :, :]
    else:
        qm_g = qm.reshape(frames, kv_heads, group, dim)
        qv_g = qv.reshape(frames, kv_heads, group, dim)
        k_sub = k
        v_sub = v

    if scope == 'frame':
        q_hat = qm_g.mean(axis=2)
        q_var_hat = np.maximum(qv_g.mean(axis=2) + np.square(qm_g - q_hat[:, :, None, :]).mean(axis=2), 0.0)
    else:
        seg_mean = qm_g.mean(axis=(0, 2), keepdims=True)
        seg_var = np.maximum(
            qv_g.mean(axis=(0, 2), keepdims=True) + np.square(qm_g - seg_mean).mean(axis=(0, 2), keepdims=True),
            0.0,
        )
        q_hat = np.broadcast_to(seg_mean.squeeze(2), (frames, qm_g.shape[1], dim))
        q_var_hat = np.broadcast_to(seg_var.squeeze(2), (frames, qm_g.shape[1], dim))

    k_ref = k_sub[:, :, :1, :]
    k_mean = k_ref + (k_sub - k_ref).mean(axis=2, keepdims=True)
    dk = k_sub - k_mean
    m_t = (dk * q_hat[:, :, None, :]).sum(axis=-1) / np.sqrt(dim)
    s_sq = np.maximum((dk * dk * q_var_hat[:, :, None, :]).sum(axis=-1) / float(dim), 0.0)
    temp_sq = 1.0 + (m_t * m_t + s_sq).mean(axis=-1, keepdims=True)
    inv_temp = 1.0 / np.sqrt(temp_sq)
    logits = m_t * inv_temp + 0.5 * np.log1p(s_sq / temp_sq)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    pi = np.exp(shifted)
    pi /= pi.sum(axis=-1, keepdims=True)
    v_ref = v_sub[:, :, :1, :]
    y_mean = v_ref.squeeze(2) + np.einsum('fhn,fhnd->fhd', pi, v_sub - v_ref)
    v_dev = np.linalg.norm(v_sub - y_mean[:, :, None, :], axis=-1)
    psi = pi * v_dev
    if head_mode == 'all':
        head_disp = np.sqrt(np.maximum((pi * np.square(v_dev)).sum(axis=-1, keepdims=True), 0.0))
        psi = np.where(head_disp > 1e-12, psi / np.maximum(head_disp, 1e-12), 0.0)
    return psi.mean(axis=1).reshape(-1), pi.mean(axis=1).reshape(-1)


def frame_query_attention(directory, result, segment_index, frame_index, layer, head='all', scope='segment',
                          strategy='frame_mean_query'):
    """Frame-mean Q or Stage-1 Information-Nucleus attends to image keys/values in its segment or frame."""
    experiment = result.get('segment_experiment', {})
    if 'frame_query_attention' not in experiment:
        raise ValueError('Frame Query means are unavailable; regenerate the observation')
    if scope not in ('segment', 'frame'):
        raise ValueError('Invalid scope; expected segment or frame')
    if strategy not in ('frame_mean_query', 'frame_info_nucleus'):
        raise ValueError('Invalid strategy; expected frame_mean_query or frame_info_nucleus')
    segments = experiment['segments']
    for value, upper, name in [(segment_index, len(segments), 'segment'),
                                (frame_index, len(result['frames']), 'frame')]:
        if type(value) is not int or not 0 <= value < upper:
            raise ValueError(f'Invalid {name} index')
    segment = segments[segment_index]
    if frame_index not in segment['frame_indices']:
        raise ValueError('Selected frame is outside the selected segment')
    layers = result['model']['layers']
    if layer == 'all':
        selected = range(layers)
    elif isinstance(layer, str) and layer.isascii() and layer.isdigit() and 0 <= int(layer) < layers:
        selected = [int(layer)]
    else:
        raise ValueError('Invalid layer')
    heads, kv_heads = result['model']['heads'], result['model']['kv_heads']
    group = heads // kv_heads
    if head == 'all':
        selected_head = None
        head_mode = 'all'
        kv_head = None
    elif isinstance(head, str) and head.startswith('kv:'):
        suffix = head[3:]
        if not (suffix.isascii() and suffix.isdigit() and 0 <= int(suffix) < kv_heads):
            raise ValueError('Invalid KV head')
        kv_head = int(suffix)
        selected_head = range(kv_head * group, (kv_head + 1) * group)
        head = f'kv:{kv_head}'
        head_mode = 'kv_group'
    elif isinstance(head, str) and head.isascii() and head.isdigit() and 0 <= int(head) < heads:
        selected_head = int(head)
        head = str(selected_head)
        kv_head = selected_head // group
        head_mode = 'query'
    else:
        raise ValueError('Invalid Query head')
    first, last = (frame_index, frame_index + 1) if scope == 'frame' else (segment['start_frame'], segment['end_frame'])
    count = result['sequence']['tokens_per_frame']
    total = (last - first) * count
    before, after = np.zeros(total), np.zeros(total)
    for index in selected:
        try:
            q = np.load(Path(directory) / 'frame_query_means' / f'video-{index}.npy', mmap_mode='r', allow_pickle=False)
            k = np.load(Path(directory) / 'token_keys' / f'video-{index}.npy', mmap_mode='r', allow_pickle=False)
            if strategy == 'frame_info_nucleus':
                q_var = np.load(Path(directory) / 'frame_query_vars' / f'video-{index}.npy', mmap_mode='r', allow_pickle=False)
                v = np.load(Path(directory) / 'token_values' / f'video-{index}.npy', mmap_mode='r', allow_pickle=False)
        except FileNotFoundError as exc:
            msg = ('Frame Q/K/V states for frame_info_nucleus are unavailable; regenerate the observation'
                   if strategy == 'frame_info_nucleus'
                   else 'Frame Q/K states are unavailable; regenerate the observation')
            raise ValueError(msg) from exc
        if (q.ndim != 2 or q.shape[0] != len(result['frames']) or k.ndim != 3
                or k.shape[:2] != (len(result['frames']), count)):
            raise ValueError('Stored frame Q/K dimensions do not match the result')
        if strategy == 'frame_info_nucleus':
            if q_var.shape != q.shape or v.shape != k.shape:
                raise ValueError('Stored frame Q-var/V dimensions do not match the result')
            psi, pi = mean_frame_info_nucleus(
                q[first:last], q_var[first:last], k[first:last], v[first:last],
                heads, kv_heads, scope=scope, head_mode=head_mode,
                selected_head=selected_head if head_mode == 'query' else None, kv_head=kv_head,
            )
            before += psi
            after += pi
        else:
            logits, probabilities = mean_segment_attention(q[first:last], k[first:last].reshape(total, -1),
                                                           heads, kv_heads, head=selected_head)
            before += logits
            after += probabilities
    before /= len(selected)
    after /= len(selected)
    offset = (frame_index - first) * count
    pre, post = before[offset:offset + count], after[offset:offset + count]
    if head_mode == 'all':
        head_desc = 'all KV heads' if strategy == 'frame_info_nucleus' else 'all heads'
    elif head_mode == 'kv_group':
        head_desc = f'the GQA query group of KV head {kv_head}'
    else:
        head_desc = 'the selected Query head'
    if strategy == 'frame_info_nucleus':
        mean_psi = float(pre.mean())
        max_psi = float(pre.max())
        is_flat = max_psi <= mean_psi * (1.0 + 1e-6)
        pre_pruned = [i != 0 for i in range(count)] if is_flat else [bool(val <= mean_psi) for val in pre]
        return dict(
            segment_index=segment_index, frame_index=frame_index, layer=layer, rope='pre',
            scope=scope, head=head, head_mode=head_mode, query_heads=heads, kv_heads=kv_heads,
            kv_head=kv_head,
            query_count=last - first, image_tokens=count, segment_tokens=total,
            frame_token_start=result['frames'][frame_index]['token_start'],
            pre_softmax=pre.tolist(), post_softmax=post.tolist(),
            pre_frame_mean=mean_psi, post_frame_mean=float(post.mean()),
            pre_pruned=pre_pruned, pruning_rule='scheffe',
            frame_masses=[dict(frame_index=first + i, mass=float(row.sum()))
                          for i, row in enumerate(after.reshape(-1, count))],
            segment_mass=float(after.sum()), scoring_strategy='frame_info_nucleus',
            normalization=('per frame and head: Tempered Log-MGF softmax over image tokens in each frame '
                           + ('using frame-local Query mean/variance' if scope == 'frame'
                              else 'using segment-pooled Law-of-Total-Variance Query prior')),
            aggregation=f'separate mean of Value-Innovation psi and Tempered Log-MGF pi over {head_desc} and selected layers',
            compression_score='value_innovation_scheffe; keep psi > mean(psi) with 1-token flat-frame anchor',
            positional_encoding='pre-RoPE centered Q/K and unrotated V; no rotation applied',
        )
    return dict(segment_index=segment_index, frame_index=frame_index, layer=layer, rope='pre',
                scope=scope, head=head, head_mode=head_mode, query_heads=heads, kv_heads=kv_heads,
                kv_head=kv_head,
                query_count=last-first, image_tokens=count, segment_tokens=total,
                frame_token_start=result['frames'][frame_index]['token_start'],
                pre_softmax=pre.tolist(), post_softmax=post.tolist(),
                pre_frame_mean=float(pre.mean()), post_frame_mean=float(post.mean()),
                frame_masses=[dict(frame_index=first+i, mass=float(row.sum()))
                              for i, row in enumerate(after.reshape(-1, count))],
                segment_mass=float(after.sum()), scoring_strategy='frame_mean_query',
                normalization=('per frame query and head: softmax over image tokens in the current frame; no causal mask'
                               if scope == 'frame'
                               else 'per frame query and head: softmax over all image tokens in the same segment; no causal mask'),
                aggregation=('separate mean of logits and probabilities over '
                             + ('current frame query, ' if scope == 'frame' else 'frame queries, ')
                             + head_desc + ' and selected layers'),
                compression_score=('pre_softmax; per-KV-head GQA mean thresholded at each frame mean'
                                   if head_mode == 'kv_group'
                                   else 'pre_softmax; each layer and frame thresholded at its own mean'),
                positional_encoding='pre-RoPE Q/K; no rotation applied')


def segment_attention(directory, result, summary_index, segment_index, frame_index, layer, rope='pre'):
    experiment = result.get('segment_experiment', {})
    if 'segment_attention' not in experiment:
        raise ValueError('Summary Queries are unavailable; regenerate the observation')
    segments = experiment['segments']
    for value, upper, name in [(summary_index, len(segments), 'summary'),
                                (segment_index, len(segments), 'segment'),
                                (frame_index, len(result['frames']), 'frame')]:
        if type(value) is not int or not 0 <= value < upper:
            raise ValueError(f'Invalid {name} index')
    segment = segments[segment_index]
    if frame_index not in segment['frame_indices']:
        raise ValueError('Selected frame is outside the selected segment')
    layers = result['model']['layers']
    if layer == 'all':
        selected = range(layers)
    elif isinstance(layer, str) and layer.isascii() and layer.isdigit() and 0 <= int(layer) < layers:
        selected = [int(layer)]
    else:
        raise ValueError('Invalid layer')
    if rope not in ('pre', 'post', 'both'):
        raise ValueError('Invalid RoPE mode; expected pre, post or both')
    modes = ['pre', 'post'] if rope == 'both' else [rope]
    available = experiment['segment_attention'].get('rope_modes', ['pre'])
    if any(mode not in available for mode in modes):
        raise ValueError('Post-RoPE states are unavailable; regenerate the observation')
    tokens = segments[summary_index]['summary']['tokens']
    count = result['sequence']['tokens_per_frame']
    first, last = segment['start_frame'], segment['end_frame']
    segment_tokens = (last - first) * count
    offset = (frame_index - first) * count
    # The logical key sequence is [all selected segment tokens, all summary tokens].
    # Every summary column (including the Query token itself) is masked explicitly.
    key_mask = np.arange(segment_tokens + len(tokens)) < segment_tokens
    variants = []
    for mode in modes:
        before, after = np.zeros(segment_tokens), np.zeros(segment_tokens)
        masked_mass = 0.0
        qdir = 'token_queries' if mode == 'pre' else 'token_queries_rope'
        kdir = 'token_keys' if mode == 'pre' else 'token_keys_rope'
        if tokens:
            for index in selected:
                q = np.load(Path(directory) / qdir / f'summary-{summary_index}-{index}.npy', mmap_mode='r', allow_pickle=False)
                k = np.load(Path(directory) / kdir / f'video-{index}.npy', mmap_mode='r', allow_pickle=False)[first:last]
                summary_k = np.load(Path(directory) / kdir / f'summary-{summary_index}-{index}.npy', mmap_mode='r', allow_pickle=False)
                if (q.shape[0] != len(tokens) or k.shape[:2] != (last - first, count)
                        or summary_k.shape != (len(tokens), k.shape[-1])):
                    raise ValueError('Stored Q/K dimensions do not match the result')
                combined_k = np.concatenate([k.reshape(-1, k.shape[-1]), summary_k], axis=0)
                logits, probabilities = mean_segment_attention(q, combined_k,
                    result['model']['heads'], result['model']['kv_heads'], key_mask=key_mask)
                before += logits[:segment_tokens]
                after += probabilities[:segment_tokens]
                masked_mass += float(probabilities[segment_tokens:].sum())
            before /= len(selected)
            after /= len(selected)
            masked_mass /= len(selected)
        variants.append(dict(rope=mode,
            pre_softmax=before[offset:offset + count].tolist() if tokens else [None] * count,
            post_softmax=after[offset:offset + count].tolist() if tokens else [None] * count,
            frame_masses=[dict(frame_index=first + i, mass=float(row.sum()) if tokens else None)
                          for i, row in enumerate(after.reshape(-1, count))],
            segment_mass=float(after.sum()) if tokens else None,
            summary_mass=masked_mass if tokens else None))
    return dict(summary_index=summary_index, segment_index=segment_index, frame_index=frame_index, layer=layer,
                text_tokens=tokens, image_tokens=count, segment_tokens=segment_tokens,
                frame_token_start=result['frames'][frame_index]['token_start'],
                **variants[0], variants=variants, requested_rope=rope,
                masked_summary_tokens=len(tokens), total_key_tokens=segment_tokens + len(tokens),
                mask='segment columns visible; ALL summary key columns set to -inf before softmax; prompt and other segments excluded',
                normalization='softmax over visible segment keys separately per summary token and query head',
                aggregation='mean of logits and mean of probabilities separately over summary tokens, query heads and selected layers',
                positional_encoding='pre/post native RoPE comparison using the original position IDs of each independent input',
                positions=dict(video_token_start=result['frames'][first]['token_start'],
                               video_token_end=result['frames'][last-1]['token_end'],
                               summary_token_start=segments[summary_index]['summary'].get('encoding_token_start'),
                               summary_token_end=segments[summary_index]['summary'].get('encoding_token_end')))
