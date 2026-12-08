"""Run the EgoSchema head-budget cohort with the main job's compression and sampling settings."""
import numpy as np
import torch

from observation.data import decode_frames
from observation.head_budget import allocations, observe_snapshot


def coverage_at_budget(rows, topk, recent):
    """Compare equal, flattened probabilities and an attention oracle on the same full-pass query."""
    for row in rows:
        probabilities = np.asarray(row['retrieval_probabilities'])
        k = min(topk - len(recent), probabilities.shape[1])
        quotas = allocations(probabilities, k)
        masses = np.asarray([h['mass_by_frame'] for h in row['heads']])
        ordered = np.take_along_axis(masses, np.argsort(-probabilities, axis=1, kind='stable'), axis=1)
        total = masses.sum()
        slots = len(quotas)*k
        retained = dict(equal=ordered[:, :k].sum(),
                        adaptive=sum(values[:n].sum() for values, n in zip(ordered, quotas)),
                        oracle=np.sort(masses.ravel())[::-1][:slots].sum())
        row['retained'] = {name: float(value/total) if total > 0 else None for name, value in retained.items()}
        row['history_budget'] = k


@torch.inference_mode()
def run_study(engine, dataset, params, progress, check_cancel):
    cohort = params['head_budget_cohort']
    seed = params['head_budget_seed']
    records = dataset.records()
    layers = [i for i in (6, 13, 20) if i < len(engine.decoder.layers)] or [len(engine.decoder.layers)//2]
    total = len(cohort['calibration']) + len(cohort['evaluation'])
    evaluated, calibration, fractions = [], [], []
    fixed = None
    for phase in ('calibration', 'evaluation'):
        is_calibration = phase == 'calibration'
        if not is_calibration and fractions:
            fixed = np.mean(fractions, axis=0)
        for i, vid in enumerate(cohort[phase]):
            check_cancel()
            label = '校准' if is_calibration else '评估'
            done = len(calibration) + len(evaluated)
            progress('head_budget', f'EgoSchema {label} {i+1}/{len(cohort[phase])} · {vid}', .95 + .035*done/total)
            path = dataset.video_path(vid)
            try:
                images, frames, _ = decode_frames(path, params, None)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f'EgoSchema 视频 {vid} 采样失败：{exc}') from exc
            engine.reset()
            for image, frame in zip(images, frames, strict=True):
                check_cancel()
                engine.append_frame(image, frame['timestamp'])
            engine.close_segment()
            del images, image
            snapshot = engine.cache.acquire_snapshot(1, frames[-1]['timestamp'])
            try:
                row = observe_snapshot(engine, snapshot, records[vid], is_calibration, fixed, layers, 4, seed,
                                       engine.config['max_new_tokens'])
                video = dict(sample_id=vid, video_id=vid, recent_ids=snapshot.recent_ids,
                             source_indices=[f['source_index'] for f in frames],
                             timestamps=[f['timestamp'] for f in frames], available_frames=len(snapshot.frames))
            finally:
                engine.cache.release_snapshot(1)
                del snapshot
            if is_calibration:
                quotas = np.asarray(row['quotas'])
                slots = quotas.sum(1, keepdims=True)
                usable = bool(np.all(slots > 0))
                if usable:
                    fractions.append(quotas/slots)
                calibration.append(dict(**video, question_id=records[vid]['question_idx'], usable=usable, **row))
            else:
                coverage_at_budget(row['coverage'], engine.config['topk'], video['recent_ids'])
                for swap in row['swaps']:
                    swap['delta'] = swap['margin'] - row['policies']['equal']['margin']
                row['swap_skip_reason'] = None if row['swaps'] else '当前历史名额或候选数不足以在两个 head 间交换'
                evaluated.append(dict(**video, questions=[row]))

    questions = [v['questions'][0] for v in evaluated]
    summary = {}
    for name in questions[0]['policies']:
        scores = [q['policies'][name] for q in questions]
        correct = sum(score['correct'] for score in scores)
        summary[name] = dict(correct=correct, total=len(scores), accuracy=correct/len(scores),
                             mean_margin=float(np.mean([score['margin'] for score in scores])))
    return dict(dataset='EgoSchema', split='Subset', seed=seed, calibration=calibration, evaluation=evaluated,
                policy_summary=summary, fixed_fractions=fixed.tolist() if fixed is not None else None)
