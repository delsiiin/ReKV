"""Compare each KV head's independent top-k with the recorded layer selection."""
import argparse
import json
import math
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


NEITHER, BOTH, HEAD_ONLY, ACTUAL_ONLY, RECENT, EVICTED, ACTUAL, HEAD_EVICTED = range(8)
COLORS = ['#f5f7f8', '#087d78', '#edb75d', '#c1a6df', '#9ec3dd', '#d5dadd', '#344c59', '#e8cfc9']
LABELS = ['Neither', 'Both / All heads', 'KV head only', 'Other heads / Actual only', 'Protected', 'Frame evicted', 'Actual / Union', 'Head 0-bit evicted']


def selection_matrix(layer, trace, positions):
    """First row is the recorded layer selection (or union). Subsequent rows compare individual KV heads."""
    candidates = layer['frame_ids']
    columns = np.array([positions[i] for i in candidates], dtype=int)
    kv_heads = trace['kv_heads']
    cells = np.full((1 + kv_heads, len(positions)), EVICTED, dtype=np.uint8)
    selected_by_head = layer.get('selected_by_head')
    if selected_by_head is not None:
        union_set = set(layer['selected_frame_ids'])
        actual = np.isin(candidates, layer['selected_frame_ids'])
        head_token_counts = layer.get('head_token_counts') or {}
        if len(columns):
            cells[0, columns] = np.where(actual, ACTUAL, NEITHER)
            cells[1:, columns] = np.where(actual, ACTUAL_ONLY, NEITHER)
        recent_set = set(trace['recent_frame_ids'])
        head_hist_sets = [set(row) - recent_set for row in selected_by_head]
        shared_all = set.intersection(*head_hist_sets) if head_hist_sets else set()
        for head, picked_set in enumerate(head_hist_sets):
            for fid, col in zip(candidates, columns):
                counts = head_token_counts.get(str(fid))
                if counts is not None and head < len(counts) and counts[head] <= 0:
                    cells[1 + head, col] = HEAD_EVICTED
                elif fid in picked_set:
                    cells[1 + head, col] = BOTH if fid in shared_all else HEAD_ONLY
                elif fid in union_set:
                    cells[1 + head, col] = ACTUAL_ONLY
                else:
                    cells[1 + head, col] = NEITHER
        recent_cols = [positions[i] for i in trace['recent_frame_ids'] if i in positions]
        if recent_cols:
            cells[:, recent_cols] = RECENT
        return cells

    actual = np.isin(candidates, layer['selected_frame_ids'])
    scores = np.asarray(layer['scores'], dtype=np.float64)
    group = scores.shape[0] // kv_heads
    totals = scores.reshape(kv_heads, group, len(candidates)).sum(axis=1)
    order = np.argsort(-totals, axis=1, kind='stable')[:, :actual.sum()]

    if len(columns):
        cells[0, columns] = np.where(actual, ACTUAL, NEITHER)
        cells[1:, columns] = np.where(actual, ACTUAL_ONLY, NEITHER)
    for head, selected in enumerate(order):
        cells[1 + head, columns[selected]] = np.where(actual[selected], BOTH, HEAD_ONLY)
    recent_cols = [positions[i] for i in trace['recent_frame_ids'] if i in positions]
    if recent_cols:
        cells[:, recent_cols] = RECENT
    return cells


def head_overlap_labels(cells):
    """Label each KV row with full and scored-only overlap over that head's picks."""
    def percent(shared, picked):
        if not picked:
            return '—'
        hundredths = math.floor(10000 * shared / picked + .5)
        return f'{hundredths / 100:.2f}%'

    labels = ['Actual']
    protected = np.count_nonzero(cells[0] == RECENT)
    for head, row in enumerate(cells[1:]):
        shared = np.count_nonzero(row == BOTH)
        picked = shared + np.count_nonzero(row == HEAD_ONLY)
        labels.append(f'KV {head}   {percent(shared + protected, picked + protected)} | {percent(shared, picked)}')
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path, help='Path to the observation result.json')
    parser.add_argument('--side', choices=('before', 'after'), default='before')
    parser.add_argument('--question', type=int, default=1, help='Question ID in the run (starts at 1)')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding='utf-8'))
    runs = result.get('compression_experiment', {}).get('runs', {})
    answers = runs.get(args.side, {}).get('answers', [])
    answer = next((a for a in answers if a['question_id'] == args.question), {})
    trace = answer.get('head_retrieval')
    if not trace:
        parser.error('No head retrieval trace for this question and cache version')

    files = trace['layer_files']
    frame_ids = [frame['index'] for frame in result['frames']]
    positions = {fid: i for i, fid in enumerate(frame_ids)}
    rows = max(1, round(math.sqrt(len(files) * .6)), math.ceil(len(files) / 4) if len(frame_ids) > 32 else 1)
    cols = math.ceil(len(files) / rows)
    panel_width = 5 if len(frame_ids) > 32 else 3.15
    panel_height = max(1.6, .22 * (trace['kv_heads'] + 1) + .55)
    fig, axes = plt.subplots(rows, cols, squeeze=False, layout='constrained', sharex=True,
                             figsize=(max(7, panel_width * cols), panel_height * rows + 1.8))
    cmap = ListedColormap(COLORS)
    for ax, filename in zip(axes.flat, files):
        layer = json.loads((args.result.parent / filename).read_text(encoding='utf-8'))
        cells = selection_matrix(layer, trace, positions)
        ax.imshow(cells, vmin=-.5, vmax=len(COLORS)-.5, cmap=cmap, aspect='auto', interpolation='nearest')
        ax.axhline(.5, color='#344c59', linewidth=.8)
        ax.set_title(f"Layer {layer['layer']}", fontsize=10, loc='left')
        ticks = np.unique(np.linspace(0, len(frame_ids) - 1, min(6, len(frame_ids)), dtype=int))
        ax.set_xticks(ticks, [frame_ids[i] for i in ticks])
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel('Sampled frame ID', fontsize=9)
        ax.set_yticks(range(len(cells)), head_overlap_labels(cells))
        ax.tick_params(labelsize=8, length=2)
    for ax in list(axes.flat)[len(files):]:
        ax.set_visible(False)
    question = textwrap.fill(textwrap.shorten(answer['question'], width=185), width=max(50, 16 * cols))
    side = 'Uncompressed' if args.side == 'before' else 'Compressed'
    fig.suptitle(f"{side}  ·  Independent KV head vs. actual Top-K\n"
                 f"{result['sample']['video_id']}  ·  Q{args.question}\n{question}\n"
                 "KV rows show overlap with actual selection (full Top-K | scored frames only)",
                 fontsize=13)
    fig.legend(handles=[Patch(color=COLORS[i], label=LABELS[i]) for i in
                        (ACTUAL, BOTH, HEAD_ONLY, ACTUAL_ONLY, NEITHER, RECENT, HEAD_EVICTED, EVICTED)],
               loc='outside lower center', ncols=4, frameon=False, fontsize=9)
    output = args.output or args.result.with_name(f'head-retrieval-{args.side}-q{args.question}.png')
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == '__main__':
    main()
