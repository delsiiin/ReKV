"""Render measured head-budget results. Run separately to regenerate the report."""
import argparse
import base64
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

NAMES = {'native': 'Native shared', 'shared_prob': 'Prob. shared', 'equal': 'Equal / head',
         'adaptive': 'Adaptive', 'fixed': 'Fixed quota'}
DIRECTIONS = ('suggested', 'reverse', 'random')
COLORS = ['#0a776b', '#d18524', '#4167a5', '#935985', '#7a6845']


def paired_ci(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(2026)
    draws = rng.choice(values, (5000, len(values)), replace=True).mean(1)
    return [float(values.mean()), *np.quantile(draws, [.025, .975]).tolist()]


def retained_fractions(row, k):
    p = np.asarray(row['retrieval_probabilities'])
    mass = np.array([h['mass_by_frame'] for h in row['heads']])
    if mass.sum() <= 0:
        return None
    equal = np.argsort(-p, axis=1, kind='stable')[:, :k]
    slots = len(p)*k
    adaptive = np.argsort(-p.ravel(), kind='stable')[:slots]
    oracle = np.argsort(-mass.ravel(), kind='stable')[:slots]
    totals = [np.take_along_axis(mass, equal, axis=1).sum(), mass.ravel()[adaptive].sum(),
              mass.ravel()[oracle].sum()]
    return (np.asarray(totals)/mass.sum()).tolist()


def figure_coverage(output, docs, k):
    all_rows = [row for doc in docs for row in doc['coverage']]
    width = min(len(row['candidate_ids']) for row in all_rows)
    heads = len(all_rows[0]['heads'])
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    for h in range(heads):
        curves = [r['heads'][h]['coverage'][:width] for r in all_rows if r['heads'][h]['coverage'] is not None]
        y = np.mean(curves, axis=0)
        ax.plot(range(width+1), [0, *y], color=COLORS[h % len(COLORS)], label=f'KV {h}')
    ax.axvline(k, ls='--', lw=1, color='#67727c')
    ax.set(xlabel='Historical frames per head', ylabel='Fraction of historical attention',
           title='Coverage along retrieval rank', xlim=(0, width), ylim=(0, 1.02))
    ax.legend(ncol=2, loc='lower right', frameon=False)
    # Unconditional probability mass of the next ranked frame, before re-normalizing on history.
    gains = np.asarray([[[h['mass_by_frame'][h['rank'][k]] for h in row['heads']]
                         for row in d['coverage']] for d in docs])
    im = heat.imshow(100*gains.mean(0).T, aspect='auto', cmap='viridis', interpolation='nearest')
    heat.set(xlabel='Decoder layer (0-based)', ylabel='KV head', yticks=range(heads),
             title=f'Attention at rank {k+1}')
    fig.colorbar(im, ax=heat, label='% of all causal attention', shrink=.86)
    fig.savefig(output/'coverage.png', dpi=170)
    plt.close(fig)
    # Keep the reference hidden states and frame scores fixed for every mask.
    # The oracle optimizes retained attention only; it is unavailable during retrieval.
    retained = [v for row in all_rows if (v := retained_fractions(row, k)) is not None]
    return dict(historical_k=k, common_curve_length=width,
                retained_history_mass=dict(zip(('equal', 'adaptive', 'oracle'), np.mean(retained, axis=0).tolist())),
                mean_history_mass=float(np.mean([h['history_mass'] for r in all_rows for h in r['heads']])),
                mean_coverage_at_k=float(np.mean([h['coverage'][k-1] for r in all_rows for h in r['heads']
                                                  if h['coverage'] is not None])),
                mean_head_range_next_frame_mass=float(np.ptp(gains, axis=2).mean()))


def figure_swaps(output, docs, layers):
    effects = np.asarray([[[next(s['margin'] for s in d['swaps'] if s['direction'] == direction and s['layer'] == layer)
                           - d['policies']['equal']['margin'] for direction in DIRECTIONS] for layer in layers] for d in docs])
    by_video = effects.mean(1)
    fig, (ax, paired) = plt.subplots(1, 2, figsize=(10, 3.7), layout='constrained')
    xs = np.arange(len(layers))
    for j, name in enumerate(DIRECTIONS):
        ci = np.asarray([paired_ci(effects[:, i, j]) for i in range(len(layers))])
        ax.errorbar(xs+.16*(j-1), ci[:, 0], yerr=[ci[:, 0]-ci[:, 1], ci[:, 2]-ci[:, 0]],
                    fmt='o', color=COLORS[j], label=name.capitalize(), capsize=3)
    ax.axhline(0, color='#758088', lw=.9)
    ax.set(xticks=xs, xticklabels=layers, xlabel='Intervened layer', ylabel='Change in correct-option margin',
           title='Mean effect and 95% video bootstrap CI')
    ax.legend(frameon=False)
    for row in by_video:
        paired.plot(range(3), row, color='#b0bec3', lw=.7, alpha=.7, marker='.', ms=4)
    paired.plot(range(3), by_video.mean(0), color=COLORS[0], marker='o', lw=2.4, label='Mean')
    paired.axhline(0, color='#758088', lw=.9)
    paired.set(xticks=range(3), xticklabels=[s.capitalize() for s in DIRECTIONS],
               ylabel='Change in margin, averaged over layers', title='One line per held-out video')
    paired.legend(frameon=False)
    fig.savefig(output/'swaps.png', dpi=170)
    plt.close(fig)
    return dict(delta_margin={name: paired_ci(by_video[:, i]) for i, name in enumerate(DIRECTIONS)},
                suggested_minus_reverse=paired_ci(by_video[:, 0]-by_video[:, 1]),
                suggested_minus_random=paired_ci(by_video[:, 0]-by_video[:, 2]))


def figure_policies(output, docs):
    policies = {}
    base = np.array([d['policies']['equal']['margin'] for d in docs])
    fig = plt.figure(figsize=(11, 5.9), layout='constrained')
    grid = fig.add_gridspec(2, 1, height_ratios=[1.45, 1])
    acc, margin, tokens = grid[0].subgridspec(1, 3).subplots(sharey=True)
    mean_ax, variation_ax = grid[1].subgridspec(1, 2).subplots()
    for i, (name, label) in enumerate(NAMES.items()):
        vals = [d['policies'][name] for d in docs]
        margins = np.array([v['margin'] for v in vals])
        counts = [sum(sum(row['visual_tokens']) for row in v['layers']) for v in vals]
        correct = sum(v['correct'] for v in vals)
        mean, lo, hi = paired_ci(margins-base)
        policies[name] = dict(correct=correct, total=len(vals), mean_margin=float(margins.mean()),
                              delta_margin_vs_equal=[mean, lo, hi], mean_visual_head_tokens=float(np.mean(counts)))
        acc.barh(i, correct/len(vals), color=COLORS[i], height=.5)
        acc.text(correct/len(vals)+.02, i, f'{correct}/{len(vals)}', va='center', fontsize=9)
        margin.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt='o', capsize=3, color=COLORS[i])
        tokens.barh(i, np.mean(counts)/1e6, color=COLORS[i], height=.5)
    acc.set(yticks=range(len(NAMES)), yticklabels=list(NAMES.values()), xlim=(0, 1.22),
            xticks=[0, .5, 1], xlabel='Fraction correct', title='Greedy QA')
    acc.invert_yaxis()
    margin.axvline(0, lw=.9, color='#758088')
    margin.set(xlabel='Mean difference (95% CI)', title='Margin vs. equal quota')
    tokens.set(xlabel='Millions per question', title='Retrieved visual head-tokens')
    quotas = np.asarray([[layer['history_quotas'] for layer in doc['policies']['adaptive']['layers']]
                         for doc in docs])
    for ax, values, title, cmap in [(mean_ax, quotas.mean(0), 'Adaptive quota: mean across videos', 'viridis'),
                                     (variation_ax, quotas.std(0), 'Adaptive quota: variation across videos', 'magma')]:
        field = ax.imshow(values.T, cmap=cmap, aspect='auto', interpolation='nearest')
        ax.set(xlabel='Decoder layer', ylabel='KV head', yticks=range(values.shape[1]), title=title)
        fig.colorbar(field, ax=ax, shrink=.84, label='Frames' if ax is mean_ax else 'SD (frames)')
    fig.savefig(output/'policies.png', dpi=170)
    plt.close(fig)
    return policies


def report_data(docs, k):
    rows = []
    for doc in docs:
        sample = {key: doc[key] for key in ('video_id', 'question', 'choices', 'gold')}
        sample['layers'] = []
        for i, layer in enumerate(doc['coverage']):
            sample['layers'].append(dict(
                coverage=[[round(x, 5) for x in h['coverage']] if h['coverage'] is not None else []
                          for h in layer['heads']],
                history=[round(h['history_mass'], 5) for h in layer['heads']],
                retained=retained_fractions(layer, k),
                next_mass=[h['mass_by_frame'][h['rank'][k]] for h in layer['heads']],
                policies={name: [v['layers'][i]['history_quotas'], v['layers'][i]['visual_tokens']]
                          for name, v in doc['policies'].items()},
                swaps=[{k: s[k] for k in ('direction', 'donor', 'recipient', 'margin', 'predicted_mass_gain')}
                       for s in doc['swaps'] if s['layer'] == i]))
        sample['answers'] = {name: [v['answer'], v['correct'], v['margin']] for name, v in doc['policies'].items()}
        rows.append(sample)
    return rows


def plot(directory):
    directory = Path(directory)
    run = json.loads((directory/'run.json').read_text())
    docs = [json.loads((directory/(v+'.json')).read_text()) for v in run['video_ids'][run['calibration']:]]
    if len(docs) != run['videos'] or any(d['calibration'] or d['video_id'] != vid for d, vid in
                                         zip(docs, run['video_ids'][run['calibration']:], strict=True)):
        raise ValueError('Incomplete or mismatched evaluation split')
    k = run['config']['topk'] - run['config']['recent_frames']
    with plt.rc_context({'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelcolor': '#2f424d',
                         'axes.titleweight': 'bold', 'font.size': 9, 'axes.titlesize': 11}):
        summary = dict(coverage=figure_coverage(directory, docs, k),
                       swaps=figure_swaps(directory, docs, run['layers']), policies=figure_policies(directory, docs))
    quotas = np.array([[r['history_quotas'] for r in d['policies']['adaptive']['layers']] for d in docs])
    summary['allocation'] = dict(min=int(quotas.min()), max=int(quotas.max()),
                                 layers_with_empty_head=int((quotas.min(2) == 0).sum()), total=int(np.prod(quotas.shape[:2])))
    (directory/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    template = (Path(__file__).parent/'dist/head-budget.html').read_text()
    data = dict(run=run, summary=summary, samples=report_data(docs, k))
    html = template.replace('/*STUDY_DATA*/null', json.dumps(data, ensure_ascii=False, allow_nan=False).replace('<', r'\u003c'))
    cohort_script = (Path(__file__).parent/'dist/head-budget-cohort.js').read_text()
    html = html.replace('/*COHORT_SCRIPT*/', cohort_script)
    for filename in ('coverage.png', 'swaps.png', 'policies.png'):
        encoded = base64.b64encode((directory/filename).read_bytes()).decode('ascii')
        html = html.replace(f'src="{filename}"', f'src="data:image/png;base64,{encoded}"')
    (directory/'index.html').write_text(html)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    plot(parser.parse_args().directory)
