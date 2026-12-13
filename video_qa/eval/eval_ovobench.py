"""Score raw OVO-Bench predictions using the reference OVOBenchScore rules."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BACKWARD_TASKS = ('EPM', 'ASI', 'HLD')
REAL_TIME_TASKS = ('OCR', 'ACR', 'ATR', 'STU', 'FPD', 'OJR')
FORWARD_TASKS = ('REC', 'SSR', 'CRR')
CATEGORIES = (
    ('backward', BACKWARD_TASKS),
    ('realtime', REAL_TIME_TASKS),
    ('forward', FORWARD_TASKS),
)
TASK_CATEGORY = {task: category for category, tasks in CATEGORIES for task in tasks}


def score_response(task, response, ground_truth):
    """Return 1 or 0 matching OVO-Bench/utils/OVOBenchScore.py."""
    if response is None:
        return 0
    response = str(response)
    gt = '' if ground_truth is None else str(ground_truth)
    if task in BACKWARD_TASKS or task in REAL_TIME_TASKS:
        return int(bool(gt) and gt in response)
    if task == 'REC':
        digits = ''.join(re.findall(r'\d+', response))
        return int(digits == gt)
    if task in ('SSR', 'CRR'):
        if (response == 'N' and gt == 'No') or (response == 'Y' and gt == 'Yes'):
            return 1
        return int(bool(gt) and gt in response)
    raise ValueError(f'Unknown OVO-Bench task: {task}')


def score(rows):
    """Aggregate per-task, per-category macro averages and overall OVO-Bench accuracy."""
    task_counts = defaultdict(Counter)
    for row in rows:
        task = row['task']
        if task not in TASK_CATEGORY:
            raise ValueError(f'Unknown OVO-Bench task: {task}')
        correct = score_response(task, row.get('pred_answer', ''), row.get('ground_truth', ''))
        task_counts[task].update(total=1, correct=correct)

    categories = {}
    category_avgs = []
    total_all = 0
    correct_all = 0

    for category, task_order in CATEGORIES:
        tasks = {}
        task_accs = []
        cat_total = 0
        cat_correct = 0
        for task in task_order:
            if task not in task_counts:
                continue
            counts = task_counts[task]
            acc = 100.0 * counts['correct'] / counts['total']
            tasks[task] = dict(total=counts['total'], correct=counts['correct'], accuracy=acc)
            task_accs.append(acc)
            cat_total += counts['total']
            cat_correct += counts['correct']
        if tasks:
            cat_avg = sum(task_accs) / len(task_accs)
            categories[category] = dict(
                total=cat_total,
                correct=cat_correct,
                accuracy=cat_avg,
                tasks=tasks,
            )
            category_avgs.append(cat_avg)
            total_all += cat_total
            correct_all += cat_correct

    overall = sum(category_avgs) / len(category_avgs) if category_avgs else 0.0
    return dict(
        ovobench_accuracy=overall,
        total=total_all,
        correct=correct_all,
        categories=categories,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--save_dir', type=Path)
    source.add_argument('--results_path', type=Path)
    args = parser.parse_args()
    results_path = args.results_path or args.save_dir / 'results.csv'
    directory = args.save_dir or results_path.parent
    with results_path.open(encoding='utf-8', newline='') as handle:
        report = score(csv.DictReader(handle))
    output = json.dumps(report, ensure_ascii=False, indent=2)
    path = directory / 'ovobench_metrics.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(output + '\n', encoding='utf-8')
    temporary.replace(path)
    print(output)


if __name__ == '__main__':
    main()
