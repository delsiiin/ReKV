"""Score raw ODVBench answers with StreamForest's MCQ and group metrics."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def extract_choice(response):
    text = response.strip()
    prefix = re.match(r'^([A-E])\.\s*(.+)$', text, re.I)
    if prefix:
        return prefix[1].upper()
    original = text.replace('\n', ' ').replace('\t', ' ')
    numeric_comma = re.search(r'\d,\d', original)
    text = original
    # StreamForest removes spaced punctuation and splits on unspaced punctuation.
    for mark in ';/[]"{}()=+\\_-<>@\x60,?!':
        remove = numeric_comma or mark + ' ' in original or ' ' + mark in original
        text = text.replace(mark, '' if remove else ' ')
    text = re.sub(r'\.(?!\d)', '', text, count=32)  # Reference passes re.UNICODE as the sub count.
    match = re.search(r'\b([A-E])\b', text, re.I)
    return match[1].upper() if match else ''


def score(rows):
    tasks = defaultdict(Counter)
    subtasks = defaultdict(Counter)
    subsubtasks = defaultdict(Counter)
    for row in rows:
        task = row['task']
        prediction = row['pred_answer']
        answered = prediction != ''
        correct = bool(row['correct_choice']) and extract_choice(prediction) == row['correct_choice']
        counts = dict(total=1, answered=int(answered), correct=int(correct))
        tasks[task].update(counts)
        subtasks[task, row['subtask']].update(counts)
        if row.get('subsubtask'):
            subsubtasks[task, row['subsubtask']].update(counts)

    def metrics(counts):
        accuracy = 100 * counts['correct'] / counts['answered'] if counts['answered'] else 0.
        return {**counts, 'accuracy': accuracy}

    by_task = {name: metrics(counts) for name, counts in tasks.items()}
    for level, groups in [('subtasks', subtasks), ('subsubtasks', subsubtasks)]:
        for (task, label), counts in groups.items():
            by_task[task].setdefault(level, {})[label] = metrics(counts)
    total = sum(counts['total'] for counts in tasks.values())
    # lmms_eval weights each task's returned accuracy by its annotation count.
    weighted = sum(task['total'] * task['accuracy'] for task in by_task.values())
    return dict(odvbench_accuracy=weighted / total if total else 0., total=total,
                answered=sum(c['answered'] for c in tasks.values()),
                correct=sum(c['correct'] for c in tasks.values()), tasks=by_task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save_dir', type=Path, required=True)
    directory = parser.parse_args().save_dir
    with (directory / 'results.csv').open(encoding='utf-8', newline='') as source:
        report = score(csv.DictReader(source))
    output = json.dumps(report, ensure_ascii=False, indent=2)
    path = directory / 'odvbench_metrics.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(output + '\n', encoding='utf-8')
    temporary.replace(path)
    print(output)


if __name__ == '__main__':
    main()
