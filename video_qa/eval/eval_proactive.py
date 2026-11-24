"""Score StreamingBench Proactive Output predictions from a merged results CSV."""
import argparse
import csv
from pathlib import Path


def score(rows):
    total = triggered = on_time = correct = 0
    for row in rows:
        total += 1
        # A missed trigger has an empty answered_time. Zero is a valid timestamp.
        if row['answered_time'] == '':
            continue
        triggered += 1
        if abs(float(row['answered_time']) - float(row['gt_time'])) <= 2:
            on_time += 1
            correct += row['gt_output'] in row['final_answer']
    return total, triggered, on_time, correct


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--save_dir', type=Path)
    source.add_argument('--results_path', type=Path)
    args = parser.parse_args()
    path = args.results_path or args.save_dir / 'results.csv'
    with path.open(encoding='utf-8', newline='') as predictions:
        total, triggered, on_time, correct = score(csv.DictReader(predictions))
    print(f'#Samples: {total}')
    print(f'#Triggered: {triggered}')
    for name, count in [('time_accuracy', on_time), ('answer_accuracy', correct)]:
        print(f'{name}: {100 * count / total if total else 0:.2f}% ({count}/{total})')


if __name__ == '__main__':
    main()
