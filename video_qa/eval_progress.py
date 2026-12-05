"""Durable question-level progress and the live CSV shared by run_eval workers."""
import csv
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4


DATABASE = 'progress.sqlite3'


@contextmanager
def result_directory(save_dir):
    directory = Path(save_dir)
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f'An evaluation is already using {directory}') from None
        yield directory
    finally:
        os.close(fd)


def export_csv(db, directory, fields):
    path = directory / 'results.csv.tmp'
    with path.open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fields)
        if fields:
            writer.writeheader()
        for row, in db.execute('SELECT record FROM answers ORDER BY chunk, position'):
            writer.writerow(json.loads(row))
    path.replace(directory / 'results.csv')


def export_stats(db, directory, num_chunks):
    for chunk, in db.execute('SELECT DISTINCT chunk FROM answers WHERE stats IS NOT NULL'):
        path = directory / f'{num_chunks}_{chunk}.stats.jsonl'
        temporary = path.with_suffix('.tmp')
        with temporary.open('w', encoding='utf-8') as output:
            for stats, in db.execute('SELECT stats FROM answers WHERE chunk = ? AND stats IS NOT NULL '
                                    'ORDER BY position', (chunk,)):
                output.write(stats + '\n')
        temporary.replace(path)


@contextmanager
def prediction_run(directory, anno_path, command, num_chunks, resume, *, open_ended, report_file=None):
    signature = json.dumps([command, hashlib.sha256(Path(anno_path).read_bytes()).hexdigest()])
    path = directory / DATABASE
    if resume and not path.exists() and (directory / 'results.csv').exists():
        raise ValueError('This results.csv has no resume checkpoint. Use --only_eval to score it '
                         'or start a fresh run without --resume.')
    with closing(sqlite3.connect(path, timeout=60)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS run (signature TEXT, token TEXT, fields TEXT, complete INTEGER)')
        db.execute('CREATE TABLE IF NOT EXISTS answers (chunk INTEGER, position INTEGER, '
                   'record TEXT, stats TEXT, PRIMARY KEY (chunk, position))')
        token = uuid4().hex
        with db:
            db.execute('BEGIN IMMEDIATE')
            state = db.execute('SELECT signature, fields, complete FROM run').fetchone()
            if resume and state:
                if signature != state[0]:
                    raise ValueError('Resume requires the same annotations, model, inference settings and chunk layout')
                fields, complete = json.loads(state[1]), state[2]
                db.execute('UPDATE run SET token = ?', (token,))
            else:
                fields, complete = [], False
                if open_ended and (directory / 'tmp').exists():
                    shutil.rmtree(directory / 'tmp')
                if report_file is not None:
                    (directory / report_file).unlink(missing_ok=True)
                db.execute('DELETE FROM answers')
                db.execute('DELETE FROM run')
                db.execute('INSERT INTO run VALUES (?, ?, ?, 0)', (signature, token, '[]'))
            # Discard any uncommitted CSV tail left by an interrupted writer.
            export_csv(db, directory, fields)
        yield None if complete else token
        if not complete:
            with db:
                fields = json.loads(db.execute('SELECT fields FROM run').fetchone()[0])
                export_csv(db, directory, fields)
                export_stats(db, directory, num_chunks)
                db.execute('UPDATE run SET complete = 1')


def require_complete(directory):
    path = directory / DATABASE
    if path.exists():
        with closing(sqlite3.connect(path)) as db:
            if not db.execute('SELECT 1 FROM run WHERE complete = 1').fetchone():
                raise ValueError('Prediction is incomplete. Run with --resume before --only_eval.')


@contextmanager
def chunk_writer(save_dir, chunk, token):
    if token is None:
        yield None
        return
    directory = Path(save_dir)
    with closing(sqlite3.connect(directory / DATABASE, timeout=60)) as db:
        yield ChunkWriter(db, directory, chunk, token)


class ChunkWriter:
    def __init__(self, db, directory, chunk, token):
        self.db, self.directory = db, directory
        self.chunk, self.token = chunk, token
        self.position = db.execute('SELECT COUNT(*) FROM answers WHERE chunk = ?', (chunk,)).fetchone()[0]

    def append(self, record, stats=None):
        # Serialize CSV appends under the same SQLite write lock as their checkpoints.
        # If interrupted between the two writes, resume regenerates the CSV from committed rows.
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            state = self.db.execute('SELECT fields FROM run WHERE token = ? AND complete = 0',
                                    (self.token,)).fetchone()
            if state is None:
                raise ValueError('This worker belongs to an expired evaluation run')
            fields = json.loads(state[0])
            self.db.execute('INSERT INTO answers VALUES (?, ?, ?, ?)',
                            (self.chunk, self.position, json.dumps(record, ensure_ascii=False),
                             json.dumps(stats, ensure_ascii=False) if stats is not None else None))
            write_header = not fields
            new_fields = [key for key in record if key not in fields]
            if new_fields:
                fields.extend(new_fields)
                self.db.execute('UPDATE run SET fields = ?', (json.dumps(fields),))
            if new_fields and not write_header:
                # Mixed question types and optional labels can extend an existing header.
                export_csv(self.db, self.directory, fields)
            else:
                with (self.directory / 'results.csv').open('a', encoding='utf-8', newline='') as output:
                    writer = csv.DictWriter(output, fields)
                    if write_header:
                        writer.writeheader()
                    writer.writerow(record)
        self.position += 1


def pending_samples(samples, saved, *, replay_prefix=False):
    """Drop a committed prefix by position, including repeated video IDs or questions."""
    for index, video in enumerate(samples):
        questions = video['conversations']
        if saved < len(questions):
            if replay_prefix:
                return samples[index:], saved
            return [dict(video, conversations=questions[saved:]), *samples[index + 1:]], 0
        saved -= len(questions)
    if saved:
        raise ValueError('Checkpoint contains more answers than the selected annotations')
    return [], 0
