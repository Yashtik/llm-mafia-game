"""Isolated, transactional results with a single writer and auditable retries."""

from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import sqlite3


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


class RunStore:
    def __init__(self, directory, spec, environment, resume=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = (self.directory / '.lock').open('a')
        self.conn = None
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db_path = self.directory / 'experiment.sqlite3'
            if db_path.exists() and not resume:
                raise ValueError('Results already exist; use --resume or a new output directory')
            self.conn = sqlite3.connect(db_path)
            self.conn.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY, started_at TEXT NOT NULL, environment TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trials (
                    model TEXT NOT NULL, condition TEXT NOT NULL, role TEXT NOT NULL,
                    repetition INTEGER NOT NULL, seed INTEGER NOT NULL, status TEXT NOT NULL,
                    record TEXT NOT NULL, PRIMARY KEY (model, condition, role, repetition)
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL,
                    model TEXT NOT NULL, condition TEXT NOT NULL, role TEXT NOT NULL,
                    repetition INTEGER NOT NULL, status TEXT NOT NULL, record TEXT NOT NULL
                );
            ''')
            row = self.conn.execute("SELECT value FROM metadata WHERE key = 'manifest'").fetchone()
            if row:
                self.manifest = json.loads(row[0])
                if self.manifest['spec'] != spec:
                    raise ValueError('Run configuration or game code changed; use a new output directory')
            else:
                self.manifest = {'schema_version': 1, 'created_at': now(), 'spec': spec,
                                 'environment': environment}
                with self.conn:
                    self.conn.execute("INSERT INTO metadata VALUES ('manifest', ?)", (encode(self.manifest),))
            (self.directory / 'manifest.json').write_text(
                json.dumps(self.manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
            with self.conn:
                cursor = self.conn.execute('INSERT INTO sessions (started_at, environment) VALUES (?, ?)',
                                           (now(), encode(environment)))
                self.session_id = cursor.lastrowid
        except BaseException:
            self.close()
            raise

    def completed(self, trial):
        row = self.conn.execute('''SELECT status FROM trials
            WHERE model=? AND condition=? AND role=? AND repetition=?''',
            tuple(trial[k] for k in ('model', 'condition', 'role', 'repetition'))).fetchone()
        return bool(row and row[0] == 'complete')

    def save(self, trial, record):
        if self.completed(trial):
            raise ValueError('Refusing to overwrite a completed trial')
        key = tuple(trial[k] for k in ('model', 'condition', 'role', 'repetition'))
        encoded = encode(record)
        with self.conn:
            self.conn.execute('''INSERT INTO attempts
                (session_id, model, condition, role, repetition, status, record)
                VALUES (?, ?, ?, ?, ?, ?, ?)''', (self.session_id, *key, record['status'], encoded))
            self.conn.execute('''INSERT OR REPLACE INTO trials
                (model, condition, role, repetition, seed, status, record)
                VALUES (?, ?, ?, ?, ?, ?, ?)''', (*key, trial['seed'], record['status'], encoded))

    def close(self):
        if self.conn is not None:
            self.conn.close()
        if not self.lock.closed:
            self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
