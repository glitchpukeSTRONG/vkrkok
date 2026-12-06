import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, fields
from pathlib import Path

from app.audit import Result, now

COLUMNS = tuple(f.name for f in fields(Result))
ASSESSMENT_COLUMNS = (
    "discipline", "label", "access", "purpose", "purpose_reason", "value_reason", "review",
)


class History:
    def __init__(self, path=Path("local/history.sqlite3")):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > 2:
                raise ValueError("История создана более новой версией приложения")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS models (
                    id TEXT PRIMARY KEY, version TEXT NOT NULL, name TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY, started TEXT NOT NULL, total INTEGER NOT NULL,
                    state TEXT NOT NULL, model_id TEXT REFERENCES models(id));
                CREATE TABLE IF NOT EXISTS results (
                    run_id INTEGER REFERENCES runs(id), line INTEGER NOT NULL,
                    original TEXT, checked TEXT, final TEXT, http INTEGER,
                    outcome TEXT, title TEXT, fragment TEXT, probability REAL,
                    decision TEXT, model TEXT, error TEXT, seconds REAL,
                    PRIMARY KEY (run_id,line));
                CREATE INDEX IF NOT EXISTS results_outcome ON results(outcome);
            """)
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] < 2:
                for name in ASSESSMENT_COLUMNS:
                    db.execute(f"ALTER TABLE results ADD COLUMN {name} TEXT NOT NULL DEFAULT ''")
                db.execute("PRAGMA user_version=2")

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.row_factory = sqlite3.Row
            db.create_function("fold", 1, str.casefold, deterministic=True)
            with db:
                yield db

    def begin(self, total, model):
        with self.connection() as db:
            key = f"{model.name}/{model.version}" if model else None
            if model:
                db.execute(
                    "INSERT OR IGNORE INTO models VALUES (?,?,?)",
                    (key, model.version, model.name),
                )
            return db.execute(
                "INSERT INTO runs(started,total,state,model_id) VALUES (?,?,?,?)",
                (now(), total, "Начата", key),
            ).lastrowid

    def save(self, run_id, result):
        names = ",".join(COLUMNS)
        args = asdict(result) | {"run_id": run_id}
        values = ",".join(":" + key for key in COLUMNS)
        with self.connection() as db:
            db.execute(
                f"INSERT INTO results(run_id,{names}) VALUES (:run_id,{values})", args
            )

    def finish(self, run_id, state):
        with self.connection() as db:
            db.execute("UPDATE runs SET state=? WHERE id=?", (state, run_id))

    def search(self, query="", outcome="", run_id=None):
        with self.connection() as db:
            sql = """SELECT results.* FROM results WHERE
                     (instr(fold(original),fold(?)) OR instr(fold(title),fold(?))
                      OR instr(fold(label),fold(?)) OR instr(fold(discipline),fold(?)))
                     AND (?='' OR outcome=?) AND (? IS NULL OR run_id=?)
                     ORDER BY run_id DESC,line"""
            return [
                dict(row)
                for row in db.execute(sql, (query, query, query, query, outcome, outcome, run_id, run_id))
            ]

    def runs(self):
        with self.connection() as db:
            return [
                dict(row) for row in db.execute("SELECT * FROM runs ORDER BY id DESC")
            ]
