"""Local SQLite event journal. Raw content is never returned by monitoring queries."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path, days: int = 7, retain_all: bool = False):
        if days < 1:
            raise ValueError("Retention must be at least one day")
        self.path, self.days, self.retain_all = path, days, retain_all

    @contextmanager
    def session(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                db.execute("PRAGMA secure_delete=ON")
                db.execute("""CREATE TABLE IF NOT EXISTS events
                    (id TEXT PRIMARY KEY, stamp TEXT NOT NULL, event TEXT NOT NULL,
                     original TEXT, false_positive INTEGER DEFAULT 0)""")
                db.execute("CREATE INDEX IF NOT EXISTS events_stamp ON events(stamp)")
                cutoff = (datetime.now(timezone.utc) - timedelta(days=self.days)).isoformat()
                db.execute("DELETE FROM events WHERE stamp < ?", (cutoff,))
                yield db
        finally:
            db.close()

    def record(self, event: dict, original: str):
        retain = self.retain_all or event["action"] in ("REVIEW", "BLOCK")
        with self.session() as db:
            db.execute("INSERT INTO events(id,stamp,event,original) VALUES(?,?,?,?)",
                       (event["id"], event["timestamp"], json.dumps(event),
                        original if retain else None))

    def feedback(self, event_id: str) -> bool:
        with self.session() as db:
            return bool(db.execute("""UPDATE events SET false_positive=1 WHERE id=?
                AND json_extract(event,'$.verdict')='malicious'""", (event_id,)).rowcount)

    def summary(self) -> dict:
        with self.session() as db:
            db.row_factory = sqlite3.Row
            counts = dict(db.execute("""SELECT count(*) AS total,
                count(*) FILTER (WHERE json_extract(event,'$.verdict')='benign') AS benign,
                count(*) FILTER (WHERE json_extract(event,'$.verdict')='malicious') AS malicious,
                count(*) FILTER (WHERE json_extract(event,'$.action')='REVIEW') AS review,
                count(*) FILTER (WHERE json_extract(event,'$.action')='BLOCK') AS blocked,
                coalesce(sum(false_positive),0) AS false_positives,
                avg(json_extract(event,'$.latency_ms')) AS mean_latency_ms FROM events""").fetchone())
            rows = db.execute("SELECT event,false_positive FROM events ORDER BY stamp DESC LIMIT 50")
            return dict(counts=counts, events=[dict(json.loads(r["event"]), false_positive=bool(r["false_positive"])) for r in rows])


    def quarantined(self, event_id: str) -> dict | None:
        """Retrieve withheld content locally for manual inspection."""
        with self.session() as db:
            row = db.execute("""SELECT event,original FROM events WHERE id=?
                AND json_extract(event,'$.action') IN ('REVIEW','BLOCK')""", (event_id,)).fetchone()
            return dict(event=json.loads(row[0]), original=row[1]) if row else None
