"""Build a validated shadow index; never replace or alter the source database.

Only schema 4 is accepted. The caller owns any eventual offline deployment.
Failures leave an explicitly incomplete shadow for inspection, never a success marker.
"""
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing
from .store import Store
from .worker import extract_user
from .policy import deny_capture
from .provenance import validate_derived

EXTRACTOR_VERSION = 'echo-1.5.0-review1'


def event_fingerprint(connection):
    rows = [list(r) for r in connection.execute(
        'SELECT namespace,turn,ts,role,text,digest FROM events ORDER BY namespace,turn,role')]
    return hashlib.sha256(json.dumps(rows,ensure_ascii=False,separators=(',', ':')).encode()).hexdigest()


def rebuild_shadow(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if not source.is_file() or source == destination:
        raise ValueError('An existing source and distinct new destination are required')
    destination.parent.mkdir(parents=True,exist_ok=True)
    # Reserve exclusively: never overwrite a user database, including on retry.
    with destination.open('xb'):
        pass
    with closing(sqlite3.connect(source.as_uri()+'?mode=ro', uri=True)) as original:
        version = original.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if version is None or str(version[0]) != '4':
            raise ValueError('Shadow rebuild requires schema 4')
        with closing(sqlite3.connect(destination)) as shadow:
            original.backup(shadow)
            before = event_fingerprint(shadow)
    store = Store(destination)
    try:
        with store.transaction():
            store._conn.execute("INSERT OR REPLACE INTO meta VALUES('rebuild_status','incomplete')")
            store._conn.execute("DELETE FROM meta WHERE key='rebuild_report'")
        with store.transaction():
            store._conn.execute("DELETE FROM facts")
            store._conn.execute("DELETE FROM slots")
            store._conn.execute("DELETE FROM extraction_marks")
            store._conn.execute("DELETE FROM jobs WHERE kind='extract'")
            # Do not alter requests, capture policy, generation or source identities.
            sources = store._conn.execute("SELECT namespace,turn,ts,text FROM events WHERE role='user' ORDER BY namespace,turn").fetchall()
            skipped = 0
            for row in sources:
                ns, turn, ts, text = row
                if deny_capture(text):
                    skipped += 1
                    continue
                facts, slots = extract_user(text, ts, turn)
                for fact in facts:
                    store.add_fact(ns, fact)
                    correction = fact.get('payload', {}).get('correction', {})
                    if correction.get('old'):
                        store.supersede(ns, correction['old'], turn, subject=fact.get('subject','user'))
                for slot in slots:
                    store.add_slot(ns,slot['slot'],slot['value'],turn,ts,slot['quote'],slot.get('confidence',.7))
                store.mark_extracted(ns,[turn])
            for ns in {row['namespace'] for row in sources}:
                _, _, _, rejected = validate_derived(ns,store.facts(ns),store.slots(ns),store.events(ns))
                if any(rejected.values()):
                    raise ValueError('Shadow contains unsupported derived records')
            if event_fingerprint(store._conn) != before:
                raise ValueError('Source history changed in shadow')
            if store._conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise ValueError('SQLite integrity check failed')
            report = dict(extractor_version=EXTRACTOR_VERSION,source=str(source),destination=str(destination),
                event_sha256=before,source_turns=len(sources),skipped_no_capture=skipped,
                facts=store._conn.execute('SELECT COUNT(*) FROM facts').fetchone()[0],
                slots=store._conn.execute('SELECT COUNT(*) FROM slots').fetchone()[0],
                source_modified=False,installed=False)
            store._conn.execute("INSERT OR REPLACE INTO meta VALUES('extractor_version',?)",(EXTRACTOR_VERSION,))
            store._conn.execute("INSERT OR REPLACE INTO meta VALUES('rebuild_report',?)",(json.dumps(report,ensure_ascii=False),))
            store._conn.execute("INSERT OR REPLACE INTO meta VALUES('rebuild_status','verified')")
        store._conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        return report
    finally:
        store.close()
