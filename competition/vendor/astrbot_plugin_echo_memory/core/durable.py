"""Transactional event/outbox and generation fencing for the review candidate.

No external delivery is implemented. Leases protect extraction commits only.
"""
from contextlib import contextmanager, closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
import time
import uuid
from .policy import deny_capture


class StaleWork(ValueError):
    pass


class DurableMixin:
    def _initialize(self, path, schema):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # Admission must not wait for SQLite's lock on the event loop. These
        # process-local tickets only cover in-flight work owned by this Store;
        # persisted generations continue fencing committed requests and jobs.
        self._capture_ticket_lock = threading.Lock()
        self._capture_tickets = {}
        self._transaction_depth = 0
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        try:
            exists = self._conn.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone()
            old = self._conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() if exists else None
            version = int(old[0]) if old else 0
            if version not in (0,3,4):
                raise ValueError(f'Unsupported schema {version}; no downgrade or implicit migration')
            if version == 3:
                backup = Path(self.path + '.pre-v4-' + uuid.uuid4().hex[:8] + '.backup')
                with closing(sqlite3.connect(backup)) as target:
                    self._conn.backup(target)
            self._conn.execute('PRAGMA journal_mode=WAL')
            self._conn.execute('PRAGMA synchronous=FULL')
            with self.transaction():
                for statement in schema.split(';'):
                    if statement.strip(): self._conn.execute(statement)
                self._conn.execute('CREATE TABLE IF NOT EXISTS namespace_state(namespace TEXT PRIMARY KEY, generation INTEGER NOT NULL DEFAULT 0, next_turn INTEGER NOT NULL DEFAULT 1, capture_enabled INTEGER NOT NULL DEFAULT 1)')
                self._conn.execute('CREATE TABLE IF NOT EXISTS requests(namespace TEXT NOT NULL, request_id TEXT NOT NULL, generation INTEGER NOT NULL, turn INTEGER NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(namespace,request_id))')
                self._conn.execute('CREATE TABLE IF NOT EXISTS extraction_marks(namespace TEXT NOT NULL, turn INTEGER NOT NULL, generation INTEGER NOT NULL, PRIMARY KEY(namespace,turn))')
                # Persistent progress cache. A row is only a hint: generation, gaps and
                # source deletions can invalidate it, so every read re-checks the tail.
                self._conn.execute('CREATE TABLE IF NOT EXISTS extract_progress(namespace TEXT PRIMARY KEY, generation INTEGER NOT NULL, through INTEGER NOT NULL, updated_at REAL NOT NULL)')
                columns={r['name'] for r in self._conn.execute('PRAGMA table_info(jobs)')}
                for name,definition in [('generation','INTEGER NOT NULL DEFAULT 0'),('next_run','REAL NOT NULL DEFAULT 0'),('job_key',"TEXT NOT NULL DEFAULT ''")]:
                    if name not in columns:self._conn.execute(f'ALTER TABLE jobs ADD COLUMN {name} {definition}')
                self._conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_job_key ON jobs(namespace,generation,job_key) WHERE job_key<>''")
                self._conn.execute("CREATE INDEX IF NOT EXISTS idx_jobs_unfinished ON jobs(namespace,generation,id) WHERE status<>'done'")
                for r in self._conn.execute("SELECT key FROM meta WHERE substr(key,1,10)='extracted:'").fetchall():
                    ns,turn=r['key'][10:].rsplit(':',1)
                    if turn.isdigit():self._conn.execute('INSERT OR IGNORE INTO extraction_marks VALUES(?,?,0)',(ns,int(turn)))
                self._conn.execute("DELETE FROM meta WHERE substr(key,1,10)='extracted:'")
                if version == 3:
                    # Legacy indexes have no enforced source checks. Rebuild them
                    # from retained user events, keeping the pre-migration backup.
                    for table in ('facts','slots','extraction_marks'):
                        self._conn.execute(f'DELETE FROM {table}')
                    self._conn.execute("DELETE FROM jobs WHERE kind='extract'")
                    for e in self._conn.execute("SELECT namespace,turn FROM events WHERE role='user' ORDER BY namespace,turn").fetchall():
                        self.enqueue(e['namespace'],'extract',{'turn':e['turn']},job_key='extract:'+str(e['turn']))
                self._conn.execute("INSERT OR REPLACE INTO meta VALUES('schema_version','4')")
        except BaseException:
            self._conn.close()
            raise

    @contextmanager
    def transaction(self):
        with self._lock:
            outer=self._transaction_depth==0
            savepoint=f'nested_{self._transaction_depth}'
            self._conn.execute('BEGIN IMMEDIATE' if outer else 'SAVEPOINT '+savepoint)
            self._transaction_depth+=1
            try:
                yield
            except BaseException:
                if outer:self._conn.rollback()
                elif self._conn.in_transaction:
                    self._conn.execute('ROLLBACK TO '+savepoint)
                    self._conn.execute('RELEASE '+savepoint)
                raise
            else:
                if outer:
                    try:self._conn.commit()
                    except BaseException:
                        # COMMIT itself may fail while leaving the transaction
                        # open. The body handler above cannot catch an exception
                        # raised in this else block. Roll back before resetting
                        # depth, or a retry starts BEGIN inside a stale write.
                        self._conn.rollback()
                        raise
                else:self._conn.execute('RELEASE '+savepoint)
            finally:self._transaction_depth-=1

    def _exec(self, sql, args=()):
        with self.transaction():return self._conn.execute(sql,tuple(args))

    def _state(self,ns):
        if not isinstance(ns,str) or not ns.strip():raise ValueError('Namespace required')
        self._conn.execute('INSERT OR IGNORE INTO namespace_state(namespace,next_turn) SELECT ?,COALESCE(MAX(turn),0)+1 FROM events WHERE namespace=?',(ns,ns))
        return self._conn.execute('SELECT * FROM namespace_state WHERE namespace=?',(ns,)).fetchone()

    def generation(self, ns):
        with self.transaction():return self._state(ns)['generation']

    def peek_generation(self, ns):
        """Read without creating namespace state, including an empty preview."""
        if not isinstance(ns,str) or not ns.strip():
            raise ValueError('Namespace required')
        rows=self._query('SELECT generation FROM namespace_state WHERE namespace=?',(ns,))
        return int(rows[0]['generation']) if rows else 0

    def set_capture(self, ns, enabled):
        """Stop or resume recording; this deliberately does not move the version.

        `read_version` answers one question: "is the readable content still the
        content a reader validated?" Turning capture off changes what will be
        written next, not what is already readable -- `ingest_request` merely
        returns None while `capture_enabled` is 0, and every existing event,
        fact and slot stays visible and unchanged.

        Publishing a snapshot built across a capture-off therefore hands the
        caller the same content the current version already describes, so
        bumping `content_revision` here would drop that build for nothing while
        costing a full re-index.

        The one thing capture-off does invalidate is admission, not content, so
        the capture tickets are revoked below. Anything that actually removes or
        rewrites readable rows (clear, prune, delete_fact, import) must move the
        version instead -- see `_bump_content_revision`. A test pins this
        asymmetry: `tests/test_version_coverage.py::
        test_capture_off_does_not_move_version`.
        """
        with self.transaction():
            state = self._state(ns)
            self._conn.execute('UPDATE namespace_state SET capture_enabled=? WHERE namespace=?',(int(bool(enabled)),ns))
            # Also revoke tickets issued while capture was OFF. Otherwise an
            # off-period message queued behind a slow executor could enter as
            # soon as capture is turned back on.
            if not enabled or not state['capture_enabled']:
                self._invalidate_capture_tickets(ns)

    def capture_ticket(self, ns):
        """Admit a hook before its first await, without database I/O.

        This is a per-Store lifecycle fence, not an inter-process coordination
        protocol. A clear/capture-off invalidates all earlier admissions for
        this namespace, even when their executor thread has not started yet.
        """
        if not isinstance(ns, str) or not ns.strip():
            raise ValueError('Namespace required')
        with self._capture_ticket_lock:
            if ns not in self._capture_tickets:
                self._capture_tickets[ns] = uuid.uuid4().hex
            return self._capture_tickets[ns]

    def _invalidate_capture_tickets(self, ns):
        # Called inside the write transaction. Rollback may conservatively
        # invalidate accepted work, but can never re-admit obsolete input.
        with self._capture_ticket_lock:
            self._capture_tickets[ns] = uuid.uuid4().hex

    def _capture_ticket_valid(self, ns, ticket):
        with self._capture_ticket_lock:
            return self._capture_tickets.get(ns) == ticket

    def capture_enabled(self, ns):
        with self.transaction():return bool(self._state(ns)['capture_enabled'])

    def latest_turn(self, ns):
        return self._query('SELECT COALESCE(MAX(turn),0) AS t FROM events WHERE namespace=?',(ns,))[0]['t']

    def put_event(self,namespace,turn,ts,role,text):
        if role not in ('user','bot'):raise ValueError('Unsupported source role')
        if role=='user' and deny_capture(text):return False
        digest=hashlib.sha256(text.encode()).hexdigest()
        with self.transaction():
            self._state(namespace)
            prior=self._conn.execute('SELECT text FROM events WHERE namespace=? AND turn=? AND role=?',(namespace,turn,role)).fetchone()
            if prior:
                if prior['text']!=text:raise ValueError('Event identity collision')
                return False
            self._conn.execute('INSERT INTO events(namespace,turn,ts,role,text,digest) VALUES(?,?,?,?,?,?)',(namespace,turn,ts,role,text,digest))
            self._conn.execute('UPDATE namespace_state SET next_turn=MAX(next_turn,?) WHERE namespace=?',(int(turn)+1,namespace))
            if role=='user':
                # A turn at or below the cached frontier means backfill or reuse;
                # drop the hint so the next read recomputes instead of trusting it.
                row=self._conn.execute('SELECT through FROM extract_progress WHERE namespace=?',(namespace,)).fetchone()
                if row is not None and int(turn)<=int(row['through']):
                    self._conn.execute('DELETE FROM extract_progress WHERE namespace=?',(namespace,))
            return True

    def put_turn(self,namespace,turn,ts,user_text,bot_text=''):
        if deny_capture(user_text):return 0
        with self.transaction():
            n=int(self.put_event(namespace,turn,ts,'user',user_text))
            if bot_text:n+=int(self.put_event(namespace,turn,ts,'bot',bot_text))
            return n

    def ingest_request(self,ns,request_id,ts,text,*,capture_ticket=None):
        if not request_id:raise ValueError('Request ID required')
        if deny_capture(text):return None
        digest=hashlib.sha256(text.encode()).hexdigest()
        with self.transaction():
            if capture_ticket is not None and not self._capture_ticket_valid(ns, capture_ticket):
                return None
            state=self._state(ns)
            if not state['capture_enabled']:return None
            prior=self._conn.execute('SELECT * FROM requests WHERE namespace=? AND request_id=?',(ns,request_id)).fetchone()
            if prior:
                if prior['generation']!=state['generation']:return None
                if prior['digest']!=digest:raise ValueError('Request ID reused with different input')
                ref = dict(prior)
                if capture_ticket is not None:ref['capture_ticket'] = capture_ticket
                return ref
            turn=state['next_turn'];gen=state['generation']
            self.put_event(ns,turn,ts,'user',text)
            self._conn.execute('INSERT INTO requests VALUES(?,?,?,?,?)',(ns,request_id,gen,turn,digest))
            self.enqueue(ns,'extract',{'turn':turn},job_key='extract:'+str(turn))
            ref = dict(namespace=ns,request_id=request_id,generation=gen,turn=turn,digest=digest)
            if capture_ticket is not None:ref['capture_ticket'] = capture_ticket
            return ref

    def attach_response(self,ns,request_id,generation,ts,text,*,capture_ticket=None):
        with self.transaction():
            if capture_ticket is not None and not self._capture_ticket_valid(ns, capture_ticket):
                return False
            state=self._state(ns)
            if state['generation']!=generation or not state['capture_enabled']:return False
            r=self._conn.execute('SELECT turn FROM requests WHERE namespace=? AND request_id=? AND generation=?',(ns,request_id,generation)).fetchone()
            if not r:return False
            # Tool loops/stream repeats may have multiple responses; retain the first complete one.
            if self._conn.execute("SELECT 1 FROM events WHERE namespace=? AND turn=? AND role='bot'",(ns,r['turn'])).fetchone():return False
            return self.put_event(ns,r['turn'],ts,'bot',text)

    def _validate_quote(self,ns,turn,quote,role='user'):
        rows=self._conn.execute('SELECT text FROM events WHERE namespace=? AND turn=? AND role=?',(ns,turn,role)).fetchall()
        if not quote or not any(quote in r['text'] for r in rows):raise ValueError('Quote/source mismatch')

    def add_fact(self,namespace,fact):
        with self.transaction():
            role='bot' if fact.get('subject')=='assistant' else 'user'
            self._validate_quote(namespace,int(fact.get('source_turn',0)),str(fact.get('quote','')),role)
            confidence=float(fact.get('confidence',.6))
            if not math.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('Invalid confidence')
            if not fact.get('value') or not fact.get('attribute'):raise ValueError('Empty fact')
            return self._insert_fact_unchecked(namespace,fact)

    def supersede(self,namespace,old_text,turn,attribute=None,subject='user'):
        """Conservative legacy correction: never mass-invalidate substring matches.

        A unique match is necessary but does not prove semantic entity identity.
        Ambiguous matches remain visible until a scoped resolver is available.
        """
        old=str(old_text or '').strip()
        if not old or len(old)<2:return 0
        if type(turn) is not int or turn<=0:raise ValueError('Positive correction turn required')
        sql=("SELECT id FROM facts WHERE namespace=? AND source_turn<?"
             " AND valid_until='' AND subject=? AND instr(value,?)>0")
        args=[namespace,turn,subject,old]
        if attribute:
            sql+=' AND attribute=?'
            args.append(str(attribute))
        with self.transaction():
            if not self._conn.execute("SELECT 1 FROM events WHERE namespace=? AND turn=? AND role='user'",(namespace,turn)).fetchone():
                raise ValueError('Correction source missing')
            matches=self._conn.execute(sql,args).fetchall()
            if len(matches)!=1:
                if matches:self.audit(namespace,'correction_ambiguous',{'turn':turn,'candidate_count':len(matches)})
                return 0
            cur=self._conn.execute('UPDATE facts SET valid_until=? WHERE namespace=? AND id=?',(str(turn),namespace,matches[0]['id']))
            return int(cur.rowcount or 0)

    def add_slot(self,namespace,slot,value,turn,ts,quote='',confidence=.7):
        with self.transaction():
            self._validate_quote(namespace,turn,quote)
            if not math.isfinite(float(confidence)) or not 0<=confidence<=1:raise ValueError('Invalid confidence')
            self._insert_slot_unchecked(namespace,slot,value,turn,ts,quote,confidence)

    def mark_extracted(self,namespace,turns,note=''):
        turns=[int(t) for t in turns]
        with self.transaction():
            gen=self._state(namespace)['generation']
            for turn in turns:self._conn.execute('INSERT OR REPLACE INTO extraction_marks VALUES(?,?,?)',(namespace,turn,gen))
            if turns:self._bump_progress(namespace,turns)

    def has_facts_for_turn(self,namespace,turn):
        return bool(self._query('SELECT 1 FROM extraction_marks WHERE namespace=? AND turn=?',(namespace,turn)))

    def watermark(self,ns):
        # Return one scalar, not the entire history. Only marks from the current
        # generation may advance the contiguous USER-event extraction frontier.
        # A namespace with no stored state has never accepted a user event, so the
        # answer is 0 without creating state: status/audit readers stay read-only.
        if self._query_one('SELECT 1 FROM namespace_state WHERE namespace=?',(ns,)) is None:
            return 0
        with self.transaction():
            through,gen=self._cached_progress(ns)
            if through is None:
                return self._watermark_scan(ns)
            # The hint is only accepted when nothing below it went missing. One
            # scalar row (two COUNTS, no text, no Python list) proves it: every
            # user turn up to 'through' must carry exactly one mark of this
            # generation. Deleted marks, a rebuilt index or a hand-edited table
            # break the equality and force a full recompute.
            if through>0 and not self._cache_intact(ns,through,gen):
                return self._watermark_scan(ns)
            # Every user turn up to 'through' was marked when the row was written.
            # Only the tail above it can still be unfinished, so one indexed range
            # query decides whether the cached value is still the answer.
            return self._frontier_from(ns,through)

    def _cache_intact(self,ns,through,gen):
        # Equal counts can hide a missing mark paired with an orphan mark.
        gap=self._query_one("""SELECT 1 FROM events e
            WHERE e.namespace=? AND e.role='user' AND e.turn<=? AND NOT EXISTS (
                SELECT 1 FROM extraction_marks m WHERE m.namespace=e.namespace
                AND m.turn=e.turn AND m.generation=?) LIMIT 1""",(ns,through,gen))
        return gap is None

    def _cached_progress(self,ns):
        """(through, generation) for a usable cache row, else (None, None)."""
        try:
            row=self._query_one('SELECT generation,through FROM extract_progress WHERE namespace=?',(ns,))
            if not row:return None,None
            state=self._query_one('SELECT generation FROM namespace_state WHERE namespace=?',(ns,))
            if not state or int(row['generation'])!=int(state['generation']):return None,None
            return int(row['through']),int(row['generation'])
        except Exception:
            # A cache that cannot be trusted is dropped, never guessed at.
            return None,None
    
    def _watermark_scan(self,ns):
        """Read-only recomputation; only mutation paths persist the hint."""
        missing=self._query_one("""SELECT e.turn FROM events e
            WHERE e.namespace=? AND e.role='user' AND NOT EXISTS (
                SELECT 1 FROM extraction_marks m
                JOIN namespace_state n ON n.namespace=m.namespace AND n.generation=m.generation
                WHERE m.namespace=e.namespace AND m.turn=e.turn
            ) ORDER BY e.turn LIMIT 1""",(ns,))
        sql="SELECT COALESCE(MAX(turn),0) AS ready FROM events WHERE namespace=? AND role='user'"
        args=(ns,)
        if missing:
            sql+=' AND turn<?';args=(ns,missing['turn'])
        ready=int(self._query_one(sql,args)['ready'])
        return ready
    
    def _store_progress(self,ns,through):
        state=self._query_one('SELECT generation FROM namespace_state WHERE namespace=?',(ns,))
        if not state:return
        self._conn.execute('INSERT OR REPLACE INTO extract_progress(namespace,generation,through,updated_at) VALUES(?,?,?,?)',
                           (ns,int(state['generation']),int(through),time.time()))
    
    def _bump_progress(self,ns,turns):
        """Advance the hint after marks land; never lower it below a real gap."""
        row=self._conn.execute('SELECT generation,through FROM extract_progress WHERE namespace=?',(ns,)).fetchone()
        state=self._conn.execute('SELECT generation FROM namespace_state WHERE namespace=?',(ns,)).fetchone()
        if row is None or state is None or int(row['generation'])!=int(state['generation']):
            self._store_progress(ns,self._watermark_scan(ns))
            return
        through=int(row['through'])
        if turns and min(int(t) for t in turns)<=through:
            self._conn.execute('DELETE FROM extract_progress WHERE namespace=?',(ns,))
            self._store_progress(ns,self._watermark_scan(ns))
            return
        self._store_progress(ns,self._frontier_from(ns,through))
    
    def _frontier_from(self,ns,through):
        gap=self._query_one("""SELECT MIN(e.turn) AS turn FROM events e
            WHERE e.namespace=? AND e.role='user' AND e.turn>? AND NOT EXISTS (
                SELECT 1 FROM extraction_marks m
                JOIN namespace_state n ON n.namespace=m.namespace AND n.generation=m.generation
                WHERE m.namespace=e.namespace AND m.turn=e.turn
            )""",(ns,through))
        top=self._query_one("SELECT COALESCE(MAX(turn),0) AS t FROM events WHERE namespace=? AND role='user'",(ns,))
        if gap and gap['turn'] is not None:
            return int(self._query_one("SELECT COALESCE(MAX(turn),0) AS t FROM events WHERE namespace=? AND role='user' AND turn<?",(ns,gap['turn']))['t'])
        return int(top['t'])
    
    def clear_namespace(self,namespace,actor=''):
        """Delete this space's content. Nothing derived may survive or be rebuilt.

        A plain DELETE is not enough: the worker still holds a queue, a progress
        hint and derived indexes. The clear therefore does five things in one
        transaction — bump the generation, drop jobs and marks, drop the progress
        hint, scrub the text columns of the request tombstones, and write an audit
        row that the clearing itself cannot erase. Earlier audit rows survive on
        purpose: they hold counts and ids only (never message text), and a clear
        that also erased its own history could not be reviewed afterwards. Row
        counts are returned so the caller can prove what went away.
        """
        with self.transaction():
            self._state(namespace)
            before={name:int(self._conn.execute(f'SELECT COUNT(*) c FROM {name} WHERE namespace=?',(namespace,)).fetchone()['c'])
                    for name in ('events','facts','slots','jobs','extraction_marks')}
            self._conn.execute('UPDATE namespace_state SET generation=generation+1 WHERE namespace=?',(namespace,))
            for table in ('events','facts','slots','jobs','extraction_marks','extract_progress'):
                self._conn.execute(f'DELETE FROM {table} WHERE namespace=?',(namespace,))
            # Keep the request-ID tombstones (duplicate delivery must still be
            # rejected) but drop the digest, which is a hash of the deleted words.
            self._conn.execute("UPDATE requests SET digest='' WHERE namespace=?",(namespace,))
            # Sequence never resets; old source_turn cannot be reused by late synchronous callers.
            self.audit(namespace,'clear',{'by':str(actor or '')[:120],'removed':before,
                                          'generation':self.peek_generation(namespace)})
            self._invalidate_capture_tickets(namespace)
            return before
    
    # ------------------------------------------------------------------ 生命周期
    def read_version(self,ns):
        """Generation fences jobs; content revision invalidates in-flight reads."""
        with self.transaction():
            row=self._query_one('SELECT value FROM meta WHERE key=?',('content_revision:'+ns,))
            return self.peek_generation(ns),int(row['value']) if row else 0

    def _bump_content_revision(self,ns):
        """Move the content half of `read_version`; call it wherever rows change.

        Every path that can alter what a reader would see must pass through
        here, or a snapshot built just before the change still validates. The
        callers are `prune`, `delete_fact` and `import_namespace`;
        `clear_namespace` moves the generation instead, which is the stronger
        fence. `set_capture` deliberately stays out -- see its docstring.
        """
        self._conn.execute("INSERT INTO meta(key,value) VALUES(?, '1') ON CONFLICT(key) DO UPDATE SET value=CAST(value AS INTEGER)+1",('content_revision:'+ns,))

    def retention_cursor(self):
        """Last successfully swept namespace; reading never creates metadata."""
        row=self._query_one("SELECT value FROM meta WHERE key='system:retention_cursor'")
        return row['value'] if row else ''

    def prune_retention(self,ns,*,keep_last):
        """Commit pruning and its restart checkpoint together, including no-op sweeps."""
        if type(keep_last) is not int or keep_last<1:
            raise ValueError('retention keep_last must be a positive int')
        with self.transaction():
            result=self.prune(ns,keep_last=keep_last,dry_run=False)
            self._conn.execute("INSERT INTO meta(key,value) VALUES('system:retention_cursor',?) "
                               "ON CONFLICT(key) DO UPDATE SET value=excluded.value",(ns,))
            return result

    def retention_namespaces(self,after='',limit=8):
        if type(limit) is not int or not 1<=limit<=1024:raise ValueError('Invalid retention batch size')
        with self.transaction():
            rows=self._query('SELECT namespace FROM namespace_state WHERE namespace>? ORDER BY namespace LIMIT ?',(after,limit))
            if len(rows)<limit:
                rows+=self._query('SELECT namespace FROM namespace_state WHERE namespace<=? ORDER BY namespace LIMIT ?',(after,limit-len(rows)))
            return [r['namespace'] for r in rows]

    def _turns_before(self,ns,before_turn=None,before_ts=''):
        """User turns eligible for retention pruning, oldest first, bounded."""
        sql="SELECT turn FROM events WHERE namespace=? AND role='user'"
        args=[ns]
        if before_turn is not None:
            sql+=' AND turn<?';args.append(int(before_turn))
        if before_ts:
            sql+=' AND julianday(ts)<julianday(?)';args.append(str(before_ts))
        return [int(r['turn']) for r in self._conn.execute(sql+' ORDER BY turn',args).fetchall()]

    def _prune_cutoff(self,ns,before_turn,keep_last):
        """Turn below which everything goes; 'all' for the whole space; None for nothing.

        Resolved in SQL. Asking for the newest keep_last turns is one indexed
        lookup with OFFSET, so a 100k-turn space never becomes a Python list.
        """
        if keep_last<1:
            return 'all' if before_turn is None else int(before_turn)
        row=self._conn.execute(
            "SELECT turn FROM events WHERE namespace=? AND role='user' ORDER BY turn DESC LIMIT 1 OFFSET ?",
            (ns,keep_last-1)).fetchone()
        if row is None:
            # Fewer user turns than keep_last: the kept window covers the space.
            return None
        keep_cutoff=int(row['turn'])
        return keep_cutoff if before_turn is None else min(int(before_turn),keep_cutoff)

    def prune(self,ns,*,before_turn=None,before_ts='',keep_last=0,dry_run=True,chunk=400):
        """Drop whole user turns (and everything derived from them) by age.

        Derived rows are removed by their source turn, never by value matching: a
        fact, slot, mark or task pointing at a deleted turn is removed. Request IDs
        remain as scrubbed tombstones. The progress hint is dropped and recomputed
        of silently skipping the hole. dry_run returns the same counts and writes
        nothing, so a caller can report before it deletes.

        Two shapes, chosen by what the caller asked for:

        * keep_last / before_turn only need a cutoff turn, so the work is a fixed
          number of statements bounded by one predicate — no turn list in Python,
          which is what keeps a 100k-turn prune cheap and small.
        * before_ts can only be expressed as a timestamp comparison on events while
          derived tables key on the source turn, so that mode resolves turn ids and
          deletes them in chunks below SQLite's bound-parameter ceiling.
        """
        if type(keep_last) is not int or keep_last<0:raise ValueError('keep_last must be a non-negative int')
        if type(chunk) is not int or not 1<=chunk<=2000:raise ValueError('chunk must be 1..2000')
        if before_turn is not None and (type(before_turn) is not int or before_turn<=0):
            raise ValueError('before_turn must be a positive int')
        if not before_ts and before_turn is None and keep_last<1:
            raise ValueError('prune needs before_turn, before_ts or keep_last>=1')
        if before_ts and self._query_one('SELECT julianday(?) AS value',(str(before_ts),))['value'] is None:
            raise ValueError('Invalid before_ts')
        job_turn="(CASE WHEN json_valid(payload) THEN CAST(json_extract(payload,'$.turn') AS INTEGER) END)"
        tables=(('jobs','jobs',job_turn),('events','events','turn'),('facts','facts','source_turn'),
                ('slots','slots','source_turn'),('extraction_marks','extraction_marks','turn'),
                ('requests','requests','turn'))
        with self.transaction():
            counts={'turns':0,'events':0,'facts':0,'slots':0,'extraction_marks':0,
                    'requests':0,'jobs':0,'progress_rows':0,'mode':'turn','chunks':0,'chunk_size':chunk}
            if not before_ts:
                cutoff=self._prune_cutoff(ns,before_turn,keep_last)
                if cutoff is None:return counts
                if cutoff=='all':
                    where,args='1=1',()
                    counts['turns']=int(self._conn.execute(
                        "SELECT COUNT(*) c FROM events WHERE namespace=? AND role='user'",(ns,)).fetchone()['c'])
                else:
                    where,args='turn<?',(int(cutoff),)
                    counts['turns']=int(self._conn.execute(
                        f"SELECT COUNT(*) c FROM events WHERE namespace=? AND role='user' AND {where}",
                        (ns,*args)).fetchone()['c'])
                if not counts['turns']:return counts
                counts['chunks']=1
                for key,table,column in tables:
                    col='turn' if table=='events' else column
                    predicate=where if table=='events' else where.replace('turn<','%s<'%column)
                    counts[key]=int(self._conn.execute(
                        f"SELECT COUNT(*) c FROM {table} WHERE namespace=? AND {predicate}",
                        (ns,*args)).fetchone()['c'])
                counts['progress_rows']=int(self._conn.execute(
                    'SELECT COUNT(*) c FROM extract_progress WHERE namespace=?',(ns,)).fetchone()['c'])
                if dry_run:return counts
                for key,table,column in tables:
                    col='turn' if table=='events' else column
                    predicate=where if table=='events' else where.replace('turn<','%s<'%column)
                    if table=='requests':
                        self._conn.execute(f"UPDATE requests SET generation=-1,digest='' WHERE namespace=? AND {predicate}",(ns,*args))
                    else:
                        self._conn.execute(f"DELETE FROM {table} WHERE namespace=? AND {predicate}",(ns,*args))
            else:
                counts['mode']='timestamp'
                cutoff=self._prune_cutoff(ns,before_turn,keep_last)
                turns=[] if cutoff is None else self._turns_before(ns,None if cutoff=='all' else cutoff,before_ts)
                counts['turns']=len(turns)
                if not turns:return counts
                batches=[turns[i:i+chunk] for i in range(0,len(turns),chunk)]
                counts['chunks']=len(batches)
                for batch in batches:
                    marks=','.join('?' for _ in batch)
                    for key,table,column in tables:
                        counts[key]+=int(self._conn.execute(
                            f"SELECT COUNT(*) c FROM {table} WHERE namespace=? AND {column} IN ({marks})",
                            (ns,*batch)).fetchone()['c'])
                counts['progress_rows']=int(self._conn.execute(
                    'SELECT COUNT(*) c FROM extract_progress WHERE namespace=?',(ns,)).fetchone()['c'])
                if dry_run:return counts
                for batch in batches:
                    marks=','.join('?' for _ in batch)
                    for table,column in ((t[0],t[2]) for t in tables):
                        if table=='requests':
                            self._conn.execute(f"UPDATE requests SET generation=-1,digest='' WHERE namespace=? AND turn IN ({marks})",(ns,*batch))
                        else:
                            self._conn.execute(f"DELETE FROM {table} WHERE namespace=? AND {column} IN ({marks})",(ns,*batch))
            self._conn.execute('DELETE FROM extract_progress WHERE namespace=?',(ns,))
            self._bump_content_revision(ns)
            self.audit(ns,'prune',{'mode':counts['mode'],'removed':counts,
                                   'before_turn':before_turn,'before_ts':str(before_ts)[:40],
                                   'keep_last':keep_last,'generation':self.peek_generation(ns)})
            return counts

    def export_namespace(self,ns):
        """Portable, self-describing dump of one space. Read-only by construction.

        Includes the control state but never the process-internal request digest
        (a hash of deleted words is not export material). Every list is bounded by
        the stored history, so the caller must decide about paging for huge spaces.
        """
        with self.transaction():
            state=self._conn.execute('SELECT namespace,generation,next_turn,capture_enabled FROM namespace_state WHERE namespace=?',(ns,)).fetchone()
            if not state:raise ValueError('Namespace not found')
            events=[dict(r) for r in self._conn.execute('SELECT turn,ts,role,text,digest FROM events WHERE namespace=? ORDER BY turn,id',(ns,)).fetchall()]
            facts=[dict(r) for r in self._conn.execute('SELECT * FROM facts WHERE namespace=? ORDER BY source_turn,id',(ns,)).fetchall()]
            slots=[dict(r) for r in self._conn.execute('SELECT * FROM slots WHERE namespace=? ORDER BY source_turn,id',(ns,)).fetchall()]
            marks=[dict(r) for r in self._conn.execute('SELECT turn,generation FROM extraction_marks WHERE namespace=? ORDER BY turn',(ns,)).fetchall()]
            audit=[dict(r) for r in self._conn.execute('SELECT at,action,detail FROM audit WHERE namespace=? ORDER BY id',(ns,)).fetchall()]
            return {
                'format':'echo-memory-export/1',
                'schema_version':int(self._conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()['value']),
                'namespace':ns,
                'state':{**dict(state),'paused':bool(self._query_one("SELECT 1 FROM meta WHERE key=? AND value='1'",('paused:'+ns,)))},
                'counts':{'events':len(events),'facts':len(facts),'slots':len(slots),'marks':len(marks),'audit':len(audit)},
                'events':events,'facts':facts,'slots':slots,
                'extraction_marks':marks,'audit':audit,
            }

    def import_namespace(self,payload,*,into=None,actor=''):
        """Import into a NEW namespace; validate content and restore controls.

        This portable format has no platform IDs, so it is not an exact delivery
        backup. Whole-database backup remains the exact recovery mechanism.
        """
        if not isinstance(payload,dict) or payload.get('format')!='echo-memory-export/1':
            raise ValueError('Unsupported export format')
        ns=into or payload.get('namespace')
        if not isinstance(ns,str) or not ns.strip():raise ValueError('Namespace required')
        state=payload.get('state') or {}
        if not isinstance(state,dict):raise ValueError('Invalid exported state')
        capture=state.get('capture_enabled',1);paused=state.get('paused',False)
        if type(capture) not in (int,bool) or capture not in (0,1) or type(paused) is not bool:
            raise ValueError('Invalid control state')
        arrays={name:payload.get(name,[]) for name in ('events','facts','slots','extraction_marks')}
        if any(not isinstance(rows,list) or any(not isinstance(r,dict) for r in rows) for rows in arrays.values()):
            raise ValueError('Invalid export rows')
        with self.transaction():
            version=int(self._query_one("SELECT value FROM meta WHERE key='schema_version'")['value'])
            if type(payload.get('schema_version')) is not int or payload['schema_version']!=version:
                raise ValueError('Export schema does not match this build')
            if self._query_one('SELECT 1 FROM namespace_state WHERE namespace=?',(ns,)) or self._query_one('SELECT 1 FROM events WHERE namespace=?',(ns,)):
                raise ValueError('Target must be a new namespace; refusing to merge controls or tombstones')
            self._state(ns)
            users=set()
            for row in arrays['events']:
                turn=row.get('turn')
                if type(turn) is not int or turn<=0 or not isinstance(row.get('text'),str) or not isinstance(row.get('ts'),str):
                    raise ValueError('Invalid exported event')
                if not self.put_event(ns,turn,row['ts'],row.get('role'),row['text']):
                    raise ValueError('Duplicate or capture-restricted event')
                if row['role']=='user':users.add(turn)
            if any(r['role']=='bot' and r['turn'] not in users for r in arrays['events']):
                raise ValueError('Assistant event without user turn')
            next_turn=state.get('next_turn',max(users,default=0)+1)
            if type(next_turn) is not int or next_turn<=max(users,default=0):raise ValueError('Invalid next turn')
            self._conn.execute('UPDATE namespace_state SET next_turn=?,capture_enabled=? WHERE namespace=?',(next_turn,int(capture),ns))
            self._conn.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',('paused:'+ns,'1' if paused else '0'))
            ids={};replacements=[]
            for row in arrays['facts']:
                fact={k:row[k] for k in ('source_turn','source_ts','subject','attribute','value','modality','condition','valid_from','valid_until','visibility','quote','confidence') if k in row}
                tags=row.get('tags') or ''
                if not isinstance(tags,str):raise ValueError('Invalid fact tags')
                fact['tags']=[t for t in tags.split(',') if t]
                body=row.get('payload') or '{}'
                fact['payload']=json.loads(body) if isinstance(body,str) else body
                if not isinstance(fact['payload'],dict):raise ValueError('Invalid fact payload')
                new_id=self.add_fact(ns,fact)
                if 'id' in row:ids[row['id']]=new_id
                replacements.append((new_id,row.get('replaces',0)))
            for new_id,old_ref in replacements:
                if old_ref and old_ref not in ids:raise ValueError('Dangling fact replacement')
                self._conn.execute('UPDATE facts SET replaces=? WHERE namespace=? AND id=?',(ids.get(old_ref,0),ns,new_id))
            for row in arrays['slots']:
                self.add_slot(ns,str(row['slot']),str(row['value']),int(row['source_turn']),str(row['source_ts']),str(row.get('quote') or ''),float(row.get('confidence',.7)))
            completed=set()
            for row in arrays['extraction_marks']:
                turn=row.get('turn')
                if type(turn) is not int or turn not in users or turn in completed or row.get('generation')!=state.get('generation',0):
                    raise ValueError('Invalid extraction mark')
                completed.add(turn)
            self.mark_extracted(ns,sorted(completed))
            for turn in sorted(users-completed):self.enqueue(ns,'extract',{'turn':turn},job_key='extract:'+str(turn))
            counts={name:len(rows) for name,rows in arrays.items()}
            counts['pending_jobs']=len(users-completed)
            # The import changed readable content, so the revision every reader
            # compares against must move too; otherwise a cached index and any
            # in-flight read keep validating against a stale version. It sits
            # inside this transaction, before the audit row, so a failed import
            # rolls the bump back with the content instead of fencing nothing.
            self._bump_content_revision(ns)
            self.audit(ns,'import',{'by':str(actor or '')[:120],'counts':counts})
            return {'namespace':ns,'imported':counts}

    def delete_fact(self,ns,fact_id,actor='',dry_run=True):
        """Delete one derived fact by id; this does not erase its source.

        The fact row disappears; the source turn stays (other facts may share it),
        so a rebuild can recreate it only if the source still says so — which is
        the documented limit of a derived-only delete, not a silent guarantee.
        """
        if type(fact_id) is not int or fact_id<=0:raise ValueError('fact_id must be a positive int')
        with self.transaction():
            row=self._conn.execute('SELECT attribute,value,source_turn FROM facts WHERE namespace=? AND id=?',(ns,fact_id)).fetchone()
            if not row:raise ValueError('Fact not found in this namespace')
            detail={'fact_id':fact_id,'attribute':row['attribute'],'source_turn':row['source_turn'],
                    'by':str(actor or '')[:120]}
            if dry_run:return detail
            self._conn.execute('DELETE FROM facts WHERE namespace=? AND id=?',(ns,fact_id))
            self._bump_content_revision(ns)
            self.audit(ns,'delete_fact',detail)
            return detail

    def enqueue(self,namespace,kind,payload,job_key=''):
        now=time.time()
        with self.transaction():
            gen=self._state(namespace)['generation']
            if job_key:
                prior=self._conn.execute('SELECT id FROM jobs WHERE namespace=? AND generation=? AND job_key=?',(namespace,gen,job_key)).fetchone()
                if prior:return prior['id']
            c=self._conn.execute("INSERT INTO jobs(namespace,kind,payload,status,created_at,updated_at,generation,job_key) VALUES(?,?,?,'pending',?,?,?,?)",(namespace,kind,json.dumps(payload,ensure_ascii=False),now,now,gen,job_key))
            return c.lastrowid

    def claim_job(self,namespace,token,lease_seconds=120):
        if not token or not math.isfinite(lease_seconds) or lease_seconds<=0:raise ValueError('Finite positive lease and nonempty token required')
        now=time.time()
        with self.transaction():
            state=self._state(namespace)
            if not state['capture_enabled']:return None
            # Strict per-namespace ordering: even a dead/retrying earlier job blocks successors.
            row=self._conn.execute("SELECT * FROM jobs WHERE namespace=? AND generation=? AND status<>'done' ORDER BY id LIMIT 1",(namespace,state['generation'])).fetchone()
            if not row or row['status']=='dead':return None
            if row['status']=='running' and row['lease_until']>now:return None
            if row['next_run']>now:return None
            reason=''
            if row['attempts']>=5:reason='attempts_exhausted'
            else:
                try:payload=self._validated_extract_payload(row)
                except ValueError as exc:reason=str(exc)
            if reason:
                self._conn.execute("UPDATE jobs SET status='dead',last_error=?,lease_token='',lease_until=0,updated_at=? WHERE id=?",(reason,now,row['id']))
                self.audit(namespace,'job_dead',{'job_id':row['id'],'generation':state['generation'],'reason':reason})
                return None
            self._conn.execute("UPDATE jobs SET status='running',lease_token=?,lease_until=?,attempts=attempts+1,updated_at=? WHERE id=?",(token,now+lease_seconds,now,row['id']))
            job=dict(self._conn.execute('SELECT * FROM jobs WHERE id=?',(row['id'],)).fetchone())
            job['payload']=payload
            return job

    def _validated_extract_payload(self,row):
        if row['kind']!='extract':raise ValueError('unsupported_job_kind')
        try:payload=json.loads(row['payload'])
        except (ValueError,TypeError):raise ValueError('invalid_payload_json') from None
        if not isinstance(payload,dict) or type(payload.get('turn')) is not int or payload['turn']<=0:
            raise ValueError('invalid_source_turn')
        if not self._conn.execute("SELECT 1 FROM events WHERE namespace=? AND turn=? AND role='user'",(row['namespace'],payload['turn'])).fetchone():
            raise ValueError('missing_source')
        return payload

    def queue_health(self,namespace):
        """Metadata only; no message text, payload or exception details."""
        with self.transaction():
            state=self._conn.execute('SELECT * FROM namespace_state WHERE namespace=?',(namespace,)).fetchone()
            if state is None:return {'exists':False,'counts':{},'head':None}
            counts={r['status']:r['c'] for r in self._conn.execute('SELECT status,COUNT(*) c FROM jobs WHERE namespace=? AND generation=? GROUP BY status',(namespace,state['generation']))}
            row=self._conn.execute("SELECT id,status,attempts,created_at,next_run,lease_until FROM jobs WHERE namespace=? AND generation=? AND status<>'done' ORDER BY id LIMIT 1",(namespace,state['generation'])).fetchone()
            head=dict(row) if row else None
            if head:head['age_seconds']=max(0,time.time()-head['created_at'])
            return {'exists':True,'generation':state['generation'],'capture_enabled':bool(state['capture_enabled']),'counts':counts,'head':head,'watermark':self.watermark(namespace)}

    def retry_dead(self,namespace,job_id,expected_generation,actor,reason):
        """Trusted operator API; caller must authorize actor. No web endpoint."""
        if not isinstance(actor,str) or not actor.strip() or len(actor)>120:raise ValueError('Operator identity required (max 120 chars)')
        if not isinstance(reason,str) or not reason.strip() or len(reason)>500:raise ValueError('Reason required (max 500 chars)')
        with self.transaction():
            state=self._conn.execute('SELECT * FROM namespace_state WHERE namespace=?',(namespace,)).fetchone()
            if state is None or state['generation']!=expected_generation:raise StaleWork('Generation changed')
            if not state['capture_enabled']:raise ValueError('Capture paused')
            row=self._conn.execute("SELECT * FROM jobs WHERE namespace=? AND id=? AND generation=? AND status='dead'",(namespace,job_id,expected_generation)).fetchone()
            if row is None:raise ValueError('No matching dead job')
            self._validated_extract_payload(row)
            if self._conn.execute('SELECT 1 FROM extraction_marks WHERE namespace=? AND turn=? AND generation=?',(namespace,json.loads(row['payload'])['turn'],expected_generation)).fetchone():raise ValueError('Source already extracted')
            self._conn.execute("UPDATE jobs SET status='pending',attempts=0,lease_token='',lease_until=0,next_run=0,last_error='',updated_at=? WHERE id=?",(time.time(),job_id))
            self.audit(namespace,'job_manual_retry',{'job_id':job_id,'generation':expected_generation,'previous_attempts':row['attempts'],'actor':actor,'reason':reason})
            return True

    def _owned(self,job_id,token):
        row=self._conn.execute('SELECT j.* FROM jobs j JOIN namespace_state n ON j.namespace=n.namespace AND j.generation=n.generation WHERE j.id=? AND j.lease_token=? AND j.status=\'running\' AND j.lease_until>? AND n.capture_enabled=1',(job_id,token,time.time())).fetchone()
        return row

    def finish_job(self,job_id,token,ok,error=''):
        with self.transaction():
            row=self._owned(job_id,token)
            if not row:return False
            status='done' if ok else ('dead' if row['attempts']>=5 else 'retry')
            delay=0 if ok else min(300,2**row['attempts'])
            self._conn.execute('UPDATE jobs SET status=?,last_error=?,lease_token=\'\',lease_until=0,next_run=?,updated_at=? WHERE id=?',(status,error[:800],time.time()+delay,time.time(),job_id))
            return True

    def commit_extraction(self,job_id,token,facts,slots):
        with self.transaction():
            row=self._owned(job_id,token)
            if not row:raise StaleWork('Expired, superseded, paused or deleted extraction')
            turn=int(json.loads(row['payload'])['turn']);ns=row['namespace']
            for f in facts:
                if int(f['source_turn'])!=turn:raise ValueError('Wrong source turn')
                self.add_fact(ns,f)
                # 给被撤回的旧值标记失效；保留旧行以供历史查询。
                corr=(f.get('payload') or {}).get('correction') or {}
                old=str(corr.get('old') or '')
                if old:self.supersede(ns,old,turn,subject=f.get('subject','user'))
            event=self._conn.execute("SELECT ts FROM events WHERE namespace=? AND turn=? AND role='user'",(ns,turn)).fetchone()
            if not event:raise StaleWork('Source deleted')
            for s in slots:self.add_slot(ns,s['slot'],s['value'],turn,event['ts'],s['quote'],s.get('confidence',.7))
            self.mark_extracted(ns,[turn])
            if not self.finish_job(job_id,token,True):raise StaleWork('Lease expired during commit')

    def pending_namespaces(self,limit=None,after_namespace=''):
        now=time.time()
        sql="""SELECT j.namespace FROM jobs j INDEXED BY idx_jobs_unfinished
          JOIN namespace_state n ON n.namespace=j.namespace AND n.generation=j.generation
          WHERE n.capture_enabled=1 AND j.status<>'done' AND j.status IN ('pending','retry','running')
          AND j.next_run<=? AND (j.status<>'running' OR j.lease_until<=?)
          AND NOT EXISTS (SELECT 1 FROM jobs h INDEXED BY idx_jobs_unfinished WHERE h.namespace=j.namespace
            AND h.generation=j.generation AND h.status<>'done' AND h.id<j.id)
          """
        if limit is None:return [r['namespace'] for r in self._query(sql+' ORDER BY j.id',(now,now))]
        if type(limit) is not int or not 1<=limit<=1024:raise ValueError('Batch limit must be 1..1024')
        # Two disjoint lexical ranges provide round-robin progression without
        # retaining an unbounded list or favoring old, permanently busy spaces.
        with self.transaction():
            rows=self._query(sql+' AND j.namespace>? ORDER BY j.namespace LIMIT ?',(now,now,after_namespace,limit))
            if len(rows)<limit:
                rows+=self._query(sql+' AND j.namespace<=? ORDER BY j.namespace LIMIT ?',(now,now,after_namespace,limit-len(rows)))
            return [r['namespace'] for r in rows]
