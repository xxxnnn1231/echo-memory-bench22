"""Prefix-safe adapter around the vendored, audited Echo core.

No dataset file is read here. Ingestion uses production durable admission, reply
attachment and extraction. A skipped no-capture message consumes an evaluator
turn but no internal turn; only metadata is mapped back. The prompt is returned
verbatim, and its source labels intentionally retain plugin internal turn IDs.
"""
from __future__ import annotations

import importlib
import importlib.machinery
import hashlib
import types
import sqlite3
import sys
import tempfile
import weakref
from dataclasses import asdict
from pathlib import Path

from .contracts import Retrieval, System
from .checkpoints import CheckpointPages


def _package(plugin_root):
    root = Path(plugin_root).resolve()
    if not (root / "metadata.yaml").is_file() or not (root / "core/config.py").is_file():
        raise ValueError("plugin_root must be the actual plugin source directory")
    # Host may already have the daily plugin loaded. Never occupy its public
    # import name, alter sys.path, or reuse its modules for a frozen contest run.
    package = '_echo_contest_vendor_' + hashlib.sha256(str(root).encode()).hexdigest()[:20]
    if package not in sys.modules:
        module = types.ModuleType(package)
        module.__path__ = [str(root)]
        module.__spec__ = importlib.machinery.ModuleSpec(package, loader=None, is_package=True)
        sys.modules[package] = module
    return package


def _policy(plugin_root):
    return importlib.import_module(_package(plugin_root) + '.core.policy')


def _runtime(plugin_root):
    root = Path(plugin_root).resolve()
    package = _package(root)
    config = importlib.import_module(package + ".core.config")
    if Path(config.__file__).resolve().parents[1] != root:
        raise RuntimeError("Plugin import did not resolve to the frozen build")
    store = importlib.import_module(package + ".core.store")
    memory = importlib.import_module(package + ".core.memory")
    worker = importlib.import_module(package + ".core.worker")
    return config.EchoConfig, store.Store, memory.MemoryService, worker.process_one


def _close_workspace(store, temporary_directory):
    store.close()
    temporary_directory.cleanup()


class EchoSystem(System):
    name = "echo-memory-audited"

    def __init__(self, gw=None, *, plugin_root=None, config=None, work_dir=None):
        plugin_root = plugin_root or Path(__file__).resolve().parents[1] / 'vendor' / 'astrbot_plugin_echo_memory'
        EchoConfig, self.Store, self.MemoryService, self.process_one = _runtime(plugin_root)
        self.policy = _policy(plugin_root)
        self._as_date = importlib.import_module(_package(plugin_root) + '.core.memory').as_date
        self.calendar_dates=importlib.import_module(_package(plugin_root)+'.core.dates').resolve_dates
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError("Echo config must be an object")
        # Explicit activation matches installing the plugin and switching it on.
        raw = {"enabled": True, **config}
        self.cfg = EchoConfig.from_dict(raw)
        if not self.cfg.enabled:
            raise ValueError("This adapter evaluates an enabled plugin")
        if self.cfg.planner_provider_id and self.cfg.planner_max_calls:
            raise ValueError("planner execution is not supported by this zero-model adapter")
        if self.cfg.retention_keep_last:
            raise ValueError("automatic retention is not supported by this history-retaining adapter")
        self._tmp = tempfile.TemporaryDirectory(prefix="echo-bench22-", dir=work_dir)
        self.checkpoints=CheckpointPages(self._tmp.name)
        self._db = Path(self._tmp.name) / "memory.sqlite"
        self.store = self._open_index_store()
        self._cleanup = weakref.finalize(self, _close_workspace, self.store, self._tmp)
        self._store_epoch = 0
        self._internal_to_external = {}
        self.service = self._new_service()
        self.ns = "isolated-benchmark-session"
        self.count = 0
        self._external_to_internal = {}
        self._snaps = {}
        self._next_snapshot = 0
        self._cache_checkpoint = None
        self._checkpoint_index = None
        self._checkpoint_pending = False
        self._closed = False

    def _new_service(self):
        return self.MemoryService(self.store, cache_budget_bytes=self.cfg.memory_cache_mb * 1024 * 1024,
                                  source_turn_order=self._internal_to_external.get)

    def _open_index_store(self):
        # This file lives in TemporaryDirectory and is always rebuilt from
        # committed conversation pairs. The host's authoritative history.sqlite
        # has its own FULL-synchronous transaction before indexing starts.
        store = self.Store(self._db)
        store._conn.execute('PRAGMA synchronous=NORMAL')
        return store

    def _open(self):
        if self._closed:
            raise RuntimeError("adapter is closed")

    def ingest(self, turn):
        self._open()
        expected = self.count + 1
        if type(turn.get("turn")) is not int or turn["turn"] != expected:
            raise ValueError("ingest requires ordered contiguous evaluator turns")
        timestamp = str(turn["time"])
        text = str(turn.get("user") or "")
        if self._checkpoint_pending:
            self._checkpoint_pending = False
            revision = self._snaps[self._cache_checkpoint][-1]
            if revision == self._rewind_revision():
                try:
                    self._checkpoint_index = self.service.copy_cached_prefix(self.ns)
                except MemoryError:
                    # The SQLite checkpoint already contains all authoritative rows.
                    self._checkpoint_index = None
                if self._checkpoint_index is not None:
                    self.service.cache_budget_bytes -= self._checkpoint_index.estimated_bytes
        # One accepted evaluator turn is one atomic durable unit. The inherited
        # store uses nested savepoints, so input, reply and extraction
        # share a single index transaction. A failed extraction must
        # not leave SQLite ahead of the in-memory external/internal turn map.
        with self.store.transaction():
            ref = self.store.ingest_request(self.ns, "benchmark:" + str(expected), timestamp, text)
            if ref is not None:
                internal = ref["turn"]
                if type(internal) is not int or internal != len(self._internal_to_external) + 1:
                    raise RuntimeError("unexpected internal turn allocation")
                assistant = str(turn.get("assistant") or "")
                if assistant:
                    attached = self.store.attach_response(
                        self.ns, ref["request_id"], ref["generation"], timestamp, assistant)
                    if not attached:
                        raise RuntimeError("production reply attachment failed")
                # Settle accepted input in ingest, never from retrieve(question).
                if not self.process_one(self.store, self.ns):
                    raise RuntimeError("accepted input had no extraction job")
                jobs = self.store._query(
                    "SELECT status FROM jobs WHERE namespace=? ORDER BY id DESC LIMIT 1", (self.ns,))
                if not jobs or jobs[0]["status"] != "done":
                    raise RuntimeError("extraction did not complete")
        if ref is not None:
            self._external_to_internal[expected] = internal
            self._internal_to_external[internal] = expected
        self.count = expected

    def retrieve(self, question, now, cutoff_turn, item_id=None, *, date_topic=None, suppressed=()):
        self._open()
        if type(cutoff_turn) is not int or not 0 <= cutoff_turn <= self.count:
            raise ValueError("invalid evaluator cutoff")
        internal_cutoff = max((internal for external, internal in self._external_to_internal.items()
                               if external <= cutoff_turn), default=0)
        result = self.service.retrieve(
            self.ns, question, now, internal_cutoff,
            budget=self.cfg.max_evidence_chars, top_k=self.cfg.retrieval_top_k,
            short_window=self.cfg.inject_short_window,
            due_enabled=self.cfg.due_memory_enabled, due_limit=self.cfg.due_memory_limit,
            cue_limit=self.cfg.cue_memory_limit, suppressed=suppressed, date_topic=date_topic)
        # Fail loudly, never "fix" a leak by dropping it from used_turns.
        def external_for(internal):
            if type(internal) is not int or internal < 1 or internal > internal_cutoff:
                raise RuntimeError("future or invalid internal source exceeds cutoff")
            external = self._internal_to_external.get(internal)
            if external is None or external > cutoff_turn:
                raise RuntimeError("unmapped or future external source exceeds cutoff")
            return external
        used = [external_for(value) for value in result.used_turns]
        mapping = []
        for evidence in result.evidence:
            internal = evidence.get("turn")
            external = external_for(internal)
            mapping.append({"source_id": evidence.get("source_id"),
                            "internal_turn": internal, "external_turn": external,
                            "role": 'assistant' if evidence.get('role') == 'bot' else evidence.get('role'),
                            "route": evidence.get('route'), "text": evidence.get('text', ''),
                            "allows_sibling_history": evidence.get('allows_sibling_history') is True})
        if len(result.prompt) > self.cfg.max_evidence_chars:
            raise RuntimeError("runtime exceeded configured memory text budget")
        meta = dict(result.stats)
        meta.update({"echo_config": asdict(self.cfg),
                     "agenda_ids": list(getattr(result, "agenda_ids", ())),
                     "evidence_routes": sorted({e.get("route", "") for e in result.evidence}),
                     "adapter_ingest_path": "ingest_request+attach_response+extract",
                     "prompt_turn_numbering": "plugin_internal",
                     "used_turn_numbering": "benchmark_external",
                     "source_turn_mapping": mapping,
                     "external_cutoff": cutoff_turn, "internal_cutoff": internal_cutoff})
        return Retrieval(result.prompt, used, meta)

    def mark(self):
        self._open()
        self._next_snapshot += 1
        token = self._next_snapshot
        with self.store._lock:
            revision = self._rewind_revision()
            snapshot=self.checkpoints.save(self.store._conn)
        self._snaps[token] = (snapshot, dict(self._external_to_internal), dict(self._internal_to_external),
                              self.count, revision)
        self._arm_index_checkpoint(token)
        return token

    def _arm_index_checkpoint(self, token):
        # SQLite retains all valid checkpoints. In memory only the latest one
        # can reserve space, on the first append that would start a new branch.
        self._cache_checkpoint = token
        self._checkpoint_pending = True
        self._checkpoint_index = None
        self.service.cache_budget_bytes = self.cfg.memory_cache_mb * 1024 * 1024

    def _rewind_revision(self):
        # total_changes covers writes on this connection, including audit-only
        # changes. data_version also notices commits through another connection.
        # The epoch prevents counters from a replaced connection matching an old
        # snapshot accidentally. This signature is process-local, never durable.
        with self.store._lock:
            return (self._store_epoch, self.store._conn.total_changes,
                    self.store._query_one('PRAGMA data_version')[0])

    def rewind(self, token):
        self._open()
        if type(token) is not int or token not in self._snaps:
            raise ValueError("invalid rewind token")
        snapshot, ext, internal, count, revision = self._snaps[token]
        if self._rewind_revision() != revision:
            with self.checkpoints.open_database(snapshot) as source:
                self.store.close()
                target=sqlite3.connect(self._db)
                try:
                    source.backup(target)
                finally:
                    target.close()
            self.store = self._open_index_store()
            self._cleanup.detach()
            self._cleanup = weakref.finalize(self, _close_workspace, self.store, self._tmp)
            self._store_epoch += 1
            self.service = self._new_service()
            if token == self._cache_checkpoint and self._checkpoint_index is not None:
                self.service.resume_cached_prefix(self.ns, self._checkpoint_index)
            self._snaps[token] = (snapshot, ext, internal, count, self._rewind_revision())
        # A read-only branch has no durable changes to restore.
        self.count = count
        self._external_to_internal = dict(ext)
        self._internal_to_external.clear()
        self._internal_to_external.update(internal)
        self._arm_index_checkpoint(token)
        for old in [value for value in self._snaps if value > token]:
            saved = self._snaps.pop(old)
            self.checkpoints.discard(saved[0])

    def close(self):
        if self._closed:
            return
        self._checkpoint_index = None
        self._cleanup()
        self._closed = True


def register():
    from bench22 import systems
    systems.REGISTRY[EchoSystem.name] = EchoSystem

