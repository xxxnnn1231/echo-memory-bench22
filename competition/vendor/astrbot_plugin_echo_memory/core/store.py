"""SQLite 存储层：原文事件、原子事实、槽位、冲突、任务队列、用量。

设计要点
- 原文永远先落库，事实只是可重建索引；删事实不影响原文。
- 每个事实必须带 source_turn + quote，quote 必须是原文连续子串（写入前校验）。
- 查询一律带 cutoff_turn 上界，未来信息不可能泄漏。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = 4

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    turn INTEGER NOT NULL,
    ts TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    digest TEXT NOT NULL,
    UNIQUE(namespace, turn, role)
);
CREATE INDEX IF NOT EXISTS idx_events_ns_turn ON events(namespace, turn);
-- 冷启的有界构建按 id 倒序翻页（core/memory.py 的 _load_bounded）。只有
-- (namespace, turn) 索引时，SQLite 会先按空间取出整段历史再建临时 B 树排序：
-- 8000 行实测每页 31-43 ms，100 ms 的回复窗口直接被一页吃掉，同一份代码
-- 有时注入成功有时被宿主掐掉。有了 (namespace, id)，同一页是 0.04 ms。
CREATE INDEX IF NOT EXISTS idx_events_ns_id ON events(namespace, id);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    source_turn INTEGER NOT NULL,
    source_ts TEXT NOT NULL,
    subject TEXT NOT NULL DEFAULT 'user',
    attribute TEXT NOT NULL,
    value TEXT NOT NULL,
    modality TEXT NOT NULL DEFAULT 'statement',
    condition TEXT NOT NULL DEFAULT '',
    valid_from TEXT NOT NULL DEFAULT '',
    valid_until TEXT NOT NULL DEFAULT '',
    visibility TEXT NOT NULL DEFAULT 'normal',
    quote TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.6,
    replaces INTEGER NOT NULL DEFAULT 0,
    tags TEXT NOT NULL DEFAULT '',
    payload TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_facts_ns_turn ON facts(namespace, source_turn);
CREATE INDEX IF NOT EXISTS idx_facts_attr ON facts(namespace, attribute);
CREATE TABLE IF NOT EXISTS slots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    slot TEXT NOT NULL,
    value TEXT NOT NULL,
    source_turn INTEGER NOT NULL,
    source_ts TEXT NOT NULL,
    quote TEXT NOT NULL DEFAULT '',
    confidence REAL NOT NULL DEFAULT 0.7,
    UNIQUE(namespace, slot, value, source_turn)
);
CREATE INDEX IF NOT EXISTS idx_slots_ns ON slots(namespace, slot);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT NOT NULL DEFAULT '',
    lease_until REAL NOT NULL DEFAULT 0,
    last_error TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(namespace, status, id);
CREATE TABLE IF NOT EXISTS usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    day TEXT NOT NULL,
    kind TEXT NOT NULL,
    calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    UNIQUE(namespace, day, kind)
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    at REAL NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '{}'
);
"""


@dataclass
class Event:
    turn: int
    ts: str
    role: str
    text: str


@dataclass
class Fact:
    id: int
    namespace: str
    source_turn: int
    source_ts: str
    subject: str
    attribute: str
    value: str
    modality: str
    condition: str
    valid_from: str
    valid_until: str
    visibility: str
    quote: str
    confidence: float
    replaces: int
    tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "turn": self.source_turn,
            "ts": self.source_ts,
            "subject": self.subject,
            "attribute": self.attribute,
            "value": self.value,
            "modality": self.modality,
            "condition": self.condition,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "visibility": self.visibility,
            "quote": self.quote,
            "confidence": self.confidence,
            "replaces": self.replaces,
            "tags": list(self.tags),
        }


from .durable import DurableMixin


class Store(DurableMixin):
    """线程安全的轻量 SQLite 封装（单连接 + 互斥锁，写事务短）。"""

    def __init__(self,path):
        self._initialize(path, SCHEMA)

    # ---------- 基础 ----------
    def close(self) -> None:
        with self._lock:
            self._conn.close()


    def _query(self, sql: str, args: Iterable = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(args)).fetchall())

    def _query_one(self, sql: str, args: Iterable = ()) -> sqlite3.Row | None:
        """Single-row read without materializing the whole result set."""
        with self._lock:
            return self._conn.execute(sql, tuple(args)).fetchone()

    # ---------- 事件 ----------


    def events(self, namespace: str, cutoff: int | None = None) -> list[Event]:
        sql = "SELECT turn, ts, role, text FROM events WHERE namespace=?"
        args: list[Any] = [namespace]
        if cutoff is not None:
            sql += " AND turn<=?"
            args.append(cutoff)
        sql += " ORDER BY turn ASC, CASE role WHEN 'user' THEN 0 ELSE 1 END"
        return [Event(r["turn"], r["ts"], r["role"], r["text"]) for r in self._query(sql, args)]

    def turn_map(self, namespace: str) -> dict[int, dict[str, str]]:
        out: dict[int, dict[str, str]] = {}
        for r in self._query(
            "SELECT turn, ts, role, text FROM events WHERE namespace=? ORDER BY turn", (namespace,)
        ):
            slot = out.setdefault(r["turn"], {"ts": r["ts"], "user": "", "bot": ""})
            slot["user" if r["role"] == "user" else "bot"] = r["text"]
        return out

    def namespace_stats(self, namespace: str) -> dict[str, int]:
        ev = self._query("SELECT COUNT(*) c FROM events WHERE namespace=?", (namespace,))[0]["c"]
        fa = self._query("SELECT COUNT(*) c FROM facts WHERE namespace=?", (namespace,))[0]["c"]
        sl = self._query("SELECT COUNT(*) c FROM slots WHERE namespace=?", (namespace,))[0]["c"]
        return {"events": ev, "facts": fa, "slots": sl}

    def namespaces(self) -> list[dict[str, Any]]:
        rows = self._query(
            "SELECT namespace, COUNT(*) c, MAX(turn) mx FROM events GROUP BY namespace ORDER BY namespace"
        )
        return [{"namespace": r["namespace"], "events": r["c"], "last_turn": r["mx"]} for r in rows]

    # ---------- 事实 ----------
    def _insert_fact_unchecked(self, namespace: str, fact: dict) -> int:
        payload = fact.get("payload") or {}
        tags = fact.get("tags") or []
        cur = self._exec(
            "INSERT INTO facts(namespace, source_turn, source_ts, subject, attribute, value,"
            " modality, condition, valid_from, valid_until, visibility, quote, confidence,"
            " replaces, tags, payload) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                namespace,
                int(fact.get("source_turn", 0)),
                str(fact.get("source_ts", "")),
                str(fact.get("subject", "user"))[:120],
                str(fact.get("attribute", ""))[:160],
                str(fact.get("value", ""))[:1200],
                str(fact.get("modality", "statement"))[:40],
                str(fact.get("condition", ""))[:400],
                str(fact.get("valid_from", ""))[:60],
                str(fact.get("valid_until", ""))[:60],
                str(fact.get("visibility", "normal"))[:40],
                str(fact.get("quote", ""))[:2000],
                float(fact.get("confidence", 0.6)),
                int(fact.get("replaces", 0) or 0),
                ",".join(str(t) for t in tags)[:400],
                json.dumps(payload, ensure_ascii=False)[:8000],
            ),
        )
        return int(cur.lastrowid or 0)

    def facts(self, namespace: str, cutoff: int | None = None, attributes: list[str] | None = None,
              include_superseded: bool = False) -> list[Fact]:
        """Read facts as known at cutoff; later corrections cannot erase history.

        Legacy numeric valid_until stores a correction turn, not a timestamp.
        Non-numeric expiry handling is unchanged and is not full valid-time logic.
        """
        sql = "SELECT * FROM facts WHERE namespace=?"
        args: list[Any] = [namespace]
        if not include_superseded:
            if cutoff is None:
                sql += " AND valid_until=''"
            else:
                sql += " AND (valid_until='' OR (valid_until NOT GLOB '*[^0-9]*' AND CAST(valid_until AS INTEGER)>?))"
                args.append(cutoff)
        if cutoff is not None:
            sql += " AND source_turn<=?"
            args.append(cutoff)
        if attributes:
            sql += " AND attribute IN (" + ",".join("?" for _ in attributes) + ")"
            args.extend(attributes)
        sql += " ORDER BY source_turn ASC, id ASC"
        out: list[Fact] = []
        for r in self._query(sql, args):
            out.append(
                Fact(
                    id=r["id"], namespace=r["namespace"], source_turn=r["source_turn"],
                    source_ts=r["source_ts"], subject=r["subject"], attribute=r["attribute"],
                    value=r["value"], modality=r["modality"], condition=r["condition"],
                    valid_from=r["valid_from"], valid_until=("" if not include_superseded and cutoff is not None and str(r["valid_until"]).isdigit() and int(r["valid_until"])>cutoff else r["valid_until"]),
                    visibility=r["visibility"], quote=r["quote"], confidence=r["confidence"],
                    replaces=r["replaces"], tags=[t for t in (r["tags"] or "").split(",") if t],
                )
            )
        return out



    # ---------- 槽位 ----------
    def _insert_slot_unchecked(self, namespace: str, slot: str, value: str, turn: int, ts: str,
                 quote: str = "", confidence: float = 0.7) -> None:
        self._exec(
            "INSERT OR IGNORE INTO slots(namespace, slot, value, source_turn, source_ts, quote, confidence)"
            " VALUES(?,?,?,?,?,?,?)",
            (namespace, slot, value, int(turn), ts, quote[:800], float(confidence)),
        )

    def slots(self, namespace: str, cutoff: int | None = None, slot: str | None = None) -> list[dict]:
        sql = "SELECT * FROM slots WHERE namespace=?"
        args: list[Any] = [namespace]
        if cutoff is not None:
            sql += " AND source_turn<=?"
            args.append(cutoff)
        if slot:
            sql += " AND slot=?"
            args.append(slot)
        sql += " ORDER BY source_turn ASC"
        return [dict(r) for r in self._query(sql, args)]

    def slot_names(self, namespace: str) -> list[dict]:
        return [
            {"slot": r["slot"], "count": r["c"]}
            for r in self._query(
                "SELECT slot, COUNT(*) c FROM slots WHERE namespace=? GROUP BY slot ORDER BY c DESC",
                (namespace,),
            )
        ]


    # ---------- 任务 ----------



    def job_stats(self, namespace: str) -> dict[str, int]:
        rows = self._query(
            "SELECT status, COUNT(*) c FROM jobs WHERE namespace=? GROUP BY status", (namespace,)
        )
        return {r["status"]: r["c"] for r in rows}

    def recent_jobs(self, namespace: str, limit: int = 40) -> list[dict]:
        rows = self._query(
            "SELECT id, kind, status, attempts, last_error, updated_at FROM jobs"
            " WHERE namespace=? ORDER BY id DESC LIMIT ?", (namespace, limit)
        )
        return [dict(r) for r in rows]

    # ---------- 用量 ----------
    def bump_usage(self, namespace: str, kind: str, prompt_tokens: int = 0,
                   completion_tokens: int = 0, calls: int = 1) -> None:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        self._exec(
            "INSERT INTO usage(namespace, day, kind, calls, prompt_tokens, completion_tokens)"
            " VALUES(?,?,?,?,?,?) ON CONFLICT(namespace, day, kind) DO UPDATE SET"
            " calls=calls+excluded.calls, prompt_tokens=prompt_tokens+excluded.prompt_tokens,"
            " completion_tokens=completion_tokens+excluded.completion_tokens",
            (namespace, day, kind, calls, prompt_tokens, completion_tokens),
        )

    def usage_by_kind_today(self, namespace: str, prefix: str = '') -> dict[str, int]:
        """Today's per-kind call counts for one namespace.

        调用方要的是「按原因分组」而不是总数；直接查 usage 表会让插件层
        依赖表的形状，换实现就炸。这里只暴露 {kind: calls}。
        """
        day = time.strftime("%Y-%m-%d", time.gmtime())
        sql = ("SELECT kind, COALESCE(SUM(calls),0) calls FROM usage"
               " WHERE namespace=? AND day=?")
        args: list[Any] = [namespace, day]
        if prefix:
            sql += " AND kind LIKE ?"
            args.append(prefix + '%')
        sql += " GROUP BY kind"
        return {str(r["kind"]): int(r["calls"]) for r in self._query(sql, args)}

    def usage_today(self, namespace: str, kind: str | None = None) -> dict[str, int]:
        day = time.strftime("%Y-%m-%d", time.gmtime())
        sql = "SELECT COALESCE(SUM(calls),0) calls, COALESCE(SUM(prompt_tokens),0) p, COALESCE(SUM(completion_tokens),0) c FROM usage WHERE namespace=? AND day=?"
        args: list[Any] = [namespace, day]
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        r = self._query(sql, args)[0]
        return {"calls": r["calls"], "prompt_tokens": r["p"], "completion_tokens": r["c"]}

    # ---------- 审计 ----------
    def audit(self, namespace: str, action: str, detail: dict | None = None) -> None:
        self._exec(
            "INSERT INTO audit(namespace, at, action, detail) VALUES(?,?,?,?)",
            (namespace, time.time(), action, json.dumps(detail or {}, ensure_ascii=False)),
        )

    def recent_audit(self, namespace: str, limit: int = 30) -> list[dict]:
        rows = self._query(
            "SELECT at, action, detail FROM audit WHERE namespace=? ORDER BY id DESC LIMIT ?",
            (namespace, limit),
        )
        return [
            {"at": r["at"], "action": r["action"],
             "detail": json.loads(r["detail"] or "{}")}
            for r in rows
        ]
