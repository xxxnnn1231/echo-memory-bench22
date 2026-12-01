"""配置对象：把 AstrBot 的配置字典收敛成一个不可变的运行时配置。

字段与 _conf_schema.json 一一对应（tests/test_review6_fixes.py 有一致性回归）。
默认本地检索不调用额外模型；显式配置planner_provider_id后可做限次检索规划。v1.5.3 时代遗留的 provider/model/配额等死字段已在
v1.5.4-review6 删除（它们从未被使用，只会让用户误以为插件会调模型或有限流）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def _int(raw: Any, default: int, lo: int, hi: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, value))


def _bool(raw: Any, default: bool) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if raw is None:
        return default
    return bool(raw)


def _str(raw: Any, default: str = "") -> str:
    if raw is None:
        return default
    return str(raw).strip()


@dataclass(frozen=True)
class EchoConfig:
    enabled: bool = False
    max_evidence_chars: int = 6000
    retrieval_top_k: int = 12
    inject_short_window: int = 2
    due_memory_enabled: bool = True
    due_memory_limit: int = 2
    # How many "what was said about today" turns may be lifted out of history even
    # when the user typed no intention verb. 0 disables the day pool.
    cue_memory_limit: int = 12
    memory_timeout_ms: int = 1500
    memory_cache_mb: int = 128
    export_keep: int = 0
    planner_provider_id: str = ""
    planner_max_calls: int = 1
    planner_timeout_ms: int = 1200
    enable_group: bool = False
    web_console: bool = True
    # Retention: 0 disables automatic pruning. When positive, the worker sweeps
    # a bounded batch of namespaces about once per hour and prunes for real
    # (audit row per sweep; see main._maybe_prune). /echo_prune remains the
    # manual entry point and still previews before deleting.
    retention_keep_last: int = 0

    @classmethod
    def from_dict(cls, raw: dict | None) -> "EchoConfig":
        raw = raw or {}
        return cls(
            enabled=_bool(raw.get("enabled"), False),
            max_evidence_chars=_int(raw.get("max_evidence_chars"), 6000, 1000, 60000),
            retrieval_top_k=_int(raw.get("retrieval_top_k"), 12, 6, 40),
            inject_short_window=_int(raw.get("inject_short_window"), 2, 0, 4),
            due_memory_enabled=_bool(raw.get("due_memory_enabled"), True),
            due_memory_limit=_int(raw.get("due_memory_limit"), 2, 0, 4),
            cue_memory_limit=_int(raw.get("cue_memory_limit"), 12, 0, 24),
            memory_timeout_ms=_int(raw.get("memory_timeout_ms"), 1500, 100, 10000),
            memory_cache_mb=_int(raw.get("memory_cache_mb"), 128, 8, 512),
            export_keep=_int(raw.get("export_keep"), 0, 0, 200),
            planner_provider_id=_str(raw.get("planner_provider_id")),
            planner_max_calls=_int(raw.get("planner_max_calls"), 1, 0, 2),
            planner_timeout_ms=_int(raw.get("planner_timeout_ms"), 1200, 100, 5000),
            enable_group=_bool(raw.get("enable_group"), False),
            web_console=_bool(raw.get("web_console"), True),
            retention_keep_last=_int(raw.get("retention_keep_last"), 0, 0, 1000000),
        )
