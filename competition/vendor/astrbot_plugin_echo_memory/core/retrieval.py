"""检索层：槽位直取 + BM25 事实召回 + 冲突识别 + 证据打包。

为什么这么分层：
- 时间题/身份题（姓名、年龄、生日、职业、地点）走槽位直取，几乎不该失败；
- 叙事题（约定、承诺、事件经过）走 BM25 召回原话，靠上下文补全；
- 口径题（"我有哪几种说法"）必须先做冲突检测，否则模型会随便挑一个。
"""
from __future__ import annotations

import re

from dataclasses import dataclass, field
from typing import Any, Iterable

from .store import Fact, Store
from .text import SLOT_FAMILIES, bm25, bigrams, detect_families, family_boost, normalize_slot

# 槽位直取的优先级：同一 attribute 只信最高置信 + 最新
SLOT_PRIORITY = ["name", "age", "birthday", "job", "place", "prefer", "boundary", "pet", "family",
                 "schedule", "debt", "money", "health", "event", "date", "remind", "utterance"]


@dataclass
class EvidenceTurn:
    turn: int
    ts: str
    user: str
    bot: str
    score: float = 0.0
    reasons: list[str] = field(default_factory=list)

    def render(self, max_chars: int = 900) -> str:
        u = (self.user or "").strip()
        b = (self.bot or "").strip()
        if len(u) > max_chars:
            u = u[:max_chars] + "…"
        if len(b) > max_chars:
            b = b[:max_chars] + "…"
        return f"[第{self.turn}轮 | {self.ts}]\n用户：{u}\n助手：{b}"


@dataclass
class Conflict:
    attribute: str
    values: list[str]
    turns: list[int]

    def render(self) -> str:
        vals = " / ".join(self.values)
        return f"关于「{self.attribute}」存在 {len(self.values)} 种说法：{vals}（分别出现在第 {'、'.join(str(t) for t in self.turns)} 轮）"


@dataclass
class EvidencePack:
    question: str
    families: list[str]
    slots: dict[str, list[dict]]
    conflicts: list[Conflict]
    turns: list[EvidenceTurn]
    cutoff: int
    resolved_state: str = ""
    addresses: list[dict] = field(default_factory=list)

    def render(self, max_chars: int = 9000) -> str:
        parts: list[str] = []
        if self.resolved_state:
            parts.append('## 已根据明确更正归并的状态（原文仅作为出处）\n'+self.resolved_state)
        if self.addresses:
            lines = ['## 称呼偏好原文（不是正式姓名；按场景和否定条件理解，不能默认永久生效）']
            for item in self.addresses:
                lines.append(f"- 第{item['turn']}轮：{item['quote']}")
            parts.append('\n'.join(lines))
        if self.slots:
            lines = ["## 结构化候选信息（须核对原话、条件、否定和时间，不能视为全部已确认）"]
            for slot in SLOT_PRIORITY:
                items = self.slots.get(slot) or []
                if not items:
                    continue
                vals = []
                seen = set()
                for it in items:
                    v = str(it.get("value", "")).strip()
                    if not v or v in seen:
                        continue
                    seen.add(v)
                    vals.append(f"{v}（第{it.get('source_turn')}轮，{it.get('source_ts','')[:10]}）")
                if vals:
                    lines.append(f"- {slot}: " + "；".join(vals[:6]))
            for slot, items in self.slots.items():
                if slot in SLOT_PRIORITY:
                    continue
                vals = [str(i.get("value", "")).strip() for i in items if str(i.get("value", "")).strip()]
                if vals:
                    lines.append(f"- {slot}: " + "；".join(dict.fromkeys(vals))[:300])
            parts.append("\n".join(lines))
        if self.conflicts:
            lines = ["## 与当前问题相关的候选冲突（须核对条件和明确更正；无解释的矛盾不能自行选一个）"]
            for c in self.conflicts:
                lines.append("- " + c.render())
            parts.append("\n".join(lines))
        if self.turns:
            body = "\n\n".join(t.render() for t in self.turns)
            parts.append("## 相关原话片段\n" + body)
        text = "\n\n".join(parts)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n…（证据已截断）"
        return text


def _slot_conflicts(facts: list[Fact]) -> list[Conflict]:
    """同一 attribute 出现不同 value 且都非空、非否定 → 冲突。"""
    buckets: dict[str, list[Fact]] = {}
    for f in facts:
        if f.attribute in ("utterance", "date", "remind", "prefer", "boundary", "debt", "address"):
            continue
        if f.modality in ("hypothetical", "dream", "negated"):
            continue
        if not f.value.strip():
            continue
        buckets.setdefault((f.subject, f.attribute, f.condition, f.valid_from, f.valid_until), []).append(f)
    out: list[Conflict] = []
    for key, items in buckets.items():
        subject, attr, *_ = key
        vals: list[str] = []
        turns: list[int] = []
        for f in items:
            v = f.value.strip()
            if any(v == x or v in x or x in v for x in vals):
                continue
            vals.append(v)
            turns.append(f.source_turn)
        if len(vals) >= 2:
            out.append(Conflict(attribute=f"{subject}:{attr}", values=vals, turns=turns))
    return out


def relevant_conflicts(question: str, families: list[str], conflicts: list[Conflict]) -> list[Conflict]:
    """Do not turn an unrelated identity conflict into an answer obligation.

    Broad conflict queries explicitly request an inventory. Otherwise use the
    same question-only family detector as slot retrieval. Raw evidence remains.
    """
    wanted = {normalize_slot(f) for f in families}
    broad = bool(re.search(r"(?:哪些|所有|全部|有什么).{0,8}(?:矛盾|冲突|说法不一)", question))
    return [c for c in conflicts if broad or c.attribute.rsplit(":", 1)[-1] in wanted]


def collect_slots(store: Store, ns: str, cutoff: int, families: list[str]) -> dict[str, list[dict]]:
    wanted: set[str] = {normalize_slot(f) for f in families}
    # Boundaries constrain behavior; other slots must match the current question.
    wanted.add("boundary")
    rows = store.slots(ns, cutoff=cutoff)
    out: dict[str, list[dict]] = {}
    for r in rows:
        slot = normalize_slot(r["slot"])
        if slot not in wanted:
            continue
        out.setdefault(slot, []).append(r)
    for slot in out:
        out[slot].sort(key=lambda x: (-float(x.get("confidence", 0)), -int(x.get("source_turn", 0))))
    return out


def rank_turns(store: Store, ns: str, question: str, cutoff: int,
               top_k: int = 24, short_window: int = 6) -> list[EvidenceTurn]:
    """BM25 事实召回 -> 映射回轮次 -> 补最近窗口 -> 排序。"""
    tmap = store.turn_map(ns)
    facts = store.facts(ns, cutoff=cutoff)
    fams = detect_families(question)
    q_bigrams = bigrams(question)

    # 事实级打分
    docs = []
    for f in facts:
        text = f"{f.attribute} {f.value} {f.quote} {f.condition}"
        docs.append((f, text))
    scores: dict[int, float] = {}
    reasons: dict[int, list[str]] = {}
    if docs:
        corpus = [d[1] for d in docs]
        bm = bm25(question, corpus)
        for (f, text), s in zip(docs, bm):
            bonus = family_boost(text, fams)
            total = s + bonus * 0.6
            if f.modality in ("hypothetical", "dream"):
                total *= 0.55
            if f.modality == "negated":
                total *= 0.8
            if total <= 0:
                continue
            turn = f.source_turn
            scores[turn] = scores.get(turn, 0.0) + total
            reasons.setdefault(turn, [])
            if bonus > 0:
                reasons[turn].append("槽位命中")
            if s > 0:
                reasons[turn].append("词面命中")

    # 直接用问题里出现的字片在原文里粗召回（覆盖模型抽取漏掉的细节）
    for turn, row in tmap.items():
        if turn > cutoff:
            continue
        raw = (row.get("user", "") + " " + row.get("bot", ""))
        hit = sum(1 for bg in q_bigrams if bg in raw)
        if hit >= 2:
            scores[turn] = scores.get(turn, 0.0) + hit * 0.35
            reasons.setdefault(turn, []).append("原文命中")

    # 问题里的数字/日期，命中原文直接加分
    for token in re.findall(r"\d{1,4}", question):
        for turn, row in tmap.items():
            if turn > cutoff:
                continue
            if token in row.get("user", "") or token in row.get("bot", ""):
                scores[turn] = scores.get(turn, 0.0) + 0.9

    # 排序取 top_k
    capped = cutoff if cutoff is not None else max(tmap) if tmap else 0
    ranked = sorted(
        ((t, s) for t, s in scores.items() if t <= capped),
        key=lambda x: -x[1],
    )[:top_k]
    picked: dict[int, EvidenceTurn] = {}
    for turn, score in ranked:
        row = tmap.get(turn)
        if not row:
            continue
        picked[turn] = EvidenceTurn(
            turn=turn, ts=row.get("ts", ""), user=row.get("user", ""), bot=row.get("bot", ""),
            score=score, reasons=list(dict.fromkeys(reasons.get(turn, [])))[:4],
        )

    # 最近窗口（交代当前处境）
    for turn in range(max(1, capped - short_window + 1), capped + 1):
        row = tmap.get(turn)
        if not row or turn in picked:
            continue
        picked[turn] = EvidenceTurn(
            turn=turn, ts=row.get("ts", ""), user=row.get("user", ""), bot=row.get("bot", ""),
            score=0.0, reasons=["最近窗口"],
        )
    return sorted(picked.values(), key=lambda e: e.turn)


def build_pack(store: Store, ns: str, question: str, cutoff: int,
               top_k: int = 24, short_window: int = 6, snapshot=None) -> EvidencePack:
    from .policy import EvidenceSnapshot
    from .state import resolve
    store = snapshot if snapshot is not None else EvidenceSnapshot(store,ns,cutoff)
    store.validate_scope(ns,cutoff)
    state_answer=resolve(question,store.events(ns),cutoff)
    fams = detect_families(question)
    slots = collect_slots(store, ns, cutoff, fams)
    facts = store.facts(ns, cutoff=cutoff)
    conflicts = relevant_conflicts(question, fams, _slot_conflicts(facts))
    addresses = [{'turn': f.source_turn, 'quote': f.quote} for f in facts
                 if f.attribute == 'address'] if 'address' in fams else []
    turns = rank_turns(store, ns, question, cutoff, top_k=top_k, short_window=short_window)
    if state_answer is not None:
        slots={}
        conflicts=[]
        turns=[t for t in turns if t.turn in state_answer.turns]
    return EvidencePack(question=question, families=fams, slots=slots,
                        conflicts=conflicts, turns=turns, cutoff=cutoff,
                        resolved_state=state_answer.text if state_answer else '', addresses=addresses)
