"""Disposable, source-linked completion relations for literal event frames.

This is deliberately not open-ended coreference. A missing object may refer
only to one task in the immediately preceding user turn. Both source turns,
the task's action/recipient, and its due day remain dependencies of the link.
No generated fact is persisted or substituted for a source quotation.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
import re

from .dates import resolve_dates, strip_dates


_ACTION = r'归还|提交|打印|清洗|整理|修补|修理|制作|做'
_VERB = re.compile(_ACTION)
_PREDICATE = re.compile(r'^(?:给(?P<recipient>[^，,。；;]+?))?(?P<action>' + _ACTION + r')(?P<object>.*)$')
_PERFECTIVE = re.compile(r'^(?P<prefix>.*?)(?:已经|早已|刚刚|刚|已)(?P<body>.+?)[了啦]$')
_UNASSERTED = re.compile(r'如果|假如|要是|万一|可能|也许|希望|打算|准备|计划|据说|听说|梦|'
                         r'没|未|不|失败|一半|部分|一点|以前|从前|曾经|上次|去年|'
                         r'[？?“”「」"\']|(?:吗|么)\s*[。！!]?\s*$')
_PLAN_HEAD = re.compile(r'^(?:我|我们)?(?:还|也|仍)?(?:要|会|准备|打算|计划)(?:先|再)?')
_TRAIL = re.compile(r'[。！!\s]+$')


def _day(timestamp):
    try:
        return datetime.fromisoformat(str(timestamp).replace('Z', '+00:00')).date()
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class Frame:
    action: str
    object: str
    recipient: str = ''


def plan_frame(text, timestamp):
    """Accept one literal first-person action, never a compound obligation."""
    base = _day(timestamp)
    if base is None or _UNASSERTED.search(text):
        return None
    # Multiple clauses may contain another referent even when the legacy task
    # splitter files them as one item. An omitted object is then ambiguous.
    if re.search(r'[，,；;\n]', text):
        return None
    body = _TRAIL.sub('', strip_dates(text, base)).strip()
    body = _PLAN_HEAD.sub('', body)
    if body.startswith(('我', '我们', '他', '她', '室友', '朋友')):
        return None
    hit = _PREDICATE.fullmatch(body)
    if not hit or not hit['object'] or len(_VERB.findall(body)) != 1:
        return None
    return Frame(hit['action'], hit['object'], hit['recipient'] or '')


def completion_frame(text, timestamp):
    """Return (literal frame, explicit event day), or decline the assertion.

    Perfective 过 is interpreted only next to an actual action and only with an
    asserted 已经…了. Removing a character from every source would corrupt nouns.
    """
    base = _day(timestamp)
    if base is None or _UNASSERTED.search(text) or re.search(r'(?:我|他|她|室友)说', text):
        return None
    parts = re.split(r'[，,；;\n]', _TRAIL.sub('', text))
    first = parts[0].strip()
    dated = resolve_dates(first, base)
    days = {entry[3] for entry in dated}
    if len(days) > 1:
        return None
    first = strip_dates(first, base).strip()
    hit = _PERFECTIVE.fullmatch(first)
    if not hit:
        return None
    prefix = hit['prefix'].strip()
    if prefix in ('我', '我们'):
        prefix = ''
    pred = _PREDICATE.fullmatch(hit['body'])
    if not pred:
        return None
    tail = pred['object']
    aspect = re.match(r'^(?:完成|做好|好|完|过)', tail)
    if not aspect:
        return None
    obj = tail[aspect.end():]
    if prefix and obj:
        return None  # an extra actor/topic cannot be discarded
    if prefix:
        obj = prefix
    if _VERB.search(obj) or re.search(r'了|以后|之后|一半|部分|[和与、]', obj):
        return None
    # With no named object, allow only a neutral continuation/invitation.
    # Another assertion in the sentence may introduce the actual referent.
    if not obj and any(part.strip() and not re.fullmatch(r'(?:你)?趁热吃吧[。！!]?|吃吧[。！!]?|好了[。！!]?', part.strip())
                       for part in parts[1:]):
        return None
    return Frame(pred['action'], obj, pred['recipient'] or ''), (next(iter(days)) if days else None)


class EventLedger:
    """Bounded derived relations, invalidated whenever source coverage changes."""

    def __init__(self):
        self.plans = {}
        self.completions = {}
        self.user_turns = set()
        self.user_chunks = defaultdict(int)
        self._cache = None
        self._bytes = 1024

    def add_source(self, doc, source_text):
        self._cache = None
        if doc.role != 'user':
            return
        if doc.turn not in self.user_turns:
            self._bytes += 160
        self.user_turns.add(doc.turn)
        self.user_chunks[doc.turn] += 1
        parsed = completion_frame(doc.text, doc.ts)
        # Sentence chunking must not discard a failure/condition attached to
        # the original utterance. Scan that whole row only for an eligible
        # completion, not once per ordinary sentence in a long letter.
        if parsed and not _UNASSERTED.search(source_text):
            self.completions[doc.id] = parsed
            self._bytes += 640 + len(parsed[0].object) * 4 + len(parsed[0].recipient) * 4

    def add_plan(self, item_id, doc, text):
        self._cache = None
        if doc.role == 'user':
            frame = plan_frame(text, doc.ts)
            if frame:
                self.plans[item_id] = frame
                self._bytes += 512 + len(frame.object) * 4 + len(frame.recipient) * 4

    def relations(self, idx, cutoff, blocked, source_turn_order=None):
        turns = sorted(t for t in self.user_turns if t <= cutoff)
        source_order = None
        if source_turn_order is not None:
            source_order = {}
            for turn in turns:
                try:
                    mapped = source_turn_order(turn)
                except Exception:
                    mapped = None
                source_order[turn] = mapped if type(mapped) is int and mapped > 0 else None
        # A host may omit private turns from durable storage and compact its
        # internal IDs. The external order is needed only to prove adjacency;
        # no omitted message text is stored. Include the visible mapping in
        # this cache key so restored/changed/missing mappings cannot reuse a
        # previously authorized objectless link.
        signature = (cutoff, frozenset(blocked),
                     tuple(source_order.items()) if source_order is not None else None)
        if self._cache is not None and self._cache[0] == signature:
            return self._cache[1]
        by_object = defaultdict(list)
        by_turn = defaultdict(list)
        for item_id, frame in self.plans.items():
            item = idx.items[item_id]
            source = idx.docs[item.doc]
            if source.turn <= cutoff and source.turn not in blocked and item.scheduled:
                by_object[(frame.action, frame.object)].append(item_id)
                by_turn[source.turn].append(item_id)
        done = set()
        out = []
        for status_id in sorted(self.completions, key=lambda i: (idx.docs[i].turn, i)):
            status = idx.docs[status_id]
            if status.turn > cutoff or status.turn in blocked:
                continue
            frame, explicit_day = self.completions[status_id]
            status_day = _day(status.ts)
            if frame.object:
                candidates = by_object.get((frame.action, frame.object), ())
            else:
                pos = bisect_left(turns, status.turn)
                candidates = by_turn.get(turns[pos - 1], ()) if pos else ()
                # Exactly one plan is required before action filtering. Two
                # recent tasks do not become unambiguous merely because the
                # omitted verb happens to resemble one of them.
                if len(candidates) != 1 or self.user_chunks[turns[pos - 1]] != 1:
                    continue
                if source_order is not None:
                    previous = source_order.get(turns[pos - 1])
                    current = source_order.get(status.turn)
                    if previous is None or current is None or previous + 1 != current:
                        continue
            eligible = []
            for item_id in candidates:
                item = idx.items[item_id]
                source = idx.docs[item.doc]
                planned = self.plans[item_id]
                if (source.turn >= status.turn or item.key in done
                        or any(t < status.turn for t in item.invalidated)):
                    continue
                if frame.action != planned.action:
                    continue
                if frame.recipient and frame.recipient != planned.recipient:
                    continue
                # Completion's event time must agree with the particular due
                # occurrence. A past experience is not today's fulfillment.
                if explicit_day is not None and explicit_day != item.due:
                    continue
                if not (0 <= (status_day - item.due).days <= 3):
                    continue
                eligible.append(item_id)
            if len(eligible) != 1:
                continue
            item_id = eligible[0]
            item = idx.items[item_id]
            source = idx.docs[item.doc]
            done.add(item.key)
            out.append({'event_key': item.key, 'plan_key': source.key,
                        'status_key': status.key, 'plan_turn': source.turn,
                        'status_turn': status.turn, 'state': 'completed',
                        'dependency_turns': sorted({source.turn, status.turn})})
        self._cache = signature, out
        return out

    def estimated_bytes(self):
        # Account for frame strings, maps, turn keys and one cached relation per
        # plan; this index remains subject to the same namespace LRU budget.
        return self._bytes
