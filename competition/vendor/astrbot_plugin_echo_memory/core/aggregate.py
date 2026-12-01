"""Bounded lexical candidate aggregation over already-indexed sources.

Counting is a query-local read: it never writes a fact that belongs to its user,
never asks a model, and never merges one person into another. The only inputs
are the disposable namespace index, the current question, the caller's
visibility callback (cutoff plus policy/privacy mask) and a fixed scan budget.
Every candidate is derived from source events the caller may read. A lexical
match is not a confirmed fact or an occurrence: negation, paraphrase and
cross-sentence references require interpretation outside this helper.

The scan is bounded on purpose: candidate documents are reached through the
rarest query terms. ``scanned_complete`` applies only to that lexical matching
procedure; ``semantic_complete`` is always false. ``lower_bound_only`` is a
lower bound on matching candidates, never on true occurrences of a fact.
"""
from __future__ import annotations

import re
import math
from itertools import islice

# Questions that ask how often / when first or last something happened. The
# timeline branch in core.hybrid keeps repeated source events for these; the
# answer still has to state the actual count, which is what this module adds.
OCCURRENCE = re.compile(
    r'几次|多少次|几次了|多少次了|次数|频次|频率|第一次|最后一次|首次|'
    r'第[一二三四五六七八九十百0-9]+次|最早|最晚')
# Question framing only. Removing it keeps content words ("钥匙", "铁盒") so a
# matching source event can be recognised as the same statement.
MARKER = re.compile(
    r'几次|多少次|几次了|多少次了|次数|频次|频率|第一次|上一次|最后一次|首次|'
    r'第[一二三四五六七八九十百0-9]+次|最早|最晚|哪天|哪一天|什么时候|何时|'
    r'我(?:说过|提过|讲过|提到)|说过|提过|讲过|提到|还记得|记不记得|'
    r'(?:我|你)(?:之前|以前)?(?:有没有)?(?:说|讲|提)')

MAX_SCAN = 4096
MAX_ANCHORS = 3
MAX_SOURCES = 24
SPEAKER = re.compile(
    r'(我|你)(?:(?:之前|以前|曾经|总共|一共|已经|曾|又|都)){0,3}(?:说|提|讲|聊)')


def wanted(question):
    """True when the question explicitly asks for a count or a first/last time."""
    if not isinstance(question, str):
        return False
    return bool(OCCURRENCE.search(question))


def topic_terms(question):
    """Content terms of the question, without its counting/timeline framing.

    The tokenizer is the index's own, so these terms are comparable with the
    stored document terms; it is imported lazily to keep the module graph
    acyclic (core.memory imports this module).
    """
    from .memory import tokens
    return set(tokens(MARKER.sub('|', str(question))))


def counts(index, question, cutoff, *, visible=None, max_scan=MAX_SCAN,
           limit=MAX_SOURCES, min_coverage=0.8, min_terms=2):
    """Return a bounded tally of visible lexical candidate source events.

    Returns None when the question is not an occurrence question, when the
    question has too little content after removing its framing, or when nothing
    visible matches. The tally unit is a distinct (turn, role) source event: the
    multiple matching chunks inside one event are reported as ``mentions``.
    Explicit "I said"/"you said" framing limits candidates to that role.
    """
    if not wanted(question):
        return None
    terms = topic_terms(question)
    if len(terms) < min_terms:
        return None
    if visible is None:
        def visible(doc):
            return doc.turn <= cutoff
    speakers = set(SPEAKER.findall(question))
    role_filter = {'我': 'user', '你': 'bot'}.get(next(iter(speakers))) if len(speakers) == 1 else None
    # Rarest terms bound the pool. They cover all threshold matches only when
    # a qualifying document cannot omit every selected anchor.
    anchors = []
    for term in sorted(terms, key=lambda t: (len(index.postings.get(t, ())), t)):
        if index.postings.get(term) and term not in anchors:
            anchors.append(term)
        if len(anchors) >= MAX_ANCHORS:
            break
    if not anchors:
        return None
    required = max(int(min_terms), math.ceil(len(terms) * float(min_coverage)))
    pool_complete = len(anchors) > len(terms) - required
    index_complete = not bool((getattr(index, 'coverage', None) or {}).get('partial'))
    budget = max(1, min(int(max_scan), 65536))
    limit = max(1, min(int(limit), 64))
    visited = 0
    complete = pool_complete and index_complete
    seen_ids = set()
    events = {}
    mentions = 0
    for term in anchors:
        postings = index.postings.get(term)
        if not postings:
            continue
        remaining = budget - visited
        if remaining <= 0:
            complete = False
            break
        if len(postings) > remaining:
            complete = False
        for doc_id in islice(postings, remaining):
            visited += 1
            if doc_id in seen_ids:
                continue
            seen_ids.add(doc_id)
            doc = index.docs[doc_id]
            if doc.turn > cutoff or not visible(doc):
                continue
            if role_filter is not None and doc.role != role_filter:
                continue
            shared = terms & doc.terms.keys()
            if len(shared) < min_terms:
                continue
            if len(shared) / len(terms) < min_coverage:
                continue
            mentions += 1
            key = (doc.turn, doc.role)
            prior = events.get(key)
            if prior is None or doc_id < prior:
                events[key] = doc_id
    if not events:
        return None
    # User statements first inside a turn, then source order: an ordinary
    # chronological listing is the least surprising rendering.
    # `events` maps (turn, role) -> doc_id, so unpacking the item's key is what
    # yields the turn; iterating the item itself would put (turn, role) pairs in
    # `turns` and turn a count of events into a list of pairs.
    ordered = sorted(events.items(),
                     key=lambda kv: (kv[0][0], kv[0][1] != 'user', kv[1]))
    turns = sorted({key[0] for key, _doc_id in ordered})
    first_key, first_id = ordered[0]
    last_key, last_id = ordered[-1]
    return {
        'count': len(ordered),
        'unit': 'candidate_events',
        'count_kind': 'lexical_candidate_events',
        'semantic_complete': False,
        'fact_count': None,
        'candidate_pool_complete': pool_complete,
        'index_complete': index_complete,
        'role_filter': role_filter,
        'mentions': mentions,
        'turns': turns,
        'source_ids': [doc_id for _key, doc_id in ordered][:limit],
        'scanned_complete': complete,
        'lower_bound_only': not complete,
        'scanned_sources': visited,
        'first_turn': first_key[0],
        'first_ts': index.docs[first_id].ts,
        'last_turn': last_key[0],
        'last_ts': index.docs[last_id].ts,
        'roles': {role: sum(1 for key, _doc_id in ordered if key[1] == role)
                  for role in sorted({key[1] for key, _doc_id in ordered})},
        'terms': sorted(terms),
    }


def statement(result):
    """Describe candidate evidence without asserting a semantic event total."""
    if not isinstance(result, dict) or not result.get('count'):
        return ''
    n = result['count']
    text = f"[来源清点] 字面匹配候选共 {n} 条（按轮次与说话角色去重）"
    mentions = int(result.get('mentions') or 0)
    if mentions > n:
        text += f"；同轮同角色另有 {mentions - n} 个匹配片段，已合并"
    turns = result.get('turns') or []
    if turns:
        shown = '、'.join(str(t) for t in turns[:12])
        text += f"；来源轮次 {shown}" + ('等' if len(turns) > 12 else '')
    if result.get('first_ts'):
        text += f"；候选最早时间 {result['first_ts']}"
    if result.get('last_ts') and result.get('last_turn') != result.get('first_turn'):
        text += f"，候选最近时间 {result['last_ts']}"
    if result.get('lower_bound_only'):
        text += f"。扫描有界，至少找到 {n} 条候选，未覆盖全部历史"
    else:
        text += "。本次字面候选扫描已结束"
    text += "；语义统计不完备，不能据此确定实际发生次数、完整提及次数或真正首次/最近时间。请核对原文的否定、转述和跨句指代"
    return text
