"""Bounded rank fusion and explicit question facets; no generated facts."""
from __future__ import annotations

import re
from collections import defaultdict
from itertools import islice


OCCURRENCE_QUERY = re.compile(
    r'几次|多少次|每次|各次|次数|频率|频次|第一次|最后一次|最早|最晚|'
    r'第[一二三四五六七八九十百0-9]+次|以前|原先|最初|后来|变化|变过|'
    r'先后|前后|一路|经过|演变|历史|哪天|何时|什么时候|时间线')
TIME_NUMBER = r'(?:\d+(?:\.\d+)?|[零〇一二两三四五六七八九十百千万半几数]+)'
RELATIVE_CONTEXT = re.compile(
    r'今天|明天|后天|昨天|前天|今早|今晚|昨晚|明早|明晚|今儿|明儿|昨儿|'
    r'这周|本周|下周|上周|下下周|上上周|星期|礼拜|周末|周[一二三四五六日天]|'
    r'本月|这个月|上个月|下个月|上月|下月|月底|月末|月初|中旬|今年|明年|去年|'
    rf'{TIME_NUMBER}\s*(?:天|日|周|个月|年)(?:以|之)?[前后内]|'
    rf'(?:再过|过|每隔|隔)\s*(?:{TIME_NUMBER})?\s*(?:天|日|周|星期|礼拜|个月|年)')
INSTANT_CONTEXT = re.compile(
    r'刚才|刚刚|现在|目前|如今|最近|这会儿|等会|待会|'
    rf'{TIME_NUMBER}\s*(?:个)?(?:小时|钟头|分钟|分|秒钟|秒|刻钟)|'
    r'(?:半|\d+\.\d+)\s*天')


def _time_flags(doc):
    """(instant, relative) for one row, computed once and kept on the row.

    `diverse_order` runs on every retrieval and its signature key includes these
    two flags for every candidate turn. They depend on the row's text only, so
    recomputing them per read is pure waste: a full history measured 40k regex
    scans per warm read, 206 of its 256 ms. The row is a slotted dataclass, and
    the memo is a small int (bit 0 instant, bit 1 relative) that is already
    inside the object's measured size.
    """
    flags = getattr(doc, 'time_flags', -1)
    if flags < 0:
        text = doc.text
        flags = (1 if INSTANT_CONTEXT.search(text) else 0) | (2 if RELATIVE_CONTEXT.search(text) else 0)
        try:
            doc.time_flags = flags
        except AttributeError:
            pass          # a caller's stand-in row without the field: just recompute
    return bool(flags & 1), bool(flags & 2)


def diverse_order(index, ordering, question='', *, visible=None, limit=4096,
                  max_visits=16384):
    """Deduplicate equal source events before any rank-fusion cutoff.

    Same clause text alone is insufficient: its other clauses may contain
    different conditions. Compare complete indexed same-role event text and
    clause position. Long events are conservatively left unmerged. This is a
    query-local candidate view; source events are never deleted or rewritten.

    Occurrence/time-history questions retain repeats, and relative-date text
    keeps its calendar context. The original ranking order chooses a source
    representative; this is not a claim that newer facts supersede older ones.
    The caller must supply its visibility rule or already-visible candidates.
    """
    limit = max(0, min(int(limit), 16384))
    max_visits = max(0, min(int(max_visits), 65536))
    if not limit or not max_visits:
        return []
    visible = visible or (lambda doc: True)
    keep_occurrences = bool(OCCURRENCE_QUERY.search(str(question)))
    # Local aliases: this loop runs once per candidate turn on every read, and the
    # attribute lookups alone were measurable on a full history. `docs` also keeps
    # the row access in the inner comprehension to one subscript.
    docs = index.docs
    by_turn = index.by_turn
    signatures = {}
    seen = set()
    seen_ids = set()
    result = []
    for doc_id in islice(ordering, max_visits):
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)
        doc = docs[doc_id]
        if not visible(doc):
            continue
        key = ('source', doc_id)
        if not keep_occurrences:
            event = (doc.turn, doc.role)
            if event not in signatures:
                turn_ids = by_turn[doc.turn]
                if len(turn_ids) > 128:
                    signatures[event] = None
                else:
                    role_ids = [i for i in turn_ids if docs[i].role == doc.role
                                and visible(docs[i])]
                    if len(role_ids) > 64:
                        signatures[event] = None
                    else:
                        # A list, not a generator: `tuple()` over a genexpr pays a
                        # Python-level call per element, and this tuple is built for
                        # every distinct event on every read (measured 6.1 ms of a
                        # 35 ms loop over 7982 events).
                        texts = tuple([docs[i].text for i in role_ids])
                        instant = relative = False
                        for i in role_ids:
                            row_instant, row_relative = _time_flags(docs[i])
                            instant = instant or row_instant
                            relative = relative or row_relative
                            if instant and relative:
                                break
                        time_scope = doc.ts if instant else str(doc.ts)[:10] if relative else ''
                        # The clause position is kept as a lookup into `role_ids`
                        # instead of a prebuilt dict: the list is already ordered by
                        # position and capped at 64, so `index()` is cheaper than
                        # building 64 dict entries this event may never look up.
                        signatures[event] = (texts, time_scope, role_ids)
            signature = signatures[event]
            if signature is not None:
                texts, time_scope, role_ids = signature
                key = (doc.role, texts, time_scope, role_ids.index(doc_id))
        if key in seen:
            continue
        seen.add(key)
        result.append(doc_id)
        if len(result) >= limit:
            break
    return result


def facets(question):
    """Split only explicit clauses, not names containing conjunction characters.

    This supplements the full original query. It is not a semantic parser and
    never replaces the user's question or adds a guessed entity.
    """
    parts = re.split(r'[？?；;。\n]+|(?:另外|此外|以及|还有)', str(question)[:1800])
    result = []
    for part in parts:
        part = part.strip(' ，,、:：')
        if len(part) >= 3 and part not in result:
            result.append(part)
        if len(result) == 4:
            break
    return tuple(result) if len(result) > 1 else ()


def fuse(rankings, weights=None, *, limit=192):
    """Reciprocal-rank fusion: score scales across routes need not match.

    Input rankings must already be visible, deterministic and relevance-filtered.
    Duplicate IDs inside one route do not get additional votes. Fixed constants
    are algorithm choices, not weights learned from an evaluation answer key.
    """
    total = defaultdict(float)
    weights = weights if weights is not None else [1.0] * len(rankings)
    for ordering, weight in zip(rankings, weights):
        seen = set()
        for doc_id in ordering:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            total[doc_id] += weight / (60 + len(seen))
            if len(seen) >= 192:
                break
    ids = sorted(total, key=lambda i: (-total[i], i))[:max(1, min(int(limit), 512))]
    return {i: total[i] for i in ids}
