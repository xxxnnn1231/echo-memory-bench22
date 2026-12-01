"""Bounded original context from an explicitly continuing user message.

Adjacency is a retrieval hint, not a resolved identity or a merged fact. The
caller must retain each returned source's turn, timestamp and role and apply its
ordinary evidence budget. This route never writes a summary or persisted state.
"""
from __future__ import annotations

import re
from datetime import datetime
from itertools import islice


TOPIC_SWITCH = re.compile(
    r'另外|另一个话题|换(?:个|一个)?话题|换件事|再说(?:个|一件|件)别的|顺便说|题外话')
CONTINUES = re.compile(
    r'^(?:'
    r'它(?:们)?(?:就)?(?:在|是|放|收|装|藏|需要|只能|得|还|已经|要|不能|不在)|'
    r'这(?:件事|个方案|个计划|个安排|个东西|项计划|项安排|项活动)(?:就|还|只|必须|要|不|的|是)|'
    r'(?:(?:不过|但是|但)[，,\s]*)?(?:只有|前提是|否则)|'
    r'(?:不过|但是|但)[，,\s]*(?:必须|要先|需要先|不能|不可以)|'
    r'补充(?:一下|一点|一句|说明|个条件)?(?:[，,:：]|(?=它|这|只有|必须|前提|否则|不能|需要))'
    r')')


def _nearby(first, second):
    """Reject invalid/mixed-offset clocks rather than guess a shared timezone."""
    try:
        left = datetime.fromisoformat(str(first).replace('Z', '+00:00'))
        right = datetime.fromisoformat(str(second).replace('Z', '+00:00'))
        if left.utcoffset() != right.utcoffset():
            return False
        return 0 <= (right - left).total_seconds() <= 24 * 60 * 60
    except (ValueError, TypeError, OverflowError):
        return False


def following(index, anchor, visible, max_sources=2):
    """Return at most two visible source IDs in the next logical user turn.

    Only an explicit sentence-initial continuation establishes the route. A
    hidden first user clause cannot be skipped to borrow a later one, assistant
    text cannot establish a user continuation, and an explicit topic switch
    ends the returned context. A bounded prefix scan handles backfilled rows
    without walking an arbitrarily large neighboring message.
    """
    if type(anchor) is not int or not 0 <= anchor < len(index.docs):
        return ()
    source = index.docs[anchor]
    if source.role != 'user' or not visible(source):
        return ()
    count = max(0, min(int(max_sources), 2))
    if not count:
        return ()
    next_ids = index.by_turn.get(source.turn + 1, ())
    candidates = []
    first = None
    for doc_id in islice(next_ids, 32):
        doc = index.docs[doc_id]
        if doc.role != 'user':
            continue
        if first is None:
            first = doc
            text = doc.text.lstrip()
            if (not visible(doc) or not _nearby(source.ts, doc.ts)
                    or TOPIC_SWITCH.search(text[:80]) or not CONTINUES.match(text)):
                return ()
        if doc.ts != first.ts or not visible(doc) or TOPIC_SWITCH.search(doc.text[:80]):
            break
        candidates.append(doc_id)
        if len(candidates) >= count:
            break
    return tuple(candidates)
