"""Read-only selection of exact source spans within a rendered-character budget.

No semantic equivalence is inferred. Cross-turn folding requires identical
complete source text, role and timestamp; every supporting source is shown.
Visibility is checked before any merging, duplicate grouping or budgeting.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class EvidenceBlock:
    turn: int
    role: str
    start: int
    end: int
    text: str
    time: str
    source_ids: tuple[int, ...]
    supporting_sources: tuple[dict, ...]
    rendered: str


@dataclass
class _Span:
    turn: int
    role: str
    start: int
    end: int
    rank: int
    source_ids: list[int]
    windows: list[tuple[int, int, int]]


def _source_spans(turns, docs, order, allowed, cutoff, context_chars, full_text_chars):
    grouped = defaultdict(list)
    for rank, source_id in enumerate(dict.fromkeys(order)):
        if type(source_id) is not int or not 0 <= source_id < len(docs):
            raise ValueError('invalid source id')
        doc = docs[source_id]
        number = doc.get('turn')
        if (type(number) is not int or number not in allowed
                or not 1 <= number <= min(cutoff, len(turns))):
            continue
        if doc.get('available_at', number) > cutoff:
            continue
        if any(n not in allowed or not 1 <= n <= cutoff for n in doc.get('dependencies', (number,))):
            continue
        original = turns[number - 1]
        if original is None:
            continue
        role = doc.get('role')
        if role not in ('user', 'assistant'):
            raise ValueError('invalid raw source role')
        text = original[role]
        start, fragment = doc.get('start', 0), doc.get('text', '')
        if (type(start) is not int or start < 0 or not isinstance(fragment, str)
                or start + len(fragment) > len(text)
                or text[start:start + len(fragment)] != fragment):
            raise ValueError('source text does not match its original span')
        if not fragment:
            continue
        left = max(0, start - context_chars)
        right = min(len(text), start + len(fragment) + context_chars)
        window = (rank, left, right)
        if len(text) <= full_text_chars:
            left, right = 0, len(text)
        grouped[number, role].append(_Span(number, role, left, right, rank, [source_id], [window]))

    merged = []
    for spans in grouped.values():
        current = None
        for span in sorted(spans, key=lambda item: (item.start, item.end, item.rank)):
            if current is None or span.start > current.end:
                current = span
                merged.append(current)
            else:
                current.end = max(current.end, span.end)
                current.rank = min(current.rank, span.rank)
                current.source_ids.extend(span.source_ids)
                current.windows.extend(span.windows)
    return sorted(merged, key=lambda item: item.rank)


def _render(turns, spans, start, end):
    primary = max(spans, key=lambda span: span.turn)
    original = turns[primary.turn - 1]
    text = original[primary.role]
    stamp = str(original['time'])
    numbers = sorted({span.turn for span in spans})
    sources = tuple({'turn': number, 'time': str(turns[number - 1]['time']),
                     'role': primary.role, 'start': start, 'end': end} for number in numbers)
    role_label = '用户原话' if primary.role == 'user' else '助手原话（不等同用户事实）'
    partial = '；节选，前后可能还有条件' if start or end < len(text) else ''
    header = f'[来源轮次 {primary.turn} | {stamp} | {role_label}{partial}]'
    if len(numbers) > 1:
        header += '\n[相同时间、同角色原话支持轮次: ' + ', '.join(map(str, numbers)) + ']'
    excerpt = text[start:end]
    return EvidenceBlock(primary.turn, primary.role, start, end, excerpt, stamp,
                         tuple(sorted({i for span in spans for i in span.source_ids})),
                         sources, header + '\n' + excerpt)


def exact_source_block(turns, index, number, role, start, end, quote):
    """Render an indexed source clause only after verifying its original offsets."""
    text = turns[number - 1][role]
    if not 0 <= start < end <= len(text) or text[start:end] != quote:
        raise ValueError('indexed clause does not match its original span')
    ids = [i for i in index.ids_for_turn(number) if index.docs[i]['role'] == role
           and index.docs[i]['start'] < end
           and index.docs[i]['start'] + len(index.docs[i]['text']) > start]
    if not ids:
        raise ValueError('indexed clause has no raw source')
    return _render(turns, [_Span(number, role, start, end, 0, ids, [])], start, end)


# A window is cut only where an emitted block already quotes the same turn and
# role, never to make text fit: the first chunk of a long reply brings its own
# context window, and that window can cover the only ranked evidence of the
# chunk holding the clause right after the answer. Dropping the whole later
# group loses a condition the answer depends on; quoting the unquoted run keeps
# the excerpt an exact original slice with no character shown twice. Same-turn
# duplicates differ only in start/end, so an already quoted span belongs to the
# run it sits in, not to a separate start: only a real gap survives the cut.
_MIN_TRIMMED_SPAN = 32


def _unquoted_runs(left, right, blocked):
    """Runs of [left, right) that no already emitted block quotes."""
    runs, cursor = [], left
    for start, end in sorted(blocked):
        if end <= cursor or start >= right:
            continue
        if start > cursor:
            runs.append((cursor, min(start, right)))
        cursor = max(cursor, end)
    if cursor < right:
        runs.append((cursor, right))
    return [run for run in runs if run[0] < run[1]]


def _admitted_groups(groups, turns, clip, excluded_spans):
    """Resolve per-turn gates on demand, then offer extra excerpts after first choices."""
    gates, extra = {}, []
    for group in groups:
        by_interval = defaultdict(list)
        for span in group:
            slot = (span.turn, span.role)
            if slot not in gates:
                choice = clip(*slot, turns[span.turn - 1][span.role]) if clip else None
                if choice is None or (len(choice) == 2 and type(choice[0]) is int):
                    choice = (choice,)
                gates[slot] = tuple(dict.fromkeys(choice))
            for interval in gates[slot]:
                if interval is None or span.start <= interval[0] < interval[1] <= span.end:
                    cuts = excluded_spans.get(slot) if excluded_spans else None
                    if not cuts:
                        by_interval[interval, None].append(span)
                        continue
                    left, right = interval or (span.start, span.end)
                    for a, b in _unquoted_runs(left, right, cuts):
                        if turns[span.turn-1][span.role][a:b].strip(' \t\n\r，,。；;！？!?'):
                            by_interval[interval, (a, b)].append(span)
        choices = iter(by_interval.items())
        first = next(choices, None)
        if first is not None:
            yield first
            extra.extend(choices)
    yield from extra


def select_evidence(turns, docs, order, *, allowed, cutoff, max_chars, max_blocks,
                    per_turn_limit=2, context_chars=100, full_text_chars=1500, clip=None,
                    existing=(), accept=None, priority_sources=(), excluded_spans=None):
    """Return exact raw blocks; each costs ``len(block.rendered) + 2`` chars.

    ``order`` contains raw document IDs in caller-ranked order. This function
    first joins overlapping or adjacent windows of one turn/role, then folds
    exact duplicates only when the complete original, role, timestamp and
    selected source span all match. The latest supporting turn is primary.

    One candidate per primary turn is attempted before second fragments.
    ``per_turn_limit`` counts slots per turn *and* role: a question's own words
    and the reply that answers it are different sources, so a short question
    must not spend the reply's allowance and evict the sentence that answers
    it from the same turn.
    A requested reply in ``priority_sources`` retains its original rank if
    its question already occupies a slot for that turn. All caps still apply.
    A preferred merged/full span that does not fit can fall back to an original
    context window; no new character truncation is invented to fit a budget.
    A caller's clip can admit one interval, several disjoint exact intervals,
    or None for ordinary source selection. Each interval uses its own slot.
    The complete clause must fit the existing source context: an incomplete or
    unrelated window is rejected, never expanded to manufacture its context.
    The caller owns semantic admission and interpretation of incomplete text.
    ``existing`` reserves already emitted source spans and per-turn slots when
    filling reclaimed space; max_chars/max_blocks are the remaining allowance.
    ``accept(block, selected)`` can additionally check a joint budget with
    other source routes, including copies that this block will replace.
    """
    if max_chars <= 0 or max_blocks <= 0 or per_turn_limit <= 0:
        return []
    if context_chars < 0 or full_text_chars < 0:
        raise ValueError('negative source context size')
    spans = _source_spans(turns, docs, order, set(allowed), cutoff, context_chars, full_text_chars)
    duplicates = {}
    for span in spans:
        original = turns[span.turn - 1]
        key = (span.role, str(original['time']), original[span.role], span.start, span.end)
        duplicates.setdefault(key, []).append(span)

    first, rest, seen_turns = [], [], set()
    for group in duplicates.values():
        primary = max(span.turn for span in group)
        priority = priority_sources and any(i in priority_sources for span in group for i in span.source_ids)
        (rest if primary in seen_turns and not priority else first).append(group)
        seen_turns.add(primary)

    selected, spent, counts = [], 0, Counter()
    occupied = defaultdict(list)
    for block in existing:
        counts.update({(source['turn'], source['role']) for source in block.supporting_sources})
        for source in block.supporting_sources:
            occupied[source['turn'], source['role']].append((source['start'], source['end']))
    for (admitted, available), group in _admitted_groups(first + rest, turns, clip, excluded_spans):
        if len(selected) >= max_blocks:
            break
        supporting_slots = {(span.turn, span.role) for span in group}
        if any(counts[slot] >= per_turn_limit for slot in supporting_slots):
            continue
        preferred = group[0]
        alternatives = [(preferred.start, preferred.end)]
        windows = sorted(window for span in group for window in span.windows)
        alternatives.extend((left, right) for _, left, right in windows)
        blocked = [(start, end) for span in group
                   for start, end in occupied[span.turn, span.role]]
        ranges = []
        for left, right in dict.fromkeys(alternatives):
            if admitted is not None:
                # A long old turn often contributes only one chunk. Quoting
                # that chunk unchanged would restore revoked/foreign clauses
                # which the same gate already removes from a whole-turn block.
                # Reject partial coverage instead of silently widening a chunk
                # or shrinking away a condition from the admitted clause.
                if not (left <= admitted[0] < admitted[1] <= right):
                    continue
                left, right = admitted
            if available is not None:
                left, right = max(available[0], left), min(available[1], right)
                if left >= right:
                    continue
            for run in _unquoted_runs(left, right, blocked):
                ranges.append((run, run != (left, right)))
        for (left, right), trimmed in dict.fromkeys(ranges):
            # A sliver between two already quoted spans is not a usable
            # excerpt; an untouched window is quoted exactly as requested and
            # may legitimately be shorter than the sliver bound.
            if trimmed and right - left < _MIN_TRIMMED_SPAN:
                continue
            block = _render(turns, group, left, right)
            cost = len(block.rendered) + 2
            if spent + cost > max_chars:
                continue
            if accept is not None and not accept(block, tuple(selected)):
                continue
            selected.append(block)
            spent += cost
            counts.update(supporting_slots)
            break
    return selected
