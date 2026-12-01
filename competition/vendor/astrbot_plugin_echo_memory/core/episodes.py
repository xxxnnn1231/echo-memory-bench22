"""Bounded turn-level evidence candidates, derived only from indexed sources.

Sentence matching can find an entity and miss its pronoun-only continuation.
This route scores distinct query coverage per turn and returns a small source
bundle, rather than synthesizing a summary. It does not infer coreference or
merge claims. The caller still owns final selection, visibility and char budget.

Posting visits, retained parent candidates, matched anchors and neighboring
sources are bounded. The caller can reuse its visible lexical candidate IDs. Very broad
postings can be truncated; the ordinary lexical route remains necessary. No full-history scan,
new persisted state, model call or prefit benchmark weight is introduced here.
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import chain, islice


@dataclass(frozen=True, slots=True)
class EpisodeCandidate:
    turn: int
    source_ids: tuple[int, ...]
    matched_ids: tuple[int, ...]
    score: float
    matched_terms: frozenset[str]


def _bundle(index, hit_ids, query, visible, max_sources):
    """At most two complementary anchors plus adjacent, same-role source text."""
    remaining = set(hit_ids)
    anchors = []
    uncovered = set(query)
    while remaining and len(anchors) < min(2, max_sources):
        best = min(remaining, key=lambda i: (-len(index.docs[i].terms.keys() & uncovered), i))
        gained = index.docs[best].terms.keys() & uncovered
        if anchors and not gained:
            break
        anchors.append(best)
        remaining.remove(best)
        uncovered.difference_update(gained)
    if not anchors:
        return (), ()

    sources = set(anchors)
    neighbors = []
    turn_ids = index.by_turn[index.docs[anchors[0]].turn]
    # by_turn IDs are appended in source order, even for backfilled turns.
    # A slice/bisect avoids copying a long event just to find two neighbors.
    for anchor in anchors:
        pos = bisect_left(turn_ids, anchor)
        for distance, offset in ((1, 1), (1, -1), (2, 2)):
            target = pos + offset
            if 0 <= target < len(turn_ids):
                i = turn_ids[target]
                if i not in sources and index.docs[i].role == index.docs[anchor].role:
                    neighbors.append((distance, offset < 0, anchor, i))
    checked = set()
    for _distance, _backward, _anchor, i in sorted(neighbors):
        if len(sources) >= max_sources or len(checked) >= max_sources:
            break
        if i in checked:
            continue
        checked.add(i)
        if visible(index.docs[i]):
            sources.add(i)
    return tuple(sorted(sources)), tuple(sorted(anchors))


def context(index, doc_id, visible, *, max_sources=4):
    """Return source context for a visible agenda or source-link anchor.

    Such an anchor need not contain query tokens. This uses the same bounded
    same-role neighborhood as lexical episodes and preserves the original IDs.
    """
    if type(doc_id) is not int or not 0 <= doc_id < len(index.docs):
        return ()
    if not visible(index.docs[doc_id]):
        return ()
    max_sources = max(1, min(int(max_sources), 4))
    sources, _anchors = _bundle(index, (doc_id,), (), visible, max_sources)
    return sources


def rank(index, query_tokens, visible, *, limit=12, max_postings=4096,
         max_parents=256, max_sources=4, candidate_ids=None):
    """Return source-backed parent candidates independent of fragment TF scores.

    `visible` must enforce the caller's namespace index, cutoff and policy mask.
    `candidate_ids` should be the caller's already-filtered lexical candidates,
    in a deterministic order calculated only from visible history. This avoids
    repeating posting reads. Without it, each sorted query term gets a fixed
    share of the visit budget: appending future postings cannot steal another
    term's allowance or change a past read by changing corpus frequencies.
    Both hits and their neighboring sources pass it; assistant text is never
    attached as continuation of a user hit. Scores are query-term coverage only:
    repeated words/sentences do not add votes, and future corpus sizes do not
    affect the score. Candidate truncation is a recall tradeoff, not a guarantee
    that all matching history has been examined.
    """
    query = frozenset(query_tokens)
    limit = max(0, min(int(limit), 40))
    max_postings = max(0, min(int(max_postings), 16384))
    max_parents = max(0, min(int(max_parents), 256))
    max_sources = max(1, min(int(max_sources), 4))
    if not query or not limit or not max_postings or not max_parents:
        return []

    # Accumulate coverage across the entire bounded visit pool before choosing
    # parents. The first short clauses must not permanently occupy every parent
    # slot while an old complementary event remains unseen. Integer bitsets keep
    # coverage storage bounded by visits and query width rather than one copied
    # Python term set for every parent.
    parents = {}
    term_bits = {term: 1 << pos for pos, term in enumerate(sorted(query))}
    if candidate_ids is None:
        terms = sorted(query)
        allowance, extra = divmod(max_postings, len(terms))
        candidates = chain.from_iterable(
            islice(index.postings.get(term, ()), allowance + (pos < extra))
            for pos, term in enumerate(terms))
    else:
        candidates = islice(candidate_ids, max_postings)
    for doc_id in candidates:
        doc = index.docs[doc_id]
        if not visible(doc):
            continue
        matches = doc.terms.keys() & query
        if not matches:
            continue
        parent = (doc.turn, doc.role)
        if parent not in parents:
            parents[parent] = [set(), 0]
        hits, covered = parents[parent]
        hits.add(doc_id)
        # An encountered source can contribute all its query terms without
        # rereading the same common posting once per token.
        for term in matches:
            covered |= term_bits[term]
        parents[parent][1] = covered

    # User statements and assistant advice cannot supply one another's missing
    # query facets. They remain separately attributable even in the same turn.
    ranked = sorted(parents, key=lambda parent: (-parents[parent][1].bit_count(),
                    -parent[0], min(parents[parent][0])))[:min(limit, max_parents)]
    result = []
    for turn, role in ranked:
        hits, covered_bits = parents[(turn, role)]
        covered = frozenset(term for term, bit in term_bits.items() if covered_bits & bit)
        sources, anchors = _bundle(index, hits, query, visible, max_sources)
        if sources:
            result.append(EpisodeCandidate(turn, sources, anchors,
                                           len(covered) / len(query), covered))
    return result
