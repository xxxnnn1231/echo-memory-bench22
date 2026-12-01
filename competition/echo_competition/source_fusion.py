"""Fuse independent rankings while retaining distinct, attributable lines of evidence."""


def _ranks(span,views):
    n,r,left,right=span
    result=[]
    for items in views:
        best=None
        for rank,(m,role,a,b) in enumerate(items[:18]):
            if n==m and r==role and min(b,right)-max(a,left)>=max(1,min(b-a,right-left)*.55):
                best=rank
                break
        result.append(best)
    return result


def _weight(ranks):
    return sum(1/(7+rank) for rank in ranks if rank is not None)


def local_selection(sources, views, due, intent):
    if intent == 'social':
        return [i for i, span in enumerate(sources) if span in due][:1]
    if not sources:
        return []
    ranks_by_source = [_ranks(span, views) for span in sources]
    selected = []
    def add(i):
        n, role, left, right = sources[i]
        for other in selected:
            m, speaker, a, b = sources[other]
            if (n == m and role == speaker and
                    min(right, b) - max(left, a) >= .5 * min(right-left, b-a)):
                return
        selected.append(i)

    # Different routes can find different necessary facts. In particular, quoted
    # wording and a paraphrased event often come from two different turns.
    # Slot 4 is the current utterance alone, without any pronoun expansion.
    for channel in (4, 1, 2):
        if channel >= len(views):
            continue
        heads = [(r[channel], -_weight(r), sources[i][1] != 'user', i)
                 for i, r in enumerate(ranks_by_source) if r[channel] is not None and r[channel] <= 1]
        if heads:
            add(min(heads)[-1])
    ranked = []
    for i, span in enumerate(sources):
        ranks = ranks_by_source[i]
        present = [rank for rank in ranks if rank is not None]
        if not present or (min(present) > 3 and sum(rank < 10 for rank in present) < 2):
            continue
        score = _weight(ranks) + .08 / (1 + min(present))
        ranked.append((score * (1 if span[1] == 'user' else .87), i))
    limit = 7 if intent in ('need', 'recall') else 5
    for _, i in sorted(ranked, key=lambda pair: (-pair[0], pair[1])):
        if len(selected) >= limit:
            break
        add(i)
    return selected
