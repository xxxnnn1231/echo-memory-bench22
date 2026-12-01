"""Bounded source association and diversity; no learned persona facts or answers.

All links are retrieval hints. They never merge people or assert a new fact.
Every document and alias witness must pass the caller's historical visibility.
"""
from __future__ import annotations

import heapq
import math
import re
from collections import defaultdict

from .ranking import diverse_order

TIMELINE = re.compile(r"以前|原先|最初|最早|后来|变化|变过|先后|前后|一路|经过|演变|历史")
CURRENT = re.compile(r"现在|目前|当前|最新|最近|如今|还在|仍然|上次")
ASSISTANT_QUERY = re.compile(r"你(?:上次|之前|以前|当时)|你.{0,10}(?:推荐|建议|答应|说过|提醒|承诺)")
REVISION = re.compile(r"更正|纠正|改成|改为|改到|换到|搬到|不再|已经|后来|实际|其实|准确说|说错|现在")
ALIAS_CUE = re.compile(r"简称|别名|又名|也叫|又叫|代号|英文名|原名|改名")
QUOTED = re.compile(r"[「『“\"]([^」』”\"\n]{2,28})[」』”\"]")
ASCII_ALIAS = re.compile(r"\b([A-Za-z][A-Za-z0-9_.-]{1,28})\s*(?:简称|也叫|又叫|又名|代号(?:是|为)?)\s*([A-Za-z][A-Za-z0-9_.-]{1,28})\b",re.I)
COMMON_LINKS = set('今天 明天 昨天 现在 后来 但是 然后 因为 所以 这个 那个 我的 我们 他们 一个 一些 时候 事情 知道 觉得 记得 真的 还是 可以 需要 不要 不是 没有 已经 里面 这次 上次 的时 的事 的人 我在 我把 我想 我会 我要 我说 的那'.split())
COMMON_LINKS.update('交给 寄给 送给 给我 给你 给他 给她 位于 属于 关于 颜色 装在 放在 在这 在那 这里 那里 有个 这是 那是'.split())
SOURCE_IDENTIFIER = re.compile(r'(?<![A-Za-z0-9_.-])[A-Za-z][A-Za-z0-9_]*(?:[-.][A-Za-z0-9_]+)*(?![A-Za-z0-9_-]|\.[A-Za-z0-9_])')


def aliases(text):
    """Only explicit, locally witnessed aliases; do not infer identity."""
    if not ALIAS_CUE.search(text) or re.search(r"不是|并非|不同|不要|别叫|如果|假如|[？?]",text):return []
    out=[]
    quotes=list(QUOTED.finditer(text))[:8]
    for left,right in zip(quotes,quotes[1:]):
        between=text[left.end():right.start()]
        if len(between)<=40 and ALIAS_CUE.search(between):
            a,b=left.group(1).strip(),right.group(1).strip()
            if a!=b:out.append((a,b))
    out.extend((m.group(1),m.group(2)) for m in ASCII_ALIAS.finditer(text))
    return out[:8]


def alias_queries(index,question,visible):
    result=[];witnesses=[];frontier=[question.lower()];visited=set()
    # Two hops, at most eight edges. Witnesses after cutoff cannot add terms.
    for _ in range(2):
        next_frontier=[]
        for text in frontier:
            for name in index.aliases:
                if name in visited or name not in text:continue
                visited.add(name)
                for other,doc_id in index.aliases[name]:
                    if not visible(index.docs[doc_id]):continue
                    if other not in result:result.append(other);next_frontier.append(other)
                    if doc_id not in witnesses:witnesses.append(doc_id)
                    if len(result)>=8:return result,witnesses
        frontier=next_frontier
    return result,witnesses


def source_chain(doc_id,parents,max_hops=2):
    """Return source witnesses from root to leaf, or nothing for a broken cycle.

    This is provenance only, not an assertion that linked statements have the
    same subject. The caller must still check visibility and pack every witness
    within its evidence budget before rendering a linked leaf.
    """
    chain=[doc_id];seen={doc_id}
    for _ in range(max(0,min(2,int(max_hops)))):
        if doc_id not in parents:return tuple(reversed(chain))
        doc_id=parents[doc_id]
        if doc_id in seen:return ()
        seen.add(doc_id);chain.append(doc_id)
    return () if doc_id in parents else tuple(reversed(chain))


def _strong_link(source,target,shared):
    """Require a witnessed identifier or a contiguous Chinese phrase.

    Ordinary English words and disconnected Chinese bigrams cannot establish
    an edge. Capitalized acronyms and mixed letter/digit identifiers keep the
    useful opaque-name route without treating every four-letter word as an ID.
    """
    terms={term for term,_weight in shared}
    source_ids={match.group().lower():match.group() for match in SOURCE_IDENTIFIER.finditer(source.text)}
    target_ids={match.group().lower():match.group() for match in SOURCE_IDENTIFIER.finditer(target.text)}
    for identifier in source_ids.keys() & target_ids.keys():
        if len(identifier)<4:continue
        parts=set(re.findall(r'[A-Za-z0-9_]+',identifier))
        if not parts & terms:continue
        if any(char.isdigit() for char in identifier):return True
        if source_ids[identifier].isupper() and target_ids[identifier].isupper():return True
    chinese={term for term in terms if len(term)==2 and not term.isascii()}
    for left in chinese:
        for right in chinese:
            if left==right or left[-1]!=right[0]:continue
            phrase=left+right[-1]
            if phrase in source.text and phrase in target.text:return True
    return False


def associate(index,scores,q,visible,n,excluded=None,limit=24,max_hops=2):
    """At most two bounded source hops, with an acyclic parent witness chain.

    Six roots and six first-hop witnesses may expand, fourteen rare terms per
    witness, at most sixty-four postings per term, and twenty-four retained
    links by default. Each hop attenuates its parent's score. No new facts or
    entities are invented, and all documents still pass caller visibility.
    """
    limit=max(0,min(48,int(limit)))
    max_hops=max(0,min(2,int(max_hops)))
    if not scores or not limit or not max_hops:return {},{}
    seeds=heapq.nsmallest(6,(i for i in scores if visible(index.docs[i]) and scores[i]>0),
                          key=lambda i:(-scores[i],-index.docs[i].turn,i))
    df_cache={};links={};parents={}
    def valid_post(term):
        if term not in df_cache:
            df_cache[term]=[i for i in index.postings.get(term,()) if visible(index.docs[i])]
        return df_cache[term]
    maximum=max(5,min(192,math.ceil(n*.025)))
    def neighbors(seed,score):
        source=index.docs[seed]
        candidates=[]
        for term in source.terms:
            if term in q or term in COMMON_LINKS or term.isdigit():continue
            postings=index.postings.get(term,{})
            if excluded is None:
                count=len(valid_post(term))
            elif len(excluded)<len(postings):
                count=len(postings)-sum(i in postings for i in excluded)
            else:
                count=sum(i not in excluded for i in postings)
            if not 1<count<=maximum:continue
            ids=valid_post(term)
            weight=math.log(1+n/count)
            candidates.append((weight,term,ids))
        candidates=heapq.nlargest(14,candidates,key=lambda x:(x[0],x[1]))
        support=defaultdict(list)
        for weight,term,ids in candidates:
            # Both ends of a rare link remain available on long histories.
            bounded=ids if len(ids)<=64 else ids[:16]+ids[-48:]
            for other in bounded:
                if other!=seed:support[other].append((term,weight))
        found={}
        for other,shared in support.items():
            if not _strong_link(source,index.docs[other],shared):continue
            if index.docs[other].turn==source.turn:continue
            strength=sum(w for _t,w in shared)/max(1,sum(w for w,_t,_ids in candidates))
            found[other]=score*min(.60,.20+strength)
        return found
    visited=set(seeds);frontier=list(seeds)
    for depth in range(max_hops):
        layer={};layer_parents={}
        for seed in frontier:
            score=scores[seed] if depth==0 else links[seed]
            for other,value in neighbors(seed,score).items():
                if other in visited:continue
                if value>layer.get(other,0):layer[other]=value;layer_parents[other]=seed
        links.update(layer);parents.update(layer_parents);visited.update(layer)
        frontier=heapq.nlargest(6,layer,key=lambda i:(layer[i],index.docs[i].turn,-i))
        if not frontier:break
    # Selection must not orphan an endpoint if a small candidate budget is used.
    keep=[]
    for i in sorted(links,key=lambda i:(-links[i],-index.docs[i].turn,i)):
        chain=source_chain(i,parents)
        needed=[j for j in chain if j in links and j not in keep]
        if len(keep)+len(needed)<=limit:keep.extend(needed)
        if len(keep)>=limit:break
    return {i:links[i] for i in keep},{i:parents[i] for i in keep}


def select(index,scores,q,weights,question,limit,preferred=(),pinned=(),*,visible=None):
    """Cover distinct turns and query facets without flooding repetitive text."""
    if not scores and not pinned:return []
    pool=heapq.nsmallest(max(48,limit*6),scores,key=lambda i:(-scores[i],-index.docs[i].turn,i))
    # Source association and planner preferences can reintroduce duplicates
    # after lexical fusion. Deduplicate the bounded union using complete event
    # context, never the matching clause alone. Keep explicit priorities first.
    preferred=tuple(preferred);pinned=tuple(pinned)
    candidates=list(dict.fromkeys((*preferred,*pinned,*pool)))
    allowed=set(diverse_order(index,candidates,question,visible=visible,limit=len(candidates)))
    pool=[i for i in pool if i in allowed]
    selected=[];per_turn=defaultdict(int);covered=set();remaining=set(pool)
    maximum=max(scores.values(),default=1) or 1
    def add(i):
        if i in selected:return
        selected.append(i);remaining.discard(i);per_turn[index.docs[i].turn]+=1
        covered.update(index.docs[i].terms.keys() & q)
    for i in list(preferred)+list(pinned):
        if len(selected)>=limit:break
        if i in allowed:add(i)
    temporal=bool(TIMELINE.search(question))
    current=bool(CURRENT.search(question))
    if temporal and pool and len(selected)<limit:
        # Earliest and latest relevant evidence, not arbitrary oldest messages.
        strongest=max(scores.values())
        related=[i for i in pool if scores[i]>=strongest*.28 and len(index.docs[i].terms.keys() & q)>=2]
        if related:
            for i in (min(related,key=lambda i:(index.docs[i].turn,i)),max(related,key=lambda i:(index.docs[i].turn,-i))):
                if len(selected)<limit:add(i)
    while remaining and len(selected)<limit:
        best=None;best_value=-math.inf
        for i in remaining:
            d=index.docs[i]
            if per_turn[d.turn]>=2:continue
            # Candidate routes already deduplicate complete same-role events
            # in ranking.diverse_order. Equal clauses can have different
            # conditions in their neighboring source text, or different dates;
            # collapsing them again here silently removes that evidence.
            new=d.terms.keys() & (q-covered)
            gain=sum(weights.get(t,1) for t in new)/max(1,sum(weights.get(t,1) for t in q))
            overlap=max((len(d.terms.keys() & index.docs[j].terms.keys())/max(1,min(len(d.terms),len(index.docs[j].terms))) for j in selected),default=0)
            recency=(.18 if REVISION.search(d.text) else .06) if current else 0
            value=scores.get(i,0)/maximum + .45*gain - .32*overlap + recency - .16*per_turn[d.turn]
            tie=(value,d.turn,-i)
            if best is None or tie>best_value:best=i;best_value=tie
        if best is None:break
        add(best)
    return selected


def snippet(text,weights,limit=600):
    """A contiguous source window centered on informative matches, case-insensitive."""
    if len(text)<=limit:return text
    lower=text.lower()
    terms=heapq.nlargest(64,weights,key=lambda t:(weights[t],len(t),t))
    positions={term:lower.find(term.lower()) for term in terms}
    positions={term:pos for term,pos in positions.items() if pos>=0}
    starts={0,len(text)-limit}
    starts.update(max(0,min(len(text)-limit,pos-100)) for pos in positions.values())
    def score(start):
        window=lower[start:start+limit]
        return sum(weights[t] for t in positions if t.lower() in window),-start
    start=max(starts,key=score)
    return ('…' if start else '')+text[start:start+limit]+('…' if start+limit<len(text) else '')
