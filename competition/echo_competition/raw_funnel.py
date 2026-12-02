"""Retrieve original speaker-labelled passages before selecting or shortening evidence."""
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from math import log1p
import hashlib
import re
import unicodedata

from .word_search import index_word_views, terms


_CUT = re.compile(r'[。！？!?；;\n]')
_WORDS = re.compile(r'[a-z0-9]+(?:[._-][a-z0-9]+)*|[\u3400-\u9fff]+')
_HISTORIC = re.compile(r'第一次|最早|起初|原先|当初|最初|以前|原本|那年|先后')
_REPLY_FACT=re.compile(r'我(?:答应|约好|会|承诺|负责|喜欢|不喜欢|不能吃|决定|的名字)|我们(?:说好|约好)|'
                       r'改[成为到]|已(?:经|确认)|[A-Za-z]{2,}[-_]?\d+|《[^》]+》')


def dense_document_text(role,text,user):
    """Keep the user's full voice and attributable reply facts in the dense channel."""
    if role=='user':
        return text
    if _REPLY_FACT.search(text) and (len(text)<=95 or re.search(r'[？?]|什么|哪|多少|谁',user)):
        return text
    return None


def raw_spans(text, target=200, limit=288):
    """Bound passages without discarding a suffix or changing Unicode offsets."""
    a = 0
    while a < len(text):
        b = min(len(text), a + limit)
        if b < len(text):
            breaks = [m.end() for m in _CUT.finditer(text, a, b) if m.end() >= a + target//2]
            if breaks:
                b = min(breaks, key=lambda p: abs(p-a-target))
        if text[a:b].strip():
            yield a, b
        a = b


def _features(text):
    text = unicodedata.normalize('NFKC', text).lower()
    return _indexed_fields(text, terms(text))


def _indexed_fields(text, words):
    fields = {'w'+k: 1.35 * min(1.7, v) for k,v in words.items() if len(k)>1}
    grams = Counter()
    for m in _WORDS.finditer(text):
        word = m[0]
        if word[0].isascii():
            fields['t'+word] = 1.65
        elif len(word) == 1:
            grams['u'+word] += 1
        else:
            grams.update('b'+word[i:i+2] for i in range(len(word)-1))
    for k,freq in grams.items():
        fields[k] = (.73 if k.startswith('b') else .24) * (1+min(.32,.13*(freq-1)))
    return fields


class RawArchive:
    """A rewindable parallel index of exact, non-overlapping original spans."""
    def __init__(self, embed=None, *, dense_key=None):
        self.embed = embed
        self.dense_key = dense_key
        self.spans = []
        self.turns = []
        self.lengths = []
        self.features = []
        self._surface_words = {}
        self.postings = defaultdict(lambda: array('I'))
        self.vectors = None
        self._stored_positions = array('I')
        self.has_vector = bytearray()

    def _store(self, start, size, positions, rows):
        import numpy as np
        v = np.asarray(rows, dtype=np.float32)
        if (v.ndim != 2 or v.shape[0] != len(positions) or not v.shape[1] or not np.all(np.isfinite(v))
                or self.vectors is not None and v.shape[1] != self.vectors.shape[1]):
            raise ValueError('invalid raw passage embedding')
        first = len(self._stored_positions)
        last = first + len(positions)
        if not positions or positions[0] < 0 or positions[-1] >= size or (
                first and self._stored_positions[-1] >= positions[0]) or any(
                a >= b for a,b in zip(positions,positions[1:])):
            raise ValueError('unordered original-passage positions')
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise ValueError('invalid raw passage embedding norm')
        if self.vectors is None or last > len(self.vectors):
            capacity = max(64, last, 2*first)
            matrix = np.zeros((capacity, v.shape[1]), dtype=np.float32)
            if first:
                matrix[:first] = self.vectors[:first]
            self.vectors = matrix
        self.vectors[first:last] = v / norms
        self._stored_positions.extend(positions)

    def add(self, turn, user, assistant):
        items = [(role,a,b,text[a:b]) for role,text in (('user',user),('assistant',assistant))
                 for a,b in raw_spans(text)]
        if self.turns and turn <= self.turns[-1]:
            raise ValueError('raw turns must be appended in order')
        start = len(self.spans)
        active=bytearray(len(items))
        if self.embed:
            keys=[]
            positions=[]
            for i,(role,a,b,text) in enumerate(items):
                key=self.dense_key(role,text,user) if self.dense_key else text
                if key:
                    keys.append(key)
                    positions.append(start+i)
                    active[i]=1
            self._write_vectors(start,start+len(items),positions,keys)
        self.has_vector.extend(active)
        for role,a,b,quote in items:
            pos = len(self.spans)
            canonical = unicodedata.normalize('NFKC', quote).lower()
            words, alternate = index_word_views(quote, canonical)
            fields = tuple(_indexed_fields(canonical, words))
            if alternate is not None:
                self._surface_words[pos] = alternate
            self.features.append(fields)
            self.spans.append((turn,role,a,b))
            self.turns.append(turn)
            self.lengths.append(len(fields))
            for term in fields:
                self.postings[term].append(pos)

    def source_word_features(self, position):
        """The 'w' keys reflect the original speaker's spelling at this index position."""
        return self._surface_words.get(position, self.features[position])

    def _write_vectors(self,start,size,positions,keys):
        rows = []
        for i in range(0,len(keys),24):
            texts = keys[i:i+24]
            vectors = self.embed(texts,'ingest')
            if len(vectors) != len(texts):
                raise ValueError('incomplete raw passage embeddings')
            rows.extend(vectors)
        if rows:
            self._store(start,size,positions,rows)

    def _similarities(self,dense_ids,end,query):
        import numpy as np
        positions=np.frombuffer(self._stored_positions,dtype=np.uint32)
        slots=np.searchsorted(positions,dense_ids)
        if len(slots) and (slots[-1]>=len(positions) or not np.array_equal(positions[slots],dense_ids)):
            raise ValueError('unmaterialized original passage')
        # Slice long permitted runs directly. For fragmented permissions, gather
        # just the requested rows in bounded blocks, never a surrounding prefix.
        cuts=np.flatnonzero(np.diff(slots)!=1)+1
        scores=np.empty(len(slots),dtype=np.float32)
        if len(cuts)<=16:
            a=0
            for b in (*cuts,len(slots)):
                if b>a:
                    block=self.vectors[slots[a]:slots[b-1]+1]
                    np.einsum('ij,j->i',block,query,out=scores[a:b],optimize=False)
                a=b
        else:
            for a in range(0,len(slots),128):
                b=min(a+128,len(slots))
                np.einsum('ij,j->i',self.vectors[slots[a:b]],query,out=scores[a:b],optimize=False)
        return scores

    def _trim_vectors(self,count):
        previous=len(self._stored_positions)
        if count<previous:
            self.vectors[count:previous]=0
            del self._stored_positions[count:]

    def rewind(self, cutoff):
        keep = bisect_right(self.turns, cutoff)
        changed = {term for fields in self.features[keep:] for term in fields}
        for term in changed:
            hits = self.postings[term]
            del hits[bisect_right(hits,keep-1):]
            if not hits:
                del self.postings[term]
        for values in (self.spans, self.turns, self.lengths, self.features):
            del values[keep:]
        for i in tuple(self._surface_words):
            if i >= keep:
                del self._surface_words[i]
        del self.has_vector[keep:]
        self._trim_vectors(bisect_right(self._stored_positions,keep-1))

    def digest(self):
        order = hashlib.sha256(str(self.spans).encode())
        order.update(self.has_vector)
        if self._stored_positions:
            order.update(self.vectors[:len(self._stored_positions)].tobytes())
        return order.hexdigest()

    def search(self, query, cutoff, allowed, permits, limit=80, *, query_vector=None):
        return self._rank(query,cutoff,allowed,permits,limit,query_vector,False)

    def search_views(self, query, cutoff, allowed, permits, limit=80, *, query_vector=None):
        """Expose the lexical rank from the same scan and one metered query embedding."""
        return self._rank(query,cutoff,allowed,permits,limit,query_vector,True)

    def search_episodes(self,query,now,history,cutoff,allowed,permits,limit=32,*,query_vector=None):
        """Include nearby explanations and updates from visible, time-local exchanges."""
        return self._rank(query,cutoff,allowed,permits,limit,query_vector,False,episode=(now,history))

    def search_threads(self,query,now,history,cutoff,allowed,permits,limit=32,*,query_vector=None,conversation_windows=False):
        """Prefer turns supported by an adjacent speaker or related original account."""
        return self._rank(query,cutoff,allowed,permits,limit,query_vector,False,
                          episode=(now,history),corroboration=True,conversation_windows=conversation_windows)

    def _rank(self, query, cutoff, allowed, permits, limit, query_vector, separate, *, episode=None,corroboration=False,conversation_windows=False):
        import numpy as np
        end = bisect_right(self.turns, cutoff)
        if not end or limit<=0 or not query.strip():
            return ([],[]) if separate else []
        valid = np.fromiter((s[0] in allowed and permits(*s) for s in self.spans[:end]), bool, count=end)
        ids = np.flatnonzero(valid)
        if not len(ids):
            return ([],[]) if separate else []
        lengths = np.asarray(self.lengths[:end], dtype=np.float32)
        scores = np.zeros(end, dtype=np.float32)
        mean = max(1., float(lengths[ids].mean()))
        query_fields=_features(query)
        for k,weight in query_fields.items():
            hits = self.postings.get(k)
            if not hits:
                continue
            stop = bisect_right(hits,end-1)
            positions = np.frombuffer(hits,dtype=np.uint32,count=stop)
            positions = positions[valid[positions]]
            if len(positions):
                idf = log1p((len(ids)-len(positions)+.5)/(len(positions)+.5))
                scores[positions] += weight*idf/(.83+.17*lengths[positions]/mean)
        has_words = ids[scores[ids]>0]
        depth = max(160,limit*2) if episode is not None else limit*2
        sparse_order = has_words[np.argsort(-scores[has_words],kind='stable')]
        sparse = sparse_order[:depth]
        views = [(1., sparse)]
        dense_order = dense_positions = similarities = None
        if self.embed:
            embedded=np.frombuffer(self.has_vector,dtype=np.uint8,count=end)
            dense_ids=ids[embedded[ids]!=0]
            if len(dense_ids):
                q = np.asarray(query_vector if query_vector is not None else self.embed([query], 'retrieve')[0], dtype=np.float32)
                # The slice never extends past the cutoff, even when the array has spare capacity.
                similarities=self._similarities(dense_ids,end,q)
                dense_order=dense_ids[np.argsort(-similarities,kind='stable')]
                dense_positions=dense_ids
                views.append((1.,dense_order[:depth]))
        rank = Counter()
        for weight, ranking in views:
            for i,idx in enumerate(ranking):
                rank[int(idx)] += weight/(19+i)
        newest = self.turns[int(ids[-1])]
        historic = bool(_HISTORIC.search(query))
        def boost(idx):
            turn, role, _, _ = self.spans[idx]
            recency = 1. if historic else 1. + .16/(1+(newest-turn)/90.)
            return recency * (1. if role=='user' else .79)
        for idx in rank:
            rank[idx] *= boost(idx)
        if episode is not None:
            from .local_episodes import order_spans
            ordered=order_spans(self,query,*episode,valid,scores,sparse_order,dense_positions,
                                similarities,dense_order,rank,max(96,limit) if corroboration else limit)
            if corroboration:
                from .source_clusters import corroborate
                if conversation_windows:
                    from .conversation_windows import rank_exchanges
                    threads=corroborate(self,query_fields,episode[1],valid,ordered,45)
                    return rank_exchanges(self,query_fields,*episode,valid,dense_positions,similarities,threads,limit)
                return corroborate(self,query_fields,episode[1],valid,ordered,limit)
            return ordered
        ranked=[(self.spans[idx], score) for idx,score in rank.most_common(limit)]
        if not separate:
            return ranked
        lexical=Counter({int(idx):1/(19+i)*boost(idx) for i,idx in enumerate(sparse)})
        return ranked, [(self.spans[idx],score) for idx,score in lexical.most_common(limit)]


def compact_selection(groups, verified, primary, intent):
    """Balance independent high-ranking originals with the reader's literal witnesses."""
    direct=[]
    for seed in primary[:8]:
        match=next((i for i,group in enumerate(groups) if _overlaps(group[0],seed)),None)
        if match is not None and match not in direct:
            direct.append(match)
    verified=list(verified or ())
    if intent in ('recall','need'):
        # A reader's preference for a similar anecdote must not discard all of
        # the independent retrieval channels or the update following a promise.
        order=[*direct[:1],*verified[:2],*range(min(3,len(groups))),*direct[1:4],
               *verified[2:],*range(min(7,len(groups)))]
    elif intent=='situational':
        order=verified[:2]
    elif verified:
        order=[*verified[:2],*direct[:2],*range(min(2,len(groups))),*verified[2:4]]
    else:
        order=[]
    return list(dict.fromkeys(order))[:10]


def situational_hint(text):
    """An unresolved practical situation can invite help without a question mark."""
    recurrence=re.search(r'又|还是|依旧|一直|再一次|这次|这回',text)
    obstacle=re.search(r'不[能行够会回]|没[有能带]|找不到|忘|担心|耽误|坏|不住|弄错|为难|多收|来催',text)
    decision=re.search(r'(?:想|准备|打算).{0,5}(?:推荐|转交|替换|请.{0,4}帮忙)|在犹豫|拿不定|不知该',text)
    return bool(recurrence and obstacle or decision)


def recent_window(history, cutoff, allowed, now):
    try:
        last=datetime.fromisoformat(str(now))
    except ValueError:
        return set()
    near=set()
    for n in range(cutoff,0,-1):
        if n not in allowed:
            continue
        try:
            hours=(last-datetime.fromisoformat(str(history[n-1]['time']))).total_seconds()/3600
        except (TypeError,ValueError):
            continue
        if 0<=hours<=36:
            near.add(n)
        if len(near)>=160:
            break
    return near


_CONTINUES = re.compile(r'^(?:是[的啊]|对[了的啊，,]|[他她它这那]|还[说要是]|结果|原来|后来|本来|我(?:说|问|回)|[\u3400-\u9fff]{1,4}说|嗯[，,])')
_DETAIL = re.compile(r'说|约|改|换|还给|取消|确认|本来|其实|收到了|决定|[0-9]|[一二两三四五六七八九十]+[岁元斤日点分个份]')
_QUERIES = re.compile(r'[?？]|哪|几|多少|为什么|怎么|什么')


def _raw(history, span):
    n,role,a,b=span
    return history[n-1][role][a:b]


def _overlaps(one, two):
    return (one[:2]==two[:2] and min(one[3],two[3])-max(one[2],two[2])
            > .60*min(one[3]-one[2],two[3]-two[2]))


def _matching(query, quote):
    return {w for w in terms(quote) if len(w)>1 and w in query}


def _companions(span, question, history, allowed, cutoff, permits):
    """Return attributable context for a standalone quote, observed by this cutoff."""
    n,role,a,b = span
    row=history[n-1]
    main=row[role][a:b]
    options=[]
    try:
        at=datetime.fromisoformat(str(row['time']))
    except (TypeError,ValueError):
        return []
    compare=question+' '+main
    for turn in (n,n-1,n+1):
        if turn not in allowed or not 1<=turn<=cutoff:
            continue
        other=history[turn-1]
        if not other:
            continue
        try:
            minutes=abs((datetime.fromisoformat(str(other['time']))-at).total_seconds())/60
        except (TypeError,ValueError):
            continue
        if minutes>28:
            continue
        # Adjacent turns provide conversational context. A partner's guess remains
        # explicitly labelled. Same-turn user context identifies what a reply refers to.
        voices = (('user',) if role=='assistant' else ('assistant',)) if turn==n else ('user',)
        for voice in voices:
            for x,y in raw_spans(other[voice]):
                s=(turn,voice,x,y)
                if not permits(*s):
                    continue
                text=other[voice][x:y]
                if len(text.strip())<4 or text.strip()==main.strip():
                    continue
                shared=_matching(compare,text)
                score=sum(min(4,len(w)) for w in shared)
                if turn==n:
                    if role=='assistant':
                        score+=4
                    elif _QUERIES.search(main):
                        score+=2
                    elif not shared or not _DETAIL.search(text):
                        continue
                    else:
                        score-=3
                elif not shared:
                    # A nearby "then she said ..." is a legitimate continuation.
                    # Punctuation, proximity, or a mention of the same date alone is insufficient.
                    continuation = _CONTINUES.search(text if turn>n else main)
                    if minutes>12 or not continuation:
                        continue
                    score+=1
                if _DETAIL.search(text):score+=1
                if voice=='user':score+=1
                if score>0:
                    options.append((score,-minutes,s))
    options.sort(key=lambda v:(-v[0],-v[1],v[2]))
    return [s for _,_,s in options[:1]]


def _literal_preview(text, query_terms, width):
    if len(text)<=width:
        return text
    lowered=text.lower()
    starts={0,len(text)-width}
    for word in query_terms:
        at=lowered.find(word)
        while at>=0:
            starts.add(min(len(text)-width,max(0,at-width//3)))
            at=lowered.find(word,at+len(word))
    for match in _CUT.finditer(text):
        starts.add(min(match.end(),len(text)-width))
    def value(start):
        segment=lowered[start:start+width]
        matches=[(word,weight,segment.find(word)) for word,weight in query_terms.items() if word in segment]
        overlap=sum(weight for _,weight,_ in matches)
        margin=sum(weight*min(18,at,width-at-len(word)) for word,weight,at in matches)
        return overlap, margin, bool(_DETAIL.search(segment)), -start
    best=max(starts,key=value)
    return text[best:best+width]


def candidate_groups(question, history, views, allowed, cutoff, permits, *, frames=None, budget=4100, limit=42):
    """Fuse source positions only. Every label is built from visible original text."""
    rank=Counter()
    for weight,view in views:
        seen=set()
        for i,span in enumerate(view):
            n,r,a,b=span
            if (span in seen or n not in allowed or not 1<=n<=cutoff or r not in ('user','assistant')
                    or not (0<=a<b<=len(history[n-1][r])) or not permits(*span)):
                continue
            rank[span]+=weight/(9+i)
            seen.add(span)
    groups, labels, covered = [],[],[]
    used=0
    query_terms={word.lower():weight*min(4,len(word)) for word,weight in terms(question).items() if len(word)>1}
    for span in dict.fromkeys([*list(frames or ())[:2],*(s for s,_ in rank.most_common())]):
        if span not in rank:
            continue
        if any(_overlaps(span,other) for other in covered):
            continue
        group=[span]
        parents=(frames or {}).get(span,())
        if parents:
            if not all(s[0] in allowed and 1<=s[0]<=cutoff and permits(*s) for s in parents):
                continue
            group.extend(parents)
        else:
            group.extend(_companions(span,question,history,allowed,cutoff,permits))
        parts=[]
        complete=[]
        for s in group:
            n,r,_,_=s
            text=_literal_preview(_raw(history,s),query_terms,90 if s==span else 46)
            label=f'{history[n-1]["time"][:10]} {"本人" if r=="user" else "助手"}：{text}'
            if s in parents:
                label='关联上文 '+label
            if used+6+len(label)+sum(len(part)+3 for part in parts)>budget:
                continue
            parts.append(label)
            complete.append(s)
        if not complete or complete[0]!=span:
            continue
        label=' / '.join(parts)
        groups.append(complete)
        labels.append(label)
        covered.extend(complete)
        used+=len(label)+6
        if len(groups)>=limit or used+28>=budget:
            break
    return groups,labels


def _witness_offsets(text, witness):
    if not witness:
        return None
    at=text.find(witness)
    if at>=0:
        return at,at+len(witness)
    positions=[i for i,ch in enumerate(text) if not ch.isspace()]
    match=''.join(text[i] for i in positions).find(witness)
    if match<0:
        return None
    return positions[match],positions[match+len(witness)-1]+1


_SUBJECT_BREAK=re.compile(r'\n+|(?<=[。！？!?；;])(?=(?:换个话题|岔开一句|另外一件事|顺便说个别的|至于另外))')
_QUALIFIER=re.compile(r'因为|所以|原来|倒是|不过|除非|只要|要是|要等|以后才|才能|还没|从而|改成|后来|拖到|只好')
_CONTEXT_STOP=frozenset('没有 已经 还是 当时 现在 之前 后来 这个 那个 自己 一直 觉得 不是 可以 事情 因为 所以'.split())


def context_bounds(text, start, end, width):
    """Keep the witnessed clause with the explanation in its own paragraph."""
    left,right=0,len(text)
    for boundary in _SUBJECT_BREAK.finditer(text):
        if boundary.end()<=start:
            left=boundary.end()
        elif boundary.start()>=end:
            right=boundary.start()
            break
        else:
            return start,end
    if right-left<=width:
        return left,right
    stops=[left,*(m.end() for m in _CUT.finditer(text,left,right)),right]
    i=max(0,bisect_right(stops,start)-1)
    j=bisect_right(stops,end-1)
    if stops[j]-stops[i]>width:
        return start,end
    anchor=text[stops[i]:stops[j]]
    anchor_terms={w for w in terms(anchor) if len(w)>1}-_CONTEXT_STOP
    def relevant(part,continuation):
        return bool(_QUALIFIER.search(part) or _CONTINUES.match(continuation.lstrip())
                    or anchor_terms.intersection(w for w in terms(part) if len(w)>1))
    while i>0 or j+1<len(stops):
        sides=[]
        if i and stops[j]-stops[i-1]<=width:
            part=text[stops[i-1]:stops[i]]
            if part.strip() and relevant(part,text[stops[i]:stops[j]]):
                sides.append((bool(_QUALIFIER.search(part)),True,i-1,j))
        if j+1<len(stops) and stops[j+1]-stops[i]<=width:
            part=text[stops[j]:stops[j+1]]
            if part.strip() and relevant(part,part):
                sides.append((bool(_QUALIFIER.search(part)),False,i,j+1))
        if not sides:
            break
        _,_,i,j=max(sides)
    return stops[i],stops[j]


def restore_context(spans, history, permits, *, width, extra_chars):
    output=[]
    for n,role,a,b in spans:
        original=history[n-1][role]
        x,y=context_bounds(original,a,b,min(width,b-a+extra_chars))
        added=y-x-(b-a)
        if added>0 and added<=extra_chars and permits(n,role,x,y):
            a,b=x,y
            extra_chars-=added
        source=n,role,a,b
        if source not in output:
            output.append(source)
    return output


def _focused_span(history,span,terms_for_question,witness,width):
    text=_raw(history,span)
    match=_witness_offsets(text,witness)
    if not match and len(text)<=width:
        return span
    stops=[0,*(m.end() for m in _CUT.finditer(text))]
    if stops[-1]!=len(text):
        stops.append(len(text))
    if match:
        a,b=match
        x,y=context_bounds(text,a,b,width)
        if (x,y)!=(a,b):
            n,role,start,_=span
            return n,role,start+x,start+y
        left=bisect_right(stops,a)-1
        right=bisect_right(stops,b-1)
    else:
        pieces=list(zip(stops,stops[1:]))
        def score(piece):
            start,end=piece
            words=text[start:end].lower()
            return sum(w for term,w in terms_for_question.items() if term in words),bool(_DETAIL.search(words)),-start
        left=max(range(len(pieces)),key=lambda i:score(pieces[i]))
        right=left+1
    # Keep the premise of a contrast or a pronoun next to the verified reply.
    if left and _CONTINUES.search(text[stops[left]:]) and stops[right]-stops[left-1]<=width:
        left-=1
    # A whole sentence may exceed the target width. Keeping a qualifier or
    # negation is worth the extra characters; the packet still has a hard cap.
    n,role,start,_=span
    return n,role,start+stops[left],start+stops[right]


def select_groups(groups, indices, history, *, limit=14, budget=2200, question='', witnesses=None, excerpt=None):
    """Give each independently selected original a place before adding context."""
    selected=[i for i in dict.fromkeys(indices) if type(i) is int and 0<=i<len(groups)]
    verified=witnesses or {}
    query_terms={s.lower():w*min(4,len(s)) for s,w in terms(question).items() if len(s)>1} if excerpt else {}
    admitted=set()
    spans=[]
    used=0
    for level in range(max((len(groups[i]) for i in selected),default=0)):
        for i in selected:
            group=groups[i]
            if level>=len(group):
                continue
            s=group[level]
            if level and i not in admitted:
                continue
            if excerpt:
                s=_focused_span(history,s,query_terms,verified.get(i),excerpt)
            cost=len(_raw(history,s))+36
            if any(_overlaps(s,other) for other in spans):
                if not level:
                    admitted.add(i)
                continue
            if len(spans)<limit and used+cost<=budget:
                spans.append(s)
                used+=cost
                if not level:
                    admitted.add(i)
    return sorted(spans,key=lambda s:(s[0],s[1]!='user',s[2]))
