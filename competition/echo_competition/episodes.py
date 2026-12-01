"""Rank original conversation passages, then expand short replies in their own episode."""
from __future__ import annotations

import heapq
import math
import re
import unicodedata
from array import array
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime
from .word_search import WordIndex


_WORDS = re.compile(r"[\u3400-\u9fff]+|[a-z]+|[0-9]+")
_FILLER = re.compile(r"【用户】|见信如晤|展信佳|见字如面|见字如晤|长话短说|\[[^\]\n]{1,14}\]")
_STOP = set("这个 那个 这样 那样 什么 怎么 不是 就是 一个 一下 还是 真的 今天 这会 那会 之前 最近 好像 有没有 时候 说说 感觉 我就 你就 我说 你说 的是 但是 而且 还有 其实 然后 话说 对了 想起 记得 现在 知道 看看 觉得 有点 好了 不过 事情 好的 那么 这一 我的 你的 怎么办 回头 这事".split())
_FACT = re.compile(r"改成|改到|取消|原来|更正|终于|已经|约了|说好|答应|提醒|定在|只能|不能|不吃|不碰|放在|放回|忘了|叫作|叫做|名字|生日|一共|上次|记错|还没|最爱|最喜欢|[\d一二两三四五六七八九十]+(?:块|号|月|日|点|斤|次|条|岁|楼|张)")
_SUBJECT = re.compile(r'(?:老|小|阿)[\u3400-\u9fff](?=[，、的和又他她要今发去来那在上给也有是跟把]|$)|《[^》]{2,24}》|“[^”]{2,16}”')
_NOT_NAMES = {'小心', '小时', '小事', '老是', '小的', '老了'}
_HISTORICAL = re.compile(r'最初|最早|当初|先前|原来|原本|起初|从前|以前')
_SHIFT = re.compile(r"^(?:对了|换个话题|话说回来|说回正经|另外|再说个事|顺便说)")
_REFER = re.compile(r"^(?:嗯|对|是|那|她|他|它|没|还|已经|就|这个|我选|给|都|已经|改成|放在|记得|说好|上次)")
_DATE = re.compile(r"(?:\d{1,4}[-月./年]\d{1,2}(?:[-月./]\d{1,2})?|[一二三四五六七八九十两\d]{1,3}[号日])")
_FAMILIES = (
    ("出生", "生日", "生辰", "阳历", "阴历", "农历", "公历"),
    ("欠款", "欠钱", "还钱", "还清", "还款", "转账"),
    ("存放", "收在", "收到哪", "放在", "搁在", "放哪", "放回", "收哪"),
    ("忌口", "过敏", "不吃", "不碰", "不能吃", "口味", "菜谱"),
    ("称过", "体重", "多重", "太胖", "多沉", "胖了", "斤重"),
    ("几点", "时间", "开场", "开始", "钟点"),
    ("费用", "花了", "多少钱", "价格", "单价", "一共"),
    ("改到", "改期", "改成", "延期", "推迟", "记错", "更正"),
)


def _terms(text):
    clean = _FILLER.sub(" ", unicodedata.normalize("NFKC", text).lower())
    counts = Counter()
    for word in _WORDS.findall(clean):
        if not "\u3400" <= word[0] <= "\u9fff":
            counts[word] += 1
            continue
        for width in (2, 3):
            counts.update(word[i:i+width] for i in range(len(word)-width+1))
    for i, family in enumerate(_FAMILIES):
        if any(term in clean for term in family):
            counts["~" + str(i)] += 1
    return counts


def _passages(text):
    if not text.strip():
        return
    if len(text) <= 180:
        yield 0, len(text)
        return
    for paragraph in re.finditer(r"[^\n]+", text):
        start, end = paragraph.span()
        while end-start > 230:
            stops = list(re.finditer(r"[。！？；]", text[start+65:start+225]))
            cut = start+65+stops[-1].end() if stops else start+200
            yield start, cut
            start = cut
        if start < end:
            yield start, end


def related_terms(text):
    return {k for k in _terms(text) if len(k)>=3 and k not in _STOP
            and not k.startswith('~') and not re.search(r'[年月号日周]|这个|那个|时候|今天|明天',k)}


_CONTINUATION=re.compile(r'^(?:嗯[，, ]?|对[，, ]?|是的|没错|她|他|它|就是|原来|结果|后来|最后|反正|已经|还没|我当时|我说的|一共|总共|其实|差不多|[零一二两三四五六七八九十百\d]+(?:块|元|斤|点|号|月|张|件|次|页))')
_CONCRETE_DETAIL=re.compile(r'实际|原本|原定|最后|原因|说错|不是|换成|改成|改到|忘带|扫码|转账|现金|付了|下回|改口|还差|结清|说的是|亲口|说好了?|提醒|一定|[零一二两三四五六七八九十百\d]+(?:块|元|斤|点|号|月|张|件|次|页|成|折|个|层|楼|公里)')


def conversation_neighbors(question,seeds,history,index,allowed,cutoff):
    """Select bounded original replies that complete a grounded exchange."""
    query=set(_terms(question))-_STOP
    occupied={(n,r) for n,r,_,_ in seeds}
    scores={}
    for rank,(n,role,start,end) in enumerate(seeds[:4]):
        source=history[n-1][role][start:end]
        if len(source.strip())<7 or not index.times.get(n):
            continue
        terms=set(_terms(source))-_STOP
        for m in (n,n+1,n-1,n+2,n-2):
            if m not in allowed or not 1<=m<=cutoff or (m,'user') in occupied or not index.times.get(m):
                continue
            gap=abs(index.times[m]-index.times[n])
            if gap>3600:
                continue
            body=history[m-1]['user']
            for a,b in _passages(body):
                text=body[a:b].strip()
                if len(text)<3 or len(text)>230 or re.match(r'^(?:换个话题|另外|说个别的|说回正经|不说这个)',text):
                    continue
                bits=set(_terms(text))-_STOP
                overlap={x for x in bits & (query|terms) if not x.startswith('~')}
                shared=min(8,sum(1.45 if len(x)>=3 else .75 for x in overlap))
                follows=bool(_CONTINUATION.search(text))
                fact=bool(_FACT.search(text) or _CONCRETE_DETAIL.search(text))
                distance=abs(n-m)
                same_exchange=m==n and role=='assistant'
                if not (same_exchange or shared>=2.1 or distance==1 and gap<=1200 and follows and fact):
                    continue
                value=(shared+2*fact+1.4*follows+2.4*same_exchange+.75*(distance==1)
                       +.6*(gap<=900)-rank*.30-distance*.30)
                span=(m,'user',a,b)
                scores[span]=max(scores.get(span,0),value)
    result=[]
    for span in sorted(scores,key=lambda s:(-scores[s],s[0],s[2])):
        if (span[0],span[1]) not in occupied and sum(b-a for _,_,a,b in result)+span[3]-span[2]<=620:
            result.append(span)
            occupied.add((span[0],span[1]))
        if len(result)==4:
            break
    return result


class EpisodeIndex:
    def __init__(self):
        self.docs = []
        self.postings = defaultdict(lambda: array("I"))
        self.turn_docs = defaultdict(list)
        self.times = {}
        self.words = WordIndex()

    def add(self, turn):
        n = turn["turn"]
        try:
            self.times[n] = datetime.fromisoformat(turn["time"]).timestamp()
        except (ValueError, OverflowError, OSError):
            self.times[n] = 0
        for role in ("user", "assistant"):
            original = turn[role]
            for start, end in _passages(original):
                text = original[start:end]
                terms = _terms(text)
                if not terms:
                    continue
                doc = len(self.docs)
                self.words.add(text)
                self.docs.append((n,role,start,end,len(terms), bool(_FACT.search(text))))
                self.turn_docs[n].append(doc)
                for term in terms:
                    if term not in _STOP:
                        self.postings[term].append(doc)

    def rewind(self, turn):
        if not self.docs or self.docs[-1][0] <= turn:
            return
        limit = bisect_right(self.docs, turn, key=lambda doc: doc[0])
        changed = set()
        # Only postings belonging to the removed suffix require attention.
        for key, items in self.postings.items():
            if items and items[-1] >= limit:
                del items[bisect_right(items, limit-1):]
                if not items:
                    changed.add(key)
        for key in changed:
            del self.postings[key]
        for n, *_ in self.docs[limit:]:
            self.turn_docs.pop(n, None)
            self.times.pop(n, None)
        del self.docs[limit:]
        self.words.truncate(limit)

    def ranked_words(self, question, allowed, cutoff):
        total=sum(len(self.turn_docs.get(n,())) for n in allowed if n<=cutoff)
        return self.words.rank(question,self.docs,allowed,cutoff,total)

    def ranked(self, question, allowed, cutoff):
        end = bisect_right(self.docs, cutoff, key=lambda doc: doc[0])
        if not end:
            return []
        visible_count = sum(len(self.turn_docs.get(n,())) for n in allowed if n<=cutoff)
        scores = defaultdict(float)
        for term in _terms(question):
            ids = self.postings.get(term)
            if not ids or term in _STOP:
                continue
            prefix = bisect_right(ids, end-1)
            visible = [i for i in ids[:prefix] if self.docs[i][0] in allowed]
            size = len(visible)
            if not size:
                continue
            weight = math.log1p((visible_count-size+.5)/(size+.5))
            weight *= .42 if term.startswith("~") else 1.18 if len(term)>2 else 1
            if weight < min(1.45, .10 + math.log1p(visible_count)/6):
                continue
            for i in visible:
                scores[i] += weight
        if not scores:
            return []
        for i, score in scores.items():
            n, role, _, _, length, fact = self.docs[i]
            pivot = 1 + .22 * math.log1p(length/55)
            scores[i] = score/pivot * (1 if role=="user" else .79) * (1.13 if fact else 1)
        # Two speakers independently mentioning the same issue strengthen the episode.
        top = heapq.nlargest(90, scores, key=scores.get)
        for i in top:
            n,role,*_ = self.docs[i]
            partner = max((scores.get(j,0) for j in self.turn_docs[n] if self.docs[j][1]!=role),default=0)
            scores[i] += min(scores[i], partner)*.15
        return [(self.docs[i][:4], scores[i]) for i in heapq.nlargest(70,scores,key=scores.get)]

    def focused(self, question, history, allowed, cutoff):
        """Rank the actual message independently of the recent conversation."""
        terms = {m[0].strip('《》“”') for m in _SUBJECT.finditer(question)} - _NOT_NAMES
        historic = bool(_HISTORICAL.search(question))
        now = self.times.get(cutoff, 0)
        def priority(item):
            (n, role, a, b), relevance = item
            text = history[n-1][role][a:b]
            days = max(0, now-self.times.get(n, now))/86400
            freshness = 1 if historic else .76 + .36 / (1 + days/12)
            owner = 1 if role == 'user' else .77
            detail = 1.09 if _FACT.search(text) else 1
            subject = 1.45 if any(term in text for term in terms) else 1
            return relevance * freshness * owner * detail * subject

        rows = sorted(self.ranked(question, allowed, cutoff), key=priority, reverse=True)
        seen = set()
        result = []
        for span, _ in rows:
            if span[0] not in seen:
                result.append(span)
                seen.add(span[0])
                if len(result) == 16:
                    break
        return result

    def retrieve(self, question, history, allowed, cutoff, *, limit=12, chars=2100):
        ranks = self.ranked(question, allowed, cutoff)
        if not ranks:
            return []
        rows, seen, per_turn = [], set(), Counter()
        budget = chars

        def add(row):
            nonlocal budget
            n,role,start,end = row
            if (row in seen or per_turn[n] >= 3 or len(rows)>=limit
                    or end-start > budget or not 1<=n<=cutoff or n not in allowed):
                return
            quote = history[n-1][role][start:end].strip()
            if len(quote)<3 or quote in seen:
                return
            rows.append(row)
            per_turn[n]+=1
            seen.update((row,quote))
            budget -= end-start

        # Reserve room for distinct episodes before expanding their immediate replies.
        seeds = []
        for row, score in ranks:
            if score < max(min(2.8, .45*math.log1p(len(allowed))), ranks[0][1]*.23):
                break
            if per_turn[row[0]] >= 1:
                continue
            add(row)
            seeds.append(row)
            if len(seeds)>=max(2,limit*2//3):
                break
        for n,role,start,end in seeds[:4]:
            turn = history[n-1]
            if role=="assistant" and len(turn["user"])<=180:
                add((n,"user",0,len(turn["user"])))
            for other in (n+1,n-1):
                if other not in allowed or not 1<=other<=cutoff or not history[other-1]:
                    continue
                if abs(self.times.get(other,0)-self.times.get(n,0))>1200:
                    continue
                reply = history[other-1]["user"]
                if (3<=len(reply)<=100 and not _SHIFT.search(reply)
                        and (len(reply)<=25 or _REFER.search(reply) or _FACT.search(reply))):
                    add((other,"user",0,len(reply)))
        for row,score in ranks:
            if score<max(3,ranks[0][1]*.32) or len(rows)>=limit:
                break
            add(row)
        return rows
