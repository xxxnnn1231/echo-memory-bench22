"""Chinese word and entity retrieval with a general-purpose frequency dictionary."""
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import heapq
import math
from pathlib import Path
import re
import unicodedata


_CHUNKS = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*|[\u3400-\u9fff]+')
_NAME = re.compile(r'《([^》\n]{2,32})》|(?:老|阿)([\u3400-\u9fff])(?=[，、的和又他她要今发去来那在上给也有是跟把]|$)')
_GENERIC = set('事情 东西 觉得 最近 今天 明天 现在 之前 以前 上次 那个 这个 我们 你们 这边 那边 对方 一个 '
               '知道 感觉 时候 怎么 什么 还是 应该 可以 可能 想起 记得 想想 想问 好像 一下 到底 这样 这么 那么 '
               '消息 帮忙 帮我 聊天 直接 先说 回头 刚才 差不多 刚刚 发条 随便 不知道 有点 记不清 有没有 是不是'.split())
_DECORATION = re.compile(r'\[(?:(?i:doge|lol)|微笑|捂脸|笑哭|大笑|偷笑|害羞|呲牙|流泪|大哭|尴尬|苦笑|叹气|可怜|摊手|点赞|比心|抱拳|爱心|疑问|允悲)\]'
                         r'|(?<![A-Za-z0-9_])(?:T_T|Q_Q|TAT|QAQ)(?![A-Za-z0-9_])')
_LITERAL_MARKER = re.compile(r'表情|颜文字|符号|代码|代号|型号|序列号|字符|变量|原样|怎么打|怎么拼|什么意思')


@lru_cache(maxsize=1)
def dictionary():
    entries={}
    total=0
    with gzip.open(Path(__file__).with_name('word_data')/'dictionary.txt.gz','rt',encoding='utf8') as stream:
        for row in stream:
            word, count, pos=row.rstrip().rsplit(' ',2)
            n=int(count)
            if n>0:
                entries[word]=(math.log(n),pos)
                total+=n
    return entries, math.log(total)


def without_decorations(text):
    """Remove conventional chat reactions; callers decide if the literal symbol matters."""
    return _DECORATION.sub(' ',text)

def _term_inputs(text):
    normalized=unicodedata.normalize('NFKC',text)
    if ('[' in normalized or 'T' in normalized or 'Q' in normalized) and not _LITERAL_MARKER.search(normalized):
        normalized=without_decorations(normalized)
    return normalized, tuple(m[1] or m[0] for m in _NAME.finditer(text))


def _term_map(normalized, names):
    lex, norm=dictionary()
    words={}
    for chunk in _CHUNKS.finditer(normalized):
        run=chunk[0]
        if run[0].isascii():
            if len(run)>1 or run.isdigit():
                words[run.lower()]=1.25
            continue
        length=len(run)
        best=[(0.,0,'x')]*(length+1)
        for i in range(length-1,-1,-1):
            top=(-norm+best[i+1][0],i+1,'x')
            for j in range(i+1,min(i+8,length)+1):
                entry=lex.get(run[i:j])
                if entry is not None:
                    candidate=entry[0]-norm+best[j][0]
                    if candidate>top[0]:
                        top=(candidate,j,entry[1])
            best[i]=top
        i=0
        while i<length:
            _,j,pos=best[i]
            word=run[i:j]
            if word not in _GENERIC and (pos[:1] in 'navtizjl' or len(word)>=3 and pos[:1] not in 'rcud'):
                factor=1.65 if pos.startswith(('nr','ns','nt','nz')) else 1.12 if pos.startswith('n') else .82
                words[word]=factor if len(word)>1 else factor*.35
            i=j
    for name in names:
        words[name]=2.
    return words


def terms(text):
    return _term_map(*_term_inputs(text))


def index_word_views(text, canonical):
    """Index canonical spelling; keep alternate source keys only when they actually differ."""
    lookup = _term_inputs(canonical)
    words = _term_map(*lookup)
    if text != canonical:
        original = _term_inputs(text)
        if original != lookup:
            source = frozenset('w'+w for w in _term_map(*original) if len(w)>1)
            if source != {'w'+w for w in words if len(w)>1}:
                return words, source
    return words, None


class WordIndex:
    def __init__(self):
        self.postings=defaultdict(lambda:array('I'))
        self.by_doc=[]

    def add(self, text):
        words=tuple(terms(text))
        number=len(self.by_doc)
        self.by_doc.append(words)
        for word in words:
            self.postings[word].append(number)

    def truncate(self, size):
        changed={word for row in self.by_doc[size:] for word in row}
        for word in changed:
            ids=self.postings[word]
            del ids[bisect_left(ids,size):]
            if not ids:
                del self.postings[word]
        del self.by_doc[size:]

    def rank(self, question, docs, allowed, cutoff, visible_count):
        end=bisect_right(docs,cutoff,key=lambda row:row[0])
        if not end:
            return []
        scores=defaultdict(float)
        for word, factor in terms(question).items():
            ids=self.postings.get(word)
            if not ids:
                continue
            visible=[i for i in ids[:bisect_left(ids,end)] if docs[i][0] in allowed]
            if not visible:
                continue
            idf=math.log1p((visible_count-len(visible)+.5)/(len(visible)+.5))
            for i in visible:
                scores[i]+=idf*factor
        for i,score in scores.items():
            n,role,a,b,_,fact=docs[i]
            size=len(self.by_doc[i])
            scores[i]=score*(1.08 if fact else 1)*(1 if role=='user' else .79)/(1+.19*math.log1p(size/12))
        top=heapq.nlargest(80,scores,key=scores.get)
        return [(docs[i][:4],scores[i]) for i in top]
