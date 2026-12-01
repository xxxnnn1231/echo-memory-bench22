"""Index short answers together with the earlier speech that gives them a subject."""
from bisect import bisect_right
from datetime import datetime
import re

from .episodes import _passages
from .word_search import WordIndex, terms


_QUESTION=re.compile(r'[？?]|哪[种个类天位]|多少|几[个张天份号块]|是谁|给谁|怎么|什么|还是|有没有|要不要|结果呢')
_SWITCH=re.compile(r'^(?:[嗯啊哦][，, ]*)?(?:另外|换个话题|说点别的|先不说|先不聊|对了[，,]|顺便说|另(?:一件|一个))')
_EMPTY=re.compile(r'^(?:嗯+|啊+|好[的嘞]?|对[啊呀]?|是[呀啊的]?|知道[了啦]|行[啦吧]?|记下了)[。！!～~\s]*$')
_GENERIC={'最后','最终','结果','然后','当时','具体','一种','一个','那种','哪种','样子','颜色','金额','时间','位置','还有','什么','之前','现在',
          '多少','多少钱','价钱','价格','费用','型号','哪里','哪个','哪位','放在','什么地方'}
_SLOTS=tuple(re.compile(pattern) for pattern in (
    r'多少钱|花了多少|几块|多少元|什么价格|价钱',
    r'在哪里|在哪[儿里边]|放哪|搁哪|什么地方|哪个位置|哪一?层',
    r'几点|几号|哪[天年]|什么时候|周几|星期几|什么时间',
    r'哪[一]?位|谁(?:来|给|收|借|送|拿|管|的|了)|给谁|是谁|哪个人',
    r'哪[种款]|什么(?:材料|纸|颜色|型号|牌子|款式)|用的是什么|叫什么',
    r'多少(?:个|件|页|册|斤)|几(?:个|件|页|册|斤)|第几',
    r'为什么|什么原因|怎么会|为何',
))


def _slots(text):
    return {i for i,pattern in enumerate(_SLOTS) if pattern.search(text)}


def _subjects(text):
    return {w for w,weight in terms(text).items() if len(w)>=2 and weight>=.8 and w not in _GENERIC}


def _question_span(text):
    candidates=list(re.finditer(r'[^。！？!?\n]+[？?。！!]?',text))
    for m in reversed(candidates):
        if len(text)-m.end()>170:
            break
        if _QUESTION.search(m[0]):
            return max(m.start(),m.end()-160),m.end()
    return None


def parent_spans(span,frames):
    for answer,parents in frames.items():
        if (span[:2]==answer[:2] and min(span[3],answer[3])-max(span[2],answer[2])
                >=.75*min(span[3]-span[2],answer[3]-answer[2])):
            return parents
    return ()


def complete_selected(spans,primary,frames,limit):
    proof=[]
    remaining=580
    for s in primary[:3]:
        if s not in spans:
            continue
        parents=parent_spans(s,frames)
        cost=sum(b-a+20 for n,r,a,b in parents if (n,r,a,b) not in proof)
        if parents and cost<=remaining:
            group=list(dict.fromkeys([*proof,*parents,s]))
            if len(group)<=limit:
                proof=group
                remaining-=cost
    if not proof:
        return spans,False
    final=list(dict.fromkeys([*proof,*(s for s in primary if s in spans),*spans]))[:limit]
    return sorted(final,key=lambda s:(s[0],s[1]!='user',s[2])),True


class FollowupIndex:
    def __init__(self):
        self.words=WordIndex()
        self.docs=[]
        self.entries={}

    def add(self,row,history):
        n=row['turn']
        if n<2 or n>len(history) or not history[n-2]:
            return
        prev=history[n-2]
        try:
            elapsed=(datetime.fromisoformat(row['time'])-datetime.fromisoformat(prev['time'])).total_seconds()
        except (TypeError,ValueError):
            return
        line=row['user']
        if not 0<=elapsed<=5400 or not 2<=len(line.strip())<=260 or _SWITCH.search(line.lstrip()) or _EMPTY.fullmatch(line.strip()):
            return
        question=_question_span(prev['assistant'])
        if not question:
            return
        cut=re.search(r'[\n。！？]\s*(?:另外|换个话题|对了[，,]|顺便说|再说一件)',line)
        b=min(cut.start()+1 if cut else len(line),210)
        if not line[:b].strip() or line[:b].rstrip().endswith(('？','?')):
            return
        qa,qb=question
        ask=prev['assistant'][qa:qb]
        ask_words=_subjects(ask)
        parents=[]
        topic=''
        user=prev['user']
        pieces=list(_passages(user))
        if pieces and not _SWITCH.search(ask.lstrip()):
            ranked=[(len(ask_words&_subjects(user[x:y])),y,x) for x,y in pieces]
            overlap,y,x=max(ranked)
            if overlap or len(pieces)==1:
                y=min(y,x+165)
                topic=user[x:y]
                parents.append((n-1,'user',x,y))
        parents.append((n-1,'assistant',qa,qb))
        anchors=_subjects(topic+' '+ask)
        if not anchors:
            return
        answer=(n,'user',0,b)
        self.words.add(topic+' '+ask+' '+line[:b])
        self.docs.append((*answer,0,True))
        self.entries[n]=(answer,tuple(parents),anchors,_slots(ask))

    def find(self,question,allowed,cutoff,permits):
        asked=_subjects(question)
        if not asked:
            return {}
        slots=_slots(question)
        end=bisect_right(self.docs,cutoff,key=lambda row:row[0])
        visible=set()
        for n,*_ in self.docs[:end]:
            if n not in allowed or n-1 not in allowed:
                continue
            answer,parents,anchors,known_slots=self.entries[n]
            common=asked&anchors
            related=common and (len(common)>=2 or any(len(w)>=3 for w in common) or bool(slots&known_slots))
            if slots and known_slots and slots.isdisjoint(known_slots):
                continue
            if related and permits(*answer) and all(permits(*s) for s in parents):
                visible.add(n)
        if not visible:
            return {}
        hits=self.words.rank(question,self.docs,visible,cutoff,len(visible))
        return {span:self.entries[span[0]][1] for span,_ in hits[:5]}

    def rewind(self,cutoff):
        size=bisect_right(self.docs,cutoff,key=lambda row:row[0])
        self.words.truncate(size)
        for n,*_ in self.docs[size:]:
            del self.entries[n]
        del self.docs[size:]
