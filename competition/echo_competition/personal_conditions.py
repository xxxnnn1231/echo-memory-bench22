"""Recall the speaker's conditional plans when the reported event meets their terms."""
from bisect import bisect_right
from dataclasses import dataclass
import re

from .conversation_focus import _QUOTED
from .daybook import _number
from .word_search import terms


_SENTENCE=re.compile(r'[^。！？!?\n；;]+[。！？!?；;]?')
_RULE=re.compile(r'(?:如果|要是|只要|每当|一旦|下次遇到|下次碰到)'
                 r'(?P<trigger>[^。！？!?\n；;，,]{3,55}?)[，,]?\s*(?:你就|就请你|你要|就|请你|你|到时)?'
                 r'(?:记得)?(?:提醒我|叫我|喊我|帮我记得|别让我)(?P<action>.{2,90})')
_PERSONAL_PLAN=re.compile(r'(?:如果|要是|只要|每当|一旦)(?P<trigger>[^。！？!?\n；;，,]{3,55})'
                          r'[，,]\s*(?:那|到时候)?(?:我|我们|咱们)(?:就打算|就会|就|再|才会)'
                          r'(?P<action>[^，,。！？!?\n；;]{3,90})')
_WITHDRAW=re.compile(r'(?P<topic>[^，,。！？!?\n；;]{3,48}?)(?:那条|这条|那个|这个|的)?'
                     r'(?:提醒|约定)(?:已经|就|先)?(?:取消|作废|撤销|不用了)')
_HEARSAY=re.compile(r'听说|据说|打个比方|举个例子|不是说|没说|并没有说|'
                    r'(?:[他她]|朋友|同事|师傅|老师|同学|家人).{0,4}(?:说|希望|觉得|要求|建议|交代)')
_SPECULATION=re.compile(r'如果|要是|假如|万一|也许|可能会|预计|可能要|听说|据说|假设|明天会|担心会|[？?]')
_REPEAT=r'连续|连着|接连|一连|持续|连第|第'
_BOUND=r'超过|多于|至少|满|达到|不低于|不到|少于|不满|最多|不超过'
_DURATION=re.compile(rf'(?P<prefix>(?:(?:{_REPEAT}|{_BOUND}|已经|了)){{0,4}})'
                     r'(?P<value>[0-9一二两三四五六七八九十]{1,3})(?P<unit>小时|分钟|星期|天|周|次|回)')
_OTHER_OWNER=re.compile(r'(?:他们|她们|邻居|室友|亲戚|同事|朋友|同学|[他她])(?:家里?|屋里|房间里?|的)')
_ACTOR=re.compile(r'(?:[老小阿][\u3400-\u9fff]|[他她]们?|[爸妈姐哥弟妹]{2}|同事|朋友|室友|邻居|师傅|同学)$')
_FILLER=re.compile(r'连续|连着|接连|刚刚开始|开始|又开始|我[的家]|咱们|我们|已经|一直|刚刚|刚才|这次|这回|'
                   r'又在|突然|的话|那个|这个|[我的把了又再正着才就]')
_NEG=re.compile(r'不再|并没|还没|并未|没有|没|未|不')


def _interval(match,reported):
    value=_number(match['value'])
    prefix=match['prefix']
    if '不超过' in prefix or '最多' in prefix:return 0,value
    if any(word in prefix for word in ('少于','不到','不满')):return 0,value-1
    if '超过' in prefix or '多于' in prefix:return value+1,float('inf')
    if not reported or any(word in prefix for word in ('至少','满','达到','不低于')):
        return value,float('inf')
    return value,value


def _meets(rule,clause):
    repeat,unit,low,high=rule
    counts=[m for m in _DURATION.finditer(clause) if m['unit']==unit]
    if len(counts)!=1:return False
    current=counts[0]
    if repeat and (not re.search(_REPEAT,current['prefix']) or '断断续续' in clause or '间断' in clause):
        return False
    observed_low,observed_high=_interval(current,True)
    return low<=observed_low and observed_high<=high


def _core(text):
    return _FILLER.sub('',_DURATION.sub('',text)).strip(' ，,。！？；')


@dataclass(frozen=True)
class _Instruction:
    span: tuple
    core: str
    keywords: frozenset
    minimum: tuple | None
    cancelled: bool
    actor: str


class PersonalConditions:
    def __init__(self):
        self.entries=[]

    def add(self,turn,text):
        if not (_RULE.search(text) or _PERSONAL_PLAN.search(text) or _WITHDRAW.search(text)):return
        quotes=[m.span() for m in _QUOTED.finditer(text)]
        for part in _SENTENCE.finditer(text):
            if ('?' in part[0] or '？' in part[0] or _HEARSAY.search(part[0]) or
                    any(a<part.end() and part.start()<b for a,b in quotes)):continue
            cancelled=_WITHDRAW.search(part[0])
            m=cancelled or _RULE.search(part[0]) or _PERSONAL_PLAN.search(part[0])
            if not m:continue
            trigger=m['topic'] if cancelled else m['trigger']
            core=_core(trigger)
            if len(core)<3:continue
            words=frozenset(w for w in terms(core) if len(w)>1)
            if not words:continue
            threshold=_DURATION.search(trigger)
            minimum=(bool(re.search(_REPEAT,threshold['prefix'])),threshold['unit'],
                     *_interval(threshold,False)) if threshold else None
            # In “某人要是……，我就……” the subject of the condition precedes
            # the conditional marker. The speaker owns only the subsequent action.
            actor=_ACTOR.search(part[0][:m.start()].strip()) if not cancelled else None
            self.entries.append(_Instruction((turn,'user',part.start(),part.end()),core,words,minimum,bool(cancelled),actor[0] if actor else ''))

    def find(self,question,allowed,cutoff,permits):
        if not self.entries or _SPECULATION.search(question) or _HEARSAY.search(question):return None
        clauses=[p for p in re.split(r'[，,。！？!?\n；;]',question) if p.strip()]
        end=bisect_right(self.entries,cutoff,key=lambda entry:entry.span[0])
        revoked=[]
        for entry in reversed(self.entries[:end]):
            if entry.span[0] not in allowed or not permits(*entry.span):continue
            if entry.cancelled:
                revoked.append(entry.core);continue
            if any(entry.core in earlier or earlier in entry.core for earlier in revoked):continue
            for clause in clauses:
                if entry.actor and entry.actor not in clause:continue
                owner=_OTHER_OWNER.search(clause)
                if owner and _core(owner[0]) not in entry.core:continue
                actual=_core(clause)
                if bool(_NEG.search(actual))!=bool(_NEG.search(entry.core)):continue
                if entry.core not in actual and (len(entry.keywords)<2 or any(w not in actual for w in entry.keywords)):
                    continue
                if entry.minimum and not _meets(entry.minimum,clause):continue
                return entry.span
        return None

    def rewind(self,cutoff):
        end=bisect_right(self.entries,cutoff,key=lambda entry:entry.span[0])
        del self.entries[end:]
