"""Remember when a person explicitly wants to leave a particular conversation topic for later."""
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import re

from .conversation_focus import _QUOTED
from .word_search import terms

_PERIODS={'清晨':(5,9),'早晨':(5,9),'早上':(6,12),'上午':(6,12),'午休':(11,14),
          '午饭':(11,14),'中午':(11,14),'午后':(13,18),'下午':(13,18),'晚上':(18,24),'今晚':(18,24)}
_PERIOD=re.compile('|'.join(_PERIODS))
_PREFERENCE=re.compile(r'(?P<choice>不要|不想|不用|别再?|先别|不再|不|可以|愿意)(?:再|跟我|和我|跟你|和你|主动|一起|想|来)*'
                       r'(?:讨论|谈论|提起|提及|聊聊|谈谈|说说|问我(?:关于)?|聊|谈|提)(?P<topic>[^。！？!?\n，,；;]{0,26})')
_END=re.compile(r'的(?:烦心事|烦事|糟心事|那些事|事儿|话题|事情|事)|这(?:件事|个话题)|[了啦呀啊吧]$')
_PERSON=re.compile(r'我|咱|咱们|我们|别(?:再)?(?:跟|和)我|说好')
_ATTRIBUTED=re.compile(r'(?:说|问|写道|转述|告诉我|表示|要求)(?:他|她|自己|大家|我不|我们不)|'
                       r'(?:别人|同事|朋友|[他她]|.{1,3}(?:老师|师傅|同学|同事)).{0,5}(?:说|提到|觉得|表示|希望)|'
                       r'并(?:非|没有)|没(?:有)?说|不是说|假如|假设|要是|如果|据说|听说')
_REPEAT=re.compile(r'以后|今后|往后|从此|每天|每日|每次|每逢|每周|每星期|每个(?:工作日|周末)|一律|工作日|周末|说好')
_EXCEPTION=re.compile(r'破[一个次例]{1,3}|这次例外|改主意了|(?:我现在|现在我|我今天|今天我)(?:就是|就|偏|特别)?想(?:聊|谈|说)|'
                      r'我主动(?:提|问)|紧急|出事了|必须马上')
_WEEKDAY=re.compile(r'(?:每(?:个)?(?:周|星期)|星期|礼拜|周)([一二三四五六日天])')
_SENTENCE=re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_REST=re.compile(r'想.{0,4}(?:清静|安静|清净|歇|放空|休息|轻松)|让我.{0,3}(?:歇|静|休息)')
_LIGHT=re.compile(r'(?:陪我|咱们|我们|就|只)?(?:聊|说|谈)(?:点|些|点儿|一点)?(?:轻松|开心|好玩)的')
_SHIFT=re.compile(r'另外|至于|不过另|换个话题|顺便说件别的|换件事')
_REFER_BACK={'','它','了','啦','吧','这个','那个','这事','这件事','这事儿','这个话题','这个了'}
_CLOCK=re.compile(r'(?<!\d)([01]?\d|2[0-3])[:：]([0-5]\d)\s*(?:到|至|[-–~～])\s*([01]?\d|2[0-3])[:：]([0-5]\d)')
_BROAD={'事情','话题','烦事','烦心事','糟心事','说话','东西','我俩','几个','那段','那些','别的'}
_WORK=re.compile(r'工作|单位|职场|同事|上司|领导|加班|办公室|排班|轮班')
_DISTRESS=re.compile(r'烦|争|吵|气|糟|指责|抱怨|压力|难受|闹心|窝火|插队|受不了|崩溃|委屈|扯皮')


@dataclass(frozen=True)
class TopicPeriod:
    span: tuple
    day: date
    daily: bool
    weekdays: frozenset
    minutes: tuple
    topic: str
    words: frozenset
    permitted: bool
    trouble_only: bool


class TimedTopics:
    def __init__(self):
        self.rules=[]

    def add(self,turn,text,stamp):
        if not _PERIOD.search(text) or not _PREFERENCE.search(text):
            return
        try:
            day=datetime.fromisoformat(str(stamp)).date()
        except ValueError:
            return
        quotes=[m.span() for m in _QUOTED.finditer(text)]
        sentences=list(_SENTENCE.finditer(text))
        for position,part in enumerate(sentences):
            prefs=list(_PREFERENCE.finditer(part[0]))
            for index,match in enumerate(prefs):
                start=part.start()
                end=part.start()+match.end()
                before=part[0][:match.start()]
                if not _PERIOD.search(before):
                    for earlier in reversed(sentences[max(0,position-2):position]):
                        if (_SHIFT.search(earlier[0]) or not (_REST.search(earlier[0]) or _LIGHT.search(earlier[0]))
                                or part.start()+match.start()-earlier.start()>75):break
                        start=earlier.start()
                        before=text[start:part.start()+match.start()]
                        if _PERIOD.search(earlier[0]):break
                statement=text[start:part.end()]
                if (not _PERSON.search(statement) or _ATTRIBUTED.search(statement) or
                        '?' in statement or '？' in statement or
                        any(a<part.end() and start<b for a,b in quotes)):
                    continue
                periods=list(_PERIOD.finditer(before))
                if not periods:
                    continue
                period=periods[-1]
                if len(before)-period.end()>45 or _SHIFT.search(before[period.end():]):
                    continue
                phrase=match['topic'].strip()
                if phrase in _REFER_BACK:
                    if not index:
                        continue
                    antecedent=prefs[index-1]
                    if (antecedent['choice'] not in ('可以','愿意') or
                            _SHIFT.search(part[0][antecedent.end():match.start()])):
                        continue
                    phrase=antecedent['topic'].strip()
                subject=_END.split(phrase,1)[0].strip('的那这点些事儿了 ')
                words=frozenset(w for w in terms(subject) if len(w)>1 and w not in _BROAD)
                if len(subject)<2 or subject in _REFER_BACK or (not words and len(subject)>12):
                    continue
                first,last=_PERIODS[period[0]]
                minutes=(60*first,60*last)
                if clock:=_CLOCK.search(before):
                    minutes=(int(clock[1])*60+int(clock[2]),int(clock[3])*60+int(clock[4]))
                    if minutes[0]>=minutes[1]:continue
                days=frozenset(range(7))
                if '工作日' in before:days=frozenset(range(5))
                elif '周末' in before:days=frozenset((5,6))
                elif weekday:=_WEEKDAY.search(before):days=frozenset(('一二三四五六日'.index(weekday[1].replace('天','日')),))
                once=re.search(r'今天|今日|今晚|明天|后天|这次|这回',before)
                repeated=not once and bool(_REPEAT.search(before))
                offset={'明天':1,'后天':2}.get(once[0],0) if once else 0
                span=(turn,'user',start,end)
                self.rules.append(TopicPeriod(span,day+timedelta(days=offset),repeated,days,minutes,subject,words,
                                              match['choice'] in ('可以','愿意'),bool(_DISTRESS.search(phrase))))

    def current(self,question,now,allowed,cutoff,permits):
        if not self.rules or _EXCEPTION.search(question):
            return None
        try:
            when=datetime.fromisoformat(str(now))
        except ValueError:
            return None
        minute=60*when.hour+when.minute
        qwords=None
        for rule in reversed(self.rules):
            n=rule.span[0]
            if n>cutoff or n not in allowed or not permits(*rule.span):
                continue
            if when.date()<rule.day or not rule.daily and when.date()!=rule.day or when.weekday() not in rule.weekdays:
                continue
            if not rule.minutes[0]<=minute<rule.minutes[1]:
                continue
            if rule.trouble_only and not _DISTRESS.search(question):
                continue
            if qwords is None:qwords=set(terms(question))
            matches=(rule.topic in question or rule.words&qwords or
                     '工作' in rule.words and _WORK.search(question) and _DISTRESS.search(question))
            if matches:return None if rule.permitted else rule.span
        return None

    def rewind(self,cutoff):
        while self.rules and self.rules[-1].span[0]>cutoff:
            self.rules.pop()
