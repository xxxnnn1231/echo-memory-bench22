"""Respect a speaker's own quiet hours when they ask for a timed notification."""
from dataclasses import dataclass
from datetime import date,datetime,timedelta
import re

from .conversation_focus import _QUOTED
from .daybook import _number


_PERIOD=r'凌晨|清晨|早上|上午|中午|下午|傍晚|晚上|今晚|明晚|今早|明早|晚间'
_N=r'(?:\d{1,2}|[零〇一二两三四五六七八九十]{1,3})'
_TIME=re.compile(rf'(?P<period>{_PERIOD})?\s*(?P<hour>{_N})(?:(?:[:：])(?P<digits>\d{{2}})|[点时](?:钟|(?P<half>半)|(?P<minute>{_N})分)?)')
_TO=re.compile(r'\s*(?:到|至|[-－–—~～])\s*(?:次日|翌日|第二天)?\s*')
_POLICY=re.compile(r'(?:请|你)?(?P<mode>别再?|不要再?|不用再?|先别|不许|可以|允许)(?:再|来|主动|特意|给我|向我|跟我|和我|我这边)*'
                   r'(?:发(?:条|个)?消息(?:给我)?|发信息(?:给我)?|联系我|找我|打扰我|给我打电话|叫我|喊我|提醒我)')
_REQUEST=re.compile(r'(?:提醒|叫|喊|通知)我|给我(?:发(?:一)?[条个]?(?:消息|信息)|打(?:个)?电话)|主动(?:来)?找我')
_WEEKDAY=re.compile(r'(?P<next>下(?:个)?)?(?:周|星期|礼拜)([一二三四五六日天])')
_WEEK='一二三四五六日'
_REPEAT=re.compile(r'每(?:个)?(?:天|晚|周|星期|礼拜|工作日)|工作日|周末|固定|一律|往后|以后|今后')
_OTHER=re.compile(r'(?:同事|朋友|室友|同学|家人|邻居|他|她)(?:说|表示|要求|希望)|'
                  r'我(?:会|要|来)?(?:叫|提醒|联系|通知)(?:他|她|同事|朋友|家人|室友)|如果|假如|举例|比如|没(?:有)?说|不是说')
_OVERRIDE=re.compile(r'破例|例外|这次不受|这回不受|不用遵守|这次.{0,5}照样提醒|紧急|急事')
_BREAK=re.compile(r'\n\s*\n|换个话题|另外一件事|说件别的')


def _minutes(match,inherited=''):
    hour=_number(match['hour'].replace('〇','零').replace('两','二'))
    minute=30 if match['half'] else _number((match['digits'] or match['minute'] or '0').replace('两','二'))
    if not 0<=hour<24 or not 0<=minute<60:return None
    period=match['period'] or inherited
    if period in ('下午','傍晚','晚上','今晚','明晚','晚间') and 1<=hour<=11:hour+=12
    elif period=='中午' and 1<=hour<=3:hour+=12
    elif period in ('凌晨','清晨','早上','明早','今早') and hour==12:hour=0
    return hour*60+minute


def _on_day(words,today):
    if '后天' in words:return today+timedelta(days=2)
    if re.search(r'明天|明日|明晚|明早',words):return today+timedelta(days=1)
    if match:=_WEEKDAY.search(words):
        wd=_WEEK.index(match[2].replace('天','日'))
        difference=wd-today.weekday()
        return today+timedelta(days=difference+7 if match['next'] else difference%7)
    return today


@dataclass(frozen=True)
class Period:
    span: tuple
    start_day: date
    recurring: bool
    weekdays: frozenset
    begin: int
    end: int
    permitted: bool


class ContactHours:
    def __init__(self):
        self.periods=[]

    def add(self,turn,text,stamp):
        if not _POLICY.search(text):return
        try:today=date.fromisoformat(str(stamp)[:10])
        except ValueError:return
        clock=list(_TIME.finditer(text))
        quotes=[m.span() for m in _QUOTED.finditer(text)]
        for first,last in zip(clock,clock[1:]):
            if not _TO.fullmatch(text[first.end():last.start()]):continue
            clause_start=max(text.rfind(ch,0,first.start())+1 for ch in '。！？\n；;')
            end=min(len(text),last.end()+105)
            policy=_POLICY.search(text,last.end(),end)
            if policy is None:continue
            scope=text[clause_start:policy.end()]
            if (_BREAK.search(scope) or _OTHER.search(scope) or any(clause_start<b and a<policy.end() for a,b in quotes)
                    or any(ch in scope for ch in '？?') or len(re.findall(r'[。！？;\n；]',text[last.end():policy.start()]))>2):
                continue
            begin=_minutes(first);finish=_minutes(last,first['period'] or '')
            if begin is None or finish is None or begin==finish:continue
            prefix=text[clause_start:first.start()+1]
            days=frozenset(range(7))
            if '工作日' in prefix:days=frozenset(range(5))
            elif '周末' in prefix:days=frozenset((5,6))
            elif match:=_WEEKDAY.search(prefix):days=frozenset((_WEEK.index(match[2].replace('天','日')),))
            repeating=bool(_REPEAT.search(prefix))
            starts=today if repeating else _on_day(prefix,today)
            self.periods.append(Period((turn,'user',clause_start,policy.end()),starts,repeating,days,begin,finish,
                                       policy['mode'] in ('允许','可以')))

    def conflict(self,question,stamp,allowed,cutoff,permits):
        if not self.periods or _OVERRIDE.search(question):return None
        visible_text=_QUOTED.sub(' ',question)
        request=_REQUEST.search(visible_text)
        if request is None or _OTHER.search(visible_text):return None
        if re.search(r'(?:不用|不必|不要|别再?|先不用)(?:主动|再|特地|特意)?(?:给我|跟我)?$',
                     visible_text[:request.start()]):return None
        clocks=list(_TIME.finditer(visible_text))
        if not clocks or re.search(r'点(?:钟|半)?(?:或|或者|还是)',visible_text):return None
        before=[m for m in clocks if m.end()<=request.start()]
        nearest=before[-1] if before else clocks[0]
        minute=_minutes(nearest)
        if minute is None:return None
        try:today=date.fromisoformat(str(stamp)[:10])
        except ValueError:return None
        target=_on_day(visible_text[:nearest.end()],today)
        for p in reversed(self.periods):
            if p.span[0]>cutoff or p.span[0] not in allowed or not permits(*p.span):continue
            anchor=target
            if p.end<p.begin:
                if minute<p.end:anchor-=timedelta(days=1)
                elif minute<p.begin:continue
            elif not p.begin<=minute<p.end:continue
            if anchor<p.start_day or not p.recurring and anchor!=p.start_day or anchor.weekday() not in p.weekdays:continue
            return None if p.permitted else p.span
        return None

    def rewind(self,cutoff):
        while self.periods and self.periods[-1].span[0]>cutoff:self.periods.pop()
