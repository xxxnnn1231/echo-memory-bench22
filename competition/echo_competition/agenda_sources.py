"""Index the original date mention first and check its status at the time of a reminder."""
from collections import defaultdict
from datetime import date
import re

from .daybook import _same_event, _subject, booking_still_pending, unowned_routine
from .word_search import terms


_SENTENCE = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_TENTATIVE = re.compile(r'如果|假如|假设|要是|也许|不确定|说不准|开玩笑|做梦|梦到|梦见|未必|可能|没[能有]?约上|还没定')
_CONDITION = re.compile(r'如果|假如|假设|要是|除非|万一|倘若|一旦')
_FIRM = re.compile(r'约好|说好|定好|订好|已(?:经)?确[认定]|答应|预约成功|务必|提醒我')
_WAIT_FOR = re.compile(r'(?:等(?:到)?(?:我|你|咱|他|她|这|那|把)|等到|一旦|待我)[^。！？；]{0,55}(?:再|以后|之后|的话)')
_COMPLETED = re.compile(r'取消[了掉]|不用再|不去了|作废|已经.{0,8}(?:办|拿|取|交|付|送|退|还|考|看完|去过)|'
                        r'(?:货|票|材料|文件).{0,6}(?:收到了|拿回来了)|(?:还清|付清|办妥|考完|取到|交好|办完|做好|做完|递到|送到|交齐)了')
_DUTY = re.compile(r'约[定好了]|答应|说好|预约|预订|订好|提醒[我你]|别忘|记得[去带]|必须|务必|截止|最[晚迟]|'
                   r'安排在|定[在于]|改[到在成]|轮到|报[了完]名|会[去来]|我(?:得|要去|会去|亲自|自己)')
_EVENT = re.compile(r'到[货站店驿]|送[达到来]|取[件货票药书]|归还|还[钱款账我你]|值班|交[班款费表材料]|缴费|要交|'
                    r'面试|考试|[一二三四]考|复[查诊]|回访|报到|开幕|演出|开[庭会]|出发|接[人站机]|'
                    r'排练|上[课台]|出差|搬家|签约|跑一趟|来一趟|看望|去.{0,5}(?:取|交|还|接|见)')
_PROSPECTIVE = re.compile(r'明天|后天|下(?:个|礼拜|周|月|星期)|届时|到时候|预计|预定|将在|会在')
_MOVED = re.compile(r'改[到在为成]|推迟[至到]|提前[到至]|更正[为成]')
_PAST = re.compile(r'曾经|已经去过|之前以为|原来以为|本来以为|听说以前|那时还以为')
_PAUSE = re.compile(r'(?:先别|别再?|不要再?|不用再?|暂时别|先不用)(?:主动)?(?:提醒|催)(?:我|这|那|任|别|[，。！!]|$)')
_ONLY_QUIET = re.compile(r'任何事|什么事都|就想(?:安静|静静|自己待|休息)|只想(?:安静|静静|休息|待一会)')


def pause_reminders(question):
    return bool(_PAUSE.search(question))


_QUOTED_SPEECH = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"\n]*"')
_REPORTED_REQUEST = re.compile(r'(?:朋友|同事|家人|同学|对方|[他她])(?:当时|刚才|又)?(?:对我|跟我|和我)?(?:说|问|写道)[：:\s]*'
                               r'(?:“[^”]*|「[^」]*|『[^』]*|"[^"]*)提醒我')
_NOTICE_CLAUSE = re.compile(r'[^，,。！？!?；;\n]+')
_NONPARTICIPANT = re.compile(r'我(?:本人|自己|这次|那天|到时|就|也)?(?:并不会|不会|不打算|不准备|不)(?:参加|参与|出席|同行|过去|去)(?!不了|不行|也得)')
_OPTIONAL_OUTING = re.compile(r'我(?:也|还|本来)?(?:想|打算|考虑|琢磨)[^。！？!?；;\n]{0,50}?(?:去[^。！？!?；;\n]{0,22}?(?:看看|逛逛|转转)|随便逛|随便转)')
_DECIDE_LATER = re.compile(r'(?:到时候|到时|届时)?看(?:我(?:自己|当时)?的?)?心情|还没(?:有)?决定去不去|去不去(?:到时候|到时)?再(?:定|说|决定)')
_OWN_DUTY = re.compile(r'(?:请你|麻烦你|你记得|你要|帮我)[^。！？!?；;\n]{0,18}提醒我|(?:^|[，,。；;\n])(?:到时(?:候)?|记得|务必)?提醒我|'
                       r'我(?:亲口|也|还)?(?:答应|负责|必须|需要|得)|我(?:也|还)?要(?:帮|替|送|接|通知|代办|转交)|'
                       r'我(?:已(?:经)?|早就)?(?:约好|预约|订好|定好)|我不去不行')

_REPORT = re.compile(r'(?:刚才?|已经|才)?(?:收到|得知|听说|发现|注意到|查到|查出|查过|翻到|才知道|填错|录错|记错|看错|有误)|(?:资料|档案|表格|系统|记录).{0,8}(?:填|录|写|登记)成')
_IDIOM = re.compile(r'(?:说|谈|定|约)好(?:的事|的安排|的)?[^，,；;。！？\n]{0,8}(?:不算|变卦|作废)')
_SOLO_IDEA = re.compile(r'(?:我(?:本来|也|还)?(?:想|打算|考虑|琢磨)(?:着|要)?(?:自己|一个人)|我(?:自己|一个人)(?:想|打算|考虑))')
_OUTSTANDING = re.compile(r'(?:我|咱们|我们)?(?:还得|必须|务必|还要|得去|得交|该去|要去|要交|要带|负责)|'
                          r'(?:上午|下午|傍晚|晚上|今晚|稍后|待会儿?|[零一二两三四五六七八九十\d]+点)[^，,。！？；;\n]{0,12}(?:去|得|要|须|轮到|开会|集合|出发|签约|开场|开庭|开考|上课|交接)|'
                          r'(?:今天|今日)(?:(?:是|过)(?:我|我们|他的?|她的?)?的?)?(?:生日|纪念日)|'
                          r'(?:提醒我|记得提醒|别忘|记得带|约好.{0,7}(?:见|碰头|去|来)|不可错过|到期|截止)')

def allows_unsolicited_notice(role, quote, day, resolve, *, reported_on=None):
    """An optional idea can be looked up without becoming a reminder for its date."""
    if role != 'user':
        return True
    same_day=reported_on==day
    reporting=same_day and bool(_REPORT.search(quote) or _IDIOM.search(quote))
    if not reporting and not any(p.search(quote) for p in (_NONPARTICIPANT,_OPTIONAL_OUTING,_DECIDE_LATER,_REPORTED_REQUEST,_SOLO_IDEA)):
        return True
    # A different dated action in the same original must not lend its
    # obligation (or its caveat) to this occurrence. Keep undated follow-ups
    # with the date they describe. The emitted quotation is never rewritten.
    anchors=list(resolve())
    if any(d==day for _,d in anchors) and any(d!=day for _,d in anchors):
        parts=list(_NOTICE_CLAUSE.finditer(quote));date_at={}
        for offset,d in anchors:
            j=next((j for j,m in enumerate(parts) if m.start()<=offset<m.end()),None)
            if j is not None:date_at.setdefault(j,set()).add(d)
        starts=sorted(date_at)
        scopes=[quote[parts[j].start():parts[starts[k+1]].start() if k+1<len(starts) else len(quote)]
                for k,j in enumerate(starts) if day in date_at[j]]
    else:
        scopes=[quote]
    for scope in scopes:
        own=_QUOTED_SPEECH.sub(' ',scope)
        if reporting and _IDIOM.search(quote):
            # An expression about plans being unreliable isn't a dated appointment.
            # A separate actual action on that date may still be actionable.
            if not _OUTSTANDING.search(own):continue
        if reporting and _REPORT.search(own) and not _OUTSTANDING.search(own):
            continue
        if _SOLO_IDEA.search(own) and not (_OWN_DUTY.search(own) or _OUTSTANDING.search(own)):
            continue
        if _REPORTED_REQUEST.search(scope) and not _OWN_DUTY.search(_REPORTED_REQUEST.sub(' ',own)):
            continue
        if _NONPARTICIPANT.search(own):
            continue
        if _OWN_DUTY.search(own) or not (_OPTIONAL_OUTING.search(own) or _DECIDE_LATER.search(own)):
            return True
    return False


_PROPOSAL = re.compile(r'我(?:本来|自己|也|正|还)?(?:打算|考虑|琢磨)(?:着|要)?|'
                       r'我(?:也|还)?想(?:去|把|带|在|和|跟|请|约|订|借|试|坐)|'
                       r'(?:想|要)(?:拉|邀|约)我|(?:问我|问我要)(?:想不想|要不要|去不去)|'
                       r'(?:想|希望)让我[^。！？!?；;\n]{0,16}(?:陪|一起|一道)')
_ACCEPTED = re.compile(r'(?:我(?:们|俩)?|咱们)(?:也|已经|当时|就)?(?:答应了|约好|约了|订好|定好|同意了)|'
                       r'已经(?:约好|订好|约定|确定)|就这么定|就定在|预约成功|报名成功')
_REQUESTED = re.compile(r'提醒我|记得叫我|帮我记着|托你记|记得喊我')


def provisional_notice(role, quote, day, dated_offsets):
    """Does the dated source describe a proposal still being discussed?"""
    if role != 'user' or not _PROPOSAL.search(quote):
        return False
    dates = list(dated_offsets)
    scopes = [quote]
    if len({value for _, value in dates}) > 1:
        clauses = list(_NOTICE_CLAUSE.finditer(quote))
        anchors = [(part.start(), {value for pos, value in dates if part.start() <= pos < part.end()})
                   for part in clauses]
        anchors = [(pos, values) for pos, values in anchors if values]
        scopes = [quote[pos:anchors[i+1][0] if i+1 < len(anchors) else len(quote)]
                  for i,(pos,values) in enumerate(anchors) if values == {day}]
    elif dates and dates[0][1] != day:
        return False
    own = '。'.join(_QUOTED_SPEECH.sub(' ', scope) for scope in scopes)
    return bool(_PROPOSAL.search(own) and not _REQUESTED.search(own) and not _ACCEPTED.search(own))


def quiet_request(question):
    pause=_PAUSE.search(question)
    if not pause:
        return False
    tail=question[pause.end():].strip()
    return bool(_ONLY_QUIET.search(question) or
                re.fullmatch(r'[了啦啊吧哈噢哦嘛\s，,。.!！]*(?:(?:谢了|谢谢你?|感谢)[\s。.!！]*)?',tail))


class AgendaSources:
    def __init__(self):
        self.by_date=defaultdict(list)
        self.closed=[]
        self.daily_preferences=defaultdict(list)

    def add(self,row,resolve):
        try:
            when=date.fromisoformat(str(row['time'])[:10])
        except ValueError:
            return
        message=row['user']
        paused=quiet_request(message) and bool(re.search(r'今天|今日|这一整天|当天',message))
        resumed=bool(re.search(r'(?:可以|现在|恢复|重新)(?:继续|再|正常)?提醒我',message)) and not pause_reminders(message)
        if paused or resumed:
            self.daily_preferences[when].append((row['turn'],len(message),paused))
        for role in ('user','assistant'):
            text=row[role]
            for part in _SENTENCE.finditer(text):
                line=part[0]
                if (role=='user' and _COMPLETED.search(line) and not _TENTATIVE.search(line) and not _WAIT_FOR.search(line)
                        and not re.search(r'还没|没有|并没|[吗?？]',line)):
                    self.closed.append((row['turn'],part.start(),part.end(),_subject(line)))
                if role=='assistant' and not re.search(r'我.{0,6}(?:答应|会提醒|来提醒|负责|说好)',line):
                    continue
                markers=resolve(line,when)
                for x,y,phrase,target,_ in markers:
                    if not target or not 0<=(target-when).days<=370:
                        continue
                    # Keep the entire original clause, including its conditions.
                    # Dates disappear from consideration only at query time.
                    span=row['turn'],role,part.start(),part.end()
                    self.by_date[target].append((span,phrase,x,y,when))

    def due(self,day,question,history,allowed,cutoff,permits):
        wanted={w for w in terms(question) if len(w)>=2}
        ranked=[]
        seen=set()
        for span,phrase,x,y,created in self.by_date.get(day,()):
            n,role,a,b=span
            if n not in allowed or not 1<=n<=cutoff or not permits(*span):
                continue
            text=history[n-1][role][a:b]
            if booking_still_pending(text) or unowned_routine(text):
                continue
            condition=_CONDITION.search(text)
            assertion=text[:condition.start()] if condition else text
            if condition and (y>condition.start() or not _FIRM.search(assertion)):
                continue
            if _TENTATIVE.search(assertion) or re.search(r'不(?:用再?|要再?|必)(?:去|提|记|提醒)',assertion):
                continue
            if _MOVED.search(assertion[y:]) or (_PAST.search(assertion[:x]) and not _MOVED.search(assertion[:x])):
                continue
            strong=bool(_DUTY.search(assertion))
            event=bool(_EVENT.search(assertion))
            if (not (strong or event) or _COMPLETED.search(assertion) and not _PROSPECTIVE.search(assertion)
                    or created==day and not (strong and re.search(r'待会|稍后|今晚|下午|晚上|一会',assertion))):
                continue
            if self.is_closed(span,history,allowed,cutoff,permits) or span in seen:
                continue
            seen.add(span)
            overlap=sum(min(4,len(w)) for w in wanted if w in text)
            value=3*strong+2*event+int(role=='user')+int(bool(_PROSPECTIVE.search(text)))+min(5,overlap)
            ranked.append((span,phrase,value))
        return sorted(ranked,key=lambda item:(-item[2],-item[0][0],item[0][2]))[:12]

    def is_closed(self,span,history,allowed,cutoff,permits):
        n,role,a,b=span
        if not 1<=n<=cutoff or n not in allowed or not permits(*span):
            return True
        topic=_subject(history[n-1][role][a:b])
        return any(n<m<=cutoff and m in allowed and permits(m,'user',left,right) and _same_event(topic,other)
                   for m,left,right,other in self.closed)

    def paused(self,day,allowed,cutoff,permits):
        for n,length,flag in reversed(self.daily_preferences.get(day,())):
            if n<=cutoff and n in allowed and permits(n,'user',0,length):
                return flag
        return False

    def rewind(self,cutoff):
        self.closed[:]=[v for v in self.closed if v[0]<=cutoff]
        for store,turn in ((self.by_date,lambda v:v[0][0]),(self.daily_preferences,lambda v:v[0])):
            for day,items in list(store.items()):
                kept=[v for v in items if turn(v)<=cutoff]
                if kept:store[day]=kept
                else:del store[day]
