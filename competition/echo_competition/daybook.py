"""A grounded calendar for prospective actions mentioned in ordinary conversation."""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date, datetime, timedelta

from .episodes import _terms, _STOP
from .spoken_reminders import action_key, direct_clauses


def recently_reminded(span,history,allowed,cutoff,day,permits=None,*,spoken=None):
    n,role,a,b=span
    if n not in allowed or not 1<=n<=cutoff or (permits and not permits(*span)):
        return False
    source=history[n-1]
    original=source[role][a:b]
    if spoken is not None:
        if spoken.covers(span,history,allowed,cutoff,day,permits):
            return True
        # When the promised action is identifiable in full, word overlap
        # cannot override a different actor, location, quantity or appointment.
        if action_key(original,role,source['time'],day) is not None:
            return False
    subject=set(_terms(original))-_STOP
    generic={'提醒','提醒我','记得','记一下','别忘','别忘了','要去','今天','明天','那天','一声','昨天','周末'}
    subject={t for t in subject if not t.startswith('~') and t not in generic}
    for turn in range(cutoff,max(n,cutoff-12),-1):
        if turn not in allowed:
            continue
        row=history[turn-1]
        if not row or str(row['time'])[:10]!=day.isoformat():
            continue
        reply=row['assistant']
        for clause in direct_clauses(reply):
            if permits and not permits(turn,'assistant',clause.start(),clause.end()):
                continue
            if not re.search(r'别忘|记得|提醒|今天.{0,25}(?:约|要|截止|最后|得去|生日|记着)|该去|到点|最晚',clause[0]):
                continue
            common=subject & set(_terms(clause[0]))
            if len(common)>=5 and any(len(x)>=3 for x in common):
                return True
    return False


_SOCIAL = re.compile(r'早[呀啊安上，,！!]|早起|起床|起了|刚起|早饭|起来|出门|出发|到(?:单位|工位|公司|办[公事]室|工作室)|上班|下班|收工|忙完|收拾好|早上好|晚上好|下午好|中午好|吃过|吃完饭|吃饱|早餐|吃早饭|晚饭|喘口气|歇会|醒了|坐.{0,6}(?:会|一阵|缓一缓)|闲|发蔫|发呆|没什么事|没啥事|今天.{0,4}(?:如何|怎么样|过得|日子)|好久不见|来报到|天[气色]|阳光|风.{0,3}(?:小|大)|降温|[泡倒]了?杯.{0,2}[水茶]|睡不着|随便聊')
_ASK = re.compile(r'几点|多少|还有谁|给谁|在哪|哪里|哪天|几号|怎么(?:办|选|做|说|回)|有什么|记得|印象|之前|上次|原来|当时|来着|哪个|建议|是不是|要不要|能不能|会不会|要紧|提醒我|别提|别说|先别|不想聊')
_HARD = re.compile(r'生日|纪念日|截止|最后期限|最后一天|复查|复诊|预约|约好|约了|约在|约定|说好|讲好|谈妥|敲定|商量好|答应|开庭|面试|考试|缴费|交费|交租|还款|到期|试用|报到|报到日|提醒我|你记一下|帮我记|叫我一声|替你记|提醒你|别忘了|记下了')
_PLAN = re.compile(r'准备|打算|那天|当天|届时|轮到|要去|来一趟|去一趟|要来|该来|该去|该交|要交|记着|记得|得去|得交|一起去|过去看|开始|开场|请.{1,8}吃|让.{1,9}来|带.{1,10}去|到时候')
_MILESTONE = re.compile(r'报名|验收|签约|手术|开业|开学|答复|开考|报考|参加.{1,8}考|(?:周[一二三四五六日天]|号|日)考|培训|缴费|缴款|交款|领证|缴纳|截稿|交稿|交卷')
_CONCRETE = re.compile(r'取(?:件|货|票|药|镜|证|书)|付款|尾款|余款|房租|电费|物业费|快递|证件|申报|回访|打针|门诊|到岗|登记|手续|退还|报销')
_DURATION = re.compile(r'解禁|戒到|停到|归还|偿还|还回去|还给|退租|最迟|限期|为期|第一天|替班|顶班|轮值|接站')
_PHYSICAL = re.compile(r'(?:后天|明天|周[一二三四五六日天]|星期[一二三四五六日天]|[号日])'
                       r'(?:[一早上午中午下午傍晚晚上]{0,3})(?:就|要|得)?(?:还[他她您你]|到[店站货]|送[达到])|'
                       r'(?:已下单|订的|快递|包裹|订单|物流).{0,24}(?:到驿站|到店|到货|送达)')
_SHORTHAND = re.compile(r'我俩|两人|咱俩|我们俩|他俩|她俩|跟[他她]|和[他她]|到时(?:候)?再|(?:一起|再).{0,7}(?:一趟|一场|一圈)')
_ACTIVITY = re.compile(r'排练|演出|试装|取景|写生|校色|值班|晨跑|夜跑|骑行|夜骑|登山|'
                       r'[跑骑游练拍逛]|打(?:球|牌)|看(?:展|戏)')
_EVENT_RETURN = re.compile(r'下次|下回|下一场|到时|届时|这回(?:得|要|会)|再.{0,5}(?:记得|带上|准备)')
_REPEAT = re.compile(r'每(?:个)?(?:周|星期|礼拜)(?:的)?([一二三四五六日天])|每(?:个)?月(?:的)?([一二三四五六七八九十\d]{1,3})(?:号|日)')
_REPEAT_ACTION = re.compile(r'送|来|取|交|缴|付|还|约|去|接|看望|值班|换班|上课|练习|训练|回访|复查|'
                            r'登记|汇报|报[账帐备数]|报给|报.{0,8}(?:费用|开销|支出|用量|进度)')
_ARRANGE=re.compile(r'提前.{0,8}(?:安排|准备|交代|处理|说一声)|(?:安排|约定|预约).{0,12}(?:冲突|撞[期车])|'
                    r'(?:冲突|撞期|错过|赶不上|来不及)|(?:能|够不够).{0,12}(?:办完|办妥|赶回来|赶回去)|'
                    r'有(?:什么|没有|啥).{0,8}(?:要办|要带|得去|别忘|要先做)')
_PERSONAL_SCHEDULE=re.compile(r'我(?:们|俩|和|跟|约|已经|固定|每|都|到时|得|要|负责|答应|下周|明天)|'
                              r'给我|替我|接我|陪我|来找我|记得提醒我|跟我约|咱们|咱俩')
_OTHER_PLANS=re.compile(r'(?:邻居|室友|同事|朋友|同学|[他她])(?:自己|说自己|打算自己)|'
                        r'举例|打个比方|要是|假如|还没定')
_DATE_FRAGMENT = re.compile(r'^(?:日[子期]|时间|就?定在|约在|是(?:这|下)?个?月|具体是|就在)|^[\d一二三四五六七八九十这下本个周月号日星期礼拜初廿腊正农历阳历]{2,15}[了。！ ]*$')
_CONDITION = re.compile(r'假如|假设|如果|万一|要是|还没定|说不准|不一定|可能会|也许|能不能|恐怕|听说|举个例|梦见|梦到')
_UNBOOKED = re.compile(r'(?:还没|没来得及|尚未|没有)(?:正式)?(?:报(?:上名|名|上)?|订(?:到|好|票|位)?|约(?:到|上|好)|预约|确认)[呢啊呀。！\s，,]|还在(?:纠结|犹豫).{0,8}(?:报|订|去不去)')
_NOT_SUBMITTED = re.compile(r'(?:还没|都没|一直没|尚未|没有|没)(?:有)?(?:点(?:击)?|按|提交)(?:了|过|那个|最后的|最终的|确认)?(?:报名|预约|预订|确认键)')
_BOOKED_LATER = re.compile(r'(?:已(?:经)?|刚(?:刚)?)(?:报名成功|约好|订好|确认报名|预约成功)|确认函(?:已)?收到')
_REGISTER_REMINDER = re.compile(r'(?:提醒我|记得叫我|当天叫我)[^，。！？；,\n]{0,18}(?:报名|提交申请|预约)(?=[，。！？；,\n\s]|$)')


def booking_still_pending(line):
    negative=list(_NOT_SUBMITTED.finditer(line))
    if not negative:
        return False
    return not (_REGISTER_REMINDER.search(line) or _BOOKED_LATER.search(line,negative[-1].end()))
_CLOSE = re.compile(r'取消|作废|不去了|不用再|不用提|不用去|改期|改到了?|挪到了?|改成|推迟|搁置|已经.{0,6}(?:办完|做完|去过|交了|付了|还了|确认完成)|(?:办妥|办完|付清|交齐|交完|还清|做完|取到了|拿到了|交过了)')
_PAST = re.compile(r'上次|上回|上个月|上周|去年|原先|原来|记错了|以为|本来')
_SHIFT = re.compile(r'但是|不过|后来|结果|其实是|是这个月|改在|改为|(?:改|挪|推迟)到了?')
_CLAUSE = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_REL = re.compile(r'([一二两三四五六七八九十\d]{1,2})天(?:以|之)?后')
_BARE = re.compile(r'(?<![\d月])([一二三四五六七八九十\d]{1,3})号')
_NUM = dict(zip('零一二三四五六七八九',range(10)),两=2)
_GENERIC = set('明天 今天 后天 周末 下周 这周 号前 那天 时间 时候 这个 打算 准备 说好 提醒 答应 记得 一下 已经 事情 取消 取消了 安排 原来 我们 一个 到时候 当天 下个月 这个月 那件 这件 上周 下个'.split())
_ADVANCE = re.compile(r'提前一(?:天|晚)|前一天(?:晚上)?|前一晚|前一夜|头天(?:晚上|夜里)?|头一天|头一晚|前夜')
_NOTICE = re.compile(r'提醒(?:我|你|一下)|叫我|提一[嘴句]|说一声|跟我说|跟你说')
_ADVANCE_NOTICE = re.compile(rf'(?:{_ADVANCE.pattern})'
                             r'(?:的时候|那天|到时|务必|记得|一定|请你|请|先|再|就|要|给我|帮我|来|得|晚上|早上|\s){0,4}'
                             rf'(?:{_NOTICE.pattern})')
_NO_NOTICE = re.compile(r'不用|不必|无需|别再|别特意|别主动|不要|不想|没(?:有)?让|万一|如果|假如|要是|比方|例如')
_NOTICE_PREFACE = re.compile(r'^(?:(?:你|请|麻烦|劳驾|记得|一定|务必|到时|在|这件事|这个事|这次|还要|得|要|帮我|给我)[，, ]*)*$')
_FREQUENCY=re.compile(r'每(?:个)?(?:周|星期|礼拜)一(?=[次趟回场遍测检更练轮份])')
_WEEKEND=re.compile(r'(?<!上)(?P<which>下(?:个)?|这(?:个)?|本)?周末(?!前)')
_DEADLINE=re.compile(r'最后(?:一天|期限|时限)|截止|到期|到.{0,5}为止|(?:号|日|天|周[一二三四五六日]|月底)(?:之)?前.{0,13}(?:得|要|交|付|答复|回复|通知|还款|办)|限期|最迟')
_SPECIFIC_APPT=re.compile(r'预约|试用|到岗|报到|复查|复诊|手术|还款|生日|开考|开庭|面试|要考试|来.{0,4}(?:面谈|试工)|解禁')
_VISITOR=re.compile(r'(?:来|过来|到).{0,9}(?:送|接|取|交|陪)|轮到.{0,10}(?:来|送|接)|约了.{0,16}(?:去|来|见|跑|走)')
_PROMISED_NOTICE=re.compile(r'我(?:来|会|帮你|替你|给你).{0,8}(?:记着|提醒|记下)|到时候.{0,8}(?:提你|叫你|提醒你|跟你说)')
_REPORTING_DAY=re.compile(r'^(?:那天|的时候)?[，, ]*(?:我|他|她|我们|他们|对方)?(?:跟.{1,6}说|告诉.{1,6}|发来消息说|来电话说)')
_RETURN = re.compile(r'(?:好久|好几天|好些天|几天|隔了.{0,6}天|有阵子|一阵子|好长时间).{0,10}(?:没来|没聊|不见|没找|没说话|才来找)|(?:终于|总算).{0,5}(?:回来找你|又能找你聊)')
_PENDING_RESULT = re.compile(r'等.{0,10}(?:结果|通知|答复|批复|回复|公布|消息)|(?:还没|还在等|没等到).{0,10}(?:结果|答复|回音|进展|定下来)|还悬着')
_SHARE_LATER = re.compile(r'(?:有(?:了)?(?:结果|消息)|到时候|回头|等[^，,。；;\n]{0,9}?(?:通知|结果|消息)|下次)'
                          r'(?:出来|下来|到了|来了|以后|之后|了)*[，,\s]*'
                          r'(?:(?:我)?(?:会|再|就|一定|第一时间)*(?:跟你说|给你说|告诉你|和你说|来报信|跟你讲)|'
                          r'你(?:可以|到时|再|来)*(?:问我|问问我))')
_REPORTED_SPEECH = re.compile(r'“[^”]*(?:”|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|"[^"]*(?:"|$)')


def pending_invitation(text):
    """Only the speaker can invite a later check-in; another person's question cannot."""
    if not _PENDING_RESULT.search(text) or re.search(r'别问|不要问|不想提|别提|保密',text):
        return None
    masked=_REPORTED_SPEECH.sub(lambda m:' '*len(m[0]),text)
    for offer in _SHARE_LATER.finditer(masked):
        left=max((masked.rfind(c,0,offer.start()) for c in '。；;，,\n！？!?'),default=-1)+1
        preceding=masked[left:offer.start()].strip()
        if preceding and not re.fullmatch(r'我(?:会|想|答应|说好)?',preceding):
            continue
        matches=[m for m in _PENDING_RESULT.finditer(masked,max(0,offer.start()-160),offer.end())
                 if not _TOPIC_BREAK.search(masked[m.start():offer.end()])]
        if matches:
            return matches[-1].start(),offer.end()
    return None
_RESOLVED = re.compile(r'通过了|没通过|没选上|选上了|已经.{0,9}(?:收|办|定|知道)|结果(?:出来|到了|是)|答复了|通知(?:下来|到了)|批复.{0,4}(?:寄来|下来)|正式录取|落选|不再等|不用问|别再问')


def returning(text):
    return bool(_RETURN.search(text))


def _recalled_annual_date(phrase,origin,resolve):
    """Pick the last occurrence by the speech day for an explicitly retrospective quote."""
    start=date.fromordinal(max(1,origin.toordinal()-400))
    previous=None
    for _ in range(3):
        candidates=[day for left,right,_,day,_ in resolve(phrase,start)
                    if left==0 and right==len(phrase) and isinstance(day,date) and start<=day<=origin]
        if not candidates:
            break
        previous=min(candidates)
        if previous==origin:
            break
        start=previous+timedelta(days=1)
    return previous


def calendar_notes(question,spans,history,resolve,now=None):
    if not re.search(r'哪[天年]|几[号日月天]|周几|星期几|礼拜几|多少天|什么时候|公历|阳历|农历|阴历|日历|日期|时间线|提前几|过了多久|隔了多久|相隔|距今',question):
        return ''
    notes=[]
    targets={}
    try:
        today=date.fromisoformat(str(now)[:10])
    except ValueError:
        today=None
    subject=re.sub(r'上回|上次|到底|几号|哪天|哪年|几月|周几|星期几|什么时候|日期|时间|那天|我记得|记不清|之前|最后一次',' ',question)
    words={w for w in _terms(subject) if not w.startswith('~') and w not in _STOP}
    past_event=bool(re.search(r'上次|上回|最后一次|最近一次|去过|领过|做过|实际|已经办',question)
                    and not re.search(r'打算|安排|约[好定在的]|计划|原定|预计|预订|预约|提醒',question))
    candidates=[]
    for n,role,a,b in spans:
        row=history[n-1]
        try:
            origin=date.fromisoformat(row['time'][:10])
        except (TypeError,ValueError):
            continue
        quoted=row[role][a:b]
        sentences=list(_CLAUSE.finditer(quoted))
        for left,right,phrase,target,recurring in resolve(quoted,origin):
            if (not isinstance(target,date) or not isinstance(phrase,str) or not 0<len(phrase)<=32
                    or quoted[left:right]!=phrase):
                continue
            sentence=next((part for part in sentences if part.start()<=left<right<=part.end()),None)
            if sentence is None:
                continue
            place=left-sentence.start()
            # Keep a relative date bound to the actual event in its own clause.
            start=max(sentence[0].rfind(ch,0,place) for ch in '，,')+1
            stop=re.search(r'[，,]',sentence[0][place:])
            local=sentence[0][start:place+stop.start() if stop else len(sentence[0])]
            planned=bool(re.search(r'打算|计划|准备|预计|假如|要是|说不准|想(?:去|回|做|看|领|拿|请)|准备去|到时候',local))
            if past_event and planned:
                continue
            after=quoted[right:sentence.end()]
            uncertain=re.search(r'[?？]|没[有去领办回来]|没能|并非|下次|明年',local)
            completed=not planned and not uncertain and bool(re.match(r'(?:那[天晚]|当天|当晚|的时候)?[^，,。；？]{0,12}'
                                                    r'(?:已经|终于|去了|去过|去.{0,4}过|领了|领过|见了|'
                                                    r'到了|拿了|办完|做完|回了|回到|吃了|送过|交过|见过)',after))
            recalled=completed or re.search(r'(?:上次|上回|前一个|刚(?:刚)?过(?:去|完)?的?)$',quoted[max(0,left-8):left])
            if recurring and target>origin and recalled:
                target=_recalled_annual_date(phrase,origin,resolve)
                if target is None:
                    continue
            relevance=sum(len(w) for w in words if w in local)
            if not relevance and len(local.strip())<=len(phrase)+4:
                relevance=sum(len(w) for w in words if w in sentence[0])*.5
            candidates.append((relevance+6*(phrase in question),completed,n,phrase,target))
    best=max((r[0] for r in candidates),default=0.)
    for score,_,n,phrase,target in sorted(candidates,key=lambda r:(-r[0],-int(past_event and r[1]),-r[2])):
        if best and not score:
            continue
        if not best and len(candidates)>1 and words:
            continue
        note=f'第{n}轮的“{phrase}”按该轮发言日换算为{target.isoformat()}（星期{"一二三四五六日"[target.weekday()]}）'
        targets.setdefault(target,(n,phrase))
        if today and re.search(r'过了(?:几|多少)|还有几天|还有多少天|还剩|距(?:今|离今天)|到今天|截至今天',question):
            gap=(target-today).days
            note+=f'，相对今天{today.isoformat()}是{abs(gap)}天'+('后' if gap>0 else '前' if gap<0 else '，即同一天')
        if note not in notes:
            notes.append(note)
        if len(notes)>=5:
            break
    if len(targets)==2 and re.search(r'相隔|隔了|两次.{0,10}(?:差|多久)|中间.{0,8}(?:几天|多久)|之间.{0,8}(?:几天|多久)',question):
        first,last=sorted(targets)
        notes.append(f'两处原文日期{first.isoformat()}与{last.isoformat()}相隔{(last-first).days}天')
    return '。'.join(notes)


def ambient(text):
    return bool(len(text)<=135 and _SOCIAL.search(text) and not _ASK.search(text))


def appointment_context(span,history,allowed,cutoff,permits):
    """Find the preparation that an elliptical booking refers back to in the same utterance."""
    n,role,a,b=span
    if role!='user' or not 1<=n<=cutoff or n not in allowed or not permits(*span) or not a:
        return []
    source=history[n-1][role]
    booked=source[a:b]
    if not _SHORTHAND.search(booked):
        return []
    actions={m[0][-1] if m[0] in ('晨跑','夜跑','夜骑') else '骑' if m[0]=='骑行' else m[0] for m in _ACTIVITY.finditer(booked)}
    if not actions:
        return []
    left=max(source.rfind('\n',0,a)+1,a-420,0)
    for match in reversed(list(_CLAUSE.finditer(source,left,a))[-4:]):
        before=match[0]
        if re.search(r'换个话题|另外一件事|再说件别的',before):
            break
        if len(before)>210 or not _EVENT_RETURN.search(before) or _CONDITION.search(before):
            continue
        witness=(n,role,*match.span())
        if permits(*witness) and any(action in before for action in actions):
            return [witness]
    return []


def _number(value):
    if value.isascii() and value.isdigit():
        return int(value)
    if '十' in value:
        a,b=value.split('十',1)
        return _NUM.get(a,1)*10+_NUM.get(b,0)
    return _NUM.get(value,0)


def _subject(text):
    return {k for k in _terms(text) if not k.startswith('~') and k not in _GENERIC
            and len(k)>=2 and not re.search(r'[年月日号周天]|了$',k)}


def _same_event(a,b):
    common=sorted(a&b,key=len,reverse=True)
    independent=[]
    for t in common:
        if not any(t in other for other in independent):
            independent.append(t)
    return (len(independent)>=2
            or any(len(t)>=4 or _CONCRETE.fullmatch(t) for t in independent))


_DATE_ONLY=re.compile(r'(?:春节|元宵|清明|端午|中秋|国庆|新年|除夕|大年|重阳|元旦|冬至)(?:节|[初前后])?(?:[前后]?[一二两三四五六七八九十\d]+[天日]?)?|'
                      r'(?:这|下|上|每|本)?(?:周|星期|礼拜)[一二三四五六日天末]|[〇零一二两三四五六七八九十\d]+[年月号日天]|'
                      r'答应|约好|商量好|说好|讲好|到时候|还得|记得|准备|别忘了|提醒我|给我')
_SELF_RECURRENCE=re.compile(r'我(?:们|俩|和|跟|每|会|得|要|都|固定|自己|负责|值班|去)|咱(?:们|俩)|'
                            r'(?:陪|接|给|找|约|带|叫|替|送给|等|提醒)我(?!的|家人|同[学事]|朋友|[表堂][兄弟姐妹]|[爸妈哥姐弟妹叔姨舅爷奶])|'
                            r'来我(?:家|这|这里|店)')


def unowned_routine(line):
    """A third party having a schedule is not a standing appointment with the speaker."""
    freq=_REPEAT.search(_FREQUENCY.sub('每周约有一',line))
    if not freq:
        return False
    if re.search(r'(?:听说|听见|听到|转述|[“「『"])',line) and not re.search(r'(?:请|记得|麻烦)提醒我',line):
        return True
    if _SELF_RECURRENCE.search(line):
        return False
    # Elliptical first-person schedule: “每周四都要去值班”. Once the speaker
    # supplies a separate subject, require explicit participation for a nudge.
    pre=re.sub(r'^(?:(?:约(?:定)?好了?|说好了?|谈妥了?|对了|还有|从现在起|以后|现在|固定|一般|通常|最近)[，,、\s]*)+','',line[:freq.start()].strip())
    return bool(pre or
                not re.match(r'(?:的)?(?:一早|早上|上午|中午|下午|晚上|傍晚|夜里)?[，,\s]*(?:都|还|得|要|会|就|去|来|给|交|送|取|值班|上课|练习)',line[freq.end():]))
_HANDOVER=re.compile(r'拿回来|还(?:你|我|给|书|钱)|归还|退还|交还|去换|交换|借给|送回|取回|要交|得交|交给|要接|去接|接站')
_AGREED=re.compile(r'约好|答应|说好|讲好|谈妥|敲定|商量好|确认|签了|已经订|就定|记下了')
_TODAY_ACTION=re.compile(r'今天|今晚|今早|今儿|等会|稍后|待会')


def agenda_related(first,second):
    """A shared deadline alone cannot identify what to bring or whom to see."""
    return _same_event(_subject(_DATE_ONLY.sub(' ',first)),_subject(_DATE_ONLY.sub(' ',second)))


_REFERENT=re.compile(r'[这那](?:[一两三]?[本件笔张份趟块个台]|架|套)|(?:[她他]说|[她他](?:会|来|去|还|得))')
_OBJECT_FAMILIES=tuple(re.compile(s) for s in (
    r'《[^》]+》|[这那本还借]书|绘本|册子|杂志',r'借款|欠款|这笔|那笔|转账|租金|房租|押金|款项|垫付',
    r'车次|车票|[火动列]车|班车|航班|接站|票根', r'礼物|礼盒|生日礼|纪念品',
    r'器材|相机|镜头|摄像机', r'图纸|样稿|原稿|底片|印版|校样',
    r'快递|包裹|提货|取件|运单', r'材料清单|登记表|申请表|收据|凭证|票据'))


def agenda_antecedent(seed,history,allowed,cutoff,permits):
    """Resolve an object's shorthand from the same exchange, keeping its source sentence."""
    n,role,a,b=seed
    row=history[n-1]
    current=row[role][a:b]
    if role!='user' or not _REFERENT.search(current):
        return []
    families=[pattern for pattern in _OBJECT_FAMILIES if pattern.search(current)]
    if not families:
        return []
    try:
        stamp=datetime.fromisoformat(row['time'])
    except (ValueError,TypeError):
        return []
    candidates=[]
    for other in range(n,max(0,n-4),-1):
        if other not in allowed or other>cutoff:
            break
        previous=history[other-1]
        try:
            gap=(stamp-datetime.fromisoformat(previous['time'])).total_seconds()
        except (ValueError,TypeError):
            break
        if not 0<=gap<=1800:
            break
        for part in _CLAUSE.finditer(previous['user']):
            if other==n and part.end()>a or len(part[0])>240:
                continue
            span=(other,'user',*part.span())
            if any(fam.search(part[0]) for fam in families) and permits(*span):
                title=re.search(r'《[^》]{1,45}》',part[0])
                candidates.append((bool(title),other,part.end(),title[0] if title else '',span))
    if not candidates or len({c[3] for c in candidates if c[3]})>1:
        return []
    return [max(candidates)[4]]


_MATERIAL_RELATIONS=tuple((re.compile(cue),re.compile(anchor)) for cue,anchor in (
    (r'去换|来换|去交换|取回换好的',r'(?:拿|用|把|带).{1,42}(?:去换|来换|交换|换取)|拿.{1,24}跟.{1,20}换'),
    (r'拿回来|去拿回|取回|还(?:回去|回来|给[他她我你])|归还',r'借[给走了]|借.{1,12}(?:去|用|看)|寄存|送修|托.{1,10}保管'),
    (r'去交|去递|去取件|去领',r'(?:材料|证件|表格|回执|证书|包裹|申请).{0,18}(?:备齐|填好|办好|签好|寄出|到货)'),
))
_TOPIC_BREAK=re.compile(r'换个话题|顺便说件别的|再说件别的|另外[一有还]?件事|至于另一|先不说这个')
_BIRTH_AGE=re.compile(r'(?:就|将)?满[一二两三四五六七八九十百零〇\d]{1,4}(?:周)?岁(?=[了啦，,。！!；;\s]|$)')
_AGE_ELIGIBILITY=re.compile(r'入场|可[报入]|年龄要求|限龄|须满|需满|年满|符合.{0,4}(?:条件|资格)|[?？]|是不是|是否|假[如设]|听说')
_ELLIPTICAL_DATE=re.compile(r'改[到在成]|挪[到在]|推迟到|提前到|换到|周末的事|[这那]天的事|[这那]件事|记得就行|记着就行|就定在')
_BOOKING_ACTION=re.compile(r'验光|体检|维修|保养|交付|试车|公演|答辩|看诊|开诊|搬家|订票|领[A-Za-z\u3400-\u9fff]{1,4}证|'
                           r'去.{1,14}(?:检查|试|看|练|报|上课|登记)|借.{0,8}(?:钱|款|书)|见.{0,5}(?:师傅|医生|老师)|'
                           r'转(?:账|款)|赴约|聚餐|还债|还车|还书|汇报|应聘|参加.{1,10}(?:会|赛|活动)|开[会课]|取回|接人|预订.{0,9}(?:车|座)')


def booking_witnesses(span,history,allowed,cutoff,permits):
    """A bare reschedule can carry an earlier, uniquely identified appointment."""
    n,role,a,b=span
    if n not in allowed or not 1<=n<=cutoff or not permits(*span):return None
    text=history[n-1][role]
    vague=_ELLIPTICAL_DATE.search(text,a,b)
    if not vague:return []
    def actionable(line):
        return (_MILESTONE.search(line) or _CONCRETE.search(line) or _HANDOVER.search(line) or
                _DEADLINE.search(line) or _BOOKING_ACTION.search(line) or _SPECIFIC_APPT.search(line)
                and re.search(r'复诊|复查|手术|面试|接种|开庭|看病',line))
    clause=next((p for p in _CLAUSE.finditer(text,a,b) if p.start()<=vague.start()<p.end()),None)
    if clause is None or actionable(clause[0]):return []
    try:stamp=datetime.fromisoformat(history[n-1]['time'])
    except (TypeError,ValueError):return None
    for m in range(n,max(0,n-3),-1):
        if m not in allowed:return None
        row=history[m-1]
        try:gap=(stamp-datetime.fromisoformat(row['time'])).total_seconds()
        except (TypeError,ValueError):return None
        if not 0<=gap<=1800:return None
        # The subject of a moved date must come from the user's own account.
        source=row['user']
        end=clause.start() if m==n and role=='user' else len(source)
        if not end:continue
        if not permits(m,'user',0,end):return None
        parts=list(_CLAUSE.finditer(source,0,end))[-3:]
        candidates=[]
        for part in parts:
            line=part[0]
            if _TOPIC_BREAK.search(line):candidates.clear()
            witness=m,'user',*part.span()
            if (actionable(line) and not (_CONDITION.search(line) or _CLOSE.search(line))
                    and len(line)<=220 and permits(*witness)):
                candidates.append(witness)
        if len(candidates)==1:return candidates
        if candidates or re.sub(r'[嗯哦好行啦啊的知道了。！？!?\s]','',source[:end]):return None
    return None


def appointment_materials(seed,history,allowed,cutoff,permits):
    """Find the item introduced earlier in the same first-person account of a handover."""
    n,role,a,b=seed
    if role!='user' or n not in allowed or not 1<=n<=cutoff or not permits(*seed):return []
    source=history[n-1][role]
    booked=source[a:b]
    anchors=[anchor for cue,anchor in _MATERIAL_RELATIONS if cue.search(booked)]
    if len(anchors)!=1 or a<5 or _TOPIC_BREAK.search(booked):return []
    start=max(0,a-520)
    for boundary in _TOPIC_BREAK.finditer(source,start,a):start=boundary.end()
    prior=[]
    for part in re.finditer(r'[^\n]+',source[start:a]):
        left,right=start+part.start(),start+part.end()
        if not (link:=anchors[0].search(part[0])):continue
        # Keep an article title or an object described in the preceding sentence
        # alongside the action. A long paragraph is cropped at sentence boundaries.
        if right-left>310:
            sentences=list(_CLAUSE.finditer(part[0]))
            where=next((i for i,s in enumerate(sentences) if s.start()<=link.start()<s.end()),None)
            if where is None:continue
            first=sentences[max(0,where-1)];last=sentences[where]
            left,right=left+first.start(),left+last.end()
        witness=(n,role,left,right)
        if right-left<=310 and permits(*witness):prior.append(witness)
    if len(prior)!=1:return []
    return prior


def _clock_fit(text,hour):
    if hour is None:
        return 0
    parts=[(r'清晨|一早|早上|早晨|上午|晨跑',6,12),
           (r'中午|午休|午饭',11,14),(r'下午|午后',13,18),
           (r'晚上|今晚|傍晚|入夜|夜跑|下班后',17,24)]
    periods=[(a,b) for pattern,a,b in parts if re.search(pattern,text)]
    if len(periods)!=1:
        return 0
    a,b=periods[0]
    if hour>=b:
        return -5
    return 5 if hour>=a-2 else 0


_TIME_POINT=re.compile(r'(?P<period>凌晨|清晨|早上|早晨|上午|中午|下午|晚上|傍晚|夜里|明早|今晚)?\s*'
                       r'(?:(?P<h24>[01]?\d|2[0-3])[:：](?P<m24>[0-5]\d)|'
                       r'(?P<hour>[零一二两三四五六七八九十\d]{1,3})点(?:(?P<half>半)|(?P<quarter>[一三])刻|'
                       r'(?P<minute>[零一二两三四五六七八九十\d]{1,3})分)?)')
_PUNCTUAL=re.compile(r'出发|发车|起飞|到站|到港|到机场|开场|开演|开幕|开考|开始检票|'
                     r'开会|集合|签到|报到|登机|接站|接机|碰面|见面|开赛')
_FLEXIBLE=re.compile(r'至|一直到|随时|有空|之后|以后|都可以|都行|期间|最晚|截止|之前|前都|'
                     r'改到|改成|改期|原定|昨天|前天|上回|上次|直到')


def elapsed_appointment(text,now,source_time=None,event_day=None):
    """Whether the time for a punctual invitation has passed, without inferring its outcome."""
    try:
        when=datetime.fromisoformat(str(now))
        if source_time:
            origin=datetime.fromisoformat(str(source_time))
            if origin.tzinfo is not None and when.tzinfo is not None:
                when=when.astimezone(origin.tzinfo)
    except (TypeError,ValueError):
        return False
    if event_day is not None and event_day!=when.date():
        return False
    clocks=list(_TIME_POINT.finditer(text))
    if len(clocks)!=1 or _FLEXIBLE.search(text):
        return False
    clock=clocks[0]
    left=re.split('[。！？；;\\n]',text[:clock.start()])[-1][-30:]
    right=re.split('[。！？；;\\n]',text[clock.end():],1)[0][:48]
    if not _PUNCTUAL.search(left+right):
        return False
    if clock['h24'] is not None:
        hour=int(clock['h24']);minute=int(clock['m24'])
    else:
        hour=_number(clock['hour'])
        if hour<=12 and clock['period'] is None:return False
        minute=(30 if clock['half'] else 15*_number(clock['quarter']) if clock['quarter'] else
                _number(clock['minute'] or '零'))
    if clock['period'] in ('下午','晚上','傍晚','夜里') and 1<=hour<12:hour+=12
    if clock['period']=='中午' and 1<=hour<=3:hour+=12
    if clock['period']=='凌晨' and hour==12:hour=0
    if not 0<=hour<24 or not 0<=minute<60:return False
    return when.hour*60+when.minute>hour*60+minute+20


def _early_notice(source,parts,index,start,end,pairs):
    """Return exact bounds covering both the booked date and its own notice request."""
    if len({day for _,day in pairs if isinstance(day,date)})!=1:
        return None
    event=source[start:end]
    def requested(clause):
        hit=_ADVANCE_NOTICE.search(clause)
        if hit is None or _NO_NOTICE.search(clause) or _CONDITION.search(clause):
            return None
        return hit
    if requested(event):
        return start,end
    if index+1>=len(parts):return None
    following=parts[index+1]
    text=following[0]
    if len(text)>56 or following.end()-start>310 or _TOPIC_BREAK.search(text):
        return None
    notice=requested(text)
    if not notice:return None
    preface=text[:notice.start()].strip()
    if not _NOTICE_PREFACE.fullmatch(preface) and not any(
            len(term)>=2 for term in _subject(preface)&_subject(event)):
        return None
    return start,following.end()


class Daybook:
    def __init__(self):
        self.dates=defaultdict(list)
        self.repeating=[]
        self.recurrence_origins=defaultdict(list)
        self.closures=[]
        self.pending_results=[]
        self.result_updates=[]
        self.origins={}

    def _origin(self,day,span,tier,phrase,event_day):
        key=(day,span)
        if key not in self.origins or self.origins[key][0]<tier:
            self.origins[key]=(tier,phrase,event_day)

    def occurrence(self,day,span):
        dated=self.origins.get((day,span))
        if dated and dated[2]!=day:  # An explicitly requested advance reminder.
            return dated
        best=dated
        for kind,value,start,tier,phrase in self.recurrence_origins.get(span,()):
            if (start<day and (day.weekday() if kind=='week' else day.day)==value
                    and (best is None or best[0]<tier)):
                best=(tier,phrase,day)
        return best

    def commitment_strength(self,day,span):
        origin=self.occurrence(day,span)
        return origin[0] if origin else 0

    def describe(self,day,span):
        item=self.occurrence(day,span)
        if not item:return ''
        _,phrase,event_day=item
        if not phrase:return ''
        if '周末' in phrase:
            return f'原文约在“{phrase}”，今天在约定的周末范围内，原话未必指定了周末哪一天。'
        note=f'原话中“{phrase}”对应{event_day.isoformat()}（星期{"一二三四五六日"[event_day.weekday()]}）。'
        return note if day==event_day else note+'双方约好提前提醒，今天是提醒日。'

    def add(self,row,resolve):
        n=row['turn']
        try:
            src_day=date.fromisoformat(row['time'][:10])
        except ValueError:
            return
        user=row['user']
        if (invitation:=pending_invitation(user)) is not None:
            a,b=(0,len(user)) if len(user)<=270 else (max(0,invitation[0]-78),min(len(user),invitation[1]+35))
            self.pending_results.append((n,src_day,a,b,_subject(user[a:b])))
        if _RESOLVED.search(user):
            previous=None
            for sentence in _CLAUSE.finditer(user):
                if _RESOLVED.search(sentence[0]):
                    a,b=sentence.span()
                    if previous and re.fullmatch(r'\s*(?:我|这次|这回)?(?:通过了|没通过|选上了|没选上|落选了)[。！!，\s]*',sentence[0]) and not _TOPIC_BREAK.search(previous[0]):
                        a=previous.start()
                    self.result_updates.append((n,a,b,_subject(user[a:b])))
                previous=sentence
        for role in ('user','assistant'):
            source=row[role]
            parts=list(_CLAUSE.finditer(source))
            def dates_in(part):
                values=resolve(part,src_day)
                return {v[3] if len(v)==5 else v[1] for v in values}
            for i,part in enumerate(parts):
                line=part[0]
                left,right=part.span()
                if i and len(line)<=27 and _DATE_FRAGMENT.search(line):
                    previous=parts[i-1]
                    if len(previous[0])<=108 and (_HARD.search(previous[0]) or _MILESTONE.search(previous[0])):
                        left=previous.start()
                        line=source[left:right]
                if _CLOSE.search(line) and role=='user' and not _CONDITION.search(line):
                    self.closures.append((n,left,right,_subject(line)))
                if len(line)<3 or _CONDITION.search(line) or _UNBOOKED.search(line+' ') or booking_still_pending(line) or re.search(r'(?:不用|不需要|别再?|不要)(?:你|再|特意)?(?:提醒|记|提起|记着)',line):
                    continue
                dated_line=_FREQUENCY.sub('每周约有一',line)
                repeating=_REPEAT.search(dated_line)
                if repeating and unowned_routine(line):
                    continue
                if (repeating and role=='user' and _REPEAT_ACTION.search(line) and not _CLOSE.search(line)
                        and not _PAST.search(line) and not re.search(r'以前|原本|曾经|过去|本来',line)):
                    weekday,monthday=repeating.groups()
                    kind='week' if weekday else 'month'
                    value='一二三四五六日'.index(weekday.replace('天','日')) if weekday else _number(monthday)
                    # A recurrence is evidenced by its own statement. A later
                    # appointment in the same message need not be due as well.
                    a,b=left,right
                    strength=5 if re.search(r'约好|答应|提醒|送来|来.{0,9}(?:送|接)|给我|我(?:得|要|负责)',line) else 2
                    self.repeating.append((kind,value,src_day,(n,role,a,b,strength,_subject(line))))
                    self.recurrence_origins[n,role,a,b].append((kind,value,src_day,strength,repeating[0]))
                birthday=_BIRTH_AGE.search(line) if role=='user' and not _AGE_ELIGIBILITY.search(line) else None
                commitment=_HARD.search(line) or _MILESTONE.search(line) or _DURATION.search(line) or _PHYSICAL.search(line) or birthday
                hard=bool(commitment)
                if not hard and not _PLAN.search(line):
                    continue
                if role=='assistant' and not re.search(r'我.{0,7}(?:答应|记着|记下|提醒)|你(?:约|说好|答应|记得|之前说)|生日',line):
                    continue
                # Bind a date to the revised clause; an explicitly superseded date is historical.
                text=dated_line
                if _SHIFT.search(text) and _PAST.search(text):
                    text=_SHIFT.split(text)[-1]
                if _PAST.search(text) and not re.search(r'改到|改成|确定是',text):
                    continue
                pairs=[]
                resolved_dates=list(resolve(text,src_day))
                for resolved in resolved_dates:
                    if len(resolved)==5:
                        _left,_right,phrase,event_day,_recurring=resolved
                    else:
                        phrase,event_day=resolved
                    if (len(resolved)==5 and isinstance(phrase,str) and _REPORTING_DAY.match(text[_right:])
                            and any(p[3]!=event_day and p[0]>=_right and p[3] is not None
                                    for p in resolved_dates if len(p)==5)):
                        continue
                    pairs.append((phrase if isinstance(phrase,str) and phrase in source else '',event_day))
                weekend=_WEEKEND.search(text)
                if weekend and not re.search(r'上(?:个)?周末|刚过的周末|上星期|每个?周末',text):
                    saturday=src_day+timedelta(days=5-src_day.weekday())
                    if (weekend['which'] or '').startswith('下'):
                        saturday+=timedelta(days=7)
                    if saturday>=src_day:
                        pairs.extend((weekend[0],saturday+timedelta(days=i)) for i in (0,1))
                for match in _REL.finditer(text):
                    step=_number(match[1])
                    if 1<=step<=31:
                        pairs.append((match[0],src_day+timedelta(days=step)))
                if not pairs:
                    for m in _BARE.finditer(text):
                        try:
                            pairs.append((m[0],src_day.replace(day=_number(m[1]))))
                        except ValueError:
                            pass
                if not pairs:continue
                notice=(_early_notice(source,parts,i,left,right,pairs) if _ADVANCE.search(line)
                        or i+1<len(parts) and _ADVANCE.search(parts[i+1][0]) else None)
                local_days={day for _,day in pairs if day}
                another_subject=(len(source)<=210 and any(
                    j!=i and (_TOPIC_BREAK.search(other[0]) or _TOPIC_BREAK.search(part[0])
                              or (other_days:=dates_in(other[0])) and other_days-local_days)
                    for j,other in enumerate(parts)))
                if len(source)<=210 and not another_subject:
                    left,right=0,len(source)
                # The date, confirmation and other qualifiers were all read from
                # this clause. The same range must be visible at retrieval time.
                # An oversized clause stays in the original archive for ordinary
                # search; a short prefix cannot authenticate the omitted suffix.
                elif right-left>1024:
                    continue
                for phrase,day in dict.fromkeys(pairs):
                    if not isinstance(day,date) or not 0<=(day-src_day).days<=400:
                        continue
                    birthday_date=bool(birthday and phrase and any(
                        (gap:=birthday.start()-match.end())>=0 and gap<=10
                        and not re.search(r'[，,。；;]',line[match.end():birthday.start()])
                        for match in re.finditer(re.escape(phrase),line)))
                    if birthday and commitment is birthday and not birthday_date:continue
                    if day==src_day and (not _TODAY_ACTION.search(line) or _CLOSE.search(line)
                                         or not (hard or _AGREED.search(line))):
                        continue
                    score=(3*hard+bool(_PLAN.search(line))+2*bool(re.search(r'生日|截止|复查|复诊|预约|约好|约了|说好|提醒',line))
                           + int((day-src_day).days>=3) + int(bool(_MILESTONE.search(line)))
                           + 2*bool(_CONCRETE.search(line)))
                    if score<2 and len(_subject(line))<14:
                        continue
                    span=n,role,left,right
                    agreed_handover=role=='user' and _AGREED.search(line) and _HANDOVER.search(line)
                    tier=(7 if agreed_handover or role=='assistant' and _PROMISED_NOTICE.search(line) else 6 if _DEADLINE.search(line)
                          else 5 if birthday_date or _SPECIFIC_APPT.search(line) or _VISITOR.search(line)
                          else 4 if re.search(r'约好|约了|答应|说好|替你记|记着|提醒我',line) else 1)
                    self.dates[day].append((*span,score,_subject(line)))
                    self._origin(day,span,tier,phrase,day)
                    if notice:
                        notify=day-timedelta(days=1)
                        notice_span=n,role,*notice
                        self.dates[notify].append((*notice_span,score+2,_subject(line)))
                        self._origin(notify,notice_span,7,phrase,day)

    def follow_up(self,day,history,allowed,cutoff,*,permits=None):
        for n,started,a,b,topic in reversed(self.pending_results):
            if n>cutoff or n not in allowed or not 2<=(day-started).days<=35:
                continue
            if permits and not permits(n,'user',a,b):
                continue
            if any(n<m<=cutoff and m in allowed and len(topic & terms)>=4
                   and any(len(t)>=3 for t in topic & terms) and (not permits or permits(m,'user',left,right))
                   for m,left,right,terms in self.result_updates):
                continue
            return [(n,'user',a,b)]
        return []

    def on(self,day,history,allowed,cutoff,*,min_strength=0,at=None,permits=None):
        choices=[]
        try:
            hour=at.hour if isinstance(at,datetime) else datetime.fromisoformat(str(at)).hour
        except (ValueError,TypeError):
            hour=None
        rows=list(self.dates.get(day,()))
        for kind,value,start,row in self.repeating:
            if start<day and (day.weekday()==value if kind=='week' else day.day==value):
                rows.append(row)
        rows=[row for row in rows if row[0]<=cutoff and row[0] in allowed and (not permits or permits(*row[:4]))]
        for n,role,a,b,strength,topic in rows:
            if n>cutoff or n not in allowed:
                continue
            if any(n<m<=cutoff and m in allowed and _same_event(topic,terms)
                   and (not permits or permits(m,'user',left,right)) for m,left,right,terms in reversed(self.closures)):
                continue
            corroborated=any(other[0]!=n and _same_event(topic,other[5]) for other in rows)
            priority=strength+int(role=='user')+2*corroborated+3*self.commitment_strength(day,(n,role,a,b))
            if priority>=min_strength:
                priority+=_clock_fit(history[n-1][role][a:b],hour)
                choices.append((priority,n,role,a,b,topic))
        choices.sort(key=lambda x:x[:5],reverse=True)
        distinct=[]
        repeats=[]
        seen=set()
        for _,n,r,a,b,topic in choices:
            span=(n,r,a,b)
            if span in seen:
                continue
            seen.add(span)
            if any(_same_event(topic,prev) for _,prev in distinct):
                repeats.append(span)
            else:
                distinct.append((span,topic))
        return ([s for s,_ in distinct]+repeats)[:6]

    def planning(self,question,now,history,allowed,cutoff,permits,resolve,closed):
        """Find known obligations on the day the speaker is making plans for."""
        if not _ARRANGE.search(question) or _OTHER_PLANS.search(question):
            return None
        try:
            today=date.fromisoformat(str(now)[:10])
        except ValueError:
            return None
        dates={r[3] if len(r)==5 else r[1] for r in resolve(question,today)}
        if len(dates)!=1:return None
        target=dates.pop()
        if not isinstance(target,date) or not 1<=(target-today).days<=120:return None
        recurring={row[:4] for kind,value,start,row in self.repeating if start<target
                   and (target.weekday()==value if kind=='week' else target.day==value)}
        sources=[]
        for span in self.on(target,history,allowed,cutoff,permits=permits):
            n,r,a,b=span
            if r!='user' or not permits(*span) or closed(span):continue
            text=history[n-1][r][a:b]
            if _OTHER_PLANS.search(text) or not _PERSONAL_SCHEDULE.search(text):continue
            origin=self.origins.get((target,span))
            if span not in recurring and (not origin or origin[2]!=target or not
                    (_AGREED.search(text) or _DEADLINE.search(text) or _SPECIFIC_APPT.search(text))):
                continue
            sources.append(span)
            if len(sources)==2:break
        return (target,sources) if sources else None

    def rewind(self,cutoff):
        self.origins={key:value for key,value in self.origins.items() if key[1][0]<=cutoff}
        for span in list(self.recurrence_origins):
            if span[0]>cutoff:
                del self.recurrence_origins[span]
        for events in (self.pending_results,self.result_updates):
            while events and events[-1][0]>cutoff:
                events.pop()
        while self.repeating and self.repeating[-1][3][0]>cutoff:
            self.repeating.pop()
        for day,rows in list(self.dates.items()):
            if rows and rows[-1][0]>cutoff:
                kept=[r for r in rows if r[0]<=cutoff]
                if kept:
                    self.dates[day]=kept
                else:
                    del self.dates[day]
        while self.closures and self.closures[-1][0]>cutoff:
            self.closures.pop()
