"""Index attributable preferences and time-limited boundaries for everyday planning."""
from calendar import monthrange
from collections import defaultdict
from datetime import date, datetime, timedelta
import re

_FAMILY = {
    '父亲': ('我爸','爸爸','父亲','老爸'), '母亲': ('我妈','妈妈','母亲','老妈'),
    '外祖母': ('外婆','姥姥','外祖母'), '外祖父': ('外公','姥爷','外祖父'),
    '祖母': ('奶奶','祖母'), '祖父': ('爷爷','祖父'),
    '姐姐': ('姐姐','我姐'), '妹妹': ('妹妹','我妹'), '哥哥': ('哥哥','我哥'), '弟弟': ('弟弟','我弟'),
    '儿子': ('儿子',), '女儿': ('女儿',), '叔叔': ('叔叔','我叔'), '姑姑': ('姑姑','我姑'),
    '妻子': ('妻子','老婆','媳妇'), '丈夫': ('丈夫','老公'), '伴侣': ('伴侣','对象'),
}
_ALIAS = {a:owner for owner,aliases in _FAMILY.items() for a in aliases}
_KIN = re.compile('|'.join(map(re.escape,sorted(_ALIAS,key=len,reverse=True))))
_CLAUSE = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_PERSON = re.compile(r'(?:^|[，,：:]\s*)([\u4e00-\u9fff]{2,4}?)(?=(?:说(?:自己|她|他)?)?(?:对|最喜欢|特别喜欢|爱吃|喜欢吃|不吃|不能吃|从不吃|吃素|忌口|不能喝|不喝|爱喝|乳糖不耐|不碰))')
_DIET = re.compile(r'过敏|忌口|禁食|乳糖不耐|素食|吃素|吃荤|清真|不碰|口味|不耐受|爱吃|喜欢吃|不吃|'
                   r'不喝|吃不了|不能吃|不能喝|不爱吃|无辣不欢|爱喝|最爱.{0,4}(?:味|茶|饭|菜|食|鱼|肉|果|饼|糖)')
_MEAL = re.compile(r'菜谱|菜单|点菜|食材|备菜|做菜|做饭|做顿|下厨|露一手|点餐|点心|甜点|下午茶|'
                   r'吃饭|吃顿|请.{1,8}吃|带.{1,8}吃|买菜|做点什么|做哪|做什么吃|零食|订餐|选餐|吃什么|'
                   r'晚饭|早饭|午饭|晚餐|早餐|午餐|饮食|请客')
_MEAL_PLAN = re.compile(r'菜单|菜谱|备菜|点菜|点餐|订餐|下厨|露一手|做哪|做什么|怎么做|吃什么|'
                        r'买什么|选哪|挑哪|(?:准备|想做|做点|要做|打算做|给.{1,9}做).{0,12}(?:菜|餐|饭|吃|汤|甜点|点心)|'
                        r'有什么.{0,5}(?:忌口|口味)|要避开|能吃什么')
_SKIP = re.compile(r'别提|别管|不用考虑|不给|不要给|几号|几点|哪天|多少钱|花了多少|欠多少|谁请|'
                   r'以前|上次|之前那次|在哪里|在哪家|吃过没|去了没|原因是什么|对比|分别|除此以外')
_AMBIGUOUS_SOURCE = re.compile(r'[?？]|也许|要是|假如|如果|不知道|猜测|猜他|猜她|听说|好像|据说|是不是')
_BAD_NAME = re.compile(r'我|你|他|她|它|这|那|应该|听说|现在|以前|后来|有人|可能|大家|朋友|一般|我们|对方')
_GUEST = re.compile(r'(?:邀请|招待|请|约)([\u4e00-\u9fff]{2,4}?)(?=来|到|一起|去|吃)|(?:^|[，,])([\u4e00-\u9fff]{2,3})(?=要?来我家)')
_INVITATION = re.compile(r'(?:来|到)(?:我|咱)?(?:家|店|这里|这儿).{0,7}(?:吃|聚餐)|(?:请|招待).{1,10}(?:吃饭|用餐)')
_OTHER_POSSESSOR = re.compile(r'(?:他|她|你|别人|同事|朋友)的?$')
_SWITCH = re.compile(r'顺便|另外|换个|说别的|说起来|不聊这个|不想聊|对了')
_PART = re.compile(r'[^，,]+')
_DETAIL = re.compile(r'^(?:吃了|喝了|碰了|哪怕|即使|连一点|做汤也|炖汤也|也不能|也不放|会起|会长)')
_MEAL_REPLY=re.compile(r'点(?:啥|什么|哪|菜)|想好.{0,8}(?:吃|点|做)|菜谱|菜单|搭配|口味|选菜')
_PANTRY=re.compile(r'(?:冰箱|厨房|菜篮|食材|手边)(?:里|里面)?(?:现在|目前)?(?:还|只|就|剩|现)?有|(?:现有|手头的)食材')
_AMOUNT=re.compile(r'(?:[一二两三四五六七八九十半几\d]+|一小|一大)[颗根把袋只棵盒斤块片个份包]')
_GUEST_CHANGE=re.compile(r'改了|换人|不来|不请|自己吃|只给我|一个人吃|换个话题')


def _continues(now,then):
    if not now and not then:
        return True
    try:
        return 0<=(datetime.fromisoformat(now)-datetime.fromisoformat(then)).total_seconds()<=1800
    except (TypeError,ValueError):
        return False


def family_mentions(text):
    result=set()
    for m in _KIN.finditer(text):
        if not _OTHER_POSSESSOR.search(text[max(0,m.start()-4):m.start()]):
            result.add(_ALIAS[m[0]])
    return result


class RecipientFacts:
    def __init__(self):
        self.by_owner=defaultdict(list)
        self.added=[]
        self.guest_sources={}
        self.guest_times={}
        self.pronoun_sources={}

    def add(self, turn, text, when=None):
        if _MEAL.search(text):
            for line in _CLAUSE.finditer(text):
                if not _MEAL.search(line[0]) or re.search(r'[、和与]|俩|两位|几个人|[？?]',line[0]):
                    continue
                guests=family_mentions(line[0]) or {s for hit in _GUEST.finditer(line[0]) for s in hit.groups() if s and not _BAD_NAME.search(s)}
                if len(guests)==1:
                    self.guest_sources[turn]=(guests.pop(),(turn,'user',*line.span()))
                    self.guest_times[turn]=when
        previous=self.guest_sources.get(turn-1)
        if previous and not _continues(when,self.guest_times.get(previous[1][0])):
            previous=None
        if (turn not in self.guest_sources and previous and turn-previous[1][0]<=2 and _MEAL_REPLY.search(text)
                and not _SWITCH.search(text) and not family_mentions(text)
                and not re.search(r'同事|同学|朋友|邻居|另一个人',text)):
            self.guest_sources[turn]=previous
        if not _DIET.search(text):
            return
        for sentence in _CLAUSE.finditer(text):
            quote=sentence[0]
            if not 5 <= len(quote) <= 170 or not _DIET.search(quote) or _AMBIGUOUS_SOURCE.search(quote):
                continue
            clauses = list(_PART.finditer(quote))
            for index, clause in enumerate(clauses):
                diet = _DIET.search(clause[0])
                if not diet:
                    continue
                subject = clause[0][:diet.start()]
                owners = family_mentions(subject)
                antecedent = None
                if not owners:
                    match = _PERSON.search(clause[0])
                    if match and not _BAD_NAME.search(match[1]):
                        owners.add(match[1])
                if not owners and re.fullmatch(r'[她他](?:一向|特别|最|只|爱|从|一直|向来)?',subject.strip()):
                    reference=previous
                    if reference is not None:
                        owner,antecedent=reference
                        owners.add(owner)
                if len(owners) != 1 or re.search(r'(?:说|听说|问).{0,6}(?:别人|你|我|邻居|同事|朋友)', subject):
                    continue
                owner, = owners
                end = clause.end()
                for detail in clauses[index+1:]:
                    continuation=(_DETAIL.match(detail[0].strip()) or
                                  re.match(r'^(?:但(?:是)?|不过|尤其|只是|另外)',detail[0].strip()) and _DIET.search(detail[0]))
                    if not continuation or family_mentions(detail[0]):
                        break
                    end = detail.end()
                self.by_owner[owner].append((turn, sentence.start()+clause.start(),
                                             sentence.start()+end, quote[clause.start():end]))
                if antecedent is not None:
                    self.pronoun_sources[turn,sentence.start()+clause.start()]=antecedent
                self.added.append((turn,owner))

    def rewind(self, cutoff):
        self.guest_sources={n:source for n,source in self.guest_sources.items() if n<=cutoff}
        self.guest_times={n:t for n,t in self.guest_times.items() if n<=cutoff}
        self.pronoun_sources={key:source for key,source in self.pronoun_sources.items() if key[0]<=cutoff}
        while self.added and self.added[-1][0]>cutoff:
            _,owner=self.added.pop()
            self.by_owner[owner].pop()
            if not self.by_owner[owner]:
                del self.by_owner[owner]

    def owners(self, text, allowed, cutoff):
        owners=family_mentions(text)
        for run in re.findall(r'[\u4e00-\u9fff]+',text[:220]):
            for start in range(len(run)):
                for size in (2,3,4):
                    piece=run[start:start+size]
                    if (len(piece)==size and piece not in _FAMILY and piece not in owners
                            and any(n <= cutoff and n in allowed for n, *_ in self.by_owner.get(piece, ()))):
                        owners.add(piece)
        return owners

    def for_meal(self, question, previous, allowed, cutoff,*,planning=False):
        if (_SKIP.search(question) or not (planning or _MEAL_PLAN.search(question) or _INVITATION.search(question))
                or not _MEAL.search(question+' '+previous)):
            return []
        owners=self.owners(question, allowed, cutoff)
        if not owners and previous and not _SWITCH.search(question):
            owners=self.owners(previous, allowed, cutoff)
        if len(owners)!=1:
            return []
        owner,=owners
        spans=[]
        seen=set()
        for n,a,b,quote in reversed(self.by_owner.get(owner,())):
            if n>cutoff or n not in allowed or quote in seen:
                continue
            source=self.pronoun_sources.get((n,a))
            if source is not None and source[0] not in allowed:
                continue
            seen.add(quote)
            spans.append((n,'user',a,b))
            if source is not None and source not in spans:
                spans.append(source)
            if len(spans)>=3:
                break
        return sorted(spans)

    def meal_thread(self, question, previous, allowed, cutoff):
        ingredients=bool(_PANTRY.search(question) and len(_AMOUNT.findall(question))>=2)
        if not (_MEAL_PLAN.search(question) or ingredients) or _SKIP.search(question) or _SWITCH.search(question):
            return []
        direct=self.owners(question,allowed,cutoff)
        if direct:
            return self.for_meal(question,'',allowed,cutoff)
        for message in reversed(previous):
            if _SWITCH.search(message) or _GUEST_CHANGE.search(message):
                break
            if _MEAL.search(message) and self.owners(message,allowed,cutoff):
                return self.for_meal(question,message,allowed,cutoff,planning=ingredients)
        return []


_RANGE = re.compile(r'(?:只|尽量|大多|主要|只能|都在|就在).{0,20}(?:附近|周边|一带|这片|这一片)|'
                    r'(?:别|不用|不要)(?:再|给我|专门|特意|帮我)*(?:推荐|推给我|推).{0,8}(?:远|跨区)|'
                    r'(?:别|不用|不要).{0,8}(?:推荐|推给我).{0,8}(?:远|跨区)|(?:太远|远一点)的.{0,6}(?:别|不用|不想)')
_PERIOD = re.compile(r'(?:接下来|今后|未来|往后|这|后面)([一二两三四五六七八九十\d]{1,2})个?(天|周|星期|礼拜|月)|本月|这个月|本周|这周|这个星期')
_RELEASE = re.compile(r'不再.{0,8}(?:限于|限制|局限)|(?:活动范围|出行).{0,6}(?:恢复|不受限)|(?:我现在|我已经|现在我).{0,6}(?:能|可以)(?:跑|走|去)远')
_VENUE = re.compile(r'餐厅|馆子|咖啡[馆店]|甜品店|饭[店馆]|小吃|餐馆|家店|店铺|逛街|去哪里吃|去哪[里儿]?吃|'
                    r'找(?:家|个|一[家处])|公园|步道|去踏青|逛展|吃顿|吃一顿|出门.{0,7}(?:逛|吃)|'
                    r'(?:地点|去处)|出去.{0,5}(?:吃|犒劳|转转)|周末去(?:哪|玩)')
_DECIDE = re.compile(r'推荐|挑|选|哪里|哪[家儿里]|去哪|找|想吃|想去|想找|打算.{0,9}(?:出去|出门)|帮我订')
_OTHER_TRIP = re.compile(r'网店|网上|网购|商城|外卖|网路|小说|电影推荐|朋友想|给(?:他|她|朋友|同事).{0,6}(?:选|找|推荐)|我不去|不想出门')


def _period_end(match, start):
    value,unit=match.groups()
    if value is None:
        if '月' in match[0]:
            return date(start.year,start.month,monthrange(start.year,start.month)[1])+timedelta(days=1)
        return start+timedelta(days=7-start.weekday())
    from .daybook import _number
    n=_number(value)
    if not n or not 1<=n<=60:
        return None
    if unit!='月':
        return start+timedelta(days=n if unit=='天' else 7*n)
    years,month=divmod(start.year*12+start.month-1+n,12)
    return date(years,month+1,min(start.day,monthrange(years,month+1)[1]))


class OutingLimits:
    """Keep the source of an explicit local outing restriction and its exclusive end date."""
    def __init__(self):
        self.changes=[]

    def add(self, turn, text, when):
        period=_PERIOD.search(text)
        released=_RELEASE.search(text)
        if not released and (not period or not _RANGE.search(text) or '我' not in text):
            return
        if re.search(r'假如|要是|如果|[？?]|我(?:朋友|同事|邻居|爸|妈|姐|哥)(?:最近|接下来|这|未来)',text):
            return
        try:
            start=date.fromisoformat(when[:10])
        except (ValueError,TypeError):
            return
        if released:
            self.changes.append((turn,start,None,None))
            return
        bound=_RANGE.search(text)
        left=min(period.start(),bound.start())
        right=max(period.end(),bound.end())
        a=max((text.rfind(ch,0,left) for ch in '。！？\n'),default=-1)+1
        stop=re.search(r'[。！？\n]',text[right:])
        b=right+stop.end() if stop else len(text)
        end=_period_end(period,start)
        if end and 5<=b-a<=240:
            self.changes.append((turn,start,end,(turn,'user',a,b)))

    def find(self,question,previous,now,allowed,cutoff):
        if not _DECIDE.search(question) or _OTHER_TRIP.search(question):
            return []
        context=question
        if not _VENUE.search(context) and re.search(r'两家|几家|哪家|哪[里儿]|挑|选|那就',question) and not _SWITCH.search(question):
            context+=' '+previous
        if not _VENUE.search(context) or _OTHER_TRIP.search(context):
            return []
        try:
            today=date.fromisoformat(now[:10])
        except (ValueError,TypeError):
            return []
        for turn,start,end,span in reversed(self.changes):
            if turn<=cutoff and turn in allowed and start<=today:
                return [span] if end and today<end else []
        return []

    def rewind(self,cutoff):
        while self.changes and self.changes[-1][0]>cutoff:
            self.changes.pop()

