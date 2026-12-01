"""Remember an explicit, time-limited agreement about conversational focus."""
from dataclasses import dataclass
from datetime import date, datetime
import re

_STATEMENT = re.compile(r'[^。！？!?；;\n]+[。！？!?；;]?')
_CLAUSE = re.compile(r'[^，,。！？!?；;\n]+')
_FOCUS = re.compile(r'(?:只|就只|只想)(?:谈|说|讲|聊)(?:正事|工作|学习|眼前的事)|'
                    r'(?:先别|别再|少|不要|不想|不用)(?:跟我)?(?:闲聊|闲扯|扯闲篇|聊闲篇|聊闲话|聊题外话)')
_REPORTED = re.compile(r'["“”「」『』？?]|(?:听说|如果|假设|说不定)|(?:同事|朋友|别人|他|她).{0,8}(?:说|要求|希望)')
_QUOTED = re.compile(r'“[^”]*(?:”|$)|「[^」]*(?:」|$)|『[^』]*(?:』|$)|"[^"]*(?:"|$)')
_DENIAL = re.compile(r'不是|并非|不表示|不代表|不意味着|没说|不用非得|没有要求')
_DONE = re.compile(r'交付|付印|送审|提交|上交|交稿|交图|交卷|定稿|完稿|验收|完工|收尾|结束|完成|考完|答辩')
_BEFORE = re.compile(r'([^，,。！？；\n]{1,26}?)(?:之前|以前|前)(?=[，,。！；\s]|咱|我们|只|先|白天|日间|上午|下午|晚上|$)')
_PREFIX = re.compile(r'^(?:一直|直到|到|等|把|这次|这回|咱们|我们|我|那个|这个)+')
_TENSE = re.compile(r'还没|没有|没能|不能|尚未|计划|打算|明天|后天|准备|下周|如果|要是|也许|可能|预计|快要|等.{0,10}再')
_RELEASE = re.compile(r'(?:现在|以后|接下来|已经)(?:又|也|就)?(?:可以|能)(?:恢复|继续|重新)?'
                      r'(?:闲聊|聊闲篇|聊点别的|聊题外话)|(?:可以)?恢复闲聊|'
                      r'(?:只聊正事|不闲聊|不聊闲话)(?:的)?(?:约定|规矩|限制).{0,8}(?:取消|作废|解除|先放一放)')
_WORK_ASIDE = re.compile(r'工作|交稿|批注|图纸|班表|排班|对账|备课|改稿|报表|加班|校对|交卷')
_LIGHT_TONE = re.compile(r'哈哈|嘿嘿|开个?玩笑|笑死|笑出声|搞笑|逗死')
_INTERRUPT = re.compile(r'[?？]|想聊|聊点别的|帮我|你说|给我|该不该|要不要|怎么|如何|请教|想问|'
                        r'记得|拿不准|安慰我|听我说|不知道.{0,12}办|接着(?:讲|聊)|陪我|怎么办')
_THIS_ONLY = re.compile(r'只(?:用|要|需|需要|想让你)?(?:回答|答|说|讲)(?:我)?(?:这[一]?个|这[一]?题|这一问|眼前这题)|'
                        r'就题(?:作答|回答)|只说答案|别扯(?:别的|远了)|不用(?:联系|结合)(?:我|之前|以前|个人)')
_HISTORY_REQUEST = re.compile(r'以前|从前|之前|上次|那(?:次|家|笔|本|份|件|天)|刚才|记得|记不清|记不住|'
                              r'答应|约好|约了|约定|提醒我|我叫|我(?:自己)?的(?:生日|名字|昵称|偏好|习惯)|'
                              r'我(?:是|有|用|过|买|借|说|提|放|存|喜欢|选|选过|和谁|跟谁).{0,12}(?:谁|什么|哪|几|多少)|'
                              r'我(?:家|妈|爸|姐|哥|妹|弟|同事|朋友|对象|室友)|我们(?:聊|说|谈|约)')
_MEDIA = re.compile(r'(?:新闻|报道|纪录片|电影|小说|电视剧|故事里)')
_COMFORT = re.compile(r'安慰|说.{0,14}(?:心里舒服|好受一点|宽心)|陪我缓|哄哄我|陪我待')
_SUPPLIED_TRANSLATION = re.compile(r'(?:这[句段]话|这(?:段|句)文字|下面这[句段]|这段原文).{0,15}(?:译成|翻译)|'
                                   r'(?:翻译|译成).{0,18}(?:下面这[段句]|这[句段]话)')
_GENERAL_KNOWLEDGE = re.compile(r'(?:字|成语|词语|单词).{0,10}(?:怎么读|几[个笔]?画|什么偏旁|什么部首|拼音|什么意思)|'
                                r'(?:偏旁|部首|笔画数).{0,5}(?:是|几|多少)|'
                                r'(?:面积|周长|体积|均值|方差|斜率|概率).{0,14}(?:怎么[算计]|如何[算计]|公式)|'
                                r'(?:解释|讲解|说明).{0,25}(?:概念|定义|原理)|'
                                r'(?:通常|一般|日常).{0,15}(?:怎么|如何|什么办法|什么方法).{0,9}(?:清洁|清洗|清理|去除|保存)|'
                                r'(?:清洁|清洗|清理|保存).{0,10}(?:一般|通常).{0,8}(?:怎么|如何|什么方法)')


def self_contained_request(question):
    """Respect a request that can be answered entirely within the current message."""
    outside=_QUOTED.sub(' ',question)
    if (re.search(r'不想(?:解释(?:原因)?|说(?:原因|为什么)|谈(?:原因|为什么))',outside)
            and re.search(r'陪我(?:坐|待|呆|静)|安静地?陪|就陪陪我',outside)
            and not re.search(r'帮我回忆|提醒我|你还记得',outside)):
        return True
    if (re.match(r'^\s*(?:那|所以)?为什么',outside) and re.search(r'(?:这(?:个说法|个道理|种说法)?|是)(?:有道理|靠谱|真的|对的)吗',outside)
            and not re.search(r'记得|记不清|我(?:妈|爸|家|们|以前|那次).{0,14}(?:怎么说|为什么|哪[天个]|什么时候)|从前.{0,10}那次',outside)):
        return True
    if _HISTORY_REQUEST.search(outside):return False
    return bool(_THIS_ONLY.search(outside) or _MEDIA.search(outside) and _COMFORT.search(outside)
                or _GENERAL_KNOWLEDGE.search(outside)
                or _SUPPLIED_TRANSLATION.search(outside) and (_QUOTED.search(question) or re.search(r'[：:]\s*\S',question)))


@dataclass(frozen=True)
class Agreement:
    source: tuple
    day: date
    hours: tuple
    same_day: bool
    subject: str
    action: str


def _agreement(line, when):
    focus=_FOCUS.search(line)
    if not focus or _REPORTED.search(line) or _DENIAL.search(line[:focus.start()]) or _RELEASE.search(line):
        return None
    period=re.search(r'日间|白天|上午|下午|今晚|晚上',line[:focus.start()])
    hours={'日间':(6,18),'白天':(6,18),'上午':(0,12),'下午':(12,18),'今晚':(18,24),'晚上':(18,24)}
    same_day=bool(re.search(r'今天|今日|今晚',line))
    limit=_BEFORE.search(line)
    name=action=''
    if limit:
        phrase=_PREFIX.sub('',limit[1])
        end=_DONE.search(phrase)
        if end:
            name=(phrase[:end.start()]+phrase[end.end():]).strip()
            action=end[0]
            if not name and action in ('结束','完成','收尾','提交','交付','验收'):
                action=''
    if not same_day and not action:
        return None
    return when.date(),hours.get(period[0] if period else '',(0,24)),same_day,name,action


class FocusAgreements:
    def __init__(self):
        self.agreements=[]
        self.closures=[]

    def add(self, turn, text, stamp):
        if not self.agreements and not _FOCUS.search(text):
            return
        try:
            when=datetime.fromisoformat(stamp)
        except (ValueError,TypeError):
            return
        quotations=[hit.span() for hit in _QUOTED.finditer(text)]
        for match in _STATEMENT.finditer(text):
            if any(a<match.end() and match.start()<b for a,b in quotations):
                continue
            line=match[0]
            span=(turn,'user',*match.span())
            if params:=_agreement(line,when):
                self.agreements.append(Agreement(span,*params))
            if _REPORTED.search(line):
                continue
            for part in _CLAUSE.finditer(line):
                literal=part[0]
                if _TENSE.search(literal) or _DENIAL.search(literal):
                    continue
                release=bool(_RELEASE.search(literal))
                if not release and not _DONE.search(literal):
                    continue
                closure=(turn,'user',match.start()+part.start(),match.start()+part.end())
                for earlier in self.agreements:
                    if earlier.source[0]>=turn:
                        continue
                    if (release or earlier.action and earlier.action in literal
                            and earlier.subject in literal and re.search(r'已(?:经)?|终于|总算|好了|完了|了(?:$|[啊啦])',literal)):
                        self.closures.append((earlier.source,closure))

    def current(self,question,intent,now,allowed,cutoff,permits):
        aside=intent=='context' and _WORK_ASIDE.search(question) and _LIGHT_TONE.search(question)
        if (not self.agreements or intent not in ('social','situational') and not aside
                or _INTERRUPT.search(question) or _RELEASE.search(question)):
            return None
        try:
            when=datetime.fromisoformat(str(now))
        except (TypeError,ValueError):
            return None
        def visible(span):
            return span[0]<=cutoff and span[0] in allowed and permits(*span)
        for item in reversed(self.agreements):
            if not visible(item.source) or when.date()<item.day:
                continue
            if item.same_day and when.date()!=item.day or not item.hours[0]<=when.hour<item.hours[1]:
                continue
            if any(source==item.source and visible(closed) for source,closed in self.closures):
                continue
            return item.source
        return None

    def rewind(self,cutoff):
        self.agreements=[item for item in self.agreements if item.source[0]<=cutoff]
        self.closures=[pair for pair in self.closures if pair[1][0]<=cutoff]
