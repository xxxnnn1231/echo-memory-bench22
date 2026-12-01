"""Small, sourced state resolver for names, ages and residences.

Never claims to cover arbitrary NLP. Unsupported/mixed questions fall back to the
existing evidence retrieval, rather than emitting a partially answered response.
"""
from dataclasses import dataclass
import re

RELATIONS=('姐姐','妹妹','哥哥','弟弟','妈妈','爸爸','母亲','父亲','同事','朋友','妻子','丈夫')
REL='|'.join(RELATIONS)
SUBJECT=re.compile(r'我(?:的)?('+REL+r')')
CORRECTION=re.compile(r'更正|纠正|写错|说错|改成|改为|改到|改叫|搬到|搬去|现(?:在|已)(?:住|居)')
UNSAFE=re.compile(r'如果|假如|假设|梦见|梦里|打算|准备|想要|听说|据说|可能|明天|后天|下周|下个月|明年|将要|以后')
# This fast path has no tense scope or coreference model. Decline the whole
# event when clause carry-over could turn a plan/quotation into a current fact.
AMBIGUOUS=re.compile(r'以前|曾经|去年|当时|过去|另一个|另一位|有两个|有两位|说我|说他|说她|告诉我|[“”「」"]')


@dataclass(frozen=True)
class Observation:
    subject:str
    predicate:str
    value:str
    turn:int
    offset:int
    quote:str
    correction:bool


@dataclass(frozen=True)
class StateAnswer:
    text:str
    turns:tuple[int,...]


def observations(events):
    out=[]
    for e in sorted(events,key=lambda e:e.turn):
        if e.role!='user' or UNSAFE.search(e.text) or AMBIGUOUS.search(e.text):continue
        subject=None
        for m in re.finditer(r'[^，,。；;！？!?\n]+',e.text):
            clause=m.group().strip()
            if re.search(r'不是|并非|不对|不正确',clause):continue
            if re.search(r'什么|哪里|哪儿|几岁|多少|多大|(?:吗|么)$',clause):continue
            sm=SUBJECT.search(clause)
            if sm:subject=sm.group(1)
            elif re.search(r'^(?:更正一下|更正|纠正一下)?[：: ]*(?:我(?!的?(?:'+REL+r'))|本人)',clause):subject='user'
            # A correction marker may be its own comma-separated clause.
            prefix=e.text[max(0,m.start()-12):m.start()]
            correction=bool(CORRECTION.search(clause) or re.search(r'(?:更正|纠正)[，,：: ]*$',prefix))
            if not subject or UNSAFE.search(clause):continue
            name=re.search(r'(?:我叫|本人叫|(?:我的)?(?:名字|姓名)(?:是|叫|写作)|(?:姐姐|妹妹|哥哥|弟弟|妈妈|爸爸|母亲|父亲|同事|朋友|妻子|丈夫)(?:的名字)?(?:叫|是))([\u4e00-\u9fff]{2,6})$',clause)
            if name:
                # The fast path must obey the same identity guard as ingestion.
                from .extract import _formal_names
                if subject!='user' or any(n['value']==name.group(1) for n in _formal_names(clause)):
                    out.append(Observation(subject,'name',name.group(1),e.turn,m.start(),clause,correction))
            age=re.search(r'(?:今年|现在)?\s*(\d{1,3})\s*岁',clause)
            if age and not re.search(r'不是|并非|没有|不满|不到|大约|差不多|比|大了|小了|差了',clause):
                out.append(Observation(subject,'age',age.group(1),e.turn,m.start(),clause,correction))
            place=re.search(r'(?<![不没未记惦])(?:住在|住|现居|搬到|搬去)([\u4e00-\u9fff]{2,12}?)(?:了)?$',clause)
            if place and not re.search(r'不是|并非|不住|没住|从没',clause):
                out.append(Observation(subject,'residence',place.group(1),e.turn,m.start(),clause,correction))
    return out


def _subjects(q,previous=None):
    rel=[r for r in RELATIONS if r in q]
    user=bool(re.search(r'我(?:和|与|、)',q)) or (not rel and bool(re.search(r'我|本人',q)))
    result=(['user'] if user else [])+rel
    return list(dict.fromkeys(result)) or previous or ['user']


def _requests(question):
    requests=[];previous=None
    if UNSAFE.search(question):return None
    if re.search(r'称呼|昵称|外号|叫我|怎么叫|面前|私下',question):return None
    # Leave pet/cross-entity references and location-of-objects to other engines.
    if re.search(r'猫|狗|它|她的|他的|梦|如果|假设|几个|几种|不同说法',question):return None
    if re.search(r'以前|曾经|去年|当时|之前',question) and not re.search(r'更正之前|纠正之前',question):return None
    for raw in re.split(r'[，,？?。；;\n/／]|以及|并且|同时|还有',question):
        q=raw.strip()
        if not q:continue
        # Only standalone discourse markers may be ignored. Unknown requests
        # must still force fallback, including requests on a new line.
        if re.fullmatch(r'(?:请|麻烦|帮我)?(?:填个表|填表|登记一下|核对一下|回忆一下|想一下|告诉我|帮我理一下)',q):continue
        if q in ('更正之前','在更正之前','更正以后','在更正以后'):continue
        predicates=[]
        if re.search(r'叫什么|名字|姓名|全名',q):predicates.append('name')
        if re.search(r'几岁|多大|年龄',q):predicates.append('age')
        if re.search(r'住哪|住在(哪|什么)|居住|哪个城市.*住',q):predicates.append('residence')
        if not predicates:return None
        subjects=_subjects(q,previous);previous=subjects
        for subject in subjects:
            for predicate in predicates:requests.append((subject,predicate))
    return list(dict.fromkeys(requests)) or None


def resolve(question,events,cutoff=None):
    requested=_requests(question)
    if not requested:return None
    eligible=[e for e in events if cutoff is None or e.turn<=cutoff]
    # A relation label is not a unique entity ID. Do not collapse two friends
    # (or siblings/coworkers) into one authoritative state answer.
    if any(re.search(r'另一个|另一位|有两个|有两位',e.text) and
           any(s!='user' and s in e.text for s,_ in requested) for e in eligible):return None
    records=observations(eligible)
    historical=bool(re.search(r'更正之前|纠正之前|改名之前',question))
    answers=[];turns=set()
    labels={'name':'姓名','age':'年龄','residence':'住址'}
    for subject,predicate in requested:
        relevant=sorted([o for o in records if (o.subject,o.predicate)==(subject,predicate)],key=lambda o:(o.turn,o.offset))
        if not relevant:return None
        corrections=[o for o in relevant if o.correction]
        if historical:
            if not corrections:return None
            last=corrections[-1]
            relevant=[o for o in relevant if (o.turn,o.offset)<(last.turn,last.offset)]
            if not relevant:return None
        state=[]
        for o in relevant:
            if o.correction:state=[]
            if o.value not in [x.value for x in state]:state.append(o)
        if not state:return None
        who='你' if subject=='user' else '你的'+subject
        values=[o.value+('岁' if predicate=='age' else '') for o in state]
        turns.update(o.turn for o in state)
        if len(values)>1:
            answers.append(f'{who}的{labels[predicate]}有不同记录：'+ '、'.join(values)+'；没有明确更正，暂不能确定哪一项有效')
        else:
            prefix='更正之前，' if historical else ''
            answers.append(prefix+f'{who}的{labels[predicate]}是{values[0]}')
    return StateAnswer('；'.join(answers)+'。',tuple(sorted(turns)))
