"""Bind a brief first-person outcome to the single task in the preceding question."""
from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime
import re

from .conversation_focus import _QUOTED
from .word_search import terms


_LINE=re.compile(r'[^。！？!?\n；;]+[。！？!?；;]?')
_ASK=re.compile(r'(?:了[没吗么]|好了?没|有没有|是否|到底|进展|结果|了吗|还没|后来|没.{0,4}成|'
                r'([交贴修发签付送寄还订换办领收做])没\1)')
_VERBS=re.compile(r'交|办|寄|发|付|签|还|装|修|换|领|退|订|预订|送|做|拿|取|买|收|修理|维修|结清|解决')
_OPERATIONS=tuple(re.compile(s) for s in (r'交|寄|递|发送|发出|送到|收到|签收',r'维修|修好|修过|修了|修完|修得|修没',
                   r'安装|装好|组装|装上',r'归还|还回|还给|还没还|还了|退还',r'付款|付清|还款|结清|缴费',
                   r'下单|买[过到好完了]|订购|预订',r'取[件走到完了]|领取|拿到'))
_NEGATIVE=re.compile(r'还没|仍没|没(?:有)?(?:[交办寄发付签还装修换领退订送做拿取买收]|成|弄好|搞定)|暂时没|未能|没成功')
_POSITIVE=re.compile(r'(?:[交办寄发付签还装修换领退订送做拿取买收](?:好了?|完了?|齐了?|妥了?|成了?|清了?|到了?|回去了?)|'
                     r'弄好|搞定|办妥|完成|付清|结清|送达|签收|办好了)[了啦哟的]?(?:[，,。！!～\s]|$)')
_INFERRED=re.compile(r'应该|可能|大概|估计|好像|听说|据说|如果|也许|打算|准备要|明天就|等.{0,9}就|'
                     r'([他她]|同事|朋友).{0,7}(?:说|声称|已经弄好)|[？?]')
_RESPONSE=re.compile(r'^\s*(?:嗯+|是的|对[啊呀的]?|[刚昨今]才?|已经|顺利|终于|我|那个|这个|这件|那件|早就|还没|仍没|没|'
                     r'弄好|搞定|完成|[交办寄发付签还装修换领退订送做拿取买收])')
_MORE=re.compile(r'^(?:对了|顺便|另外|换个话题|至于)|[，,](?:另外|对了|还有一件|不过我[爸妈姐弟])')
_OTHER_ACTOR=re.compile(r'(?:^|[，,])\s*(?:我(?:的)?(?:爸|妈|姐|妹|哥|弟|同事|朋友|同学|邻居|室友)|[他她]们?|别人|朋友|邻居|同事)')
_HISTORIC=re.compile(r'最初|起初|当时打算|原来说好|怎么答应|哪天答应')
_CHANGED=re.compile(r'重做|重交|重新|打回|退回|又坏了|另约|改期|撤销|取消|没成功|更正|弄错|说错|记错|还得再')
_FILL=re.compile(r'怎样|怎么|后来|现在|到底|你那边|情况|结果|当时|以前|刚才|已经|还没|有没有|办好了?|弄好了?|修好了?|'
                 r'交好了?|了没有|好了吗|好吗|提醒我|交给|给我|什么时候|是不是|没弄好|那一?件|这一?件')
_STOP={'完成','最后','事情','一下','你说','自己','你们','那边','这个','那个','这次','最近','上次','明天','今天',
       '昨天','知道','记得','确认','送到','搞定','有没有','有了','说好','答应','方便','怎么样','有没有','进展','好了','到时候'}


def _topics(text):
    return frozenset(w for w,v in terms(_FILL.sub(' ',text)).items() if len(w)>1 and v>=.78 and w not in _STOP)


def _same(left,right):
    shared=sorted(left&right,key=len,reverse=True)
    return bool(shared and (len(shared[0])>=3 and not re.search(r'员$|负责人|经办人|经理|老师|办公室|工作室',shared[0])
                            or any(w not in shared[0] for w in shared[1:])))


@dataclass(frozen=True)
class Outcome:
    subject: frozenset
    operations: frozenset
    parent: tuple
    reply: tuple
    done: bool


class ResolutionReplies:
    def __init__(self):
        self.rows=[]
        self.changes=[]

    def add(self,row,history):
        n=row['turn']
        user=row['user']
        if self.rows and _CHANGED.search(user):
            for part in _LINE.finditer(user):
                if _CHANGED.search(part[0]) and not (_QUOTED.search(part[0]) or _INFERRED.search(part[0])):
                    self.changes.append(((n,'user',*part.span()),_topics(part[0])))
        if n<2 or not history[n-2] or not 1<len(user.strip())<=230:return
        prev=history[n-2]
        try:gap=(datetime.fromisoformat(row['time'])-datetime.fromisoformat(prev['time'])).total_seconds()
        except (TypeError,ValueError):return
        if not 0<=gap<=1800:return
        prompt=prev['assistant']
        questions=[p for p in _LINE.finditer(prompt) if _ASK.search(p[0]) and _VERBS.search(p[0]) and p[0].endswith(('？','?'))]
        if len(questions)!=1:return
        parent=questions[0]
        if len(prompt)-parent.end()>70 or _QUOTED.search(parent[0]) or len(re.findall('[吗么]',parent[0]))>1:return
        part=next(_LINE.finditer(user),None)
        if not part or not _RESPONSE.search(part[0]) or _INFERRED.search(part[0]) or _MORE.search(part[0]) or _QUOTED.search(part[0]):return
        negative=_NEGATIVE.search(part[0])
        positive=next((m for m in _POSITIVE.finditer(part[0])
                       if not negative or not negative.start()<=m.start()<negative.end()),None)
        if bool(negative)==bool(positive):return
        match=negative or positive
        if _OTHER_ACTOR.search(part[0][:match.start()]):return
        topic=_topics(parent[0])
        if not topic:return
        ops=frozenset(i for i,pattern in enumerate(_OPERATIONS) if pattern.search(parent[0]))
        self.rows.append(Outcome(topic,ops,(n-1,'assistant',*parent.span()),(n,'user',*part.span()),bool(positive)))

    def _latest(self,text,allowed,cutoff,permits):
        if not self.rows:return None
        subject=_topics(text)
        ops={i for i,pattern in enumerate(_OPERATIONS) if pattern.search(text)}
        end=bisect_right(self.rows,cutoff,key=lambda record:record.reply[0])
        for record in reversed(self.rows[:end]):
            if not _same(subject,record.subject):continue
            if ops and record.operations and not (ops&record.operations):continue
            if not all(span[0] in allowed and permits(*span) for span in (record.parent,record.reply)):continue
            if any(record.reply[0]<span[0]<=cutoff and span[0] in allowed and _same(record.subject,changed) and permits(*span)
                   for span,changed in self.changes):return None
            return record
        return None

    def lookup(self,question,allowed,cutoff,permits):
        if not _ASK.search(question) or _HISTORIC.search(question):return None
        return self._latest(question,allowed,cutoff,permits)

    def completed(self,span,history,allowed,cutoff,permits):
        if not self.rows:return False
        n,r,a,b=span
        record=self._latest(history[n-1][r][a:b],allowed,cutoff,permits)
        return bool(record and record.done and n<=record.parent[0])

    def rewind(self,cutoff):
        del self.rows[bisect_right(self.rows,cutoff,key=lambda record:record.reply[0]):]
        del self.changes[bisect_right(self.changes,cutoff,key=lambda record:record[0][0]):]
