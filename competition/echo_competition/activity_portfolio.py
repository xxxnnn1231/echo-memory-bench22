"""Index attributable records of repeated activities; read back the original passages."""
from bisect import bisect_right
from collections import defaultdict
import re

from .conversation_focus import _QUOTED


_SENTENCE=re.compile(r'[^。！？!?\n；;]+[。！？!?；;]?')
_TITLE=re.compile(r'《[^》\n]{1,42}》')
_MONEY=re.compile(r'[零一二两三四五六七八九十百千万\d.点]+(?:多|来)?(?:块(?:钱)?|元|圆|毛钱)|[¥￥]\s*\d')
_MONEY_TEXT=re.compile(r'欠款|欠账|欠债|借款|借钱|那笔钱|这笔钱|那笔款|垫钱|还钱|钱款')
_NUM=r'[零一二两三四五六七八九十百千万\d]'
_BARE_CASH=re.compile(rf'(?:借(?:了他|了她|出去|走了?|了)?|差|垫(?:了|的)?|欠[他她](?:的)?){_NUM}{{1,12}}(?!{_NUM}|[把本支台套张辆件支册个瓶卷小时天周页人])')
_CASH_CONTEXT=re.compile(r'钱|现金|[车路餐运]费|到付|交.{0,6}(?:费|租|电|网)|押金|工资|薪|报销|转(?:账|了|给|过去)|发了红包|还我|月底.{0,6}还')
_CASH_SHORT=re.compile(r'我[^，。；]{0,8}(?:没带|忘带|忘了带|不够|没拿).{0,8}(?:现金|钱包|钱)|'
                       r'只收现金[^。！？]{0,25}我[^，。；]{0,7}(?:忘带|没带)')
_DEFERRED=re.compile(r'(?:下(?:次|回)|回头|改天|过(?:两|几|三)天)[^，。；]{0,9}(?:结[账帐]?|补[上款]?|付[钱款]?)|'
                     r'(?:先|暂时)(?:赊[账帐了]?|记[账帐]|欠着)')
_CREDIT_SETTLED=re.compile(rf'(?:^|[，,；;])\s*(?:(?:我|昨天|今天|后来|周末|刚好|顺路|回去|去|已经|终于|刚)){{0,6}}'
                           rf'(?:补[了上]|补交了|补付了|结清了){_NUM}+(?:块钱?|元)(?=$|[\s，,。！？；;])')
_ADVANCER=re.compile(r'(?:^|[，,；;])\s*(?:(?:后来|当时|幸好|还好))?(?P<party>[\u3400-\u9fff·]{2,8}?)'
                     r'(?:先|又|刚|曾|已经|也){0,3}(?:替|帮|给)我(?:先)?垫(?:了|的|付)?')
_TRANSFER=re.compile(rf'转(?:了|给(?:了)?)(?P<party>[\u3400-\u9fff·]{{2,8}}?)(?P<amount>{_NUM}+)(?:块钱?|元)?(?=$|[\s，,。！？；;])')
_REPORT_MONEY=re.compile(r'工资|薪水|发薪|报销|到账|还款|还钱|上次的|之前欠|补上|补给')
_DIFFERENT_PAYMENT=re.compile(r'订金|定金|预付|预交|另(?:一)?笔|代购|分摊|礼金|份子钱|压岁钱|货款|买.{0,8}用的')
_AMOUNT_AFTER=re.compile(rf'(?:垫(?:了|的|付)?|合计|总共|一共)\s*(?P<amount>{_NUM}+)')
_OUT=re.compile(r'我(?:又|也|还|先|就|曾|才|刚|已经|当时|当场|临时|之前|之前还){0,3}'
                r'(?:借(?:出|给)|(?:替|帮|给)[^，。；]{1,10}?垫)|(?:找|向|跟|问)我借(?:了|走)|'
                r'(?:我把|我拿)[^，。；]{1,18}借给|我借了[他她].{1,28}还我|'
                r'(?:找|向|跟|问)我借.{1,50}我.{0,5}转(?:给|了|过去)')
_IN=re.compile(r'(?:借给|借了给|转借给|借予)我|(?:给|替|帮)我(?:先)?垫|'
               r'我(?:又|还|先|曾|当时|已经){0,2}(?:向|找|跟|问)[^，。；]{1,12}借(?:了|到|来)|我欠(?:着|过|了)|'
               r'我(?:把|又|还)?欠[他她](?:的)?[零一二两三四五六七八九十百千万\d]|(?:我刚?|我已经)转钱给.{1,12}欠[他她]')
_PAID_TO_ME=re.compile(r'还(?:钱)?给我|把[^，。；]{1,14}还我|还了我|还我(?:了|的|那|这|[零一二两三四五六七八九十百千万\d])')
_I_REPAID=re.compile(r'我(?:也|还|就|才|都|又|刚|已经|今天|后来|当时|终于|这次){0,3}'
                     r'(?:还(?:钱)?给|把[^，。；]{1,18}还(?:清了|给)|还清了)')
_UNREAL=re.compile(r'要是|如果|假设|假如|打个比方|以后有空|打算|准备要|本来想|想(?:再)?借|拒绝|没(?:有)?借|不(?:再|会|肯)?借|'
                   r'听说|据说|有人说|(?:[他她]|同事|朋友|邻居|老师).{0,2}说[，,：:]|[?？]')
_OTHER_READER=re.compile(r'(?:[他她](?:们)?|同事|朋友|同学|我(?:的)?(?:姐|妹|哥|弟|爸|妈|父亲|母亲|室友|同桌|同事))'
                        r'(?:[^，。；《]{0,7}|把《[^》]{1,42}》[^，。；]{0,5})(?:在读|在看|读|看完|看过|翻完)')
_READ=re.compile(r'(?:在|正|开始|晚上|睡前|睡觉前|又|接着|继续|重新)(?:看|读|翻)|'
                 r'读(?:的|到|过|了|完|着|书)|看(?:到第|过|完了|完啦|了一半)|翻到第|(?:第|到)[零一二两三四五六七八九十百千万\d]+页')
_MY_BOOK_OUT=re.compile(r'我(?:把|将)?[^。；]{0,46}(?:借给|借出)|(?:找|跟|向|问)我借(?:走|了)|还(?:书)?给我|'
                        r'《[^》]{1,42}》(?:已经|后来|昨天)?借给')
_BOOK_FOLLOW=re.compile(r'^(?:(?:[，, ]|于是|后来|然后|当时|结果|放着也是放着[，,]|我){0,5}'
                        r'(?:把它|把书|把那本|这本|那本|全书|(?:[他她]说)?(?:月底|下周|周[一二三四五六日天]|这周).{0,16}(?:拿回来|还书|还给我)|读到第))')
_COLLECT=re.compile(r'一共|总共|合计|加起来|几(?:笔|回|本|样|次)|哪(?:些|几|一笔|一回)|'
                    r'按(?:先后|顺序|时间)|第[零一二两三四五六七八九十\d]+[本笔次回样]|'
                    r'最(?:少|多|小|大|厚|薄|快|慢|靠后)|哪边|差多少|盘[盘点]|清一清|各是|都有哪些|分别')
_ASK_OUT=re.compile(r'借(?:了)?出去|借给(?:别人|人家|其他人|他人|人的)|我借给|我.{0,8}(?:替|给|帮)别人垫')
_ASK_IN=re.compile(r'借给我|我欠|我(?:从|跟|向|找).{1,10}借|别人.{0,6}(?:帮我|给我|替我)垫|欠别人的')
_BOOKS=re.compile(r'书|哪[一几]本|这几本|几本')
_OTHERS_IOU=re.compile(r'借条|欠条|借据|欠据|(?:纸条|便条|字条|收条)[^。！？]{0,38}(?:写着欠|欠款|借款)')
_PARTY_MARK=re.compile(r'(?:[小老阿][\u3400-\u9fff]|(?:我(?:的)?(?:室友|同学|邻居|同事)|[\u3400-\u9fff]{2,3}(?:老师|师傅)))'
                       r'(?=(?:当天|刚才|今天|昨天|当时|特意|刚|来|拿|到|给|在|递|把|找|跑|跟|问|手写|写|又|塞))')
_UNCLEAR_PARTY=re.compile(r'他们|她们|两人|二人|一起|要是|假如|听说|据说|猜|可能|如果|不是|没(?:有)?(?:收|给|写)|[?？]')


def _requested(question):
    if not _COLLECT.search(question):return ()
    if _BOOKS.search(question):
        if re.search(r'借出|借给|借走|还书|催.{0,12}还',question):return ('book_out',)
        if re.search(r'睡前|读|看完|翻完|页数|看过',question):return ('reading',)
        return ()
    if not re.search(r'钱|欠账|欠债|借款|数额|金额|清账',question):return ()
    sides=[]
    if _ASK_OUT.search(question) or re.search(r'少借钱给人',question):sides.append('out')
    if _ASK_IN.search(question):sides.append('in')
    return tuple(sides)


def _kinds(text):
    kinds=set()
    if _TITLE.search(text):
        start=_UNREAL.search(text)
        factual=text[:start.start()] if start else text
        if _READ.search(factual) and not _OTHER_READER.search(factual):kinds.add('reading')
        if _MY_BOOK_OUT.search(factual):kinds.add('book_out')
    if _UNREAL.search(text):return kinds
    if _CASH_SHORT.search(text) and _DEFERRED.search(text) or _CREDIT_SETTLED.search(text):
        kinds.add('in')
    if _MONEY.search(text) or _MONEY_TEXT.search(text) or (_BARE_CASH.search(text) and _CASH_CONTEXT.search(text)):
        if _OUT.search(text) or _PAID_TO_ME.search(text):kinds.add('out')
        if _IN.search(text) or _I_REPAID.search(text):kinds.add('in')
    return kinds


def _integer(text):
    if text.isascii() and text.isdecimal():return int(text)
    numbers=dict(zip('零一二三四五六七八九',range(10)));numbers['两']=2
    units={'十':10,'百':100,'千':1000}
    total=part=value=0
    for ch in text:
        if ch in numbers:value=value*10+numbers[ch]
        elif ch in units:
            part+=(value or 1)*units[ch];value=0
        elif ch=='万':
            total+=(part+value or 1)*10000;part=value=0
        else:return None
    return total+part+value


class ActivityPortfolio:
    """Per-user source lists are append-only within a history branch."""
    def __init__(self):
        self.entries=defaultdict(list)
        self.advances=defaultdict(list)
        self.followups=[]
        self.receipts={}

    def add(self,turn,text):
        if not (_TITLE.search(text) or _MONEY.search(text) or _MONEY_TEXT.search(text) or _BARE_CASH.search(text)
                or _DEFERRED.search(text) or _TRANSFER.search(text)):return
        quoted=[match.span() for match in _QUOTED.finditer(text)]
        sentences=list(_SENTENCE.finditer(text))
        for i,sentence in enumerate(sentences):
            if any(a<sentence.end() and sentence.start()<b for a,b in quoted):continue
            if len(sentence[0])>320:continue
            end=sentence.end()
            if len(_TITLE.findall(sentence[0]))==1:
                for after in sentences[i+1:i+3]:
                    if (end!=after.start() or after.end()-sentence.start()>320 or
                            any(a<after.end() and after.start()<b for a,b in quoted) or
                            not _BOOK_FOLLOW.search(after[0]) or _TITLE.search(after[0])):break
                    end=after.end()
            excerpt=text[sentence.start():end]
            kinds=_kinds(excerpt)
            span=(turn,'user',sentence.start(),end)
            for kind in kinds:
                self.entries[kind].append(span)
            if 'out' in kinds and i and re.match(r'\s*[他她](?!们)',excerpt):
                prev=sentences[i-1]
                if (len(prev[0])<=160 and not text[prev.end():sentence.start()].strip()
                        and _OTHERS_IOU.search(prev[0]) and len(_PARTY_MARK.findall(prev[0]))==1
                        and not _UNCLEAR_PARTY.search(prev[0])
                        and not any(x<prev.end() and prev.start()<y for x,y in quoted)):
                    self.receipts[span]=(turn,'user',prev.start(),prev.end())
            if 'in' in kinds and (person:=_ADVANCER.search(excerpt)):
                amount=_AMOUNT_AFTER.search(excerpt,person.start())
                if amount and (value:=_integer(amount['amount'])):
                    self.advances[person['party'],value].append(span)
            if not kinds and _REPORT_MONEY.search(excerpt) and not (_UNREAL.search(excerpt) or _DIFFERENT_PAYMENT.search(excerpt)):
                transfer=_TRANSFER.search(excerpt)
                if transfer and ('我' in excerpt[:transfer.start()] or re.search(r'(?:工资|薪水|报销).{0,5}到账',excerpt[:transfer.start()])):
                    paid_by_other=re.search(r'(?:他|她|同事|朋友|家人|室友|同学)(?:刚|已|又|就)?$',excerpt[:transfer.start()])
                    candidates=self.advances.get((transfer['party'],_integer(transfer['amount'])),())
                    if not paid_by_other and len(candidates)==1:
                        self.followups.append((span,candidates[0]))

    def sources(self,question,allowed,cutoff,permits):
        selected=set()
        kinds=_requested(question)
        for kind in kinds:
            rows=self.entries.get(kind,())
            end=bisect_right(rows,cutoff,key=lambda span:span[0])
            selected.update(span for span in rows[:end] if span[0] in allowed and permits(*span))
        if 'in' in kinds:
            end=bisect_right(self.followups,cutoff,key=lambda pair:pair[0][0])
            selected.update(span for span,parent in self.followups[:end]
                            if parent in selected and span[0] in allowed and permits(*span))
        if 'out' in kinds:
            for transfer in tuple(selected):
                receipt=self.receipts.get(transfer)
                if receipt and permits(*receipt):
                    selected.add(receipt)
        return sorted(selected)

    def records(self,question,allowed,cutoff,permits):
        """Keep a named IOU and its directly adjacent transfer in one original quote."""
        spans=self.sources(question,allowed,cutoff,permits)
        if not self.receipts:
            return spans
        records=[]
        for span in spans:
            receipt=self.receipts.get(span)
            if records and records[-1]==receipt and receipt[:2]==span[:2] and receipt[3]==span[2]:
                joined=(*span[:2],receipt[2],span[3])
                if permits(*joined):
                    records[-1]=joined
                    continue
            records.append(span)
        return records

    def rewind(self,cutoff):
        for transfer in list(self.receipts):
            if transfer[0]>cutoff:del self.receipts[transfer]
        for rows in self.entries.values():
            del rows[bisect_right(rows,cutoff,key=lambda span:span[0]):]
        for key,rows in list(self.advances.items()):
            del rows[bisect_right(rows,cutoff,key=lambda span:span[0]):]
            if not rows:del self.advances[key]
        del self.followups[bisect_right(self.followups,cutoff,key=lambda pair:pair[0][0]):]
