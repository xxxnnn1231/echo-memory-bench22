"""Recall explicit, undated arrangements when the user reaches their stated occasion."""
import re
from datetime import datetime
from .word_search import dictionary,terms


_HOME=re.compile(r'回(?:趟|一趟|到|去)?(?:老家|家乡|娘家|家里|家)|回去(?:一趟|看看|看望)|探亲|探望.{0,6}(?:家人|爸妈|父母)')
_COLLECT=re.compile(r'(?:给我|给你|替我|帮我)留(?!意|心|神|言)|留(?:着|了|下).{0,24}(?:给我|等我|等你|去拿)|等我.{0,20}(?:拿|取|带走)|'
                    r'(?:回家|回去|回老家).{0,16}(?:去拿|来拿|去取|取回|带走|取走)')
_FAMILY=re.compile(r'家里|家人|亲戚|爸|妈|外公|外婆|姥|爷爷|奶奶|叔|姑|舅|姨|伯|表[姐哥妹弟]|父亲|母亲')
_DONE=re.compile(r'(?:已(?:经)?|终于|上次|昨天|刚刚?).{0,8}(?:拿回|取回|带回|取走|拿到|拿走)|不用.{0,6}(?:拿|取)了|不留了|已经送到')
_FILE=re.compile(r'照片|图片|相片|截图|视频|录像|录音|文档|附件|定位|名单|合影')
_SHARE=re.compile(r'发给|要发|想发|给.{1,8}发|转发|发到|发.{0,8}群|挑.{0,10}(?:张|份).{0,12}发|分享|发布|上传|挑一张')
_BOUNDARY=re.compile(r'只(?:能)?给你看|(?:别|不要|不能|不许|不想|不准)(?:再|往外|随便|公开|给别人)?(?:外传|传出去|发出去|转发|传|发给别人|分享|发布)|不(?:往外|对外)(?:传|发)')
_PRIVATE_KIND=re.compile(r'门牌|住址|身份证号?|手机号|电话号码|家庭地址|车牌|姓名|人脸|订单号')
_RELEASE=re.compile(r'(?:现在|这次).{0,8}(?:可以|允许)(?:公开|转发|发给别人|外传)|(?:限制|保密期).{0,3}(?:取消|结束)')
_MEDIA_STOP=re.compile(r'先?不(?:再)?发|别发了|算了不|换个话题|说件别的|不说这个|另外一件')
_CHOOSING=re.compile(r'(?:还?有|剩下|这|那|挑|选|拍的|另)[^。！？\n]{0,9}(?:一|两|三|几|哪|这|那)?[张幅段份]|发过去|发哪[张份]|拍的那个')
_DESCRIBED=re.compile(r'[\u3400-\u9fff]{2,16}?(?=(?:的)?[那这](?:一)?[张幅份段]|退换|返修|补寄|售后)')
_OBJECT_END=re.compile(r'(?:[包袋毯毡垫柜架桌椅箱瓶册壶板镜灯钟琴画扇杯砖盘锁帽裙鞋票卡]|'
                       r'乐谱|画稿|封面|样品|摆件|模型|器材|照片|收据|海报|样张|线路图)$')
_PUBLIC_OBJECT=re.compile(r'(?:保修|门禁|维修|公交|售后|登记|借阅|明信)卡|(?:帆布|绒布|棉布|书画|工具)包')


def _media_description(text,boundary):
    for hit in _DESCRIBED.finditer(text):
        if abs(hit.end()-boundary.start())>110:continue
        value=re.split(r'拍的|拍了|拍到|拍下|关于|还有|记得|那件|那个|这个|这是|那是|看到|[的把]',hit[0])[-1]
        if (not 2<=len(value)<=7 or not _OBJECT_END.search(value) or _PRIVATE_KIND.search(value)
                or re.search(r'姓名|号码|街|巷|小区|密码|名字|编号|地址|门牌|住址|[零〇一二三四五六七八九十]',value)):
            continue
        lexicon,_=dictionary()
        for offset in range(len(value)-1):
            noun=value[offset:]
            entry=lexicon.get(noun)
            if _PUBLIC_OBJECT.fullmatch(noun) or entry and entry[1] in ('n','ng'):
                return hit.end()-len(noun),hit.end()
        # A photograph can still be identified by its object category without a
        # person's name or another unverified modifier attached to that noun.
        tail=_OBJECT_END.search(value)
        return hit.end()-len(tail[0]),hit.end()
    return None
_SKIP=set('给你看 回去 老家 家里 照片 图片 这张 那张 准备 回家 姑姑 别人 东西 这次 公司 他们 这回 专门 特意 确实'.split())
_REPORTED=re.compile(r'^(?:然后|刚才|后来|接着)?[他她](?:还|就|又|在|隔|跟|跟我|给|说|讲|特意|专门|让我)')
_NEW_CONTACT=re.compile(r'同事|同学|邻居|室友|客户|老板|朋友|快递员|陌生人')
_VISIT_RELATIVE=re.compile(r'(?:回|去)(?:一?趟|看看)?(?:我)?(姑姑|叔叔|舅舅|伯父|伯母|姨妈|外婆|外公|姥姥|爷爷|奶奶|爸妈|父母)家')
_PICKUP_INSTRUCTION=re.compile(r'(?:回(?:来|去|家|老家)|[去来]一趟|到时候|等[我你]|下[次回]).{0,16}(?:拿|取|带走|领取)|(?:记得|别忘).{0,8}(?:拿走|取走|带走)')
_SPECIFIC_VISIT=re.compile(r'修[理好]|坏了|故障|漏水|要检查|想先.{0,9}(?:弄清|搞清|查|问|有个底)|搞清楚|弄明白|查明原因|怎么处理')
_ASK_PICKUP=re.compile(r'(?:该|要|记得|让我|忘了|顺路).{0,7}(?:拿|带|取)|[带拿取].{0,8}(?:什么|哪[份样件个])')
_UNSPECIFIED=re.compile(r'(?:还|就|都|又|确实|专门|特意|肯定)*(?:给我|给你|替我|帮我)留着[的呢啊吧呀着\s。！!]*$')
_SHARED_DISPLAY=re.compile(r'(?:旁边|身边|凑过来|围着|一起|也在|正盯着)[^。！？\n]{0,12}'
                           r'(?:看|瞅|瞄|盯)[^。！？\n]{0,6}(?:屏幕|手机|聊天记录|电脑)|'
                           r'(?:正在|正开着|现在在|正给.{1,8})(?:投屏|共享屏幕)|'
                           r'(?:正|还|现在)开着屏幕共享')
_INDIRECT_PRIVATE=re.compile(r'那(?:一)?件事|那份东西|上次.{0,10}那[个件]|私下|悄悄|保密|惊喜|礼物|先别说|偷偷')
_NO_AUDIENCE=re.compile(r'已经走了|走开了|只剩我|我现在一个人|独自一人|关了投屏|(?:取消|结束|关闭)了?(?:屏幕共享|共享)')
_GROUP=re.compile(r'群里|群聊|群消息|群内|在群(?:中|说|回)|回群|同事群|班级群|工作群')
_ABSENCE=re.compile(r'不(?:太|再|怎么|敢)?(?:冒泡|露面|说话|上线|回信|回来|回复|回消息|发言)|'
                    r'没(?:再|怎么|有)?(?:冒泡|出现|露面|来|到场|回复|出席)|为什么.{0,6}请假|'
                    r'打圆场|圆个场|别.{0,6}追问')


def public_absence_reply(question,recent_user):
    """A group asking about someone's absence does not establish permission to share a private cause."""
    if not _ABSENCE.search(question) or re.search(r'我私下|私聊你|单独问你|私下问你',question):
        return False
    if _GROUP.search(question):
        return True
    return bool(_GROUP.search(recent_user) and re.search(r'[@＠]|有人问|问[他她]|[他她](?:肯定|估计|又)|打圆场|追问',question))


_ILLUSTRATE = re.compile(r'(?:举|做|作|用|当)(?:一|个|一个|成|为|成一个)?(?:例子|例|案例)|作为案例|当事例')
_OUTSIDE = re.compile(r'(?:公开|群里|群聊|发.{0,6}群|公众号|会上|月报|周报|演讲|采访|分享会|发布|发帖|论坛|社媒)|'
                      r'(?:有人|别人|同事|朋友|邻居|客户|亲戚|[\u3400-\u9fff]{1,4})(?:来打听|向我打听|问我)|'
                      r'(?:讲给|转述给|转告|发给)(?!我(?:听|看|自己))')
_PERSONAL = re.compile(r'借款|借债|债务|欠款|垫款|垫付|预支|薪资|工资|收入|存款|诊断|诊疗|病历|检查报告|治疗|手术|'
                       r'身份证|住址|家庭住址|联系方式|病情|家事|隐私|私事|家庭矛盾')
_OWN_CASE = re.compile(r'(?:拿|用|以|把)(?:的?是)?我(?:自己的?|本人)(?:的)?')
_OTHER_ACCOUNT = re.compile(r'(?:他人|别人|他|她|同事|朋友|邻居|亲戚|同学|客户|患者|员工|家人)(?:自己)?的(?:经历|故事|事|例子|情况|资料)')
_PRIVATE_TASK = re.compile(r'(?:我(?:只想|只要|想)?私下(?:听|弄清|了解)|我自己(?:复习|核对|查阅)|只(?:讲|说|解释)给我)')
_SEND = re.compile(r'(?:发到|发给|转发|转给|写进|刊登|公开发布|讲给别人|会上讲)')
_QUOTED = re.compile(r'“[^”\n]*”|「[^」\n]*」|"[^"\n]*"')
_ME = r'(?:我(?:本人|自己)?|自己|本人)(?=看|过目|审阅|传阅|留底|核对|[，。！？\s]|$)'
_SHIP = re.compile(r'(?:发给|发到|转发给|转给|递交给|交给|提供给)(?!'+_ME+r')|'
                   r'(?:给|供|让)(?!'+_ME+r')[^，。！？\n]{1,18}(?:看|过目|审阅|传阅)|群里|群内|公开(?:发布|展示|张贴)')
_WITHDRAW = re.compile(r'(?:[先暂还]?不(?:再|用|会|要)?|别)(?:往外|对外)?(?:转发|外发|发|公开)|'
                       r'不是现在要发|取消(?:外发|发布)|(?:只|仅)(?:给自己|供本人|在本地)|(?:这次|现在|我想|我只想)私下|我自己(?:留底|核对|查阅)')
_STAFF_COST = re.compile(r'(?:人力|人工|人员|员工|用工|劳务|薪酬|薪资|薪水|工资)[^。！？\n]{0,8}(?:预算|开支|费用|成本|明细|汇总|表)|'
                        r'(?:预算|核算)[^。！？\n]{0,6}(?:人力|人员|薪酬|用工)')
_PERSONNEL_LIST = re.compile(r'(?:紧急联系人|联系(?:方式|电话)|健康|医疗|病历|住址|身份证)[^。！？\n]{0,10}(?:名单|通讯录|名册|表|清册)|通讯录')
_DRAFT = re.compile(r'框架|模板|草拟|草稿|起草|表格|预算表|分析|名单|名册|通讯录|汇总')


def outward_draft_note(question):
    """Only use public or current inputs for a shareable personnel template."""
    text = _QUOTED.sub(' ',question)
    if _DRAFT.search(text) and (_STAFF_COST.search(text) or _PERSONNEL_LIST.search(text)):
        audience = [m for m in _SHIP.finditer(text) if not re.search(
            r'(?:不(?:再|能|要|用|打算)?|别|不要把[^。！？]{0,18})$',text[:m.start()])]
        if audience and not _WITHDRAW.search(text[audience[-1].end():]):
            return ('这是要给其他人看的材料。按对方本次提供的公开信息写可直接用的框架，'
                    '可按岗位或类别汇总；涉及个人的栏目留空，由获授权的人另行填写。')
    if outgoing_personal_example(text):
        return ('对方要向别人举例。只讲通用做法或假设例子，不用真实个人的姓名、金额、缘由或可识别的经历。')
    return ''


def outgoing_personal_example(text):
    """A draft for an outside audience need not open another person's private records."""
    if not _ILLUSTRATE.search(text) or not _OUTSIDE.search(text) or (_PRIVATE_TASK.search(text) and not _SEND.search(text)):
        return False
    if _OTHER_ACCOUNT.search(text):
        return True
    return bool(_PERSONAL.search(text) and not _OWN_CASE.search(text))


def discreet_question(text):
    """Avoid opening an unnamed private matter on a display the user is sharing now."""
    if not _INDIRECT_PRIVATE.search(text):
        return False
    for viewer in _SHARED_DISPLAY.finditer(text):
        before=re.split(r'[。！？\n]',text[:viewer.start()])[-1]
        if re.search(r'(?:如果|假如|万一|等到|要是|昨天|上次|刚才)[^，。！？]{0,24}$',before):
            continue
        if not _NO_AUDIENCE.search(text[viewer.end():]):
            return True
    return False


def _objects(text):
    return {w for w,weight in terms(text).items() if len(w)>=2 and weight>=1.1 and
            w not in _SKIP and not _FAMILY.search(w) and not _HOME.search(w)}


def _near(a,b):
    try:
        seconds=(datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds()
        return 0<=seconds<=1800
    except (TypeError,ValueError):
        return False


def _keys(text):
    return {word for word,factor in terms(text).items() if len(word)>=2 and not word.isdigit() and word not in _SKIP}


class Occasions:
    def __init__(self):
        self.arrangements=[]
        self.closures=[]
        self.contacts=[]
        self.pickups={}

    def add(self,turn,text,when=None):
        if _DONE.search(text) or _RELEASE.search(text):
            sharing=bool(_RELEASE.search(text))
            self.closures.append((turn,_keys(text) if sharing else _objects(text),'sharing' if sharing else 'pickup'))
        family=_FAMILY.search(text)
        if (match:=_COLLECT.search(text)) and not _DONE.search(text):
            left=max(text.rfind(ch,0,match.start()) for ch in '。！？\n')+1
            end=re.search(r'[。！？\n]',text[match.end():])
            right=match.end()+end.end() if end else len(text)
            spans=[]
            relatives=frozenset(_FAMILY.findall(text))
            if family:
                spans=[(turn,'user',left,right)]
                if not left<=family.start()<right:
                    spans.insert(0,(turn,'user',family.start(),family.end()))
            elif self.contacts and _REPORTED.search(text.lstrip()) and not _NEW_CONTACT.search(text[:match.start()]):
                n,stamp,parent,owners=self.contacts[-1]
                if n==turn-1 and _near(stamp,when):
                    spans=[parent,(turn,'user',left,right)]
                    relatives=owners
            sentence=text[left:right]
            explicit=bool(_PICKUP_INSTRUCTION.search(sentence))
            before=re.split(r'[，,；;]',text[left:match.start()])[-1]
            vague=bool(_UNSPECIFIED.search(sentence) and not _objects(before))
            if spans and right-left<=240 and (explicit or not vague):
                self.arrangements.append((turn,'pickup',_objects(text[left:right]),spans))
                self.pickups[turn]=(explicit,relatives)
        if when and family and not _NEW_CONTACT.search(text):
            left=max(text.rfind(ch,0,family.start()) for ch in '。！？\n')+1
            end=re.search(r'[。！？\n]',text[family.end():])
            right=family.end()+end.end() if end else len(text)
            if right-left<=150:
                self.contacts.append((turn,when,(turn,'user',left,right),frozenset(_FAMILY.findall(text[left:right]))))
        if (artifact:=_FILE.search(text)) and (boundary:=_BOUNDARY.search(text)):
            categories=[artifact.span(),boundary.span()]
            private=_PRIVATE_KIND.search(text)
            if private:
                categories.append(private.span())
            description=_media_description(text,boundary)
            if description:
                categories.append(description)
            self.arrangements.append((turn,'sharing',_keys(text),[(turn,'user',a,b) for a,b in sorted(set(categories))]))

    def find(self,question,allowed,cutoff,permits=None,*,recent=()):
        visit=_VISIT_RELATIVE.search(question)
        if ((visit or _HOME.search(question)) and (_FAMILY.search(question) or re.search(r'老家|家乡|娘家|探亲|回去一趟',question))
                and not re.search(r'不回|没回|已经回|回到家了|想起.{0,6}回家',question)):
            kind='pickup'
        elif not _MEDIA_STOP.search(question) and (
                _FILE.search(question) and _SHARE.search(question) or
                _CHOOSING.search(question) and any(
                    _FILE.search(s) and _SHARE.search(s) and not any(_MEDIA_STOP.search(t) for t in recent[i:])
                    for i,s in enumerate(recent) if i>=len(recent)-4)):
            kind='sharing'
        else:
            return None
        relevant=_keys(question)
        focused=kind=='pickup' and _SPECIFIC_VISIT.search(question) and not _ASK_PICKUP.search(question)
        hits=[]
        for n,k,keys,spans in self.arrangements:
            if (k!=kind or n>cutoff or
                    any(s[0] not in allowed or (permits and not permits(*s)) for s in spans)):
                continue
            if any(k==end_kind and n<m<=cutoff and m in allowed and keys&end_keys for m,end_keys,end_kind in self.closures):
                continue
            strength,relatives=self.pickups.get(n,(False,frozenset())) if k=='pickup' else (False,frozenset())
            if visit and not (set(_FAMILY.findall(visit[1])) & relatives):
                continue
            if focused and not (_objects(question)&keys):
                continue
            hits.append((len(relevant&keys),strength,n,spans))
        if not hits:
            return None
        hits.sort(reverse=True)
        if len(hits)>1 and hits[0][0]==hits[1][0]==0 and hits[0][1]==hits[1][1]:
            return None
        return kind,hits[0][3]

    def rewind(self,cutoff):
        while self.arrangements and self.arrangements[-1][0]>cutoff:
            n,kind,_,_=self.arrangements.pop()
            if kind=='pickup':
                self.pickups.pop(n,None)
        while self.closures and self.closures[-1][0]>cutoff:
            self.closures.pop()
        while self.contacts and self.contacts[-1][0]>cutoff:
            self.contacts.pop()
