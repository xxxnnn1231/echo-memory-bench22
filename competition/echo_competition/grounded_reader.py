"""Select original, attributable passages from a bounded set of visible candidates."""
from __future__ import annotations

import re
from datetime import datetime

from .episodes import _FACT, _passages, _terms
from .lexical_index import foreign_clause_span
from .exchange_evidence import reply_witnesses
from .exchange_threads import action_in_progress
from .word_search import dictionary, terms as word_terms
from .present_problem import open_invitation, pending_request


_ASK = re.compile(r'能不能|可以吗|怎么|想不起|记不清|还记得|来着|什么时候|哪个|哪天|什么|多少|能否|有没有|是不是|该不该|谁|[？?]')
_PROMISE = re.compile(r'答应|约了|约好|说好|记下|提醒|我欠|下回|下次|续写|接着编|还没|承诺')
_ACTION = re.compile(r'最|只吃|不吃|不碰|不敢|不行|每(?:周|天|次)|不让|千万|亲自|搬|找不到|改了|记错|戒|复查|就叫|原来|用了|归还|借|欠|还清|留着|换成|答应|位置|保密|喜欢|习惯|说过')
_BRIDGE_GROUPS = (
    ('借钱|借出去|还款|垫付|欠着|算账','欠 借 还钱 转账 工资 还清 还上 借给 还我'),
    ('表格|档案|证件|登记|填表','登记 录错 更正 人事 生日 姓名 阳历 证件'),
    ('礼物|生日|过节|送给|送点','生日 礼物 送她 送他 准备 农历 阳历'),
    ('吃饭|菜谱|做菜|聚餐|下厨|点菜|订餐','忌口 爱吃 不吃 不碰 过敏 爱吃辣 不能吃'),
    ('看病|就医|体检|过敏|复查|复诊|不舒服','过敏 复查 医生 药店 病历 上次 身体 症状'),
    ('收纳|收在哪|放哪|找不到|位置|搁哪','搁在 放在 收在 夹在 抽屉 放回 交给'),
    ('作息|吃饭时间|饮食习惯|午饭|晚饭','午饭 晚饭 下班 熬夜 习惯 早餐 午餐 晚餐'),
    ('接着写|继续写|往下编|起个头|接着编|继续讲|接着讲','设定 故事 欠 下回 接着 写过 主角 名字 还没'),
    ('回家|探望|探亲|回去一趟','回家 回去 探望 看望 见面 拜访 家里'),
    ('加班|补偿|调休|排班','补休 补贴 调班 休息 值班 加班 放假'),
    ('称重|喂食|粮|胖|控制分量','称重 称了 斤 重量 零食 医生 体重'),
    ('约定|安排|约会|提醒|答应了','答应 约好 碰面 约在 提醒 改到 取消 完成'),
)
_BRIDGES = [(re.compile(p),words) for p,words in _BRIDGE_GROUPS]
_RECALL = re.compile(r'还记得|记得我|记不清|记混|记错|印象|上[次回]|那(?:件事|时候|天)|当(?:时|初)|来着|说过|说的那|答应过|提过|以前|之前|原先|后来(?:呢|怎么)|拿不准|有没有.{0,8}(?:过|说)|有一回|叫(?:什么|啥)|记不得')
_EMOTION = re.compile(r'不想说话|不想聊|鼻子.{0,3}酸|委屈|好难受|想哭|哭了|挺难过|有点难过|我怎么老是|我是不是(?:特别|太|很|真)|今天(?:怎么)?什么都|烦死|气死|白干|心都凉|别安慰|只想吐槽|就想说说|难堪|过意不去|下不来台|无地自容|自己.{0,5}过不去|脸.{0,5}(?:挂不住|往哪[儿里]?搁)')
_NEED = re.compile(r'[?？]|打算|纠结|犹豫|犯难|得(?:想|选|决定|准备|看看|安排)|得提前|该不该|要不要|可不可以|选个|挑个|准备.{0,10}(?:去|买|做|带|给)|想.{0,13}(?:选|买|写|做|带|送|请教|听听|知道|问|回趟|看望|回封)|我该|该怎么|不知道|对不上|不对劲|不确定|没想好|帮我|能否|能不能|你说|你觉得|给个|出.{0,3}主意|有什么|该留意|怎么|几[点号天次]|多少|接(?:着|下去)(?:写|编|说|讲)|继续.{0,6}(?:写|讲|编)|你来起头|续写|拿.{0,6}核对|理一理|捋一捋|算算|定不下来')
_SPOKEN = re.compile(r'是不是|有没有|会不会|能不能|[吗么](?:[呀啊呢嘿。！!～~\s]|$)|哪(?:里|儿|天|次|个|家|位|边|年|月|种|样|些)|星期几|多少|啥|咋(?:办|做|弄|说|了|选|整)|谁|要紧不|能.{1,9}吧|还得.{0,10}吧|对[吧不]|得.{1,9}(?:记下|记在|核对)|还用不|要用不')
_ACTIVITY = re.compile(r'想给|准备给|给.{1,8}(?:寄|带|买|选|挑|准备)|想(?:自己|亲手|顺路)|要来.{0,8}(?:家|店|吃|取|住|参加)|打算|盘算|正在找|少了|找不着|找不到|快到期|(?:又|可能|过两天|明[早晚天]|下[周月回]|这周).{0,15}(?:要去|要来|吃饭|寄东西|轮班|值班|还款|安排|接班)|怕又得|打电话叫|得交代|定下来了|(?:寄|送|发|挑|买).{0,10}(?:礼物|照片|东西)|想.{0,8}(?:请假|订|寄)|轮到我')


_UNRESOLVED_ACTIVITY = re.compile(
    r'(?:几|两|三|四|五|好几|多|数|\d+)(?:遍|趟|次|回).{0,10}(?:还是|也没|也不|仍然|都没)|'
    r'(?:怎么|反复|一直).{0,10}(?:不掉|不开|不上|不动|不出|不清|没成功)|'
    r'(?:问我|催我|等我|让我答复).{0,24}(?:告诉|回复|回话|答复|交代|解释|确认)|'
    r'(?:得|要|想)(?:回他|回她|回复|告诉他|告诉她|给.{1,6}个准)|'
    r'(?:想|打算|本想|正要).{1,28}(?:但|可是|可我|可手|手边|偏偏).{0,20}(?:没|不够|缺|用不了)|'
    r'(?:又|连着|一连|每逢|一到|每当).{0,15}(?:犯了|犯起|酸痛|发紧|发麻|隐隐作痛|发作)|'
    r'(?:看|找|借|拿|翻|选)不[上到着出].{1,12}(?:能用|合适|想要|想看)|'
    r'(?:想学着|想重新学|想克服|想改掉).{1,15}(?:一点|一些|毛病|习惯|脾气|性子)'
)

_SPOKEN_CHOICE = re.compile(
    r'(?:放|搁|挂|摆|藏|收|贴|装|寄|停|坐|住)(?:在|到)?哪(?:里|儿|边|处|个位置)?'
    r'(?:更|比较|才|最)?(?:好|合适|方便|妥当|稳[妥当]|安全)|'
    r'(?:是|该|要|选|挑|放|用|约|等|去|穿)[^，,。!?！？\n]{1,22}还是[^，,。!?！？\n]{1,16}'
    r'(?:好(?:点|些)?|合适|方便|稳妥|保险)(?:[啊呀吧呢嘛]?[。？！!?\s]|[啊呀吧呢嘛]?$)|'
    r'(?:^|[，,。！？!?\n])\s*(?:那|再|要不|麻烦|请|你){0,4}(?:给我|帮我)(?:再)?'
    r'(?:推荐|选|挑|找)(?!了|过)'
)


_RESOLUTION_CHANGE = re.compile(r'后来|最后|最终|改用|换成|于是我|试着把')
_RESOLUTION_RESULT = re.compile(r'(?:才|总算|终于|就)(?:.{0,9})(?:成功|顺利|顺了|正常|恢复|解决|修好|稳了|好了|通了|不再|管用|奏效|能用了|打开了)')
_REPORTED = re.compile(r'(?:朋友|同事|邻居|对方|别人|人家|店家|网友|师傅|他|她)(?:跟我|告诉我|曾经|也)?(?:说|讲|觉得|建议)|听说|据说')
_CONVERSATION_CHARS = set('的是了着过把这那还又我怎么也不没什么几一二三四五六七八九十就有个来去才前后回上次总每天早晚我的话时得都里在感觉试到些遍给正新旧自那很当它他她')
_AGAIN=re.compile(r'又|还是|依旧|一直|再一次|这次也|这回也')
_OBSTACLE=re.compile(r'找不到|坏了|故障|有点涩|不灵|卡[住壳顿]|空转|漏水|异响|失灵|不管用|'
                     r'[拧打关拉挪转推开拆装连拼插接睡]不[动开紧上稳进去着通好]|又没带|还是没[有带能]|不知该|办不成')


def recurring_obstacle(question):
    return bool(_AGAIN.search(question) and _OBSTACLE.search(question))


def past_resolution(question,history,index,allowed,cutoff,permitted):
    """Restore a firsthand outcome only when the object and its earlier problem both match."""
    recurrent=recurring_obstacle(question)
    if not recurrent and not _UNRESOLVED_ACTIVITY.search(question):
        return []
    vocabulary={word for word,weight in word_terms(question).items() if len(word)>=2 and weight>=.8}
    if not vocabulary:
        return []
    nominations={}
    for view in (index.ranked_words(question,allowed,cutoff),index.ranked(question,allowed,cutoff)):
        for position,(span,_) in enumerate(view[:24]):
            nominations[span]=nominations.get(span,0)+1/(8+position)
    hits=[]
    for span,rank_score in nominations.items():
        n,role,a,b=span
        if role!='user' or not permitted(*span):
            continue
        source=history[n-1][role][a:b]
        change=_RESOLUTION_CHANGE.search(source)
        if (not change or not _RESOLUTION_RESULT.search(source,change.end())
                or _REPORTED.search(source) or not re.search(r'我|上[一次回]|以前|之前|当时',source[:change.start()])):
            continue
        before=source[:change.start()]
        if re.search(r'如果|建议|可以试|没试过|打算|说不定',source[change.start():]):
            continue
        objects={word for word in vocabulary if word in before}
        if not objects:
            continue
        # An entity alone also matches unrelated repairs to the same object.
        # When both a noun and its predicate are lexicalized, they need no
        # extra shared character outside the already matching words.
        if recurrent:
            lexicon,_=dictionary()
            tags=[lexicon.get(w,(0,''))[1][:1] for w in objects]
            if 'n' not in tags or not ('v' in tags or 'a' in tags or any(
                    m[0] in before for m in _OBSTACLE.finditer(question))):
                continue
            hits.append((len(objects),rank_score,n,span))
            continue
        remaining=(set(before)&set(question))-_CONVERSATION_CHARS-set(''.join(objects))
        if not any('\u4e00'<=c<='\u9fff' or c.isalnum() and c.isascii() for c in remaining):
            continue
        hits.append((len(objects),rank_score,n,span))
    return [max(hits)[-1]] if hits else []


def mention_intent(question):
    question=re.sub(r'(?:这|那|前|近|头|过)几(?:个)?(?:天|晚|周|次)','一阵子',question)
    question=re.sub(r'没(?:啥|什么)(?:特别|变化|新鲜|大事|要紧事|事儿)', '平常', question)
    question=re.sub(r'没(?:有)?(?:啥|什么|几个|几位)(?:客人|顾客|客流|人|单子|活儿)', '冷清', question)
    if (re.search(r'委屈|不想谈|不用.{0,5}分析|就想吐槽|特别难受|烦自己|真丢人|觉得自己.{0,4}没用|怎么连.{1,12}都(?:能|搞|弄)|我.{0,6}自责',question) or _EMOTION.search(question)) and not re.search(r'还记得|上次.{0,10}怎么|帮我查|你答应|请提醒|是不是.{0,15}(?:记错|说错)',question):
        return 'support'
    if _RECALL.search(question):
        return 'recall'
    if open_invitation(question):
        return 'social'
    if action_in_progress(question) or _UNRESOLVED_ACTIVITY.search(question):
        return 'context'
    if (re.search(r'(?:打算|准备|想)(?:看|翻|读).{0,8}(?:书|杂志).{0,6}(?:睡|歇)|(?:准备|打算)(?:睡|歇|休息)',question)
            and not re.search(r'谁|怎么|哪[个位]|要不要|帮我|你觉得|(?:吗|么)[。？！ ]*$',question)):
        return 'social'
    if re.search(r'没(?:有)?什么事|没啥事|发蔫|闲得慌|闲着没事',question) and re.search(r'不知道(?:要)?干(?:点|些)?[啥什么]+好',question):
        return 'social'
    if (_NEED.search(question) or _SPOKEN.search(question) or _SPOKEN_CHOICE.search(question) or re.search(
            r'(?<![没无])什么(?:时候|情况|毛病|原因|型号|名字|事来着)|多久|多[重远贵大]|到底|'
            r'行不行|去不去|是不是|还是.{0,12}(?:来着|记不清|没写)|给我(?:列|算|查|想|讲|说)|'
            r'(?:你|帮忙).{0,9}(?:列一下|查一下|想个办法)',question)):
        return 'need'
    if re.search(r'(?:穿|用|拿|带|挑|买|送|吃|写|摆)什么.{0,7}(?:好|合适|对|方便)|'
                 r'我(?:还|就|也)?想(?:让你|请你|多|少|先|再|多给|顺便).{0,17}(?:给|拿|选|带|记|整理|提醒|还|借|寄|装|送)|'
                 r'(?:有人|同事|家人|他|她).{0,5}(?:让我|劝我).{1,15}(?:我嫌|我不|我怕)|'
                 r'(?:想|准备|顺路|打算).{0,14}(?:出门|换|穿|挑|去|拿|带|买).{1,13}(?:给|合适|看望|一趟)|'
                 r'(?:帮我|让你).{0,13}(?:每天|每周|每月|定时|早上|晚上|周末)',question):
        return 'context'
    if _ACTIVITY.search(question) or re.search(r'我(?:还|又|也)?想(?:要|先|去|把|借|找|买|顺口|固定)|我怕|又怕|没法决定|说不准|又.{0,6}(?:腰酸|疼了|疼起来|头晕)|'
                                              r'(?:越来越|又开始).{0,6}(?:重|沉|胖|疼|累|酸)|给.{1,10}垫.{0,5}钱|'
                                              r'(?:他|她|人家|同事|朋友).{0,5}(?:问我|让我想|找我借)|我也不好.{1,3}[。！\s]*$',question):
        return 'context'
    return 'context' if pending_request(question) else 'social'


def active_context(history,now,allowed,cutoff,revisions):
    try:
        current=datetime.fromisoformat(str(now))
    except ValueError:
        return []
    rows=[]
    for n in range(cutoff,max(0,cutoff-3),-1):
        if n not in allowed or not history[n-1]:
            break
        row=history[n-1]
        try:
            gap=(current-datetime.fromisoformat(row['time'])).total_seconds()
        except (TypeError,ValueError):
            break
        if not 0<=gap<=900:
            break
        for role in ('user','assistant'):
            text=row[role]
            if text and revisions.permits_span(n,role,0,len(text)):
                rows.append((n,role,0,len(text)))
    return sorted(rows,key=lambda x:(x[0],x[1]!='user'))


_PRACTICAL_SITUATION=re.compile(r'(?:我|我们)(?:还|正|就)?(?:想|要|打算)(?:推荐|劝|拉|托|请|多拿|问问|邀)|'
                                r'(?:刚好|正好|恰好|待会儿|马上).{0,10}(?:路过|要去|去找|带去)|'
                                r'(?:又|一直).{1,8}(?:没回|催我|催着|不肯|缠着)|'
                                r'(?:明天|待会|下回|这周末).{1,20}(?:得找人|要请人|要有人|一起去|要试)|'
                                r'我(?:都|也|就)?(?:有点|有些|快|开始).{0,12}(?:心软|招架不住|拿不定主意)')
_RECENT_CONSTRAINT=re.compile(r'别让|不要|不能|不想|不敢|不宜|过敏|禁忌|一定要|只能|必须|得先|才行|不能再|'
                              r'答应|说好|拜托|约好|托我|替我|欠|帮忙|留给|留着|要带|换成|改口|改为|'
                              r'先别|别提|保密|不公开|害怕|怕.{1,5}(?:高|水|冷|热)|提醒')


def recent_subjects(question,now,index,history,allowed,cutoff,permits):
    """Nominate matching originals from the last few conversations independently of global rank."""
    try:
        when=datetime.fromisoformat(str(now)).timestamp()
    except (ValueError,OverflowError,OSError):
        return []
    tail={n for n in range(max(1,cutoff-19),cutoff+1) if n in allowed and 0<=when-index.times.get(n,0)<=6*86400}
    words={w for w,weight in word_terms(question).items() if len(w)>=2 and weight>=.8}
    if not tail or not words:
        return []
    scores={}
    for weight,view in ((1.,index.ranked_words(question,tail,cutoff)),(.84,index.ranked(question,tail,cutoff))):
        for rank,(span,_) in enumerate(view[:15]):
            scores[span]=scores.get(span,0)+weight/(7+rank)
    choices=[]
    for span,score in scores.items():
        n,role,a,b=span
        if not permits(*span):
            continue
        text=history[n-1][role][a:b]
        if not any(w in text for w in words):
            continue
        age=when-index.times[n]
        score*=(1+.12/(1+age/43200))*(1.08 if role=='user' else .92)
        choices.append((score,span))
    selected=[]
    turns=set()
    for _,span in sorted(choices,reverse=True):
        if span[0] not in turns:
            selected.append(span)
            turns.add(span[0])
            if len(selected)==4:
                break
    return selected


_ARRIVAL = re.compile(
    r'(?:刚|才|已|我)?(?:到了?|进了?|回到)[^，。！？\n]{0,8}(?:室|间|馆|院|厂|单位|店里|学校|工位|教室|办公室|公司|车站)'
    r'|(?:单位|工作室|车间|办公室|公司|学校|店里|厂里).{0,3}(?:门口|刚到|刚开门)'
    r'|(?:开始|准备|刚来)(?:上班|开工|值班)')
_WANTS_SPACE = re.compile(r'一言难尽|不想|难受|自责|难堪|难过|一个人(?:待|静)|独处|别说了|别再讲|'
                          r'不该.{0,5}(?:传|讲|提)|别.{0,5}(?:往外传|跟人说)|没有心情')
_OPEN_ACTION = re.compile(r'拿不定|没决定|挑不出|选不出|卡在|想请|想问|要紧|请你|该[选用去哪]|'
                          r'(?:我|我们)(?:正在|正要|准备|打算).{0,8}(?:挑|选|试|买|托|请)|接着(?:写|做|编)|继续(?:写|做|编)')


def wants_space(question):
    return bool(_WANTS_SPACE.search(question))


def social_decision(question, mode):
    """An incidental action in a personal anecdote does not invite a history search."""
    if wants_space(question):
        return 'quiet'
    if _OPEN_ACTION.search(question):
        return mode
    if _ARRIVAL.search(question):
        return 'welcome'
    if mode == 'task':
        return 'quiet'
    return mode


def practical_situation(question):
    return bool(_PRACTICAL_SITUATION.search(question) and not re.search(r'想静静|想安静|不想聊|别劝|不用建议',question))


def recent_constraints(question,spans,history):
    if not practical_situation(question):
        return []
    named={w for w,weight in word_terms(question).items() if len(w)>=2 and weight>=1}
    selected=[]
    for n,role,a,b in spans[:3]:
        text=history[n-1][role][a:b]
        if role!='user' or not _RECENT_CONSTRAINT.search(text):
            continue
        usable=any(w in clause and _RECENT_CONSTRAINT.search(clause)
                   for clause in re.split(r'[。！？!?；;\n]',text) for w in named)
        if usable:selected.append((n,role,a,b))
    return selected[:2]


def recent_situation(question,spans,history):
    """Whether an established personal constraint could affect the present choice."""
    return bool(recent_constraints(question,spans,history))


_VAGUE_REFERENTS=frozenset('事情 问题 情况 结果 原因 地方 地点 时间 办法 意思 话头 时候 东西 后面 前面 当时 后来 阵子 下文 日子 方面 小心'.split())
_DEICTIC=re.compile(r'她|那[个件家]|他(?:们|那)|这事|接着|续|它|起个头|顺着|那就')


def contextual_query(question,recent_user):
    """Use the recent speaker to resolve a reference, without importing an unrelated subject."""
    if not recent_user or not _DEICTIC.search(question):return question
    nouns={word for word,factor in word_terms(question).items() if len(word)>=2 and factor>=1 and word not in _VAGUE_REFERENTS}
    needs_person=bool(re.match(r'^\s*(?:那?[她他它](?:们)?|[这那]件事|那个人)',question))
    if nouns and not needs_person and (len(nouns)>=2 or len(question.strip())>=16):return question
    hint=' '.join(line[-75:] for line in recent_user if line.strip())[-160:]
    return question+' '+hint if hint else question


def task_context(question,intent,history,recent):
    """Resolve a short reply against the immediately preceding shared activity."""
    if (not recent or intent in ('support','recall') or len(question)>115
            or re.search(r'换个话题|说另[一件]|先不说|先不聊|不想聊|对了.{0,4}(?:还有|另一)|算了',question)):
        return ''
    speakers=[(r,history[n-1][r][a:b]) for n,r,a,b in recent]
    users=[s for r,s in speakers if r=='user']
    replies=[s for r,s in speakers if r=='assistant']
    if not users or not replies:
        return ''
    goals=[s for s in users if mention_intent(s) in ('need','context','recall')]
    question_from_bot=bool(re.search(r'[？?]|有(?:哪|什么|啥)|要用什么|选哪|先说说|给我看看|告诉我|手头有|剩下什么',replies[-1]))
    detail=bool(re.search(r'^(?:那就|就用|我刚把|我刚刚把|我手(?:上|里|头|边)|手边|冰箱里|柜子里|桌上还有|工具箱|里面有|手头有|现成的|还有[一两三四五六七八九\d]|刚把|已经把|下一步)|'
                          r'[一两三四五六七八九\d](?:管|把|根|卷|张|瓶|块|盒|颗|袋|勺|枚|支|罐).{0,12}[、，,].{0,8}[一两三四五六七八九\d]',question))
    if not detail or not (goals or question_from_bot):
        return ''
    context=[*goals[-1:],*users[-2:]]
    # Only the earlier user turns become search terms. The assistant's question
    # can establish dialogue continuity without supplying an unverified fact.
    return ' '.join(dict.fromkeys(s[-110:] for s in context))[-240:]


def expanded_sources(engine, question, allowed, cutoff):
    extra = ' '.join(words for pattern, words in _BRIDGES if pattern.search(question))
    if not extra:
        return []
    return [span for span, _ in engine.episodes.ranked(question+' '+extra, allowed, cutoff)][:16]


def candidates(engine,question,cutoff,allowed,revisions,original,due,dense,sparse,links,focused=(),expanded=()):
    """Interleave independent recall routes and reserve room for both sides of a correction."""
    evidence=original.meta.get('raw_evidence',())
    originals=[(e['turn'],e['role'],e['start'],e['end']) for e in evidence]
    query_terms=_terms(question)
    recent=[]
    for n in range(cutoff,max(cutoff-20,0),-1):
        if n not in allowed:
            continue
        row=engine.turns[n-1]
        for a,b in _passages(row['user']):
            text=row['user'][a:b]
            if _FACT.search(text) or _ACTION.search(text) or n>=cutoff-1:
                recent.append((n,'user',a,b))
    sources=[]
    seen=set()
    sizes=0
    scoped={(x['external_turn'],x['role']) for x in (original.meta.get('auxiliary_stats') or {}).get('source_turn_mapping',[])
            if x.get('route')=='agenda' and 'role' in x and 'external_turn' in x}
    def add(span,*,old=False):
        nonlocal sizes
        n,r,a,b=span
        if n not in allowed or n>cutoff or span in seen or len(sources)>=72 or sizes>=6200:
            return
        row=engine.turns[n-1]
        text=row[r]
        if (not old and (n,r) in scoped and span not in due) or not revisions.permits_span(n,r,a,b):
            return
        window=foreign_clause_span(text,question)
        if not old and window and not (window[0]<=a and b<=window[1]):
            return
        quote=text[a:b]
        if len(quote)>165:
            parts=list(re.finditer(r'[^。；！？!?;\n]+[。；！？!?;]?',quote))
            if parts:
                def value(m):
                    t=_terms(m[0])
                    return len(t.keys()&query_terms.keys())+2*bool(_FACT.search(m[0]))+bool(_ACTION.search(m[0]))
                center=max(parts,key=value)
                left,right=center.span()
                if right-left>240:
                    # A long unpunctuated sentence is kept whole in the final source.
                    right=left+240
                preview=quote[left:right]
            else:
                preview=quote[:165]
        else:
            preview=quote
        normalized=preview.strip()
        if len(normalized)<3 or (r,normalized) in seen:
            return
        sources.append(span)
        seen.update((span,(r,normalized)))
        sizes+=len(normalized)+12
    for span in due[:4]:
        add(span)
    for group in (focused, sparse, dense, expanded):
        for span in group[:2]:
            add(span)
    for witness,source in (links or {}).items():
        add(source)
        add(witness)
    seeds=list(dict.fromkeys([*sparse[:3],*dense[:3],*originals[:3]]))
    for span in reply_witnesses(question,seeds,engine.turns,allowed,cutoff):
        add(span)
    for i in range(24):
        if i<len(focused):add(focused[i])
        if i<len(originals):add(originals[i],old=True)
        if i<len(dense):add(dense[i])
        if i<len(sparse):add(sparse[i])
        if i<len(expanded):add(expanded[i])
        if i<len(recent) and i<7:add(recent[i])
    return sources
