"""Recognize an unfinished request in a message that otherwise reads like small talk."""
import re

from .word_search import without_decorations


_QUOTED = re.compile(r'“[^”\n]*”|「[^」\n]*」|『[^』\n]*』|"[^"\n]*"')
_DECLINED = re.compile(r'(?:没(?:有)?(?:想|要|打算)|不(?:用|想|要|必)|别).{0,12}(?:意见|建议|办法|分析)|只想(?:说|聊|吐槽)')
_CLOSED = re.compile(r'(?:后来|最后|结果|现在|已经|终于|总算)[^，。！？\n]{0,18}(?:解决|弄好|好了|脱落|弄掉|修好|搞定|办完|还清|成功)|(?:问题|这事)解决了')
_OPINION = re.compile(r'(?:^|[，,。；;！？!?\n])\s*(?:那|所以)?(?:我|我们)?(?:想|先|再|也|还|就|来|打算){0,3}(?:问问|听听|听一下|听一听|征求一下)你(?:的)?(?:意见|建议|看法|想法)(?:[啊呀吧呢嘛。！？，,\s]|$)')
_PENDING = re.compile(r'(?:让|请|托)我(?:来|帮忙|帮着|先)?想(?:想|个|个好|想有啥)?办法|'
                      r'(?:看看|核对|盘点|查查|数数)哪(?:一)?(?:本|册|份|项|批|张|笔|件|台|套|袋|箱|几)[^，。！？\n]{0,8}(?:没|尚未|还欠|缺)|'
                      r'(?:[\u3400-\u9fff])了?(?:好?几|两三|三四|[两三四五六七八九十\d]+)(?:遍|回|次)[，,]?\s*(?:也|都|还是|仍然)[^，。！？\n]{0,5}不(?:掉|开|动|进|上|平|直|出|亮|着|牢|稳|到|干净|下来)')


def pending_request(text):
    utterance = _QUOTED.sub(' ', text)
    if _DECLINED.search(utterance) or _CLOSED.search(utterance):
        return False
    if _OPINION.search(utterance):
        return True
    for request in _PENDING.finditer(utterance):
        if request[0].startswith(('让', '请', '托')):
            clause = re.split(r'[。！？!?；;\n]', utterance[:request.start()])[-1]
            if re.search(r'(?:没(?:有)?|并未|不会|不用|不必)\s*$', clause):
                continue
            if re.search(r'(?:如果|要是|万一|假如)[^。！？]*?(?:才会|才|再)\s*$', clause):
                continue
            if re.search(r'(?:谈妥|敲定|商量好|办妥|办好)了', utterance[request.end():]):
                continue
        return True
    return False


# A generic invitation establishes intent only if it accounts for the entire message.
# Names, topics, quoted speech and qualifying clauses must survive this check.
_INVITE = re.compile(r'(?:我|我们|咱俩|咱们|你|要不|来|想|就|能不能|可以|能|找你|陪我|跟我|一起|随便|随意){0,6}'
                     r'(?:闲聊|闲扯|聊聊|聊|说说话|说会儿话)(?:一?会儿?|几句|几分钟|两句|一会儿天|天)?[呗吧呀啊呢嘛吗哈]*')
_SETTING = re.compile(r'(?:(?:今天|早上|上午|中午|下午|晚上|今晚|这会儿|现在|刚好|我|突然|有点|还|也|就){0,5}'
                      r'(?:闲着|有空|闲下来[了啦]?|无聊|没什么事[了儿]?|不知道(?:该|要)?(?:干|做|聊|说)(?:点|些)?(?:什么|啥)(?:好)?|'
                      r'没想好(?:要)?(?:说|聊|干|做)(?:点|些)?(?:什么|啥))(?:[啊呀呢吧了嘛]*))')


def open_invitation(text):
    if len(text)>100:return False
    clauses=[s.strip() for s in re.split(r'[，,。.!！?？；;～~…\n]+',without_decorations(text)) if s.strip()]
    return bool(clauses and any(_INVITE.fullmatch(s) for s in clauses)
                and all(_INVITE.fullmatch(s) or _SETTING.fullmatch(s) for s in clauses))
