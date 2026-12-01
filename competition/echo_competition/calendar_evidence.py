"""Link independent records of the same obligation on the same day."""
from collections import defaultdict
from itertools import combinations
import re

from .daybook import _DATE_ONLY
from .word_search import terms


_EVENTS=tuple(re.compile(s) for s in (
    r'归还|还[给回我你钱款债书账]|借[给走来过的了]|拿回来|还.{1,8}给',
    r'借款|欠款|欠[我他她]|垫付|转[账款]|还钱|还款|结清|借.{0,12}(?:块|元|钱)',
    r'庆祝|过寿|生日|寿宴|满[一二三四五六七八九十百零\d]{1,4}周?岁',
    r'请.{0,10}(?:吃|喝)|聚餐|下馆子|做东',
    r'送礼|送.{0,14}(?:给|礼物)|礼物|准备.{0,12}(?:礼品|贺礼)',
    r'接站|接机|接.{0,8}(?:火车|机场|到站)|(?:火车|汽车|车站|机场).{0,12}接',
    r'交稿|交图|交表|验收|提交|交付|答辩|试讲',
    r'复查|复诊|体检|验光|约.{0,6}医生|拆线|取药|检查结果',
    r'换货|退货|返修|维修|换件|修理',
))
_NAMED=re.compile(r'《[^》]{1,34}》|(?:老|小|阿)[\u3400-\u9fff](?=[，,。！？的还把说跟借来送在帮给又要或和是找会去叫让得就]|$)|'
                  r'外婆|姥姥|奶奶|爷爷|外公|爸爸|妈妈|姑姑|姨妈|邻居|师傅|厨师|老师')
_GENERIC=set('今天 明天 昨天 当天 那天 下回 这次 事情 时候 约定 约会 时间 日子 日程 周末 准备 '
             '约好 答应 活动 东西 附近 地方 确实 自己 安排 已经 提醒 当时 这边 对方 之前 之后 '
             '那个 这个 归还 生日 交付 借款 过节 礼物 还款 金额 人民币'.split())
_FILL=re.compile(r'记得|答应|按约定|说好|约好|原本|以前|这[笔件项趟天]|那[笔件项趟天]|'
                 r'[零〇一二两三四五六七八九十百千万\d]+(?:元|块|角|日|号|月|周|天|次|点)')


def _identity(text):
    kinds={i for i,pattern in enumerate(_EVENTS) if pattern.search(text)}
    names={w for w in _NAMED.findall(text) if w not in ('小心','小时','老是','老家','小的')}
    words={w for w,v in terms(_FILL.sub(' ',_DATE_ONLY.sub(' ',text))).items()
           if len(w)>=2 and v>=1 and w not in _GENERIC and not w.isdecimal()}
    return kinds,names,words-names


def corroborated_plans(spans,history,permits):
    """Dates are already checked by the caller. A shared date alone cannot link events."""
    records=[]
    for span in dict.fromkeys(spans):
        n,role,a,b=span
        if role!='user' or not permits(*span):continue
        kinds,people,objects=_identity(history[n-1][role][a:b])
        if kinds and (people or objects):records.append((span,kinds,people,objects))
    links=defaultdict(list)
    for (s,sk,sn,so),(t,tk,tn,to) in combinations(records,2):
        if s[0]==t[0] or not sk&tk or sn and tn and not sn&tn:continue
        objects=so&to
        if not objects and not (sn&tn and len(sk&tk)>=2):continue
        score=2*len(sn&tn)+min(6,sum(min(3,len(w)) for w in objects))+len(sk&tk)
        links[s].append((score,t));links[t].append((score,s))
    return {span:[p for _,p in sorted(matches,reverse=True)[:2]] for span,matches in links.items()}
