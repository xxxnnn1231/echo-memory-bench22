"""Recover a qualification or a later update from the same conversation subject."""
from bisect import bisect_left, bisect_right
from collections import Counter
import math
import re

from .lexical_index import foreign_clause_span
from .word_search import terms


_ACTION = re.compile(r'盘算|核对|对账|(?:算|列|做|记|查|排|填).{0,9}(?:预算|账目|开支|清单|日程|班表|收支)|'
                     r'(?:钱|账|行程|预约|座位|房间|票|材料).{0,12}(?:列上|核一下|核对|确认|得准备)|'
                     r'(?:准备|正想|打算|正要|想着).{0,18}(?:拜访|拜年|探望|确认|续约|退订|对照|交接|还回去)|'
                     r'(?:顺路|顺便).{0,9}(?:看看|拜访|拜年|托他|托她|取回|送给|买给)|'
                     r'想(?:再|去|趁).{0,13}(?:一趟|拜年|买点|见一面)|(?:担心|有点怕).{0,12}(?:扛不住|撑不住|吃不消|出岔子)|'
                     r'(?:月底|月初|到期).{0,8}(?:进账|还钱|收款)|我想先.{0,14}(?:列|算|约|订|选|挑|联系)|'
                     r'(?:一会儿|待会儿|晚点).{0,9}(?:要去|打算|就去|出门去)')
_SHIFT = re.compile(r'^(?:换个话题|另外(?:说|有)|说件别的|不说这个|说回另一件|对了再说)')
_CONT = re.compile(r'^(?:对[，,]|嗯[，,]|她|他|它|当时|那(?:个|次|天)|我说的|对方|那边|就是|没错|不是|只(?:有|借|拿|剩)|'
                   r'后来|其实|现在|结果|一共|还没|已经|最后)')
_UPDATE = re.compile(r'改(?:成|为|到|口)|更正|原本|原定|现在|最后|后来|实际|结果|终于|到手|到齐|办完|结清|还清|'
                     r'(?:收|拿|还|寄|交|搬|借|放|领|补|签|用|读|看|退)(?:回|走|出|好|齐|完|到|过|了)|已经|不再|取消|作废')
_DETAIL = re.compile(r'只有|只是|只借|不是|除非|前提|约好|约在|答应|说好|千万别|切记|过敏|以?前.{0,5}(?:要|交|还)|'
                     r'[0-9零一二两三四五六七八九十百]+.{0,1}(?:元|块|月|号|页|册|次|斤|岁|份|天|周|点)')
_INTENT = re.compile(r'现在|还(?:在|能|是|要|没|欠)|后来|然后|进展|前后|当时|到底|完整|分别|具体|到底|为何|怎么|以前|'
                     r'要不要|想.{0,9}(?:用|借|还|寄|买|看|说)|规矩|承诺|约定|哪个|哪一|拿给|有没有|当初|原本')


def action_in_progress(question):
    return bool(_ACTION.search(question))


def supporting_passages(question,seeds,history,index,allowed,cutoff,permits):
    if not seeds or not (_INTENT.search(question) or action_in_progress(question)):
        return []
    end=bisect_right(index.docs,cutoff,key=lambda row:row[0])
    if not end:
        return []
    query=terms(question)
    occupied={(n,r) for n,r,_,_ in seeds}
    scored={}
    for rank,(n,role,a,b) in enumerate(seeds[:4]):
        if n not in allowed or n>cutoff or not permits(n,role,a,b):
            continue
        raw=history[n-1][role][a:b]
        seed_terms=terms(raw)
        anchors=[]
        for word,factor in seed_terms.items():
            postings=index.words.postings.get(word)
            if len(word)<2 or not postings or factor<.72:
                continue
            count=bisect_left(postings,end)
            if not count:
                continue
            rarity=math.log1p(end/(1+count))
            if (count<=max(10,end*.055) and (word in query or factor>=1.1)
                    and word not in ('事情','时间','时候','之前','现在','后来','结果','其实','最后')):
                anchors.append((rarity*(1.8 if word in query else 1)*factor,word))
        anchors=sorted(anchors,reverse=True)[:5]
        candidates=Counter()
        for weight,word in anchors:
            hits=index.words.postings[word]
            for pos in hits[:bisect_left(hits,end)]:
                candidates[pos]+=weight
        neighboring=set()
        for m in (n-1,n,n+1,n+2):
            if m in allowed and 1<=m<=cutoff and abs(index.times.get(m,0)-index.times.get(n,0))<=1800:
                neighboring.update(index.turn_docs.get(m,()))
        for pos in set(candidates)|neighboring:
            m,r,x,y,*_=index.docs[pos]
            if m not in allowed or m>cutoff or r!='user' or (m,r) in occupied or not permits(m,r,x,y):
                continue
            text=history[m-1][r][x:y]
            if _SHIFT.match(text) or not (_UPDATE.search(text) or _DETAIL.search(text)):
                continue
            boundary=foreign_clause_span(history[m-1][r],question)
            if boundary and not boundary[0]<=x<y<=boundary[1]:
                continue
            proximity=pos in neighboring and (m==n or abs(m-n)==1 and bool(_CONT.match(text)))
            matches=sum(word in text for _,word in anchors)
            shared_query=any(word in query and word in text for _,word in anchors)
            if not proximity and not (matches>=2 and (shared_query or matches>=3)):
                continue
            value=(min(12,candidates[pos])+3*proximity+1.8*bool(_UPDATE.search(text))
                   +bool(_DETAIL.search(text))+.6*(m>n)-.7*rank)
            span=(m,r,x,y)
            scored[span]=max(value,scored.get(span,0))
    found=[]
    for span in sorted(scored,key=lambda s:(-scored[s],-s[0],s[2])):
        if (span[0],span[1]) not in occupied:
            found.append(span)
            occupied.add((span[0],span[1]))
        if len(found)==4:
            break
    return found
