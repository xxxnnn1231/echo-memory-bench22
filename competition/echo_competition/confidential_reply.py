"""Use only a disclosure boundary when helping the user answer an outside personal inquiry."""
import re

_ASKED=re.compile(r"(?:来|在|又|想|跑来|专门|拐弯|绕弯|悄悄|私下|变着法|旁敲侧击)?(?:问我|向我(?:打听|套话|询问)|跟我(?:打听|套话)|找我(?:打听|套话))|有人(?:想知道|来打听)|被.{1,8}追问")
_REPLY=re.compile(r"怎么(?:跟.{0,8})?(?:接|回|答|说|解释|应付|开口)|如何(?:回复|回应|回答|解释)|"
                  r"该(?:怎么)?(?:说|回|答|接)|不知道.{0,8}(?:说|接|回|答)|替我(?:回|答)|没(?:有)?接(?:话|茬)|如何措辞")
_PRIVATE=re.compile(r"(?:只|先)?(?:是)?(?:想|帮我|让我|给我)?(?:私下|自己|本人)(?:核对|查阅|回忆|对账|确认)|只想问你|不(?:准备|打算|会)回.{0,8}(?:只|自己|私下)")
_STILL_SEND=re.compile(r"(?:会|还要|要把|打算|得把|准备).{0,10}(?:转给|发给|转告|转发|给别人看)")
_PUBLIC=re.compile(r"(?:公示|公告|招聘广告|官网|公开发布|公开的|公开薪酬).{0,15}(?:标准|区间|范围|档位|薪酬|待遇)|(?:公开|统一)(?:价目|收费|岗位标准)|(?:岗位|官方|法定)(?:薪酬|工资)(?:标准|区间)")
_FIELD={
    "pay":re.compile(r"月薪|年薪|底薪|时薪|涨薪|调薪|加薪|薪酬|工资|薪水|奖金|绩效奖|到手(?:收入|多少|有多少|的数)|"
                     r"(?:转正|升职|晋升|转岗|调岗).{0,16}(?:涨|加|多拿|拿了)(?:了|到)?(?:多少|几)|(?:涨|加)(?:了)?多少钱.{0,9}(?:转正|升职)"),
    "health":re.compile(r"诊断|病历|病情|检查报告|患.{0,3}病|得了?(?:什么|哪种)病|什么毛病|用药记录|手术记录"),
    "contact":re.compile(r"手机(?:号|号码)|电话(?:号码|多少|是几)|私人电话|联系方式|家庭住址|住家地址|具体住址|身份证(?:号码|号)|私人邮箱"),
    "debt":re.compile(r"借债|欠款|欠了?(?:多少|谁)|负债|债务|私人借款|信用记录")
}
_HISTORY=dict(_FIELD)
_HISTORY["pay"]=re.compile(r"薪资|薪酬|薪水|底薪|月薪|年薪|工资|奖金|加薪|调薪|涨薪|待遇|(?:转正|升职).{0,10}(?:钱|块|千|万|月)")
_HISTORY["contact"]=re.compile(r"手机|电话|联系号码|住址|地址|身份证|私人邮箱")
_BOUND=re.compile(r"(?:你)?别往外(?:提|说|传)|(?:请)?别(?:对外|告诉别人|告诉其他人|跟别人|跟其他人)(?:说|提|透露|讲|分享)?|"
                  r"(?:不许|不要|不能)(?:对外|往外)(?:说|提|透露|讲|分享|传)|(?:只|仅)限私下(?:聊|交流|讨论)|"
                  r"(?:不|没)打算(?:对外说|公开|告诉别人|告诉其他人)")
_UNSURE=re.compile(r"如果|假如|要是|万一|要不要|能不能|是否|是不是|并非|不是说|不是不能|没说|没要求|无须|不用保密|已.{0,2}公开|解除保密")
_SHIFT=re.compile(r"顺便|说到另一|说点别的|还有一件|另外一件|换个话题|【助手】|【对方】|[“”「」『』‘’\"]")
_OPENED=re.compile(r"同意.{0,4}(?:公开|转告|公布)|(?:已经|现已|现在可以|后来可以|不再限制)(?:允许)?(?:对外|公开|转告|公布)|解除了?保密|不必再保密|可以(?:告诉别人|往外说)")
_SAFE="对外答复可使用本轮对方已提供的信息，或请询问者与当事人确认。"

def covered_topic(question):
    """Identify the audience/intent of the current message, never a stored person's identity."""
    if not isinstance(question,str) or not _REPLY.search(question):return None
    inquiries=[m for m in _ASKED.finditer(question) if not re.search(r"我$|不是(?:有人|别人|人家)?$|没(?:有)?人$",question[:m.start()])]
    if not inquiries:return None
    if re.search(r"(?:^|[，。！？\s])你(?:刚才|刚刚|怎么|来)?问我",question) and not re.search(r"有人|别人|同事|同学|他们|她们|群里",question):return None
    if _PRIVATE.search(question) and not _STILL_SEND.search(question):return None
    # Published ranges are a different question; require an affirmative public source.
    if _PUBLIC.search(question) and not re.search(r"没.{0,4}(?:公示|公开)|不.{0,3}公开|非公开|内部实际|个人实际|(?:他|她|自己)(?:的)?实际",question):return None
    return next((name for name,pattern in _FIELD.items() if pattern.search(question)),None)

def boundary_reply(topic,prompt,records,limit):
    if topic not in _HISTORY:return None
    default=(_SAFE if len(_SAFE)<=limit else "",[])
    found=[];last_release=-1
    for r in records:
        if r.get("role")!="user":continue
        text=r["text"];a,b=r["prompt_start"],r["prompt_end"]
        if not 0<=a<b<=len(prompt) or prompt[a:b]!=text or r["end"]-r["start"]!=len(text):return default
        if _HISTORY[topic].search(text) and _OPENED.search(text):last_release=max(last_release,r["turn"])
        for match in _BOUND.finditer(text):
            prefix=text[max(0,match.start()-125):match.start()]
            fields=list(_HISTORY[topic].finditer(prefix))
            if not fields:continue
            window=prefix[fields[-1].start():]+match[0]
            if _UNSURE.search(prefix[-35:]) or _SHIFT.search(window) or re.search(r"[？?]",window):continue
            if re.search(r"(?:复述|引用|转述)(?:别人|他人|同事|朋友|原来|当时)",text[max(0,match.start()-36):match.end()+42]):continue
            # A ban quoted by another speaker is not the user's own disclosure boundary.
            if re.search(r"[“「『‘\"][^”」』’\"\n]*$",text[:match.start()]) or re.search(r"(?:她|他|他们|对方|有人).{0,6}(?:说|问|转述)[^。！？\n]{0,16}$",prefix):continue
            found.append((r["turn"],match.start(),match,r))
    if not found:return default
    _,_,m,r=max(found,key=lambda v:v[:2])
    if r["turn"]<=last_release:return default
    label=f"对方此前说明的转述边界（第{r['turn']}轮用户原话）：";quote=m[0]
    out=label+quote+"。\n"+_SAFE
    if len(out)>limit:return default
    x,y=r["start"]+m.start(),r["start"]+m.end()
    provenance=dict(turn=r["turn"],role="user",time=r["time"],start=x,end=y)
    sources=r.get("supporting_sources",());ids=r.get("source_ids",())
    single=(len(sources)==1 and sources[0].get("turn")==r["turn"] and sources[0].get("role")=="user"
            and sources[0].get("start",x+1)<=x<y<=sources[0].get("end",y-1))
    item=dict(provenance,text=quote,source_ids=[i for i in ids if type(i) is int] if single else [],
              supporting_sources=[dict(provenance)],prompt_start=len(label),prompt_end=len(label)+len(quote))
    return out,[item]
