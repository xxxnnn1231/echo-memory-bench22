"""Witnesses for a dated decision, supplementary to the subject being discussed."""
from datetime import date
import re
from .agenda_sources import pause_reminders,quiet_request

_CHOICE=re.compile(r'要不要|能不能|来得及|方便不|答不答应|应不应|该怎么回|怎么回[他她复]|该不该|能去吗|能来吗|排得开|有空吗|抽得出|赶得上|会不会.{0,6}(?:冲突|撞)|'
                   r'(?:怎么|如何|提前|帮我|想把|留出).{0,12}(?:安排|时间|订好|定下|做准备)|(?:安排|行程|档期|时间).{0,16}(?:定下|确定|冲突|撞|来得及|排|确认)|'
                   r'得(?:先|提前).{0,10}(?:定|安排)|(?:我想|我准备|我打算).{0,30}(?:带.{0,6}去|出趟门|出城|赴约|出差)')
_EXCLUDE=re.compile(r'假设|举例|比方说|替.{0,4}(?:他|她|别人|室友|同事)问|你觉得.{0,4}(?:天气|股价)|别翻|不用提|不要翻|纯属|安排.{0,4}(?:剧情|小说)|(?:之前|以前|上次|原先|当时).{0,8}(?:约在|定在|说过|安排)')
_OWN=re.compile(r'我(?:们|俩|和|跟|已(?:经)?|亲口|之前|早就|当时|还)?(?:答应|约好|约了|说好|预约|定好|敲定|负责|得|要|需要|去)|咱们(?:说好|约好|定好)|'
                r'(?:来接|来找|约|陪|提醒)我(?!的|同[事学]|朋友|[表堂]?[爸妈兄弟姐妹叔姨舅爷奶])|轮到我')
_UNCERTAIN=re.compile(r'听说|据说|好像|不一定|举例|假如|如果|还没定|也许|犹豫|可能会|[“「『"]|[?？]')

def dated_sources(question,now,history,cut,live,permit,resolve,book,agenda,updates,supplied):
    if not _CHOICE.search(question) or _EXCLUDE.search(question) or pause_reminders(question) or quiet_request(question):
        return None
    try:today=date.fromisoformat(str(now)[:10])
    except ValueError:return None
    dates={row[3] for row in resolve(question,today) if row[3]}
    if len(dates)!=1:return None
    target=dates.pop()
    if not 0<=(target-today).days<=45 or agenda.paused(today,live,cut,permit):return None
    offered={s:level for s,_,level in agenda.due(target,question,history,live,cut,permit) if level>=5}
    for s in book.on(target,history,live,cut,permits=permit):
        origin=book.occurrence(target,s)
        if origin and origin[2]==target and origin[0]>=4:offered[s]=max(offered.get(s,0),origin[0])
    seen=set(supplied);chosen=[]
    for (n,r,a,b),_ in sorted(offered.items(),key=lambda row:(-row[1],-row[0][0],row[0][2])):
        s=n,r,a,b
        if n in seen or r!='user' or n not in live or not 1<=n<=cut or not permit(*s) or b-a>420:continue
        raw=history[n-1][r][a:b]
        if not _OWN.search(raw) or _UNCERTAIN.search(raw) or agenda.is_closed(s,history,live,cut,permit) or updates.completed(s,history,live,cut,permit):continue
        chosen.append(s);seen.add(n)
        if len(chosen)>=2:break
    if chosen:return target,chosen
