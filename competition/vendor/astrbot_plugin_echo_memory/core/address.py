"""Conservative address preferences. A label is not a legal name or global fact.

Keep the complete clause as its applicability condition; do not infer dates,
expiration or arbitrary replacement edges. Ambiguous text stays raw evidence.
"""
import re

PATTERN = re.compile(r'叫我(?P<label>[\u4e00-\u9fffA-Za-z·]{1,12}?)(?=就好|就行|即可|吧|哈|了|[，,。；;！？!?\s]|$)')


def extract_addresses(text, ts, turn):
    results = []
    for clause in re.split(r'[，,。；;\n]', text or ''):
        if not clause or re.search(r'[？?]|什么|怎么|是否|假如|如果|假设|梦见|他说|她说',clause):
            continue
        for match in PATTERN.finditer(clause):
            prefix = clause[:match.start()]
            # "我叫我同事" and "叫我去拿包" are actions, not preferences.
            if prefix.endswith('我') or re.search(r'^(?:去|来|回|拿|帮|做|买|把|别|不要|起来)',match['label']):
                continue
            negative = bool(re.search(r'(?:别|不要|不再).{0,3}$', prefix))
            # An explicit second-person address request or contextual directive.
            if not negative and prefix and not re.search(r'你|以后|私下|平时|面前|时候|时|就|直接|还是|可以|请',prefix):
                continue
            results.append(dict(source_turn=turn,source_ts=ts,subject='user',attribute='address',
                value=match['label'],modality='negated' if negative else 'preference',
                condition=clause,valid_from='',valid_until='',visibility='normal',quote=clause,
                confidence=.7,replaces=0,tags=['address'],
                payload={'scope_text':clause,'kind':'address_preference','extractor_version':'1.5.0'}))
    return results
