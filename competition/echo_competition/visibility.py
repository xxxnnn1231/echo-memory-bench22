"""Prefix visibility over committed turns using the durable store's literal policy."""
from bisect import bisect_right


class PrefixVisibility:
    def __init__(self, policy):
        self.policy = policy
        self.accepted = []
        self.scopes = {}
        self.blocked_from = {}

    def append(self, row, turns):
        number = row['turn']
        topic = self.policy.disclosure_scope(row['user'])
        if topic and topic not in self.scopes:
            self.scopes[topic] = number
            for earlier in self.accepted:
                if earlier not in self.blocked_from and self._matches(topic, turns[earlier - 1]):
                    self.blocked_from[earlier] = number
        if any(self.policy.restricted_by_scope(row[role], self.scopes) for role in ('user', 'assistant')):
            self.blocked_from[number] = number
        self.accepted.append(number)

    def _matches(self, topic, row):
        return any(self.policy.scope_matches(topic, row[role]) for role in ('user', 'assistant'))

    def visible(self, cutoff):
        count = bisect_right(self.accepted, cutoff)
        permitted = set(self.accepted[:count])
        permitted.difference_update(n for n, first in self.blocked_from.items() if first <= cutoff)
        return permitted, count

    def rewind(self, cutoff):
        del self.accepted[bisect_right(self.accepted, cutoff):]
        self.scopes = {topic: first for topic, first in self.scopes.items() if first <= cutoff}
        self.blocked_from = {n: first for n, first in self.blocked_from.items() if first <= cutoff}

