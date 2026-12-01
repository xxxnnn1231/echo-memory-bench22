"""Bounded background index preparation, with a publish-time fence.

A cold namespace costs seconds to tokenize, and the host only waits a moment
before it continues the chat. The read that pays that cost therefore arrives
too late for its own reply. This pool moves the cost off the chat path: memory
may ask for a namespace to be prepared ahead of time, and the reply that
follows finds a warm index.

Three invariants make that safe, and each one is enforced below rather than
assumed:

1. **Scheduling metadata only.** A request carries a namespace, an optional
   caller-observed generation and an optional frontier. No question, no answer
   and no user-authored string ever reaches this module, so a prepared index
   cannot encode what someone was about to ask.

2. **One namespace, one build.** Repeated requests for a namespace while a
   build is alive collapse into that build and are counted as coalesced. The
   global slot count is small and a namespace holds at most one slot, so a
   single busy space cannot starve the others.

3. **Re-validate before publishing.** Clearing, restoring a backup, pruning or
   withdrawing a topic advances the store's content revision. A build started
   before that advance describes content the caller may no longer read, so the
   generation is read *again* under the cache lock and the whole snapshot is
   dropped on any mismatch. Losing a build costs a retry; publishing a stale one
   leaks text that was deleted, so the check is deliberately not optimistic.

Failures are recorded, never raised: preparation only affects whether memory is
injected, and a chat read must still work when it fails.
"""
from __future__ import annotations

import threading
import time

# Two slots are enough to overlap a cold start with a warm rebuild, while
# keeping a burst of namespaces from monopolizing SQLite or the GIL.
DEFAULT_CONCURRENCY = 2
# A build holds its slot for a whole load; past this the pool gives up rather
# than queueing work nobody is waiting for any more.
SLOT_TIMEOUT_SECONDS = 30.0
# How much of a namespace a single background build may index before it stops.
# The pool exists to move work off the reply path, so it must never hold a slot
# (and the read gate) for seconds: it loads the newest window, publishes it and
# lets the reply answer from that. The uncovered remainder is reported by the
# index itself rather than pretended away, and any offline route still triggers
# the complete rebuild.
PREPARE_BUDGET_SECONDS = 0.35


class PreparationPool:
    """Per-namespace index builds for one MemoryService.

    The pool borrows the owner's cache lock and loader instead of keeping a
    second copy of either, so a prepared index and a lazily built one are the
    same kind of object and obey the same eviction rules.
    """

    def __init__(self, owner, concurrency=DEFAULT_CONCURRENCY):
        self._owner = owner
        self.concurrency = max(1, int(concurrency))
        self._slots = threading.Semaphore(self.concurrency)
        self._lock = threading.Lock()
        self._tasks = {}
        self._stopped = threading.Event()
        self._counters = {'coalesced': 0, 'completed': 0, 'failed': 0, 'stale_dropped': 0,
                          'cancelled': 0, 'deferred': 0, 'requested': 0, 'rejected': 0,
                          'last_error': '', 'last_generation': None, 'last_frontier': None}

    # -- scheduling -----------------------------------------------------

    def request(self, ns, version=None, frontier=None):
        """Ask for one namespace to be prepared; never raises.

        Returns True when this call started a build, False when it joined an
        existing one (counted as coalesced) or when the request could not be
        scheduled at all. The caller may treat False as "nothing to wait for".

        True means a build is now running for this namespace. A pool that has
        been stopped, or a namespace whose build is being cancelled, will not
        run anything, so those calls answer False and increment `rejected`
        instead of advertising work that never happens.
        """
        try:
            key = self._key(ns)
        except (TypeError, ValueError):
            with self._lock:
                self._counters['failed'] += 1
                self._counters['last_error'] = 'InvalidNamespace'
            return False
        with self._lock:
            task = self._tasks.get(key)
            if task is not None and task['alive']:
                self._counters['coalesced'] += 1
                return False
            if self._stopped.is_set() or key in self._cancelled:
                # Nothing would be built: the run loop exits on both conditions.
                self._counters['rejected'] += 1
                return False
            self._counters['requested'] += 1
            self._tasks[key] = {'alive': True, 'thread': None,
                                'started': time.monotonic()}
        thread = threading.Thread(target=self._run, args=(key, version, frontier),
                                  name='echo-prepare', daemon=True)
        with self._lock:
            entry = self._tasks.get(key)
            if entry is not None:
                entry['thread'] = thread
        try:
            thread.start()
        except Exception as exc:  # no free thread: report, do not propagate
            self._finish(key)
            with self._lock:
                self._counters['failed'] += 1
                self._counters['last_error'] = type(exc).__name__
            return False
        return True

    def cancel(self, ns=None):
        """Stop one namespace's build, or every build when ns is None.

        A cancellation is aimed at the build that is running right now, so it is
        only recorded when such a build exists. Marking an idle namespace would
        park a tombstone that no completion ever consumes, and every later
        request for that space would die in the run loop without building
        anything: one cancel, and the space could never be prepared again for
        the lifetime of this pool. Both the liveness check and the marker live
        under the same lock the run loop and `request()` use, so the marker
        cannot be left behind by a build that finishes mid-cancel.
        """
        if ns is None:
            self._stopped.set()
            return True
        try:
            key = self._key(ns)
        except (TypeError, ValueError):
            return False
        with self._lock:
            task = self._tasks.get(key)
            if task is None or not task['alive']:
                return True  # nothing running: idempotent no-op, no marker
            self._cancelled.add(key)
        return True

    def stop(self, timeout=5.0):
        """Host shutdown: refuse new builds and let running ones unwind."""
        self._stopped.set()
        return self.drain(timeout)

    def drain(self, timeout=5.0):
        """Wait for live builds to record their outcome; returns the slow count."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._lock:
                live = [t.get('thread') for t in self._tasks.values() if t['alive']]
            live = [t for t in live if t is not None]
            if not live:
                return 0
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return len(live)
            for thread in live:
                thread.join(timeout=min(0.05, remaining))

    # -- status ---------------------------------------------------------

    def status(self, ns=None):
        """Observable preparation state; empty namespaces report pool totals."""
        with self._lock:
            counters = dict(self._counters)
            alive = {k for k, v in self._tasks.items() if v['alive']}
        out = dict(counters)
        out['in_flight'] = len(alive)
        out['concurrency'] = self.concurrency
        out['stopped'] = self._stopped.is_set()
        if ns is not None:
            try:
                key = self._key(ns)
            except (TypeError, ValueError):
                out['namespace'] = None
                out['prepared'] = False
                return out
            cached = key in getattr(self._owner, '_indexes', {})
            out['namespace'] = key
            out['prepared'] = cached
            out['preparing'] = key in alive
            out['in_flight'] = 1 if key in alive else 0
        else:
            out['preparing'] = bool(alive)
        return out

    # -- work -----------------------------------------------------------

    def _run(self, key, version, frontier):
        got = self._slots.acquire(timeout=SLOT_TIMEOUT_SECONDS)
        try:
            if not got:
                with self._lock:
                    self._counters['deferred'] += 1
                    self._counters['last_error'] = 'ConcurrencyLimit'
                return
            if self._stopped.is_set():
                with self._lock:
                    self._counters['cancelled'] += 1
                return
            with self._lock:
                # Read under the same lock cancel() writes it, so a cancel that
                # lands while this build waits for a slot is still seen.
                if key in self._cancelled:
                    self._counters['cancelled'] += 1
                    return
            self._build(key, version, frontier)
        finally:
            if got:
                self._slots.release()
            self._finish(key)

    def _build(self, key, version, frontier):
        owner = self._owner
        try:
            # A busy space defers instead of queueing: the reply waiting on that
            # gate has a deadline, so the background build yields to it.
            with owner._try_reading(key) as acquired:
                if not acquired:
                    with self._lock:
                        self._counters['deferred'] += 1
                        self._counters['last_error'] = 'NamespaceBusy'
                    return
                idx, loaded = self._load(owner, key)
            if idx is None:
                with self._lock:
                    self._counters['cancelled'] += 1
                return
            built = idx.version
            observed_frontier = int(idx.last_id)
            outcome, detail = self._publish(owner, key, idx, built)
            with self._lock:
                if outcome == 'published':
                    self._counters['completed'] += 1
                    self._counters['last_error'] = ''
                    self._counters['last_generation'] = built[0] if isinstance(built, tuple) else built
                    self._counters['last_frontier'] = observed_frontier
                else:
                    self._counters['stale_dropped'] += 1
                    self._counters['last_error'] = detail
        except Exception as exc:
            # A failed build only means this reply has no injected memory.
            with self._lock:
                self._counters['failed'] += 1
                self._counters['last_error'] = type(exc).__name__

    def _load(self, owner, key):
        """Build the index without leaving an unvalidated snapshot in the cache.

        `_sync` publishes what it loads. That is right for a chat read, which
        validated the generation in the same breath, but wrong for a build: the
        generation can still advance before publish, and caching first would put
        pre-invalidation text within one read of the caller. So the snapshot is
        taken out of the cache immediately and re-adopted only at the fence.
        """
        with owner._lock:
            previous = owner._indexes.get(key)
        idx, loaded = owner._sync(key, deadline=time.monotonic() + PREPARE_BUDGET_SECONDS)
        with owner._lock:
            if owner._indexes.get(key) is idx and previous is not idx:
                owner._indexes.pop(key, None)
        return idx, loaded

    def _publish(self, owner, key, idx, built):
        """Re-validate the generation, then adopt the snapshot under the cache lock.

        The re-read has to happen while holding the same lock that guards the
        cache, otherwise a clear could land between the check and the store.
        """
        with owner._lock:
            if owner.store.read_version(key) != built:
                if owner._indexes.get(key) is idx:
                    owner._indexes.pop(key, None)
                return 'stale', 'StaleGeneration'
            if self._stopped.is_set() or key in self._cancelled:
                if owner._indexes.get(key) is idx:
                    owner._indexes.pop(key, None)
                return 'stale', 'Cancelled'
            # Another reader may have loaded the same generation while we built;
            # either snapshot describes identical content, so keep whichever is
            # already cached rather than replacing a warm entry.
            existing = owner._indexes.get(key)
            if existing is not None and existing.version == built and existing is not idx:
                return 'published', ''
            owner._indexes[key] = idx
            owner._indexes.move_to_end(key)
            weight = sum(i.estimated_bytes for i in owner._indexes.values())
            while owner._indexes and (len(owner._indexes) > owner.max_namespaces
                                      or weight > owner.cache_budget_bytes):
                _name, old = owner._indexes.popitem(last=False)
                weight -= old.estimated_bytes
        return 'published', ''

    def _finish(self, key):
        """Retire one build and consume its cancellation marker, if any.

        The pool guarantees a marker exists only while a live build exists, so
        this is the single point where a marker must go away: whichever way a
        build ends -- published, deferred, cancelled early or failed -- the
        marker is cleared here. Leaving it behind would silently disable every
        future preparation of that namespace.
        """
        with self._lock:
            task = self._tasks.get(key)
            if task is not None:
                task['alive'] = False
            self._cancelled.discard(key)

    @staticmethod
    def _key(ns):
        if not isinstance(ns, str):
            if isinstance(ns, int) and not isinstance(ns, bool):
                return str(ns)
            raise TypeError('Namespace must be a string')
        if not ns.strip():
            raise ValueError('Namespace required')
        return ns

    @property
    def _cancelled(self):
        # Lazily created so an old pickled/instantiated pool cannot miss it.
        bag = self.__dict__.get('_cancelled_keys')
        if bag is None:
            bag = set()
            self.__dict__['_cancelled_keys'] = bag
        return bag
