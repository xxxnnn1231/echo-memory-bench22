"""One bounded extraction per namespace per round; no provider calls."""
import uuid
import logging
import time
import math
from .extract import extract_facts, extract_slots
from .durable import StaleWork


def extract_user(text,ts,turn):
    from .address import extract_addresses
    return (extract_facts(text,ts,turn,speaker='user') + extract_addresses(text,ts,turn),
            extract_slots(text,ts,turn))


def process_one(store,namespace):
    token=uuid.uuid4().hex
    job=store.claim_job(namespace,token)
    if not job:return False
    try:
        if job['kind']!='extract':raise ValueError('Unsupported job kind')
        turn=int(job['payload']['turn'])
        rows=store._query("SELECT text,ts FROM events WHERE namespace=? AND turn=? AND role='user'",(namespace,turn))
        if not rows:raise StaleWork('Missing source')
        facts,slots=extract_user(rows[0]['text'],rows[0]['ts'],turn)
        store.commit_extraction(job['id'],token,facts,slots)
    except StaleWork:
        # If we still own the lease, count the failure; a deleted or superseded
        # lease remains fenced by finish_job. Never silently retry forever.
        store.finish_job(job['id'],token,False,'source_or_lease_changed')
    except Exception as exc:
        store.finish_job(job['id'],token,False,type(exc).__name__)
    return True


def process_round(store):
    processed=0
    for ns in store.pending_namespaces():
        try:processed+=bool(process_one(store,ns))
        except Exception as exc:
            # Do not leak payloads/identities through unexpected exception text.
            logging.getLogger(__name__).warning('Memory namespace worker failed: %s',type(exc).__name__)
    return processed


def process_batch(store,after_namespace='',max_namespaces=32,should_stop=None,max_seconds=0.25):
    """Bound work between stop checks; cannot preempt one extraction/SQLite wait.

    Returns (processed, cursor). Cursor is scheduling state, not a delivery proof.
    Leases and atomic commits remain the authority for multi-worker ownership.
    """
    processed=0;cursor=after_namespace
    if not math.isfinite(max_seconds) or max_seconds<=0:
        raise ValueError('Positive finite batch time budget required')
    deadline=time.monotonic()+max_seconds
    if should_stop and should_stop():return processed,cursor
    for ns in store.pending_namespaces(limit=max_namespaces,after_namespace=after_namespace):
        if should_stop and should_stop():break
        if time.monotonic()>=deadline:break
        cursor=ns
        try:processed+=bool(process_one(store,ns))
        except Exception as exc:
            logging.getLogger(__name__).warning('Memory namespace worker failed: %s',type(exc).__name__)
    return processed,cursor
