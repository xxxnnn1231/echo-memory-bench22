"""Operator CLI for the Echo Bench 2.2 memory system."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
from tempfile import gettempdir

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'competition'))
from echo_entry import EntryProcess, registered_entry, SYSTEM


def run_id(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}', value):
        raise argparse.ArgumentTypeError('use a run ID with letters, digits, period, underscore or hyphen')
    return value


def official_home():
    value = os.environ.get('BENCH22_HOME')
    if not value:
        raise ValueError('set BENCH22_HOME to the organizer checkout’s benchmark-2.2 directory')
    home = Path(value).expanduser().resolve()
    if not (home / 'harness/bench22/systems.py').is_file():
        raise ValueError('BENCH22_HOME must contain harness/bench22/systems.py')
    sys.path.insert(0, str(home / 'harness'))
    return home


def operator_ledgers(folder):
    """Resolve existing operator-owned inputs. Only the gateway/operator may provision them."""
    paths=(folder/'spend-ledger.jsonl', folder/'natural/spend-ledger.jsonl')
    for path in paths:
        if not path.is_file():
            raise ValueError('missing gateway ledger: '+str(path)+
                             '; ask the gateway operator to expose the live metered records before evaluation')
        with path.open('rb'):
            pass
    return paths


@contextmanager
def fresh_evaluation(folder, run, ledgers):
    """Reserve this local launch and refuse to consume another package's results."""
    out = folder / run / SYSTEM
    directory = Path(gettempdir()) / 'echo-bench22-operator-locks'
    directory.mkdir(exist_ok=True)
    key = os.path.normcase(str(out.resolve())).encode('utf8')
    # Keep a stable lock file; the operating system releases the lock on exit or crash.
    # Unlinking it would let another process open a different inode for the same run.
    with (directory / (sha256(key).hexdigest() + '.lock')).open('a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError('could not reserve this run ID for a single launch: '+run) from error
        if out.exists():
            raise ValueError('run ID already has an output directory for this system; retained all records: '+run)
        for index, path in enumerate(ledgers):
            if any(path.samefile(earlier) for earlier in ledgers[:index]):
                continue
            with path.open(encoding='utf8') as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    name = row.get('system') or ''
                    if row.get('run') == run and (name == SYSTEM or name.startswith(SYSTEM + ':')):
                        raise ValueError('run ID already has metered calls for this system; retained all records: '+run)
        yield


def note_isolation(folder, run, split):
    """Read the organizer's separate isolation results; never clear or reclassify a flag."""
    root = folder / run / SYSTEM
    structured = json.loads((root/split/'summary.json').read_bytes())
    natural = json.loads((root/('natural-'+split)/'summary.json').read_bytes())
    canary = json.loads((root/split/'sentinel-enforced.json').read_bytes())
    if (any((x['run'],x['system'],x['split']) != (run,SYSTEM,split) for x in (structured,natural))
            or canary['system'] != SYSTEM or canary['mode'] != 'enforced'):
        raise ValueError('official isolation reports do not match the requested run')
    rows = canary['rows']
    if not rows or len({r['id'] for r in rows}) != len(rows) or canary['n_points'] != len(rows):
        raise ValueError('missing or incomplete official canary checks; retain the results for review')
    boards = list(structured['boards'].values())
    if not boards:
        raise ValueError('missing structured isolation reports')
    if (canary['n_leaks'] or canary['leaks'] or any(r['leaked_nonces'] or r['turns_after_cutoff']
            or r['own_canary_leaked'] for r in rows) or any(b['leak_flags'] for b in boards)
            or natural['leak_flags'] or natural['n_contaminated'] or natural['tail_contamination']):
        raise ValueError('official isolation checks flagged leakage or cross-scene content; inspect the unchanged reports')
    twins = sum(len(b['time_twin_leak_flags']) for b in boards)
    print(f'Isolation receipts: {len(rows)} canary points, {twins} time-twin flags. '+
          ('Organizer review required; retain the original flags and source evidence.' if twins else
           'No flags reported by these checks.'), file=sys.stderr)


def check_natural_ledger(paths, run, split):
    def records(path):
        phases=set()
        entries=Counter()
        with path.open(encoding='utf8') as stream:
            for line in stream:
                if not line.strip():
                    continue
                row=json.loads(line)
                system=row.get('system','')
                phase=row.get('phase')
                if (row.get('run')!=run or not system.startswith(SYSTEM+':') or
                    not system.endswith(':natural-'+split) or phase not in ('ingest','retrieve')):
                    continue
                if (row.get('entry') is not True or row.get('route') not in ('embed','chat','rerank')
                    or type(row.get('in_tokens')) is not int or row['in_tokens']<=0
                    or type(row.get('out_tokens')) is not int or row['out_tokens']<0 or not row.get('model')):
                    raise ValueError('invalid memory metering row in '+str(path))
                entries[json.dumps(row,sort_keys=True,separators=(',',':'))]+=1
                phases.add(phase)
        if phases!={'ingest','retrieve'}:
            raise ValueError('missing metered natural ingest/retrieve records for this run at '+str(path))
        return entries
    primary,natural=paths
    canonical=records(primary)
    if not primary.samefile(natural) and records(natural)!=canonical:
        raise ValueError('natural memory metering rows differ from the gateway ledger; no summary produced')


def note_structured_attribution(path, run):
    """Report the organizer runner's unlabeled warm-up ingestion, without assigning a board."""
    count, amount = 0, Decimal(0)
    with path.open(encoding='utf8') as ledger:
        for line in ledger:
            if not line.strip():
                continue
            row = json.loads(line, parse_float=Decimal)
            if (row.get('run') == run and row.get('system') == SYSTEM and row.get('entry') is True
                    and row.get('phase') in ('ingest', 'retrieve') and row.get('tag') != 'model-preflight'):
                count += 1
                amount += row['cost_cny']
    if count:
        print(f'Metering notice: {count} entry records (CNY {amount:.8f} in the gateway ledger) '
              'have no board label. Ask the gateway operator to reconcile the structured cost '
              'before quoting a final score. The original ledger and scores are unchanged.', file=sys.stderr)


def run_evaluation(args, home, ledgers):
    from bench22 import natural, runner
    from bench22.systems import REGISTRY

    release = (args.release or home / 'dataset').resolve()
    natural_dir = (args.natural or release / 'natural').resolve()
    shared = ['--release', str(release), '--split', args.split, '--run', args.run, '--system', SYSTEM]
    stages = [(runner, shared)]
    stages.extend((natural, [stage, '--natural', str(natural_dir), *shared])
                  for stage in ('run', 'judge', 'confirm', 'summarize'))
    stages.append((runner, [*shared, '--sentinel']))
    for module, argv in stages:
        if module is natural and argv[0] == 'summarize':
            check_natural_ledger(ledgers, args.run, args.split)
        saved = sys.argv
        with registered_entry(REGISTRY):
            try:
                sys.argv = [module.__name__, *argv]
                module.main()
            finally:
                sys.argv = saved
        if module is runner and '--sentinel' not in argv:
            note_structured_attribution(ledgers[0], args.run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('prepare', help='verify and assemble the declared local models offline')
    if (ROOT/'model_service/install_astrbot.py').is_file():
        host=commands.add_parser('install-astrbot',help='install the offline package in a local AstrBot data directory')
        host.add_argument('--data-dir',type=Path,required=True,help='AstrBot data directory containing plugins/')
    serve = commands.add_parser('serve', help='start the declared local models for the organizer gateway')
    serve.add_argument('--port', type=int, default=18781)
    check = commands.add_parser('check', help='verify every declared model through OPENAI_BASE_URL')
    check.add_argument('--run', type=run_id, required=True)
    evaluate = commands.add_parser('evaluate', help='check local models and run the organizer’s three boards and sentinel')
    evaluate.add_argument('--run', type=run_id, required=True)
    evaluate.add_argument('--split', choices=('dev', 'sealed'), required=True)
    evaluate.add_argument('--release', type=Path, help='dataset directory supplied by the organizer')
    evaluate.add_argument('--natural', type=Path, help='natural board directory if outside the release')
    args = parser.parse_args(argv)
    if args.command=='install-astrbot':
        from model_service.install_astrbot import install
        path,previous=install(ROOT,args.data_dir)
        print('已安装回声记忆。可在 AstrBot 的插件管理中重新加载：',path)
        if previous:
            print('上一版插件已保存在',previous)
        return
    if args.command in ('prepare', 'serve'):
        if 'BENCH22_EVAL_TOKEN' in os.environ:
            raise ValueError('start the model host from its own environment without BENCH22_EVAL_TOKEN')
        from model_service.bench_backend import prepare, serve_models
        cache = prepare()
        print('Declared model assets verified. Cache:', cache, flush=True)
        if args.command == 'serve':
            serve_models(cache, args.port)
        return
    url = os.environ.get('OPENAI_BASE_URL', '').strip().rstrip('/')
    if not url:
        raise ValueError('set OPENAI_BASE_URL to the organizer’s metering gateway before testing')
    home = official_home()
    guard = nullcontext()
    if args.command=='evaluate':
        from bench22 import runner
        folder = Path(runner.ROOT)/'runs/bench22'
        ledgers = operator_ledgers(folder)
        guard = fresh_evaluation(folder, args.run, ledgers)
    from bench22.systems import Gateway
    with guard:
        with EntryProcess(Gateway(url, run=args.run, system=SYSTEM)) as preflight:
            preflight.verify_models()
        if args.command == 'evaluate':
            run_evaluation(args, home, ledgers)
            note_isolation(folder, args.run, args.split)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        sys.exit(str(error))
