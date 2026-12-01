"""Run the isolated memory adapter with the installed official harness."""
import os
import sys

from echo_entry import registered_entry


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ('runner', 'natural'):
        raise SystemExit('usage: python -m echo_competition.run_bench {runner,natural} [official arguments]')
    from bench22 import natural, runner
    from bench22.systems import REGISTRY

    old = sys.argv
    if any(arg == '--system' or arg.startswith('--system=') for arg in old[2:]):
        raise SystemExit('the memory entry assigns its own system identity')
    gateway = os.environ.get('OPENAI_BASE_URL', '').strip().rstrip('/')
    if not gateway:
        raise SystemExit('set the organizer-supplied OPENAI_BASE_URL')
    for i, arg in enumerate(old[2:], 2):
        if arg.split('=', 1)[0] in ('--gateway', '--gw'):
            value = arg.partition('=')[2] if '=' in arg else (old[i + 1] if i + 1 < len(old) else '')
            if value.rstrip('/') != gateway:
                raise SystemExit('use only the organizer-supplied OPENAI_BASE_URL')
    target = runner if old[1] == 'runner' else natural
    with registered_entry(REGISTRY) as name:
        try:
            sys.argv = [target.__name__, *old[2:], '--system', name]
            target.main()
        finally:
            sys.argv = old


if __name__ == '__main__':
    main()
