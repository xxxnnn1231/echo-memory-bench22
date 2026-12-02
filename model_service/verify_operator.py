"""Check the files for an organizer-operated OpenAI-compatible Qwen endpoint."""
import argparse
import json
from pathlib import Path

if __package__:
    from .prepare_assets import locked_filename, platform_key, verified
else:
    from prepare_assets import locked_filename, platform_key, verified


def required(backend, platform):
    service = Path(__file__).resolve().parent
    model = json.loads((service / 'passage-assets.json').read_bytes())['weights']
    releases = json.loads((service / 'openai-backends.json').read_bytes())
    manifest = json.loads((service.parent / 'MODEL-MANIFEST.json').read_bytes())
    wheel, = (w for w in manifest['requires']['python_wheel']['one_per_platform']
              if w['target'] == platform)
    packages = releases['platforms'][platform][backend]
    return [model, wheel, *packages]


def check(assets, items):
    for item in items:
        path = assets / locked_filename(item['filename'])
        if not verified(path, item['sha256']):
            raise FileNotFoundError(f'{path.name} 缺失。请在联网准备机下载 {item["url"]}')
        print(f'{item["sha256"]}  {path.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--assets', type=Path, help='含全部预置文件的目录')
    mode.add_argument('--list', action='store_true', help='列出本机需要的固定下载地址与校验值')
    parser.add_argument('--backend', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--platform', choices=('windows-x64', 'linux-x64'),
                        help='最终运行平台，默认为本机')
    args = parser.parse_args()
    try:
        items = required(args.backend, args.platform or platform_key())
        if args.list:
            for item in items:
                print(item['filename'], item['sha256'], item['url'], sep='\n')
        else:
            check(args.assets, items)
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
