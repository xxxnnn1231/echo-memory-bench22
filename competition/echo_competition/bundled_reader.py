"""Materialize the two pinned local model assets using files from this plugin."""
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import tarfile
import tempfile
from zipfile import ZipFile


SERVICE = Path(__file__).resolve().parents[2] / 'model_service'
ASSET_LOCK = SERVICE / 'reader-assets.json'


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def platform_key():
    if platform.machine().lower() not in ('amd64', 'x86_64') or platform.system() not in ('Windows', 'Linux'):
        raise OSError('the bundled language model supports Windows and Linux x64')
    return platform.system().lower() + '-x64'


def location():
    override = os.environ.get('ECHO_READER_HOME')
    if override:
        return Path(override).expanduser()
    return Path.home() / '.cache/echo-memory' / ('bench22-qwen3-4b-2507-q4km-b12816-' + platform_key())


def matches(path, expected):
    return path.is_file() and digest(path) == expected


def publish(path, expected, write, executable=False):
    """A reader only observes complete, verified files, even on a concurrent first launch."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.preparing-', delete=False) as handle:
        pending = Path(handle.name)
    try:
        with pending.open('wb') as stream:
            write(stream)
        if digest(pending) != expected:
            raise ValueError('bundled asset checksum mismatch: ' + path.name)
        if executable:
            pending.chmod(0o755)
        try:
            os.replace(pending, path)
        except PermissionError:
            if not matches(path, expected):
                raise
    finally:
        pending.unlink(missing_ok=True)


def prepare_weights(target, service, weight):
    model_path = target / weight['filename']
    if not matches(model_path, weight['sha256']):
        def join_parts(output):
            for name in weight['parts']:
                with (service / 'bundled' / name).open('rb') as part:
                    shutil.copyfileobj(part, output, 1024 * 1024)
        publish(model_path, weight['sha256'], join_parts)


def prepare(target, service=SERVICE, *, reader=True):
    lock='reader-assets.json' if reader else 'native-backends.json'
    info = json.loads((service / lock).read_bytes())
    bundled = service / 'bundled'
    native = info['backends'][platform_key()]
    target = Path(target).resolve()
    backend = target / 'backend'
    backend.mkdir(parents=True, exist_ok=True)
    if reader:
        prepare_weights(target, service, info['weights'])

    missing = {member: value for member, value in native['files'].items()
               if not matches(backend / PurePosixPath(member).name, value)}
    if missing:
        archive = bundled / native['filename']
        if digest(archive) != native['sha256']:
            raise ValueError('bundled native release checksum mismatch')
        packed = ZipFile(archive) if archive.suffix == '.zip' else tarfile.open(archive, 'r:gz')
        with closing(packed):
            for member, expected in missing.items():
                name = PurePosixPath(member).name
                source = packed.open(member) if isinstance(packed, ZipFile) else packed.extractfile(member)
                with closing(source):
                    publish(backend / name, expected, lambda out: shutil.copyfileobj(source, out, 1024 * 1024),
                            executable=name == 'llama-server')
    if os.name != 'nt':
        (backend / 'llama-server').chmod(0o755)
    return target
