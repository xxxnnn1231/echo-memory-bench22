"""Pre-stage the locked assets in an explicit operator cache before going offline."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform as sys_platform
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from zipfile import ZipFile


def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def locked_filename(name):
    if not name or Path(name).name!=name or '/' in name or '\\' in name or ':' in name or name in ('.','..'):
        raise ValueError('invalid filename in asset lock')
    return name


def verified(path, expected):
    if not path.exists():return False
    if path.is_symlink() or not path.is_file() or digest(path)!=expected:
        raise ValueError('SHA-256 mismatch: '+str(path)+'；请使用干净的专用缓存目录。')
    return True


def copy_verified(source, dest, sig, executable=False):
    if verified(dest,sig):return
    dest.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent,prefix='.echo-install-',delete=False) as f:
        tmp=Path(f.name)
    try:
        with tmp.open('wb') as f:shutil.copyfileobj(source,f,1024*1024)
        if digest(tmp)!=sig:raise ValueError('SHA-256 mismatch: '+dest.name)
        if executable:tmp.chmod(0o755)
        if not verified(dest,sig):os.replace(tmp,dest)
    finally:
        tmp.unlink(missing_ok=True)


def locked_tar_stream(packed, member, files):
    """Read an ordinary file, including one named by a locked library alias.

    Resolve only within the verified archive; never install a filesystem link.
    Each hop must have the same pinned content digest as the requested name.
    """
    expected = files[member]
    seen = set()
    while member not in seen and files.get(member) == expected:
        seen.add(member)
        item = packed.getmember(member)
        if item.isfile():
            return packed.extractfile(item)
        if not item.issym():
            break
        target = locked_filename(item.linkname)
        member = str(PurePosixPath(member).with_name(target))
    raise ValueError("native library alias does not resolve to a locked regular file: "+member)


def provision(service,inputs,cache,platform):
    service=Path(service);cache=Path(cache).expanduser().resolve()
    passage=json.loads((service/'passage-assets.json').read_bytes())
    if passage['model']!='Qwen3-Embedding-4B-Q4_K_M':raise ValueError('unexpected model in asset lock')
    if platform not in ('windows-x64','linux-x64'):raise ValueError('需要 Windows 或 Linux x64。')
    native=json.loads((service/'native-backends.json').read_bytes())['backends'][platform]
    w=passage['weights']
    weight=cache/locked_filename(w['filename']);archive=locked_filename(native['filename'])
    backend=cache/'backend'
    if backend.is_symlink() or backend.resolve().parent!=cache:raise ValueError('use an independent backend directory')
    missing={}
    for member,sig in native['files'].items():
        short=locked_filename(PurePosixPath(member).name)
        if not verified(backend/short,sig):missing[member]=(backend/short,sig)
    want_weight=not verified(weight,w['sha256'])
    if not missing and not want_weight:return cache
    src=Path(inputs) if inputs is not None else None
    required=[(archive,native['sha256'])] if missing else []
    if want_weight:required.append((weight.name,w['sha256']))
    for name,sig in required:
        if src is None or not verified(src/name,sig):
            raise FileNotFoundError(f'缺少 {name}。请按《安装与验证.md》准备文件，运行 prepare_assets.py --assets 下载目录 --cache 缓存目录。')
    # The inputs are checked as a set before publishing any new files. The cache
    # does not depend on the input directory staying mounted when the run starts.
    if want_weight:
        with (src/weight.name).open('rb') as stream:copy_verified(stream,weight,w['sha256'])
    if missing:
        archive_path=src/archive;zipped=archive_path.suffix=='.zip'
        with closing(ZipFile(archive_path) if zipped else tarfile.open(archive_path,'r:gz')) as packed:
            for member,(dest,sig) in missing.items():
                if zipped:stream=packed.open(member)
                else:stream=locked_tar_stream(packed,member,native['files'])
                with closing(stream):copy_verified(stream,dest,sig,dest.name=='llama-server')
    return cache


def platform_key():
    name=sys_platform.system().lower()
    if sys_platform.machine().lower() not in ('amd64','x86_64') or name not in ('windows','linux'):
        raise OSError('需要 Windows 或 Linux x64。')
    return name+'-x64'


def main():
    cli=argparse.ArgumentParser(description="在断网评测前安装并验证单个 4B 向量模型。本工具不会联网。")
    cli.add_argument('--assets',type=Path,help='预先下载的原始 GGUF 及本平台后端压缩包所在目录；不指定时只核验现有缓存')
    cli.add_argument('--cache',type=Path,required=True,help='持久缓存，与模型服务 ECHO_READER_HOME 指向同一处')
    arg=cli.parse_args()
    path=provision(Path(__file__).resolve().parent,arg.assets,arg.cache,platform_key())
    print('Qwen3-Embedding-4B-Q4_K_M；GGUF 及本平台所有后端文件 SHA-256 已核验。缓存：',path)


if __name__=='__main__':
    try:main()
    except (OSError,ValueError) as ex:raise SystemExit(str(ex))
