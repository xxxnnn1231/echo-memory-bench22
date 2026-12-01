"""Tie the native model server's lifetime to its Python host on Windows and POSIX."""
import os
from pathlib import Path
import subprocess
import sys
import threading


def start_backend(argv,*,cwd,env):
    # The host owns the only write handle. The kernel closes it even when the
    # host is terminated without running its Python finally blocks.
    return subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),*argv],
                            cwd=cwd,env=env,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,close_fds=True,
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def stop_backend(process):
    if process is None:
        return
    if process.stdin:
        process.stdin.close()
    process.wait(timeout=25)


def supervise(argv):
    owner_closed=threading.Event()
    def read_owner():
        try:
            os.read(0,1)
        finally:
            owner_closed.set()
    model=subprocess.Popen(argv,stdin=subprocess.DEVNULL,close_fds=True,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    try:
        threading.Thread(target=read_owner,daemon=True).start()
        while model.poll() is None and not owner_closed.wait(.2):
            pass
    finally:
        if model.poll() is None:
            model.terminate()
            try:
                model.wait(timeout=10)
            except subprocess.TimeoutExpired:
                model.kill()
        model.wait()
    return model.returncode


if __name__=='__main__':
    raise SystemExit(supervise(sys.argv[1:]))
