"""Evaluator-side process adapter for the single local embedding model."""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from types import SimpleNamespace

SYSTEM = "echo-memory-comp-single-encoder"
MODEL = "local:Qwen3-Embedding-4B-Q4_K_M"
HERE = Path(__file__).resolve().parent


def child_environment(home):
    # Build from a small allowlist. The entry requires no gateway or provider credentials,
    # dataset paths, inherited Python startup hooks, proxies or network configuration.
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "SYSTEMDRIVE") if k in os.environ}
    env.update({k: str(home) for k in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA",
                                         "TEMP", "TMP", "TMPDIR", "XDG_CACHE_HOME")})
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def _packet(pipe, value):
    pipe.write(json.dumps(value, ensure_ascii=False, allow_nan=False,
                          separators=(",", ":")).encode("utf8") + b"\n")
    pipe.flush()


class EntryProcess:
    def __init__(self, gateway, work_dir=None):
        self.gateway = gateway
        url = os.environ.get("OPENAI_BASE_URL", "").strip().rstrip("/")
        if not url or gateway.base.rstrip("/") != url or getattr(gateway, "token", ""):
            raise ValueError("an entry gateway without evaluator credentials at OPENAI_BASE_URL is required")
        if work_dir is not None:
            Path(work_dir).mkdir(parents=True, exist_ok=True)
        self._home = TemporaryDirectory(prefix="echo-entry-", dir=work_dir)
        self._proc = None
        self._closed = False
        self._finished = False
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-B", "-X", "utf8", "-u", str(HERE / "echo_worker.py")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self._home.name,
                env=child_environment(self._home.name), close_fds=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._inbox = Queue()
            self._io_lock = Lock()
            self._reader = Thread(target=self._read, daemon=True)
            self._reader.start()
            self._call("open")
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def _read(self):
        try:
            for line in self._proc.stdout:
                self._inbox.put(line)
        finally:
            self._inbox.put(None)

    def _call(self, op, *args):
        with self._io_lock:
            if self._closed:
                raise RuntimeError("entry process is closed")
            try:
                _packet(self._proc.stdin, [op, *args])
                while True:
                    try:
                        line = self._inbox.get(timeout=600)
                    except Empty:
                        raise TimeoutError("entry worker did not respond") from None
                    if line is None:
                        raise RuntimeError("entry worker exited before replying")
                    msg = json.loads(line)
                    if msg[0] == "result":
                        return msg[1]
                    if msg[0] == "invalid":
                        # Recoverable input error, e.g. a foreign checkpoint.
                        break
                    if msg[0] != "embedding" or len(msg) != 4:
                        raise RuntimeError("unexpected entry response")
                    _, body, phase, tag = msg
                    if (op not in ("ingest", "retrieve", "check") or
                            phase not in ("ingest", "retrieve") or body.get("model") != MODEL or
                            set(body) != {"model", "input"} or
                            getattr(self.gateway, "token", "")):
                        raise ValueError("entry requested an undeclared operation")
                    # Use the live entry client: the official runner may update its system label.
                    result = self.gateway.post("/embeddings", body, phase, tag)
                    _packet(self._proc.stdin, ["reply", result])
            except BaseException as error:
                # In particular, preserve the official client's CeilingExceeded type.
                self.__exit__(type(error), error, error.__traceback__)
                raise
        raise ValueError(msg[1])

    def ingest(self, turn):
        return self._call("ingest", {k: turn.get(k) for k in ("turn", "time", "user", "assistant")})

    def retrieve(self, question, now, cutoff_turn, item_id=None):
        # An item identifier, persona label and result file are never sent to the memory worker.
        return SimpleNamespace(**self._call("retrieve", question, now, cutoff_turn))

    def mark(self):
        return tuple(self._call("mark"))

    def rewind(self, token):
        if not isinstance(token, tuple) or len(token) != 2:
            raise ValueError("invalid checkpoint")
        return self._call("rewind", token)

    def verify_models(self):
        self._call("check")
        print(MODEL.removeprefix("local:") + ": ingest, retrieve verified through the metering gateway", flush=True)

    def _finish(self):
        if self._finished:
            return
        self._closed = True
        proc = self._proc
        if proc is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                # Closing an isolated database and unloading NumPy can take a
                # few seconds on a busy host. Only a stuck worker needs a kill.
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            if hasattr(self, "_reader"):
                self._reader.join(timeout=3)
            proc.stdout.close()
        self._home.cleanup()
        self._finished = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, traceback):
        try:
            self._finish()
        except Exception as cleanup:
            if error is None:
                raise
            error.add_note(f"Memory worker cleanup failed: {type(cleanup).__name__}: {cleanup}")

    def close(self):
        self._finish()


@contextmanager
def registered_entry(registry, *, work_dir=None):
    if SYSTEM in registry:
        raise ValueError("system already registered")
    with ExitStack() as children:
        lock = Lock()
        def factory(gateway):
            child = EntryProcess(gateway, work_dir)
            with lock:
                children.push(child)
            return child
        registry[SYSTEM] = factory
        try:
            yield SYSTEM
        finally:
            del registry[SYSTEM]
