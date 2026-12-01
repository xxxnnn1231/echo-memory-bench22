"""Entry-side worker. Receives individual conversations over pipes, never the dataset or credentials."""
import json
import os
from pathlib import Path
import sys


def run():
    if any(k in os.environ for k in ("BENCH22_EVAL_TOKEN", "BENCH22_HOME", "OPENAI_API_KEY",
                                      "OPENAI_BASE_URL", "BENCH22_LOCAL_URL")):
        raise RuntimeError("memory worker requires a separate, clean environment")
    def deny_network(event, args):
        if event in ("socket.__new__", "socket.getaddrinfo", "socket.connect"):
            raise PermissionError("entry worker uses only its evaluator-owned embedding pipe")
    sys.addaudithook(deny_network)
    wire = sys.stdout.buffer
    sys.stdout = sys.stderr
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from echo_competition.bench_profile import registered_profile
    from echo_competition.preflight import verify_models

    def send(value):
        wire.write(json.dumps(value, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")).encode("utf8") + b"\n")
        wire.flush()

    class ModelPipe:
        def post(self, route, body, phase, tag=""):
            if route != "/embeddings":
                raise ValueError("this entry declares only embeddings")
            send(["embedding", body, phase, tag])
            packet = json.loads(sys.stdin.buffer.readline())
            if len(packet) != 2 or packet[0] != "reply":
                raise RuntimeError("embedding service did not reply")
            return packet[1]

    registry, pipe = {}, ModelPipe()
    with registered_profile(registry, "single-encoder", work_dir=Path.cwd()) as system:
        memory = registry[system](pipe)
        for line in sys.stdin.buffer:
            op, *args = json.loads(line)
            try:
                if op == "open":
                    result = None
                elif op == "check":
                    verify_models(pipe, passage=True, reader=False, landmarks=False)
                    result = None
                elif op == "ingest":
                    result = memory.ingest(*args)
                elif op == "retrieve":
                    r = memory.retrieve(*args)
                    result = dict(prompt=r.prompt, used_turns=r.used_turns, meta=r.meta)
                elif op == "mark":
                    result = memory.mark()
                elif op == "rewind":
                    result = memory.rewind(tuple(args[0]))
                else:
                    raise ValueError("unknown entry operation")
            except ValueError as exc:
                send(["invalid", str(exc)])
                continue
            send(["result", result])


if __name__ == "__main__":
    run()
