"""Select an installed memory profile for a caller-supplied benchmark gateway."""
from contextlib import contextmanager, ExitStack, nullcontext
from dataclasses import replace
from pathlib import Path
import json
from types import SimpleNamespace

# This module belongs inside the entry worker, never in the evaluator process.
import os
if 'BENCH22_EVAL_TOKEN' in os.environ:
    raise RuntimeError('use echo_entry.registered_entry from the evaluator process')

from .system import Config, EchoCompetitionSystem
from .local_bge import EvaluatorEmbeddings
from .device_reader import DeviceReaderGateway, PassageEmbeddingGateway
from . import passage_encoder


def distribution_profile():
    manifest = Path(__file__).resolve().parents[2]/'MODEL-MANIFEST.json'
    system = json.loads(manifest.read_bytes())['system']
    profiles = {'echo-memory-comp-local-reader': 'local-reader',
                'echo-memory-comp-passage-reader': 'passage-reader',
                'echo-memory-comp-episodic-reader': 'episodic-reader',
                'echo-memory-comp-vector-funnel': 'vector-funnel',
                'echo-memory-comp-single-encoder': 'single-encoder'}
    if system not in profiles:
        raise ValueError('unrecognized distribution profile')
    return profiles[system]


class EvaluatorMemory(EchoCompetitionSystem):
    """Keep the question out of checkpoints, and identify a broken model run immediately."""
    strict_models = True

    def ingest(self, turn):
        super().ingest(turn)
        if self.cfg.embedding_enabled and self.hybrid.last_ingest_error:
            raise RuntimeError('document embedding unavailable: ' + self.hybrid.last_ingest_error)

    def retrieve(self, question, now, cutoff_turn, item_id=None):
        result = super().retrieve(question, now, cutoff_turn, item_id)
        status = result.meta.get('hybrid', {}).get('query_status', '')
        if self.cfg.embedding_enabled and status.startswith('fallback:'):
            raise RuntimeError('query embedding unavailable: ' + status)
        return result


def load_profile(name):
    """Load the named profile without changing its declared model or scoring identity."""
    if name == 'selective':  # Existing launchers may still use the old profile name.
        name = 'local-bge'
    if name == 'passage-reader':
        return replace(load_profile('local-reader'), qwen_passages=True)
    if name == 'episodic-reader':
        return replace(load_profile('passage-reader'), catalogued_sources=True)
    if name == 'vector-funnel':
        profile=load_profile('passage-reader')
        return replace(profile,device_reader=False,evidence_limit=32,supplementary_originals=17)
    if name == 'single-encoder':
        return replace(load_profile('vector-funnel'),landmark_embeddings=False)
    if name not in ('algorithm','local-bge','local-reader'):
        raise ValueError('unknown memory profile: '+str(name))
    return Config.load(Path(__file__).resolve().parents[1] / f'profile.{name}.json')


def _model_transport(gateway,config):
    if config.device_reader:
        return DeviceReaderGateway(gateway,passage=config.qwen_passages)
    if config.qwen_passages:
        return PassageEmbeddingGateway(gateway,passage=True,landmarks=config.landmark_embeddings)
    return EvaluatorEmbeddings(gateway) if config.embedding_enabled else None


@contextmanager
def registered_profile(registry, profile='local-bge', *, work_dir=None):
    """Register a distinct result identity and release each persona's SQLite handles."""
    profile = 'local-bge' if profile == 'selective' else profile
    config = load_profile(profile)
    name = 'echo-memory-comp-' + profile
    if name in registry:
        raise ValueError('profile registry name already in use: ' + name)
    with ExitStack() as engines:
        def factory(gateway):
            embeddings = _model_transport(gateway,config)
            return engines.enter_context(EvaluatorMemory(embeddings, config=config, work_dir=work_dir))

        registry[name] = factory
        try:
            yield name
        finally:
            del registry[name]


def probe_profile(gateway, profile='local-bge'):
    """Exercise one original turn through the selected route without a document cache.

    Passing a real model gateway can incur charges. The evaluator supplies the
    client and owns metering, retries and any hard budget exception.
    """
    config = load_profile(profile)
    calls=set()
    def observed(route,body,phase,tag=''):
        response=gateway.post(route,body,phase,tag)
        if route=='/embeddings' and response.get('usage',{}).get('prompt_tokens',0)>0:
            calls.add((body['model'],phase))
        return response
    monitor=SimpleNamespace(post=observed,request_scope=getattr(gateway,'request_scope',nullcontext))
    transport=_model_transport(monitor,config)
    with EvaluatorMemory(transport, config=config) as system:
        source, question = ('青铜壶放在靠窗的柜子里。', '青铜壶放在哪里？')
        if profile in ('local-bge','selective','local-reader'):
            source, question = ('我最喜欢用黄铜书签，出门读书就带它。', '想挑个读书用的书签当礼物，有什么建议？')
        system.ingest({'turn': 1, 'time': '2030-01-01T10:00:00+08:00',
                       'user': source, 'assistant': ''})
        if config.embedding_enabled and config.landmark_embeddings and not system.hybrid.vectors:
            return {'ok': False, 'profile': profile, 'failed_stage': 'document_embedding',
                    'error': system.hybrid.last_ingest_error}
        result = system.retrieve(question, '2030-01-02T09:00:00+08:00', 1)
        meta = result.meta.get('hybrid', {})
        stage = None
        if config.qwen_passages and (passage_encoder.METERED_MODEL,'ingest') not in calls:
            stage='passage_document_embedding'
        elif config.qwen_passages and (passage_encoder.METERED_MODEL,'retrieve') not in calls:
            stage='passage_query_embedding'
        elif config.embedding_enabled and not config.qwen_passages and meta.get('query_status') != 'ok':
            stage = 'query_embedding'
        elif config.vector_rerank_enabled and meta.get('rerank_status') != 'ok':
            stage = 'rerank'
        elif result.used_turns != [1]:
            stage = 'source_retrieval'
        if stage is None and config.device_reader:
            selection=system.reader.select(question,'2030-01-02T09:00:00+08:00','',[source])
            if selection!=[0]:
                stage='local_reader_selection'
        return {'ok': stage is None, 'profile': profile, 'failed_stage': stage,
                'hybrid': meta, 'used_turns': result.used_turns,
                'verified_embedding_calls':[list(pair) for pair in sorted(calls)]}


def main(argv=None):
    import argparse
    import json
    import os

    parser = argparse.ArgumentParser(description='Check one synthetic turn against the selected memory profile.')
    parser.add_argument('--profile', choices=('algorithm','local-bge','local-reader','passage-reader','episodic-reader','vector-funnel','single-encoder'), default=distribution_profile())
    parser.add_argument('--gateway', default=os.environ.get('OPENAI_BASE_URL'), help='operator-supplied OPENAI_BASE_URL')
    parser.add_argument('--run', help='budgeted evaluator run ID for the probe')
    args = parser.parse_args(argv)
    gw = None
    if args.profile != 'algorithm':
        if not (args.gateway and args.gateway == os.environ.get('OPENAI_BASE_URL') and args.run):
            parser.error('the BGE probe requires evaluator OPENAI_BASE_URL and --run')
        from bench22.systems import Gateway
        gw = Gateway(args.gateway, run=args.run, system='echo-memory-comp-' + args.profile)
    report = probe_profile(gw, args.profile)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
