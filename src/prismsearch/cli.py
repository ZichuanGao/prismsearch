"""Command-line interface (`prismsearch`) for indexing, serving, benchmarking, and training."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from prismsearch.config import (
    EngineConfig,
    GRPOTrainConfig,
    SelfEvolutionConfig,
    load_yaml_config,
    resolve_path,
)
from prismsearch.utils.logging import get_logger

logger = get_logger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="prismsearch",
        description="PrismSearch: C++17 search environment, verifiable multi-hop RLVR, and self-evolution",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("build-index", help="Build index and write binary .psidx snapshot")
    p_idx.add_argument("--config", default="configs/env.yaml")
    p_idx.add_argument("--embeddings-npy", default=None)

    p_emb = sub.add_parser("embed-corpus", help="Encode corpus passages to float16 .npy embeddings")
    p_emb.add_argument("--corpus", default="data/processed/corpus.jsonl")
    p_emb.add_argument("--out-npy", default="data/processed/corpus_emb_e5_small.npy")
    p_emb.add_argument("--model", default="intfloat/multilingual-e5-small")
    p_emb.add_argument("--batch-size", type=int, default=256)
    p_emb.add_argument("--max-docs", type=int, default=0)

    p_srv = sub.add_parser("serve", help="Start FastAPI rollout server")
    p_srv.add_argument("--config", default="configs/env.yaml")
    p_srv.add_argument("--host", default="0.0.0.0")
    p_srv.add_argument("--port", type=int, default=8088)

    p_b = sub.add_parser("bench", help="Run throughput and snapshot cold-start benchmark")
    p_b.add_argument("--config", default="configs/env.yaml")
    p_b.add_argument("--out", default="")

    p_ev = sub.add_parser("eval", help="Run resumable evaluation against an OpenAI-compatible endpoint")
    p_ev.add_argument("--config", default="configs/env.yaml")
    p_ev.add_argument("--qa", default="data/processed/dev_qa.jsonl")
    p_ev.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (defaults to runs/eval_2act_baseline or runs/eval_3act by mode)",
    )
    p_ev.add_argument("--num-questions", type=int, default=100)
    p_ev.add_argument("--max-turns", type=int, default=5)
    p_ev.add_argument("--temperature", type=float, default=0.2)
    p_ev.add_argument("--concurrency", type=int, default=4, help="Concurrent evaluation worker threads")
    p_ev.add_argument("--baseline-2act", action="store_true")
    p_ev.add_argument("--overwrite", action="store_true", help="Discard existing checkpoints in --out-dir")

    p_tr = sub.add_parser("train-grpo", help="Train a LoRA policy with multi-turn GRPO")
    p_tr.add_argument("--config", default="configs/grpo_3act.yaml")
    p_tr.add_argument("--max-samples", type=int, default=None)
    p_tr.add_argument("--output-dir", default=None)

    p_se = sub.add_parser("evolve", help="Run trajectory-attributed self-evolution and masked RFT")
    p_se.add_argument("--config", default="configs/self_evolution.yaml")
    p_se.add_argument("--max-samples", type=int, default=None)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.command == "build-index":
        from prismsearch.env.client import InProcessClient

        overrides = {"embeddings_npy": args.embeddings_npy} if args.embeddings_npy else None
        cfg = load_yaml_config(args.config, EngineConfig, overrides=overrides)
        snap_target = cfg.snapshot_path
        cfg_build = cfg.model_copy(update={"snapshot_path": ""})
        client = InProcessClient.from_config(cfg_build, auto_save_snapshot=False)
        snap_file = resolve_path(snap_target)
        snap_file.parent.mkdir(parents=True, exist_ok=True)
        client.engine.save_index(str(snap_file))
        logger.info("Wrote snapshot (%.2f MB) to %s", snap_file.stat().st_size / 1048576.0, snap_file)

    elif args.command == "embed-corpus":
        from prismsearch.data.embeddings import embed_corpus_to_npy

        embed_corpus_to_npy(
            resolve_path(args.corpus),
            resolve_path(args.out_npy),
            model_name=args.model,
            batch_size=args.batch_size,
            max_docs=args.max_docs,
        )

    elif args.command == "serve":
        import uvicorn

        from prismsearch.env.server import create_app

        cfg = load_yaml_config(args.config, EngineConfig)
        uvicorn.run(create_app(engine_cfg=cfg), host=args.host, port=args.port)

    elif args.command == "bench":
        from prismsearch.eval.benchmark import run_rollout_benchmark

        cfg = load_yaml_config(args.config, EngineConfig)
        run_rollout_benchmark(cfg, out_report_path=args.out)

    elif args.command == "eval":
        from prismsearch.eval.pilot import run_api_pilot

        cfg = load_yaml_config(args.config, EngineConfig)
        out_dir = args.out_dir or ("runs/eval_2act_baseline" if args.baseline_2act else "runs/eval_3act")
        run_api_pilot(
            engine_cfg=cfg,
            qa_path=args.qa,
            out_dir=out_dir,
            num_questions=args.num_questions,
            max_turns=args.max_turns,
            temperature=args.temperature,
            two_action_baseline=args.baseline_2act,
            concurrency=args.concurrency,
            overwrite=args.overwrite,
        )

    elif args.command == "train-grpo":
        from prismsearch.rlvr.grpo import run_grpo_training

        train_cfg = load_yaml_config(
            args.config,
            GRPOTrainConfig,
            overrides={"max_samples": args.max_samples, "output_dir": args.output_dir},
        )
        run_grpo_training(train_cfg)

    elif args.command == "evolve":
        from prismsearch.evolution.pipeline import run_self_evolution

        evo_cfg = load_yaml_config(
            args.config,
            SelfEvolutionConfig,
            overrides={"max_samples": args.max_samples},
        )
        run_self_evolution(evo_cfg)


if __name__ == "__main__":
    main()
