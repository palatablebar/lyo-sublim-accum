"""Command-line interface for lyophilization sublimation accumulation diagnostics and HTTP serving."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .engine import LyoSublimAccumEngine
from .http_api import create_http_server
from .sublim_parity_probe.service import SublimParityProbeService


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="lyo-sublim",
        description="Batch-invariant lyophilizer shelf sublimation gradient accumulation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser("demo", help="Run full lyophilization pipeline on synthetic data.")
    demo_cmd.add_argument("--samples", type=int, default=48, help="Synthetic shelf sample count.")
    demo_cmd.add_argument("--seed", type=int, default=9912, help="Deterministic RNG seed.")
    demo_cmd.add_argument("--db-path", type=str, default=":memory:", help="SQLite database path.")

    bench_cmd = sub.add_parser("bench", help="Benchmark O(N) throughput and tracemalloc memory.")
    bench_cmd.add_argument("--items", type=int, default=600, help="Total telemetry items.")
    bench_cmd.add_argument("--batches", type=int, default=12, help="Streaming batch count.")
    bench_cmd.add_argument("--seed", type=int, default=9912, help="Deterministic RNG seed.")

    fault_cmd = sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Verify five-mode parity, optimistic lock conflict, retraction, and rollback.",
    )
    fault_cmd.add_argument("--samples", type=int, default=36, help="Parity sample count.")
    fault_cmd.add_argument("--seed", type=int, default=9912, help="Deterministic RNG seed.")
    fault_cmd.add_argument("--db-path", type=str, default=":memory:", help="SQLite database path.")

    shadow_cmd = sub.add_parser(
        "shadow-replay",
        help="Replay an online shadow program trial through system promotion/abort.",
    )
    shadow_cmd.add_argument("--batches", type=int, default=8, help="Number of in-production batches.")
    shadow_cmd.add_argument("--samples", type=int, default=8, help="Samples per batch.")
    shadow_cmd.add_argument("--seed", type=int, default=9912, help="Deterministic RNG seed.")
    shadow_cmd.add_argument("--db-path", type=str, default=":memory:", help="SQLite database path.")

    serve_cmd = sub.add_parser("serve", help="Run ThreadingHTTPServer JSON API.")
    serve_cmd.add_argument("--host", type=str, default="0.0.0.0", help="Bind host address.")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port number.")
    serve_cmd.add_argument(
        "--db-path",
        type=str,
        default=os.environ.get("LYO_DB_PATH", ":memory:"),
        help="SQLite database file path.",
    )

    return parser


def run_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, object] | None]:
    """Execute a CLI subcommand and return (exit_code, structured_output)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        engine = LyoSublimAccumEngine(db_path=args.db_path)
        try:
            payload = engine.run_demo(sample_count=args.samples, seed=args.seed)
        finally:
            engine.close()
        return 0, payload

    if args.command == "bench":
        probe = SublimParityProbeService()
        report = probe.run_streaming_benchmark(
            total_items=args.items,
            batches=args.batches,
            seed=args.seed,
        )
        return 0, report.to_dict()

    if args.command in {"fault-replay", "fuzz"}:
        engine = LyoSublimAccumEngine(db_path=args.db_path)
        try:
            payload = engine.run_fault_replay(seed=args.seed, sample_count=args.samples)
        finally:
            engine.close()
        return (0 if payload.get("passed") else 1), payload

    if args.command == "shadow-replay":
        engine = LyoSublimAccumEngine(db_path=args.db_path)
        try:
            payload = engine.run_shadow_release_replay(
                seed=args.seed, batches=args.batches, sample_count=args.samples
            )
        finally:
            engine.close()
        return (0 if payload.get("audit_chain_verify", {}).get("valid") else 1), payload

    if args.command == "serve":
        engine = LyoSublimAccumEngine(db_path=args.db_path)
        server = create_http_server(args.host, args.port, engine)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            engine.close()
        return 0, None

    return 2, {"error": f"unknown command {args.command!r}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, payload = run_cli(argv)
    if payload is not None:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
