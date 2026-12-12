"""Run the ASSIST09 search with an ordered list of local plugins."""
import argparse
import fcntl
from pathlib import Path
import re

from research import ROOT, read
from . import Plugin
from .pipeline import Pipeline, SEED_MODELS
from .runner import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Distinct experiment name, required unless --check")
    parser.add_argument("--config", type=Path, help="JSON with an ordered plugins list")
    parser.add_argument("--plugin", action="append", default=[], help="Append one plugin; repeat to combine")
    parser.add_argument("--check", action="store_true", help="Show the resolved modules without running training or LLMs")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--model", default="LongCat-2.5", help="LongCat model for research proposals")
    parser.add_argument("--seed-model", choices=SEED_MODELS, default="hist",
                        help="Round 0 KT model (default: hist). 'agent' adds one initial LLM proposal")
    parser.add_argument("--final-test", action="store_true",
                        help="Lock the selection, score it, then replay scored rounds for the test plot")
    parser.add_argument("--selected-only", action="store_true",
                        help="With --final-test, skip retrospective fits and the test curve")
    args = parser.parse_args()
    if args.selected_only and not args.final_test:
        parser.error("--selected-only requires --final-test")
    if not args.check and not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run or ""):
        parser.error("Provide --run with letters, numbers, underscores or hyphens")
    if not 1 <= args.rounds <= 100 or args.timeout < 1:
        parser.error("Invalid rounds or timeout")
    config = read(args.config) if args.config else {"plugins": []}
    if not isinstance(config, dict) or set(config) != {"plugins"} or not isinstance(config["plugins"], list):
        parser.error("Expected a config with one plugins list")
    pipeline = Pipeline(config["plugins"] + [{"name": name} for name in args.plugin],
                        args.rounds, args.seed_model)
    print(f"Round 0: {pipeline.seed_model}; proposal model: {args.model}")
    print("Experiment modules (in order):")
    if not pipeline.plugins:
        print("  Baseline defaults")
    for plugin in pipeline.plugins:
        hooks = [name for name, fn in vars(Plugin).items() if not name.startswith("_")
                 and getattr(type(plugin), name) is not fn]
        print(f"  {plugin.name}: {', '.join(hooks)}")
    if args.check:
        pipeline.manifest()
        print(f"{len(pipeline.names)} features; models: {', '.join(pipeline.bounds)}")
        return
    if not (ROOT / "data/private/meta.json").is_file():
        parser.error("Missing ASSIST09 data. Run python prepare.py from the repository root first.")
    run = ROOT / "runs" / args.run
    run.mkdir(parents=True, exist_ok=True)
    with (run / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, run, pipeline)
        # Plotting is downstream of selection. Never pass test scores to the search.
        from plot_run import plot_run
        plot_run(run, "validation")
        if args.final_test and not args.selected_only:
            from .retrospective import replay_tests
            replay_tests(run, pipeline, args.timeout)
            plot_run(run, "test")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Experiment stopped: {error}") from None
