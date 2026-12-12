"""Run a configured search without modifying the hash-locked baseline modules."""
from collections import defaultdict
import difflib
import json
import os
import subprocess
import sys
import time

from prepare import DATA
import research
from research import ROOT, digest, dump, git, read
from verify_run import verify_manifest, verify_round, verify_test
from . import Plugin
from .pipeline import json_safe, load_trial, render_recipe


def assess(run, pipeline, source, timeout, predictions=None):
    hooks = ("features", "model_bounds", "diagnostics")
    if not any(getattr(type(p), hook) != getattr(Plugin, hook)
               for p in pipeline.plugins for hook in hooks):
        return research.assess(source, timeout, predictions)
    cmd = [sys.executable, "-m", "experiments.worker", str(run), str(source)]
    if predictions:
        cmd.extend(["--test-predictions", str(predictions)])
    env = os.environ.copy()
    env.pop("LONGCAT_API_KEY", None)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(cmd, cwd=ROOT, env=env, timeout=timeout, capture_output=True, text=True)
    if result.returncode:
        raise ValueError((result.stderr.splitlines() or ["Evaluation failed"])[-1][:320])
    return json.loads(result.stdout)


def propose(folder, state, pipeline, model):
    prompt = pipeline.prompt(state)
    saved = folder / "proposal.json"
    if saved.exists():
        if read(folder / "prompt.json") != prompt:
            raise ValueError("Inputs for the unfinished proposal have changed")
        return read(saved)
    dump(folder / "prompt.json", prompt)
    proposal = pipeline.proposal(state, prompt, model)
    dump(saved, proposal)
    return proposal


def run_trial(folder, state, pipeline, args, parent):
    start = time.monotonic()
    source = folder / "train.py"
    row = {"round": state.round if state else 0, "parent": parent}
    if state is None and pipeline.seed_model != "agent":
        initial, row["hypothesis"] = pipeline.seed()
        source.write_bytes(initial)
    else:
        proposal = propose(folder, state, pipeline, args.model)
        row["hypothesis"] = proposal.get("hypothesis", "Invalid proposal")
        row["usage"] = proposal["usage"]
        if "invalid" in proposal:
            if state is None:
                raise ValueError("Invalid round 0 proposal. Retry with a new --run name.")
            return dict(row, status="crash", error=proposal["invalid"],
                        seconds=round(time.monotonic() - start, 2))
        candidate = render_recipe(proposal["recipe"])
        source.write_text(candidate)
        if state is not None:
            diff = difflib.unified_diff(state.parent.source.splitlines(True), candidate.splitlines(True),
                                        "incumbent/train.py", "candidate/train.py")
            (folder / "change.diff").write_text("".join(diff))

    run = folder.parent
    row["commit"] = research.archive(run / "history.git", source, row["round"], parent)
    validation = folder / "validation.json"
    try:
        scores = assess(run, pipeline, source, args.timeout)
    except (ValueError, subprocess.TimeoutExpired) as error:
        if state is None:
            raise
        validation.unlink(missing_ok=True)
        row.update(status="crash", error=str(error)[:320])
    else:
        dump(validation, scores)
        keep = state is None or pipeline.accept(state, proposal, scores)
        row.update(auc=scores["auc"], status="keep" if keep else "discard")
    row["seconds"] = round(time.monotonic() - start, 2)
    return json_safe(row)


def execute(args, run, pipeline):
    manifest = research.config(args)
    manifest.update(engine=pipeline.manifest(), policy=pipeline.policy)
    manifest_path = run / "manifest.json"
    if manifest_path.exists() and json.dumps(read(manifest_path)) != json.dumps(manifest):
        raise ValueError("Inputs, modules or options changed. Use a new --run name.")
    counts = verify_manifest(manifest, DATA, pipeline, validation_only=True)
    if not manifest_path.exists():
        dump(manifest_path, json_safe(manifest))
    repo = run / "history.git"
    if not repo.exists():
        bundle = run / "history.bundle"
        if bundle.is_file():
            subprocess.run(["git", "clone", "--mirror", "-q", str(bundle), str(repo)], check=True)
        else:
            subprocess.run(["git", "init", "--bare", "-q", str(repo)], check=True)

    trials, rows = [], []
    best = None
    signatures = defaultdict(list)
    completed = sorted(int(p.parent.name[6:]) for p in run.glob("round-*/record.json"))
    if completed != list(range(len(completed))) or len(completed) > args.rounds + 1:
        raise ValueError("The saved round history is not a contiguous prefix")
    if len(completed) <= args.rounds and (run / "selection.json").exists():
        raise ValueError("Missing round records for the locked selection")
    for index in range(args.rounds + 1):
        if pipeline.manifest() != manifest["engine"]:
            raise ValueError("Module sources or plugin inputs changed during the run")
        folder = run / f"round-{index:02d}"
        folder.mkdir(exist_ok=True)
        record = folder / "record.json"
        state = pipeline.state(trials, args.rounds) if index else None
        parent = state.parent.round if state else None
        existing = index < len(completed)
        if existing:
            row = read(record)
        else:
            row = run_trial(folder, state, pipeline, args, rows[parent]["commit"] if state else None)
        best = verify_round(run, repo, index, row, best, counts["dev"], signatures,
                            pipeline=pipeline, state=state)
        trials.append(load_trial(folder, row, parent))
        rows.append(row)
        # Replaying an old prefix must never truncate a longer, completed run.
        if not existing:
            dump(record, row)
            git(repo, "update-ref", "refs/heads/best", best["commit"])
            research.ledger(run, rows)
        print(index, row["status"], row.get("auc"), row.get("error", ""), flush=True)

    winning = run / f"round-{best['round']:02d}" / "train.py"
    research.check_archive(repo, best, winning)
    selection = dict(round=best["round"], commit=best["commit"], sha256=digest(winning), val_auc=best["auc"])
    if (run / "selection.json").exists() and read(run / "selection.json") != selection:
        raise ValueError("Saved selection differs from the reconstructed winner")
    if len(completed) == len(rows):
        git(repo, "update-ref", "refs/heads/best", best["commit"])
        research.ledger(run, rows)
    (run / "best.py").write_bytes(winning.read_bytes())
    dump(run / "selection.json", selection)
    if args.final_test:
        counts = verify_manifest(manifest, DATA, pipeline)
        if not (run / "test.json").exists():
            result = assess(run, pipeline, run / "best.py", args.timeout * 2, run / "test_predictions.npz")
            dump(run / "test.json", result)
        result = verify_test(run, DATA, counts["test"])
        print("Locked test AUC", result["auc"], flush=True)
