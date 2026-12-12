"""Audit a completed ASSIST09 run offline. Exits nonzero on missing or inconsistent evidence."""
import argparse
import ast
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import difflib
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

from score import score_archive, summarize


ROOT = Path(__file__).resolve().parent
SOURCES = {"program.md", "train.py", "features.py", "evaluate.py", "prepare.py", "score.py", "research.py"}
LEDGER_FIELDS = ["round", "status", "auc", "seconds", "commit", "hypothesis", "error"]
METRICS = ("auc", "logloss", "accuracy", "auc_sd")
POLICY = "strict mean validation AUC improvement"


class AuditError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise AuditError(message)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(actual, expected, label):
    require(type(actual) in (float, int) and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
            f"{label} discrepancy: recorded {actual}, expected {expected}")


def git(repo, *args):
    proc = subprocess.run(["git", "--no-replace-objects", "--git-dir", str(repo), *args],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    require(proc.returncode == 0, f"Git {' '.join(args)} failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


@contextmanager
def history(run, bundle):
    if bundle is None and (run / "history.git").is_dir():
        yield run / "history.git"
        return
    bundle = (bundle or run / "history.bundle").resolve()
    require(bundle.is_file(), f"Missing history.git or bundle at {bundle}")
    with tempfile.TemporaryDirectory(prefix="verify-history-") as tmp:
        repo = Path(tmp) / "history.git"
        subprocess.run(["git", "init", "-q", "--bare", str(repo)], check=True)
        git(repo, "bundle", "verify", str(bundle))
        git(repo, "fetch", "--quiet", str(bundle), "+refs/*:refs/*")
        yield repo


def verify_manifest(manifest, data, pipeline=None, *, validation_only=False):
    if pipeline is not None:
        require(manifest["engine"] == pipeline.manifest(), "Experiment module or input hashes differ")
    else:
        require("engine" not in manifest, "Modular runs need their configured pipeline")
    require(manifest["policy"] == (pipeline.policy if pipeline else POLICY),
            "Unrecognized incumbent selection policy")
    require(type(manifest["rounds"]) is int and 1 <= manifest["rounds"] <= 100, "Invalid round count")
    require(set(manifest["hashes"]) == SOURCES, "Manifest controller file set differs")
    for name in sorted(SOURCES):
        require(digest(ROOT / name) == manifest["hashes"][name], f"Manifest SHA-256 mismatch for {name}")
    meta = manifest["data"]
    require(read(data / "meta.json") == meta, "Current data metadata differs from the manifest")
    students = {}
    counts = {}
    for split in (("dev",) if validation_only else ("dev", "test")):
        path = data / f"{split}.npz"
        require(digest(path) == meta[split]["sha256"], f"{split} archive SHA-256 differs")
        with np.load(path, allow_pickle=False) as ds:
            y, fold, uid = ds["y"], ds["fold"], ds["uid"]
        require(y.shape == (meta[split]["sequences"], meta["max_length"]), f"{split} data shape differs")
        require(fold.shape == uid.shape == y.shape[:1], f"{split} learner/fold fields differ")
        students[split] = np.unique(uid)
        require(len(students[split]) == meta[split]["students"], f"{split} learner count differs")
        eligible = y[:, 1:] >= 0
        require(int(eligible.sum()) == meta[split]["predictions"], f"{split} target count differs")
        if split == "dev":
            require(set(fold.tolist()) == set(range(5)), "Development fold labels differ")
            assignments = np.unique(np.column_stack([uid, fold]), axis=0)
            require(len(assignments) == len(students[split]), "A learner appears in multiple development folds")
            counts[split] = [int(eligible[fold == f].sum()) for f in range(5)]
        else:
            require(np.all(fold == -1), "Test fold labels differ")
            counts[split] = [int(eligible.sum())] * 5
    if not validation_only:
        require(not np.intersect1d(students["dev"], students["test"]).size, "Development and test learners overlap")
    return counts


def verify_metrics(record, counts, where):
    folds = record["folds"]
    require(len(folds) == len(counts) == 5, f"{where} needs five fold results")
    for fold, (result, count) in enumerate(zip(folds, counts)):
        require(type(result["n"]) is int and result["n"] == count, f"{where}, fold {fold} target count differs")
        for name in ("auc", "accuracy", "logloss"):
            value = result[name]
            require(type(value) in (int, float) and math.isfinite(value) and value >= 0 and
                    (name == "logloss" or value <= 1), f"{where}, fold {fold} has invalid {name}")
    summary = summarize(folds)
    for name in METRICS:
        close(record[name], summary[name], f"{where} {name}")


def source_recipe(path):
    nodes = ast.parse(path.read_text()).body
    require(len(nodes) == 1 and isinstance(nodes[0], ast.Assign) and len(nodes[0].targets) == 1
            and isinstance(nodes[0].targets[0], ast.Name) and nodes[0].targets[0].id == "RECIPE",
            f"{path} has unexpected recipe source")
    recipe = ast.literal_eval(nodes[0].value)
    return json.dumps(recipe, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def verify_round(run, repo, i, row, best, counts, signatures, *, pipeline=None, state=None):
    name = f"round-{i:02d}"
    folder = run / name
    source = folder / "train.py"
    status = row["status"]
    parent_row = best
    agent_seed = i == 0 and pipeline is not None and pipeline.seed_model == "agent"
    if state is not None:
        parent_row = read(run / f"round-{state.parent.round:02d}" / "record.json")
    if state is not None or agent_seed:
        expected_prompt = pipeline.prompt(state)
        require(read(folder / "prompt.json") == expected_prompt, f"{name} prompt differs from module output")
    parent = parent_row["commit"] if parent_row else None
    require(row["round"] == i and row["parent"] == parent, f"{name} parent differs from search policy")
    require(status in ("keep", "discard", "crash"), f"{name} status is invalid")
    require(type(row["seconds"]) in (int, float) and math.isfinite(row["seconds"]) and row["seconds"] >= 0,
            f"{name} wall time is invalid")
    require(bool(row.get("commit")) == source.is_file(), f"{name} source/commit presence differs")
    proposal = {}
    if i or agent_seed:
        proposal = read(folder / "proposal.json")
        if pipeline is not None:
            if agent_seed:
                require(len(proposal["calls"]) == 1, "Expected one initial proposal from the agent")
            from experiments.chat import _sum_usage
            usage = {}
            for call in proposal["calls"]:
                usage = _sum_usage(usage, call["usage"])
            require(usage == proposal["usage"], f"{name} usage differs from recorded LLM calls")
        require(row["hypothesis"] == proposal.get("hypothesis", "Invalid proposal"), f"{name} hypothesis differs")
        require(row.get("usage") == proposal.get("usage", {}), f"{name} proposal usage differs")
        require(("recipe" in proposal) == source.is_file(), f"{name} proposal/source presence differs")
    if source.exists():
        commit = row["commit"]
        require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit),
                f"{name} has invalid commit identifier")
        referenced = git(repo, "rev-parse", f"refs/rounds/r{i:02d}^{{commit}}").decode().strip()
        require(referenced == commit, f"{name} Git ref differs from its record")
        parents = git(repo, "show", "-s", "--format=%P", commit).decode().split()
        require(parents == ([parent] if parent else []), f"{name} Git parent differs from search policy")
        expected_blob = git(repo, "hash-object", str(source.resolve())).strip()
        expected_tree = b"100644 blob " + expected_blob + b"\ttrain.py\n"
        require(git(repo, "ls-tree", commit) == expected_tree, f"{name} Git tree differs from source")
        require(git(repo, "show", f"{commit}:train.py") == source.read_bytes(), f"{name} archived bytes differ")
        recipe = source_recipe(source)
        signatures[recipe].append(i)
        if i or agent_seed:
            proposed = json.dumps(proposal["recipe"], sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            require(recipe == proposed, f"{name} recipe differs from proposal")
        if i:
            incumbent = (run / f"round-{parent_row['round']:02d}" / "train.py").read_text().splitlines(True)
            patch = "".join(difflib.unified_diff(incumbent, source.read_text().splitlines(True),
                                                 "incumbent/train.py", "candidate/train.py"))
            require((folder / "change.diff").read_text() == patch, f"{name} Git-parent change.diff differs")
        elif not agent_seed:
            expected = pipeline.seed()[0] if pipeline else (ROOT / "train.py").read_bytes()
            require(source.read_bytes() == expected, "Seed differs from the manifest source")
    else:
        require(bool(proposal.get("invalid")), f"{name} is missing invalid-proposal reason")
    if status == "crash":
        require(i and row.get("error") and "auc" not in row and not (folder / "validation.json").exists(),
                f"{name} crash record is inconsistent")
        return best
    require(source.exists(), f"{name} successful evaluation has no source")
    validation = read(folder / "validation.json")
    verify_metrics(validation, counts, f"{name} validation")
    require(row["auc"] == validation["auc"], f"{name} record and validation AUC differ")
    improve = best is None or validation["auc"] > best["auc"]
    if state is not None:
        improve = pipeline.accept(state, proposal, validation)
    require(status == ("keep" if improve else "discard"), f"{name} status contradicts the acceptance policy")
    return row if improve else best


def verify_test(run, data, counts):
    recorded = read(run / "test.json")
    verify_metrics(recorded, counts, "test.json")
    measured = score_archive(data / "test.npz", run / "test_predictions.npz")
    for i, (actual, expected) in enumerate(zip(recorded["folds"], measured["folds"])):
        for name in ("n", "auc", "accuracy", "logloss"):
            close(actual[name], expected[name], f"rescored test fold {i} {name}")
    for name in METRICS:
        close(recorded[name], measured[name], f"rescored test {name}")
    return measured


def refit_winner(run, data, pipeline=None):
    # Keep all recomputed features in a disposable directory, including when
    # auditing an exported run on a machine with no pre-existing feature cache.
    import evaluate
    import features
    import prepare
    from unittest.mock import patch
    with tempfile.TemporaryDirectory(prefix="verify-refit-") as tmp:
        with patch.object(features, "ROOT", Path(tmp)), patch.object(prepare, "DATA", data):
            if pipeline is None:
                _, predictions = evaluate.evaluate(run / "best.py", final=True)
            else:
                from experiments.evaluation import evaluate as evaluate_with_plugins
                _, predictions = evaluate_with_plugins(run / "best.py", pipeline.plugins, final=True)
    with np.load(data / "test.npz") as ds, np.load(run / "test_predictions.npz") as archive:
        mask = ds["y"][:, 1:] >= 0
        p = archive["p"]
        if p.shape[2] == mask.shape[1] + 1:
            p = p[:, :, 1:]
        require(np.allclose(np.stack(predictions), p[:, mask], rtol=1e-10, atol=1e-12),
                "Refit of selected recipe diverges from saved test probabilities")


def audit(run, data, bundle=None, refit=False, *, validation_only=False):
    manifest = read(run / "manifest.json")
    pipeline = None
    trials = []
    if "engine" in manifest:
        from experiments.pipeline import Pipeline, load_trial
        pipeline = Pipeline.from_manifest(manifest)
    counts = verify_manifest(manifest, data, pipeline, validation_only=validation_only)
    numbers = range(manifest["rounds"] + 1)
    expected_slots = {f"round-{i:02d}" for i in numbers}
    actual_slots = {p.name for p in run.glob("round-*")}
    require(actual_slots == expected_slots,
            f"Round slots differ: missing {sorted(expected_slots-actual_slots)}, extra {sorted(actual_slots-expected_slots)}")
    signatures = defaultdict(list)
    rows = []
    best = None
    with history(run, bundle) as repo:
        for i in numbers:
            row = read(run / f"round-{i:02d}" / "record.json")
            state = pipeline.state(trials, manifest["rounds"]) if pipeline and i else None
            best = verify_round(run, repo, i, row, best, counts["dev"], signatures,
                                pipeline=pipeline, state=state)
            if pipeline:
                trials.append(load_trial(run / f"round-{i:02d}", row, state.parent.round if state else None))
            rows.append(row)
        refs = set(git(repo, "for-each-ref", "--format=%(refname)", "refs/rounds/").decode().splitlines())
        expected_refs = {f"refs/rounds/r{r['round']:02d}" for r in rows if r.get("commit")}
        require(refs == expected_refs, "Git round refs differ from recorded commits")
        require(git(repo, "rev-parse", "refs/heads/best").decode().strip() == best["commit"], "Git best ref differs")
    with (run / "results.tsv").open(newline="") as stream:
        ledger = csv.DictReader(stream, delimiter="\t")
        require(ledger.fieldnames == LEDGER_FIELDS, "Ledger columns differ")
        actual = list(ledger)
    expected = [{k: str(r.get(k, "")) for k in LEDGER_FIELDS} for r in rows]
    require(actual == expected, "results.tsv differs from the ordered round records")
    selected = read(run / "selection.json")
    winning = run / f"round-{best['round']:02d}" / "train.py"
    require(selected == dict(round=best["round"], commit=best["commit"], val_auc=best["auc"], sha256=digest(winning)),
            "Selected winner differs from the recomputed incumbent")
    require(winning.read_bytes() == (run / "best.py").read_bytes(), "best.py bytes differ from the selected commit")
    if validation_only:
        require(not refit, "Refitting for test prediction comparison requires a final test")
        return dict(candidate_slots=manifest["rounds"], validation_targets=counts["dev"],
                    selected=selected, validation_only=True)
    measured = verify_test(run, data, counts["test"])
    if refit:
        refit_winner(run, data, pipeline)
    statuses = Counter(r["status"] for r in rows[1:])
    return dict(seed_and_candidate_slots=len(rows), candidate_slots=manifest["rounds"],
                candidate_statuses={k: statuses[k] for k in ("keep", "discard", "crash")},
                distinct_recipes_including_seed=len(signatures),
                distinct_candidate_recipes=sum(any(i > 0 for i in ids) for ids in signatures.values()),
                repeated_recipe_rounds=[ids for ids in signatures.values() if len(ids) > 1],
                validation_targets=counts["dev"], test_targets_per_fold=counts["test"][0],
                selected=selected, test_metrics={k: measured[k] for k in METRICS},
                winner_refitted=refit, test_predictions_sha256=digest(run / "test_predictions.npz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "private")
    parser.add_argument("--history-bundle", type=Path, help="Explicit portable Git history bundle instead of history.git")
    parser.add_argument("--refit", action="store_true", help="Also independently train the selected recipe and compare probabilities")
    parser.add_argument("--validation-only", action="store_true", help="Audit the search without accessing test data")
    args = parser.parse_args()
    try:
        report = audit(args.run.resolve(), args.data.resolve(), args.history_bundle, args.refit,
                       validation_only=args.validation_only)
    except (AuditError, OSError, ValueError, KeyError, TypeError, SyntaxError, subprocess.CalledProcessError) as error:
        sys.exit(f"Audit failed: {error}")
    print(json.dumps(report, indent=2, allow_nan=False))
