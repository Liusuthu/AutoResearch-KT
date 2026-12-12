"""Score frozen candidates for the retrospective plot, never for search decisions."""
from pathlib import Path
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory

from prepare import DATA
from research import digest, dump, read
from verify_run import audit, verify_metrics
from . import runner


def _cached_score(saved, row, counts):
    if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in row.items()):
        return None
    try:
        verify_metrics(saved["test"], counts, f"cached round {row['round']}")
    except (ValueError, KeyError, TypeError):
        return None
    return saved["test"]


def replay_tests(run, pipeline, timeout):
    """Run under the search lock, after the selected model's final test has completed."""
    run = Path(run).resolve()
    manifest = read(run / "manifest.json")
    if manifest["engine"] != pipeline.manifest():
        raise ValueError("Cannot replay with different experiment modules")
    # Verify the complete validation history, locked choice and its saved probabilities
    # before allowing any other candidate to see the held-out split.
    verified = audit(run, DATA)
    winner = verified["selected"]["round"]
    counts = [verified["test_targets_per_fold"]] * 5
    header = {
        "manifest_sha256": digest(run / "manifest.json"),
        "selection_sha256": digest(run / "selection.json"),
        "test_sha256": manifest["data"]["test"]["sha256"],
        "selected_round": winner,
    }
    output = run / "round_test.json"
    saved = read(output) if output.exists() else {}
    cache = saved.get("rounds", []) if all(saved.get(k) == v for k, v in header.items()) else []
    rows = []
    pending = []
    for i in range(manifest["rounds"] + 1):
        folder = run / f"round-{i:02d}"
        record = read(folder / "record.json")
        recipe = folder / "train.py"
        row = dict(round=i, status=record["status"], validation_auc=record.get("auc"),
                   recipe_sha256=digest(recipe) if recipe.is_file() else None)
        if i == winner:
            row.update(source="archived_selected", test=read(run / "test.json"))
        elif record["status"] == "crash":
            row.update(source="validation_crash", test=None, error="Validation failed")
        else:
            row["source"] = "post_hoc_replay"
            row["test"] = _cached_score(cache[i] if i < len(cache) else None, row, counts)
            if row["test"] is None:
                pending.append((row, recipe))
        rows.append(row)

    report = dict(header, rounds=rows)
    dump(output, report)
    for row, recipe in pending:
        i = row["round"]
        print(f"Replaying locked round {i:02d} on test", flush=True)
        try:
            with TemporaryDirectory(prefix="kt-replay-") as tmp:
                scores = runner.assess(run, pipeline, recipe, timeout * 2, Path(tmp) / "predictions.npz")
            verify_metrics(scores, counts, f"replayed round {i}")
            row["test"] = scores
        except (TimeoutExpired, ValueError, KeyError, TypeError, OSError) as exc:
            # Leave an explicit gap and retry only missing scores on the next run.
            # Do not copy arbitrary plugin stderr into a shareable report.
            row["error"] = f"Test replay failed ({type(exc).__name__})"
            print(f"Round {i:02d}: {row['error']}", flush=True)
        dump(output, report)
    return report
