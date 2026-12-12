"""Draw self-contained ASSIST09 paper figures from a completed run, without training."""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, ticker

from baselines.references import fixed_data, references
from research import digest, read

INK, DIM, TEAL, SELECTED = "#172F3E", "#486071", "#00766F", "#C25722"


def series(run, split):
    """Read the actual candidate at each slot, including discarded and failed trials."""
    if split not in ("validation", "test"):
        raise ValueError("Expected validation or test")
    manifest = read(run / "manifest.json")
    selection = read(run / "selection.json")
    winner = selection["round"]
    fixed = fixed_data()
    for cohort in (["dev", "test"] if split == "test" else ["dev"]):
        if manifest["data"][cohort]["sha256"] != fixed[cohort]["sha256"]:
            raise ValueError(f"{cohort} data differ from the ASSIST09 baselines")
    n = manifest["rounds"] + 1
    if split == "test":
        path = run / "round_test.json"
        if not path.exists():
            raise ValueError("No retrospective scores. Complete the run with --final-test first.")
        report = read(path)
        if (report["manifest_sha256"] != digest(run / "manifest.json")
                or report["selection_sha256"] != digest(run / "selection.json")
                or report["selected_round"] != winner or len(report["rounds"]) != n
                or report["test_sha256"] != fixed["test"]["sha256"]):
            raise ValueError("Test replay does not match the locked selection and split")
    points = []
    for i in range(n):
        folder = run / f"round-{i:02d}"
        record = read(folder / "record.json")
        status, auc = record["status"], record.get("auc")
        if record["round"] != i or status not in ("keep", "discard", "crash"):
            raise ValueError(f"Invalid round record at slot {i}")
        if i == winner and (status != "keep" or selection["val_auc"] != auc
                            or selection["sha256"] != digest(folder / "train.py")):
            raise ValueError("Selection differs from the saved candidate")
        missing = status == "crash"
        if split == "test":
            row = report["rounds"][i]
            source = folder / "train.py"
            if (row["round"] != i or row["status"] != status or row["validation_auc"] != auc
                    or row["recipe_sha256"] != (digest(source) if source.exists() else None)):
                raise ValueError(f"Stale test replay at round {i}")
            auc = row["test"]["auc"] if row["test"] else None
            missing = missing or (auc is None and bool(row.get("error")))
            if i == winner and auc != read(run / "test.json")["auc"]:
                raise ValueError("Replayed score differs from the locked test score")
        if missing:
            auc = math.nan  # leave a gap in the path
        elif auc is None or not 0 <= auc <= 1:
            raise ValueError(f"Invalid AUC at round {i}")
        points.append((status, auc))
    if not 0 <= winner < n or not math.isfinite(points[winner][1]):
        raise ValueError("The selected round needs a score")
    return points, winner


def label_positions(levels, gap=.078):
    """Avoid overlapping annotations without changing the true dashed-line levels."""
    ys = []
    for y in levels:
        ys.append(min(y, ys[-1] - gap) if ys else y)
    ys[-1] = max(.025, ys[-1])
    for i in range(len(ys) - 2, -1, -1):
        ys[i] = max(ys[i], ys[i+1] + gap)
    return ys


def plot_run(run, split, output=None):
    run = Path(run)
    points, winner = series(run, split)
    scores = [value for _, value in points]
    refs = sorted(((r[split + "_auc"], r["name"]) for r in references()), reverse=True)
    extent = [s for s in scores if math.isfinite(s)] + [v for v, _ in refs]
    lo, hi = min(extent), max(extent)
    pad = (hi - lo) * .12
    lo, hi = max(0., lo - pad), min(1., hi + pad)
    stem = (Path(output) if output else run) / f"{split}_auc"
    stem.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK}):
        fig, ax = plt.subplots(figsize=(8.5, 3.85))
        fig.subplots_adjust(left=.102, bottom=.162, right=.72, top=.86)
        n = len(points) - 1
        ax.set(xlim=(-n*.025, n*1.025), ylim=(lo, hi), xlabel="Iteration",
               ylabel=f"{split.title()} ROC-AUC")
        ax.set_xticks(sorted(set(range(0, n + 1, math.ceil(n / 12))) | {n}))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))
        ax.tick_params(colors=DIM, length=0, pad=5, labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        for edge in ("bottom", "left"):
            ax.spines[edge].set_color("#B4C3CA")
        ax.set_axisbelow(True)
        ax.grid(axis="x", lw=.55, color="#E7EDEF")
        heading = "Test" if split == "test" else "Validation"
        ax.text(0, 1.095, f"ASSISTments 2009   /   {heading}", transform=ax.transAxes,
                weight="bold", va="center")
        # Direct labels in a separate column keep even near-tied references legible.
        levels = [(v - lo) / (hi - lo) for v, _ in refs]
        for k, ((value, name), level, pos) in enumerate(zip(refs, levels, label_positions(levels))):
            color = ("#60748C", "#92735A", "#617F93", "#757398")[k % 4]
            ax.axhline(value, color=color, ls=(4 * (k % 2), (4, 4)), lw=.9, alpha=.86, zorder=1)
            ax.plot([1, 1.03, 1.042], [level, pos, pos], transform=ax.transAxes,
                    clip_on=False, lw=.75, color=color)
            ax.text(1.055, pos, name, transform=ax.transAxes, va="center", fontsize=8.4, color=DIM)
            ax.text(1.356, pos, f"{value:.5f}", transform=ax.transAxes,
                    va="center", ha="right", fontsize=8.4, color=DIM)
        ax.plot(range(n + 1), scores, color=TEAL, lw=1.9, zorder=3)
        size = 5.4 if n < 25 else 3.3
        handles = []
        for status, marker, face, label in (("keep", "o", TEAL, "Kept"), ("discard", "D", "white", "Discarded")):
            idx = [i for i, (s, v) in enumerate(points) if s == status and math.isfinite(v) and i != winner]
            if not idx:
                continue
            handle, = ax.plot(idx, [scores[i] for i in idx], ls="", marker=marker, ms=size,
                              color=TEAL, mfc=face, mew=1.25, zorder=4, label=label)
            handles.append(handle)
        label = "Final score" if split == "test" else "Selected"
        selected, = ax.plot(winner, scores[winner], ls="", marker="o", ms=8, color=SELECTED,
                            mec="white", mew=1.1, zorder=5, label=f"{label}  ·  R{winner}   {scores[winner]:.5f}")
        handles.append(selected)
        if any(math.isnan(s) for s in scores):
            gaps = [i for i, s in enumerate(scores) if math.isnan(s)]
            failed, = ax.plot(gaps, [.016] * len(gaps), transform=ax.get_xaxis_transform(),
                              marker="x", ms=5, color=DIM, ls="", label="Unscored")
            handles.append(failed)
        ax.legend(handles=handles, frameon=False, ncol=len(handles), loc="center right",
                  bbox_to_anchor=(1.37, 1.095), fontsize=8.5, handletextpad=.35,
                  columnspacing=1.2, handlelength=1.35, borderaxespad=0)
        for ext in (".png", ".pdf"):
            fig.savefig(stem.with_suffix(ext), dpi=240, facecolor="white")
        plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf", flush=True)
    if split == "test":
        print(f"Final test AUC: {scores[winner]:.5f} (round {winner}, {run / 'test.json'})", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Completed run, e.g. runs/team-v1")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--output", type=Path, help="Destination directory (default: run directory)")
    args = parser.parse_args()
    try:
        plot_run(args.run, args.split, args.output)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
