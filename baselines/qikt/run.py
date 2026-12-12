"""Evaluate the published fold-specific ASSIST2009 QIKT hyperparameters."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from reference import QIKT
from score import score_archive, summarize

CONFIG = HERE / "config.json"
UPSTREAM = "e6331a6f45e597f286d1272fbb96e7bb67bcaa52"
MARGIN = 0.001
PATIENCE = 10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Sequences:
    def __init__(self, path, meta, device):
        with np.load(path, allow_pickle=False) as src:
            q, c, y = (src[k] for k in ("q", "c", "y"))
            self.folds = src["fold"]
            self.uids = src["uid"]
        assert q.shape == y.shape and c.shape[:2] == q.shape and q.shape[1] == 200
        assert np.all(np.isin(y, [-1, 0, 1]))
        valid = y >= 0
        assert np.array_equal(q > 0, valid) and np.array_equal((c > 0).any(-1), valid)
        assert np.all(valid[:, 1:] <= valid[:, :-1]), "right padding required"
        assert q.max() <= meta["n_questions"] and c.max() <= meta["n_concepts"]
        self.lengths = valid.sum(-1)
        self.n_steps = q.shape[1]
        # pyKT embeds question and KC ids from zero and represents missing KCs as -1.
        self.q = torch.as_tensor(np.maximum(q.astype(np.int64) - 1, 0), device=device)
        self.c = torch.as_tensor(c.astype(np.int64) - 1, device=device)
        self.y = torch.as_tensor(y.astype(np.int64), device=device)

    def batches(self, rows, batch_size, rng=None):
        rows = rows[self.lengths[rows] > 1]
        if rng is not None:
            rows = rng.permutation(rows)
            # Sort within shuffled pools to limit padding without fixing epoch order.
            pool_size = 8 * batch_size
            pools = np.array_split(rows, np.arange(pool_size, len(rows), pool_size))
            rows = np.concatenate([p[np.argsort(self.lengths[p], kind="stable")] for p in pools])
        groups = list(np.array_split(rows, np.arange(batch_size, len(rows), batch_size)))
        if rng is not None:
            rng.shuffle(groups)
        for group in groups:
            if not len(group):
                continue
            stop = int(self.lengths[group].max())
            ids = torch.as_tensor(group, device=self.q.device)
            q = self.q[ids, :stop]
            c = self.c[ids, :stop]
            y = self.y[ids, :stop]
            r = y.clamp_min(0)
            yield group, {
                "cq": q, "cc": c, "cr": r, "qshft": q[:, 1:],
                "cshft": c[:, 1:], "rshft": r[:, 1:], "sm": y[:, 1:] >= 0,
            }


def metrics(y, p):
    return {"n": int(len(y)), "auc": float(roc_auc_score(y, p)),
            "acc": float(accuracy_score(y, p >= 0.5)),
            "logloss": float(log_loss(y, p.astype(np.float64), labels=[0, 1])),
            "rmse": float(np.sqrt(np.mean((y - p)**2)))}


@torch.inference_mode()
def evaluate(model, data, rows, batch_size, return_matrix=False):
    model.model.eval()
    ps, ys = [], []
    if return_matrix:
        matrix = np.full((len(data.lengths), data.n_steps-1), np.nan, dtype=np.float32)
    for group, batch in data.batches(rows, batch_size):
        p = model.predict_one_step(batch, process=False).cpu().numpy()
        mask = batch["sm"].cpu().numpy()
        y = batch["rshft"].cpu().numpy()
        ys.append(y[mask])
        ps.append(p[mask])
        if return_matrix:
            matrix[group, :p.shape[1]] = np.where(mask, p, np.nan)
    score = metrics(np.concatenate(ys), np.concatenate(ps))
    return (score, matrix) if return_matrix else score


def build(meta, cfg, device):
    other = {key: value for key, value in cfg.items()
             if key.startswith("loss_") or key.startswith("output_")}
    return QIKT(meta["n_questions"], meta["n_concepts"], cfg["emb_size"],
                emb_type=cfg["emb_type"], dropout=cfg["dropout"],
                mlp_layer_num=cfg["mlp_layer_num"], seed=cfg["seed"],
                device=device, other_config=other)


def fit(args, meta, cfg, sig):
    fold = cfg["fold"]
    run = args.out / f"fold{fold}"
    run.mkdir(parents=True, exist_ok=True)
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    dev = Sequences(args.data/"dev.npz", meta, args.device)
    train, valid = np.flatnonzero(dev.folds != fold), np.flatnonzero(dev.folds == fold)
    assert not np.intersect1d(dev.uids[train], dev.uids[valid]).size
    model = build(meta, cfg, args.device)
    opt = torch.optim.Adam(model.model.parameters(), lr=cfg["learning_rate"])
    best_auc, best_epoch, history = -1.0, 0, []
    started = time.monotonic()
    for epoch in range(1, cfg["num_epochs"] + 1):
        model.model.train()
        for _, batch in dev.batches(train, cfg["batch_size"], rng):
            opt.zero_grad(set_to_none=True)
            _, loss = model.train_one_step(batch, process=False)
            loss.backward()
            opt.step()
        row, matrix = evaluate(model, dev, valid, cfg["batch_size"]*2, return_matrix=True)
        history.append(dict(epoch=epoch, seconds=round(time.monotonic()-started, 2), **row))
        if row["auc"] > best_auc + MARGIN:
            best_auc, best_epoch = row["auc"], epoch
            torch.save(dict(fold=fold, epoch=epoch, model=model.model.state_dict(),
                            config=cfg, signature=sig), run/"best.tmp")
            os.replace(run/"best.tmp", run/"best.pt")
            np.savez_compressed(run/"validation.npz", rows=valid, p=matrix[valid])
        dump(run/"history.json", history)
        print(f"fold={fold} epoch={epoch} val={row['auc']:.6f} best_epoch={best_epoch} "
              f"elapsed={history[-1]['seconds']}s", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    dump(run/"train.json", dict(fold=fold, config=cfg, best_epoch=best_epoch,
         epochs_run=len(history), seconds=history[-1]["seconds"], validation=history[best_epoch-1],
         training_sequences=len(train), validation_sequences=len(valid), signature=sig,
         checkpoint_sha256=digest(run/"best.pt"), validation_sha256=digest(run/"validation.npz"),
         history_sha256=digest(run/"history.json"), device=args.device))


def score(args, meta, configs, sig):
    records, models = [], []
    for cfg in configs:
        run = args.out / f"fold{cfg['fold']}"
        row = json.loads((run/"train.json").read_text())
        assert row["config"] == cfg and row["signature"] == sig
        for kind, name in (("checkpoint", "best.pt"), ("validation", "validation.npz"),
                           ("history", "history.json")):
            assert digest(run/name) == row[kind+"_sha256"]
        ck = torch.load(run/"best.pt", map_location="cpu", weights_only=True)
        assert ck["epoch"] == row["best_epoch"] and ck["config"] == cfg and ck["signature"] == sig
        models.append(ck["model"])
        records.append(row)
    assert digest(args.data/"test.npz") == meta["test"]["sha256"]
    data = Sequences(args.data/"test.npz", meta, args.device)
    with np.load(args.data/"dev.npz") as dev:
        assert not np.intersect1d(data.uids, dev["uid"]).size
    probabilities = []
    for cfg, state in zip(configs, models):
        model = build(meta, cfg, args.device)
        model.model.load_state_dict(state)
        _, p = evaluate(model, data, np.arange(len(data.lengths)), cfg["batch_size"]*2, True)
        probabilities.append(p)
    archive = args.out/"test_predictions.npz"
    np.savez_compressed(archive, p=np.stack(probabilities))
    fixed = score_archive(args.data/"test.npz", archive)
    validation = [dict(auc=x["validation"]["auc"], accuracy=x["validation"]["acc"],
                       logloss=x["validation"]["logloss"], n=x["validation"]["n"]) for x in records]
    result = dict(model="QIKT, published per-fold settings", config_source_commit=UPSTREAM,
                  config_source_sha256="a9bc60ca7bec67512d130684fdebb601f829684a1f9fcab21f671a8453d6bd3d",
                  patience=PATIENCE, min_validation_auc_gain=MARGIN, folds=records,
                  validation=summarize(validation), test=fixed, test_sha256=meta["test"]["sha256"],
                  predictions_sha256=digest(archive), prediction_shape=list(np.stack(probabilities).shape))
    dump(args.out/"result.json", result)
    print(json.dumps(fixed, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "test"))
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--data", type=Path, default=ROOT/"data"/"private")
    parser.add_argument("--out", type=Path, default=HERE/"runs")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    torch.set_float32_matmul_precision("high")
    meta = json.loads((args.data/"meta.json").read_text())
    configs = json.loads(CONFIG.read_text())
    assert [cfg["fold"] for cfg in configs] == list(range(5))
    sig = {name: digest(path) for name, path in
           [("config", CONFIG), ("runner", Path(__file__)), ("model", HERE/"reference.py"),
            ("dev", args.data/"dev.npz"),
            ("meta", args.data/"meta.json")]}
    assert sig["dev"] == meta["dev"]["sha256"]
    if args.action == "train":
        for cfg in configs if args.fold is None else [configs[args.fold]]:
            fit(args, meta, cfg, sig)
    else:
        score(args, meta, configs, sig)


if __name__ == "__main__":
    main()
