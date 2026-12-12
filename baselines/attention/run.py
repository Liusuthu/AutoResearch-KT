"""Train and score the two pyKT attention baselines on the immutable question-level split."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from network import QuestionAKT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from prepare import DATA
from score import metrics, score_archive, summarize

CONFIG = json.loads((HERE / "config.json").read_text())
INFERENCE = CONFIG["inference"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


class Data:
    def __init__(self, split, device, meta):
        path = DATA / f"{split}.npz"
        self.sha = sha(path)
        if self.sha != meta[split]["sha256"]:
            raise ValueError("Unexpected data digest")
        with np.load(path) as source:
            self.y = source["y"]
            self.fold = source["fold"]
            self.uid = source["uid"]
            q, c = source["q"], source["c"]
        valid = self.y >= 0
        self.length = valid.sum(1)
        assert np.array_equal(valid, self.length[:, None] > np.arange(self.y.shape[1]))
        assert np.array_equal(q > 0, valid) and np.array_equal((c > 0).any(-1), valid)
        self.tensors = tuple(torch.as_tensor(x, device=device) for x in (q, c-1, self.y))
        self.device = device

    def batches(self, rows, rng=None):
        # Mix batches across 16-event length buckets. Score arrays retain the original row order.
        buckets = (self.length[rows] + 15) // 16
        batches = []
        for bucket in np.unique(buckets):
            block = rows[buckets == bucket]
            if rng is not None:
                rng.shuffle(block)
            size = INFERENCE["batch_size"]
            batches.extend(block[i:i+size] for i in range(0, len(block), size))
        if rng is not None:
            rng.shuffle(batches)
        return batches

    def batch(self, ids):
        width = int(self.length[ids].max())
        ids = torch.as_tensor(ids, device=self.device)
        return tuple(t[ids, :width].long() for t in self.tensors)


def chunks(dataset, ids):
    # Long sequences have quadratic attention memory. Preserve the logical minibatch gradient.
    width = dataset.length[ids].max()
    cap = INFERENCE["max_train_microbatch"] if width > 96 else INFERENCE["batch_size"]
    return (ids[i:i+cap] for i in range(0, len(ids), cap))


@torch.inference_mode()
def predict(model, dataset, rows):
    model.eval()
    p = np.full((len(dataset.y), dataset.y.shape[1] - 1), np.nan, dtype="float32")
    for batch in dataset.batches(rows):
        for ids in chunks(dataset, batch):
            q, c, y = dataset.batch(ids)
            logits, _ = model(q, c, y.clamp_min(0))
            values = logits[:, 1:].sigmoid().cpu().numpy()
            p[ids, :values.shape[1]] = values
    p[dataset.y[:, 1:] < 0] = np.nan
    return p[rows]


def train(name, fold, dev, meta, device):
    cfg = CONFIG[name]
    out = HERE / "runs" / name / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.json").exists():
        record = json.loads((out / "train.json").read_text())
        if (
            record["config"] == cfg
            and record["checkpoint_sha256"] == sha(out / "best.pt")
            and record["dev_sha256"] == dev.sha
        ):
            return
        raise ValueError(f"Existing run uses different settings: {out}")
    rng = np.random.default_rng(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = QuestionAKT(cfg, meta, cfg["l2"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["learning_rate"], fused=device.type == "cuda"
    )
    train_rows, valid = np.flatnonzero(dev.fold != fold), np.flatnonzero(dev.fold == fold)
    assert set(dev.uid[train_rows]).isdisjoint(dev.uid[valid])
    gold = dev.y[valid, 1:]
    valid_mask = gold >= 0
    best, best_epoch, history = -1, 0, []
    start = time.monotonic()
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        order = rng.permutation(train_rows)
        for offset in range(0, len(order), cfg["batch_size"]):
            batch = order[offset : offset + cfg["batch_size"]]
            count = int((dev.length[batch] - 1).sum())
            # Group by length inside each randomly sampled optimizer batch.
            # The author BCE/regularizer uses denominators of the entire logical batch.
            batch = batch[np.argsort(dev.length[batch], kind="stable")]
            micro = 48
            if name == "akt":
                micro = 12 if fold in (1, 3) else 24
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(batch), micro):
                q, c, y = dev.batch(batch[i : i + micro])
                logits, penalty = model(q, c, y.clamp_min(0))
                target = y[:, 1:]
                bce = F.binary_cross_entropy_with_logits(
                    logits[:, 1:], target.clamp_min(0).float(), reduction="none"
                )
                total_bce = (bce * (target >= 0)).sum()
                if cfg["loss"] == "sum":
                    loss = total_bce + penalty
                else:
                    loss = total_bce / count + penalty / (len(batch) * meta["max_length"])
                loss.backward()
            if cfg["grad_clip"]:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
        pred = predict(model, dev, valid)
        val = metrics(gold[valid_mask], pred[valid_mask])
        history.append(dict(epoch=epoch, **val, elapsed_s=round(time.monotonic() - start, 2)))
        if val["auc"] > best:
            best, best_epoch = val["auc"], epoch
            torch.save(
                dict(state=model.state_dict(), config=cfg, fold=fold, epoch=epoch), out / "best.tmp"
            )
            os.replace(out / "best.tmp", out / "best.pt")
            np.savez_compressed(out / "validation.npz", rows=valid, p=pred)
        dump(out / "history.json", history)
        print(
            name,
            fold,
            epoch,
            round(val["auc"], 6),
            best_epoch,
            history[-1]["elapsed_s"],
            flush=True,
        )
        if epoch - best_epoch >= cfg["patience"]:
            break
    dump(
        out / "train.json",
        dict(
            fold=fold,
            config=cfg,
            best_epoch=best_epoch,
            epochs=len(history),
            validation=history[best_epoch - 1],
            dev_sha256=dev.sha,
            n_train_rows=len(train_rows),
            n_valid_rows=len(valid),
            checkpoint_sha256=sha(out / "best.pt"),
            validation_sha256=sha(out / "validation.npz"),
            history_sha256=sha(out / "history.json"),
        ),
    )


def evaluate(name, dev, meta, device):
    out = HERE / "runs" / name
    records = []
    for fold in range(5):
        folder = out / f"fold{fold}"
        record = json.loads((folder / "train.json").read_text())
        assert record["fold"] == fold and record["dev_sha256"] == dev.sha
        assert record["config"] == CONFIG[name]
        for filename, key in (("best.pt", "checkpoint"), ("history.json", "history"),
                              ("validation.npz", "validation")):
            assert sha(folder / filename) == record[key + "_sha256"]
        records.append(record)

    test = Data("test", device, meta)
    preds = []
    cfg = CONFIG[name]
    for fold, record in enumerate(records):
        state = torch.load(out / f"fold{fold}" / "best.pt", map_location=device, weights_only=True)
        assert state["fold"] == fold and state["config"] == cfg
        assert state["epoch"] == record["best_epoch"]
        model = QuestionAKT(cfg, meta, cfg["l2"]).to(device)
        model.load_state_dict(state["state"])
        preds.append(predict(model, test, np.arange(len(test.y))))
    path = out / "test_predictions.npz"
    np.savez_compressed(path, p=np.stack(preds))
    result = dict(
        model=name, validation=summarize([r["validation"] for r in records]),
        test=score_archive(DATA / "test.npz", path), predictions_sha256=sha(path),
        test_sha256=test.sha, dev_sha256=dev.sha,
    )
    dump(out / "result.json", result)
    print(json.dumps(result["test"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("operation", choices=["train", "test"])
    ap.add_argument("model", choices=["akt", "folibikt"])
    ap.add_argument("--fold", type=int, choices=range(5), nargs="+")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    meta = json.loads((DATA / "meta.json").read_text())
    dev = Data("dev", device, meta)
    if args.operation == "train":
        for fold in args.fold if args.fold else range(5):
            train(args.model, fold, dev, meta, device)
    else:
        evaluate(args.model, dev, meta, device)
