"""Train DisKT on the fixed question protocol and evaluate validation-selected checkpoints."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch.nn import functional as F

from network import DisKT

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from score import metrics, score_archive, summarize

SOURCE = "89b742243cc03dbd33ebeaf724ba3b9a04edbd28"
ARCH = dict(embedding_size=64, num_blocks=2, num_attn_heads=8, d_ff=1024,
            final_fc_dim=512, final_fc_dim2=256, dropout=0.2)
SEED = 12405
BATCH = 512
LR = 0.001
PATIENCE = 10
MAX_EPOCHS = 300


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    os.replace(tmp, path)


class Data:
    def __init__(self, path, meta):
        with np.load(path) as f:
            self.q, self.y, self.uid, self.fold = (f[k] for k in ("q", "y", "uid", "fold"))
            self.keys = np.zeros_like(self.q, dtype=np.int64)
            for col in np.sort(f["c"], axis=2).transpose(2, 0, 1):
                self.keys *= meta["n_concepts"] + 1
                self.keys += col
        self.length = (self.y >= 0).sum(1)
        assert np.array_equal(self.y >= 0, np.arange(self.y.shape[1]) < self.length[:, None])
        assert np.array_equal(self.y >= 0, self.keys != 0)

    def encode(self, vocab):
        idx = np.searchsorted(vocab, self.keys)
        hits = (idx < len(vocab)) & (vocab[idx.clip(max=len(vocab)-1)] == self.keys)
        # 0 is padding, 1 is unseen, each full observed skill set has its own ID.
        return np.where(self.keys == 0, 0, np.where(hits, idx + 2, 1)).astype(np.int32)


def stats(data, train):
    vocab = np.unique(data.keys[train][data.y[train] >= 0])
    s = data.encode(vocab)
    valid = data.y[train] >= 0
    student, inverse = np.unique(data.uid[train], return_inverse=True)
    ns = len(vocab) + 2
    idx = (inverse[:, None] * ns + s[train])[valid]
    counts = np.bincount(idx, minlength=len(student)*ns).reshape(-1, ns)
    wins = np.bincount(idx, weights=data.y[train][valid], minlength=counts.size).reshape(counts.shape)
    nc, nw = counts.sum(0), wins.sum(0)
    rate = np.divide(nw, nc, out=np.full(ns, nw.sum()/nc.sum()), where=nc > 0)
    nc_loo, nw_loo = nc - counts, nw - wins
    fallback = (nw_loo.sum(1) / nc_loo.sum(1))[:, None]
    rates_loo = np.divide(nw_loo, nc_loo, out=np.broadcast_to(fallback, counts.shape).copy(),
                          where=nc_loo > 0)
    rates = rate[s]
    rates[train] = rates_loo[inverse[:, None], s[train]]
    return vocab, rate, rates


def contradiction_mask(labels, rates, lengths):
    result = np.zeros(labels.shape, dtype=np.bool_)
    for i, n in enumerate(lengths):
        # Upstream uses Python's random.Random(row_index); the threshold at t
        # uses the prefix through t-1. This flag can first be attended at t+1.
        rng = random.Random(i)
        rand = np.fromiter((max(0.1, rng.random()) for _ in range(n)), dtype=float, count=n)
        p = rates[i, :n]
        values = rand * np.where(labels[i, :n] == 1, p, 1-p)
        threshold = np.r_[0.2, np.cumsum(values[:-1]) / np.arange(1, n)]
        result[i, :n] = values < threshold
    return result


class Batches:
    def __init__(self, data, vocab, rates, device):
        self.data = data
        s = data.encode(vocab)
        counter = contradiction_mask(data.y, rates, data.length)
        self.tensors = tuple(torch.as_tensor(arr, device=device) for arr in
                             (data.q.astype("int64"), s.astype("int64"), data.y.astype("int64"), counter))

    def chunks(self, rows, micro):
        ordered = rows[np.argsort(self.data.length[rows], kind="stable")]
        for start in range(0, len(ordered), micro):
            ids = ordered[start:start+micro]
            width = int(self.data.length[ids].max())
            yield ids, [x[ids, :width] for x in self.tensors]


def network(meta, vocab, device):
    return DisKT(len(vocab)+2, meta["n_questions"], meta["max_length"], **ARCH).to(device)


def amp(device):
    return torch.autocast(device_type=torch.device(device).type,
                          dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda")


@torch.inference_mode()
def predict(net, batches, rows, args):
    net.eval()
    data = batches.data
    result = np.full((len(data.y), data.y.shape[1]-1), np.nan, np.float32)
    for ids, (q, s, r, counter) in batches.chunks(rows, args.microbatch):
        with amp(args.device):
            logits, _ = net(q, s, r, counter)
        p = logits.sigmoid().cpu().numpy()
        result[ids, :p.shape[1]] = p
    result[data.y[:, 1:] < 0] = np.nan
    return result


def train_fold(args, meta, dev, fold):
    run = args.out / f"fold{fold}"
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    train, valid = np.flatnonzero(dev.fold != fold), np.flatnonzero(dev.fold == fold)
    assert not np.intersect1d(dev.uid[train], dev.uid[valid]).size
    vocab, rate, row_rates = stats(dev, train)
    batches = Batches(dev, vocab, row_rates, args.device)
    net = network(meta, vocab, args.device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    best, history = -1., []
    started = time.monotonic()
    for epoch in range(1, MAX_EPOCHS+1):
        net.train()
        rows = rng.permutation(train)
        for step in range(0, len(rows), BATCH):
            group = rows[step:step+BATCH]
            targets = int((dev.length[group]-1).sum())
            opt.zero_grad(set_to_none=True)
            for _, (q, s, r, counter) in batches.chunks(group, args.microbatch):
                with amp(args.device):
                    logits, distance = net(q, s, r, counter)
                    labels = r[:, 1:]
                    bce = F.binary_cross_entropy_with_logits(
                        logits, labels.clamp_min(0).float(), weight=(labels >= 0), reduction="sum")
                    loss = bce / targets + 0.001 * distance.sum() / len(group)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        p = predict(net, batches, valid, args)[valid]
        mask = dev.y[valid, 1:] >= 0
        report = metrics(dev.y[valid, 1:][mask], p[mask])
        history.append(dict(epoch=epoch, **report, elapsed_s=round(time.monotonic()-started, 2)))
        if report["auc"] > best:
            best, best_epoch = report["auc"], epoch
            torch.save(dict(state=net.state_dict(), fold=fold, epoch=epoch, vocab=vocab.tolist(),
                            rates=rate.tolist(), validation=report, dev_sha256=meta["dev"]["sha256"]),
                       run / "best.tmp")
            os.replace(run / "best.tmp", run / "best.pt")
            np.savez_compressed(run / "validation.npz", rows=valid, p=p)
        write_json(run / "history.json", history)
        print(f"fold={fold} epoch={epoch} val={report['auc']:.6f} best_epoch={best_epoch} "
              f"elapsed={history[-1]['elapsed_s']}s", flush=True)
        if epoch-best_epoch >= PATIENCE:
            break
    write_json(run / "train.json", dict(fold=fold, best_epoch=best_epoch,
               validation=history[best_epoch-1], epochs=len(history), train_sequences=len(train),
               validation_sequences=len(valid), train_students=len(np.unique(dev.uid[train])),
               validation_students=len(np.unique(dev.uid[valid])), skill_sets=len(vocab),
               dev_sha256=meta["dev"]["sha256"], checkpoint_sha256=sha(run/"best.pt"),
               validation_sha256=sha(run/"validation.npz"), history_sha256=sha(run/"history.json")))


def evaluate(args, meta):
    folds, preds = [], []
    with np.load(args.data / "dev.npz") as source:
        dev_folds, dev_labels = source["fold"], source["y"][:, 1:]
    for fold in range(5):
        run = args.out / f"fold{fold}"
        spec = json.loads((run/"train.json").read_text())
        assert spec["fold"] == fold and spec["dev_sha256"] == meta["dev"]["sha256"]
        for name, key in (("best.pt","checkpoint"), ("validation.npz","validation"), ("history.json","history")):
            assert sha(run/name) == spec[key+"_sha256"]
        history = json.loads((run / "history.json").read_text())
        assert spec["validation"] == max(history, key=lambda epoch: epoch["auc"])
        assert spec["best_epoch"] == spec["validation"]["epoch"]
        with np.load(run / "validation.npz") as saved:
            rows, probs = saved["rows"], saved["p"]
        assert np.array_equal(rows, np.flatnonzero(dev_folds == fold))
        labels = dev_labels[rows]
        valid = labels >= 0
        assert np.array_equal(np.isfinite(probs), valid)
        scores = metrics(labels[valid], probs[valid])
        assert all(spec["validation"][key] == value for key, value in scores.items())
        folds.append(spec)
    assert sha(args.data/"test.npz") == meta["test"]["sha256"]
    test = Data(args.data/"test.npz", meta)
    for spec in folds:
        ck = torch.load(args.out/f"fold{spec['fold']}"/"best.pt", map_location=args.device, weights_only=True)
        assert ck["epoch"] == spec["best_epoch"] and ck["fold"] == spec["fold"]
        assert ck["dev_sha256"] == meta["dev"]["sha256"]
        assert all(spec["validation"][key] == value for key, value in ck["validation"].items())
        vocab = np.array(ck["vocab"])
        rates = np.array(ck["rates"])[test.encode(vocab)]
        batches = Batches(test, vocab, rates, args.device)
        net = network(meta, vocab, args.device)
        net.load_state_dict(ck["state"])
        preds.append(predict(net, batches, np.arange(len(test.y)), args))
    archive = args.out/"test_predictions.npz"
    np.savez_compressed(archive, p=np.stack(preds))
    test_score = score_archive(args.data/"test.npz", archive)
    val_results = [{key: f["validation"][key] for key in ("auc","accuracy","logloss","n")} for f in folds]
    result = dict(model="DisKT", source_commit=SOURCE, configuration=ARCH,
                  training=dict(optimizer="Adam", lr=LR, seed=SEED, batch_size=BATCH,
                                microbatch=args.microbatch, max_epochs=MAX_EPOCHS, patience=PATIENCE,
                                gradient_clip=2.0, regularizer=0.001, device=args.device,
                                dtype="bf16 autocast" if args.device.startswith("cuda") else "float32"),
                  folds=folds, validation=summarize(val_results), test=test_score,
                  dev_sha256=meta["dev"]["sha256"], test_sha256=meta["test"]["sha256"],
                  predictions_sha256=sha(archive), prediction_shape=[len(preds), *preds[0].shape],
                  probability_file=archive.name, environment=dict(
                      python=sys.version.split()[0], torch=str(torch.__version__),
                      numpy=np.__version__, sklearn=sklearn.__version__,
                      device=torch.cuda.get_device_name(torch.device(args.device)) if
                      args.device.startswith("cuda") else "CPU"))
    write_json(args.out/"result.json", result)
    print(json.dumps(test_score, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "test"))
    parser.add_argument("--fold", type=int, choices=range(5))
    parser.add_argument("--out", type=Path, default=HERE/"runs")
    parser.add_argument("--data", type=Path, default=ROOT/"data"/"private")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--microbatch", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    meta = json.loads((args.data/"meta.json").read_text())
    assert sha(args.data/"dev.npz") == meta["dev"]["sha256"]
    if args.mode == "train":
        dev = Data(args.data/"dev.npz", meta)
        for fold in range(5) if args.fold is None else [args.fold]:
            train_fold(args, meta, dev, fold)
    else:
        evaluate(args, meta)


if __name__ == "__main__":
    main()
