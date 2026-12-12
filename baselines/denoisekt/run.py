"""DenoiseKT with the validation-selected regularized configuration."""
import argparse
import os
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from network import DenoiseKTNet
from prepare import DATA, sha
from score import metrics, score_archive, summarize
CONFIG = json.loads((HERE/'config.json').read_text())


def save_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temp, path)


class Sequences:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as data:
            self.questions = data["q"].astype("int32")
            self.concepts = data["c"].astype("int32")
            self.fold = data["fold"].reshape(-1)
            self.labels = data["y"].astype("int8")
        self.length = (self.labels >= 0).sum(axis=1)
        self.width = self.labels.shape[1]
        valid = np.arange(self.width) < self.length[:, None]
        assert np.array_equal(self.labels >= 0, valid)
        assert np.array_equal(self.questions > 0, valid)
        self.tensors = (torch.tensor((self.questions - 1).clip(0), device=device),
                        torch.tensor(self.concepts - 1, device=device),
                        torch.tensor(self.labels, device=device))

    def batches(self, rows, size, rng=None):
        # Suffix padding can be trimmed because every attention head is causal.
        lengths = (self.length[rows] + 15) // 16
        batches = []
        for bucket in np.unique(lengths):
            part = rows[lengths == bucket]
            if rng is not None:
                rng.shuffle(part)
            for offset in range(0, len(part), size):
                ids = part[offset:offset+size]
                width = int(self.length[ids].max())
                if width > 1:
                    batches.append((ids, width))
        if rng is not None:
            rng.shuffle(batches)
        for ids, width in batches:
            index = torch.as_tensor(ids, device=self.tensors[0].device)
            yield ids, tuple(t[index, :width].long() for t in self.tensors)


def graph(dataset, rows, meta):
    # This equals the authors' create_pt.py square matrix after dropping
    # its identically zero columns. Keep all distinct training q-KC pairs.
    n_questions, n_concepts = meta["n_questions"], meta["n_concepts"]
    weights = np.zeros((n_questions, n_concepts), dtype="float32")
    qs, cs = dataset.questions[rows], dataset.concepts[rows]
    for column in cs.transpose(2, 0, 1):
        valid = (qs > 0) & (column > 0)
        weights[qs[valid] - 1, column[valid] - 1] = 1
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1)
    return torch.from_numpy(weights)


@torch.inference_mode()
def predict(model, dataset, rows, size):
    model.eval()
    prob = np.full((len(dataset.labels), dataset.width - 1), np.nan, dtype="float32")
    for ids, (q, c, y) in dataset.batches(rows, size):
        p, _ = model(q, c, y.clamp_min(0))
        arr = p.cpu().numpy()
        prob[ids, :arr.shape[1]] = arr
    prob[dataset.labels[:, 1:] < 0] = np.nan
    return prob


def model_for(dev, training_rows, meta, cfg, device):
    adjacency = graph(dev, training_rows, meta)
    return DenoiseKTNet(num_q=meta['n_questions'], num_c=meta['n_concepts'], device=device,
                        adjacency=adjacency, **cfg['params']).to(device)


def train(args, fold, dev, meta):
    cfg = CONFIG
    folder = args.out / f'fold{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/'train.json').exists():
        raise ValueError(f'{folder} already has a completed run')
    train_rows = np.flatnonzero(dev.fold != fold)
    valid_rows = np.flatnonzero(dev.fold == fold)
    rng = np.random.default_rng(cfg['seed'])
    torch.manual_seed(cfg['seed'])
    model = model_for(dev, train_rows, meta, cfg, args.device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    history, best, best_epoch = [], -1., -1
    start = time.monotonic()
    for epoch in range(1, 201):
        model.train()
        order = rng.permutation(train_rows)
        for offset in range(0, len(order), cfg['batch_size']):
            rows = order[offset:offset+cfg['batch_size']]
            width = int(dev.length[rows].max())
            idx = torch.as_tensor(rows, device=args.device)
            q,c,y = (t[idx,:width].long() for t in dev.tensors)
            gold = y[:,1:]
            mask = gold >= 0
            opt.zero_grad(set_to_none=True)
            probs,_ = model(q,c,y.clamp_min(0))
            loss = F.binary_cross_entropy(probs, gold.clamp_min(0).float(), weight=mask, reduction='sum') / mask.sum()
            loss.backward()
            opt.step()
        p = predict(model, dev, valid_rows, 64)[valid_rows]
        labels = dev.labels[valid_rows,1:]
        mask = labels >= 0
        val = metrics(labels[mask], p[mask])
        history.append(dict(epoch=epoch, seconds=round(time.monotonic()-start,2), **val))
        if val['auc'] > best:
            best, best_epoch = val['auc'], epoch
            tmp = folder/'state.tmp'
            torch.save(dict(state=model.state_dict(), params=cfg['params'], epoch=epoch, fold=fold,
                            dev_sha256=meta['dev']['sha256']), tmp)
            tmp.replace(folder/'best.pt')
            np.save(folder/'valid_predictions.npy', p)
        save_json(folder/'history.json',history)
        print(f"DenoiseKT fold={fold} epoch={epoch} val_auc={val['auc']:.6f} best_epoch={best_epoch} seconds={history[-1]['seconds']}",flush=True)
        if epoch-best_epoch >= 10:
            break
    save_json(folder/'train.json',dict(fold=fold, params=cfg['params'], best_epoch=best_epoch, epochs=epoch,
            validation=history[best_epoch-1], lr=cfg['lr'], batch_size=cfg['batch_size'], seed=cfg['seed'],
            patience=10,max_epochs=200, dev_sha256=meta['dev']['sha256'],
            checkpoint_sha256=sha(folder/'best.pt'), valid_predictions_sha256=sha(folder/'valid_predictions.npy')))


def test(args, dev, meta):
    records = []
    for fold in range(5):
        folder = args.out / f'fold{fold}'
        row = json.loads((folder / 'train.json').read_text())
        assert row['fold'] == fold and row['dev_sha256'] == meta['dev']['sha256']
        assert all(row[k] == CONFIG[k] for k in ('params', 'lr', 'seed', 'batch_size'))
        assert row['checkpoint_sha256'] == sha(folder / 'best.pt')
        assert row['valid_predictions_sha256'] == sha(folder / 'valid_predictions.npy')
        records.append(row)
    cfg = CONFIG
    test_path = args.data/'test.npz'
    assert sha(test_path) == meta['test']['sha256']
    data = Sequences(test_path,args.device)
    probs = []
    for fold in range(5):
        folder = args.out / f'fold{fold}'
        model = model_for(dev,np.flatnonzero(dev.fold != fold),meta,cfg,args.device)
        ckpt = torch.load(folder/'best.pt',map_location=args.device,weights_only=True)
        assert ckpt['fold']==fold and ckpt['epoch']==records[fold]['best_epoch']
        assert ckpt['params']==cfg['params'] and ckpt['dev_sha256']==meta['dev']['sha256']
        model.load_state_dict(ckpt['state'], strict=True)
        probs.append(predict(model,data,np.arange(len(data.labels)),64))
    archive=args.out/'test_predictions.npz'
    np.savez_compressed(archive,p=np.stack(probs))
    report = dict(model='DenoiseKT', validation=summarize([r['validation'] for r in records]),
                  dev_sha256=meta['dev']['sha256'], test_sha256=sha(test_path),
                  predictions_sha256=sha(archive), test=score_archive(test_path, archive))
    save_json(args.out / 'result.json', report)
    print(json.dumps(report['test'], indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('operation',choices=('train','test'))
    ap.add_argument('--fold',type=int,choices=range(5))
    ap.add_argument('--device',default='cuda')
    ap.add_argument('--data',type=Path,default=DATA)
    ap.add_argument('--out',type=Path,default=HERE/'runs')
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    meta=json.loads((args.data/'meta.json').read_text())
    assert sha(args.data/'dev.npz')==meta['dev']['sha256']
    dev=Sequences(args.data/'dev.npz',args.device)
    if args.operation=='train':
        for fold in (range(5) if args.fold is None else [args.fold]):
            train(args,fold,dev,meta)
    else:
        test(args,dev,meta)


if __name__=='__main__':
    main()
