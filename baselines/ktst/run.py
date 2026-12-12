"""Train and evaluate the authors' five prespecified KTST(mean) ASSIST09 configurations."""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from network import KTST
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from prepare import DATA, sha
from score import metrics, score_archive, summarize

CONFIGS = json.loads((HERE / 'configs.json').read_text())
SOURCE = 'e6331a6f45e597f286d1272fbb96e7bb67bcaa52'


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2) + '\n')
    tmp.replace(path)


class Data:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as d:
            self.fold = d['fold']
            self.uid = d['uid']
            self.y = d['y']
            self.tensors = [torch.as_tensor(d[name], device=device) for name in ('q', 'c', 'y')]
        self.lengths = (self.y >= 0).sum(1)
        assert np.array_equal(self.y >= 0, np.arange(self.y.shape[1]) < self.lengths[:, None])

    def batches(self, rows, token_limit):
        # Reorder only inside one optimizer batch. All microbatch gradients are
        # normalized by the same full batch target count before one Adam step.
        rows = rows[np.argsort(-self.lengths[rows], kind='stable')]
        start = 0
        while start < len(rows):
            width = int(self.lengths[rows[start]])
            end = min(start + max(1, token_limit // width), len(rows))
            # Limit unnecessary tail padding inside variable-length batches.
            while end > start + 1 and self.lengths[rows[end-1]] < width * 0.35:
                end -= 1
            group = rows[start:end]
            idx = torch.as_tensor(group, device=self.tensors[0].device)
            yield group, tuple(t[idx, :width].long() for t in self.tensors)
            start = end


@torch.inference_mode()
def predict(model, data, rows, token_limit):
    model.eval()
    p = np.full((len(rows), data.y.shape[1] - 1), np.nan, np.float32)
    # data.batches performs an internal sort and can return discontiguous ids.
    relative = np.full(len(data.y), -1, int)
    relative[rows] = np.arange(len(rows))
    for group, (q,c,y) in data.batches(rows, token_limit):
        logits = model(q,c,y)[:, 1:]
        prob = logits.sigmoid().masked_fill(y[:,1:] < 0, torch.nan).cpu().numpy()
        p[relative[group], :prob.shape[1]] = prob
    return p


def train(args, fold, dev, meta):
    cfg = CONFIGS[fold]
    folder = args.out / f'fold{fold}'
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'train.json').exists():
        raise ValueError(f'{folder} is already complete. Choose a fresh output directory.')
    seed = cfg['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    train, valid = np.flatnonzero(dev.fold != fold), np.flatnonzero(dev.fold == fold)
    assert set(dev.uid[train]).isdisjoint(dev.uid[valid])
    model = KTST(meta, cfg['model']).to(args.device)
    optim = cfg['optimizer']
    groups = [dict(params=[p for k,p in model.named_parameters() if k.endswith('thetas')], lr=optim['theta_lr']),
              dict(params=[p for k,p in model.named_parameters() if not k.endswith('thetas')])]
    gpu = next(model.parameters()).is_cuda
    opt = torch.optim.Adam(groups, lr=optim['lr'], weight_decay=optim['weight_decay'], fused=gpu)
    scaler = torch.amp.GradScaler('cuda', enabled=gpu, init_scale=128.)
    history, best, best_epoch = [], -1., -1
    start = time.monotonic()
    for epoch in range(cfg['max_epochs'] + 1):
        if epoch:
            model.train()
            shuffled = rng.permutation(train)
            for offset in range(0, len(train), cfg['batch_size']):
                ids = shuffled[offset:offset+cfg['batch_size']]
                count = int((dev.lengths[ids] - 1).sum())
                opt.zero_grad(set_to_none=True)
                for _, (q,c,y) in dev.batches(ids, args.token_limit):
                    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=gpu):
                        logits = model(q,c,y)[:,1:]
                        labels = y[:,1:]
                        loss = F.binary_cross_entropy_with_logits(logits.float(), labels.clamp_min(0).float(), weight=labels>=0, reduction='sum') / count
                    scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['clip'])
                scaler.step(opt)
                scaler.update()
        probs = predict(model, dev, valid, args.token_limit)
        labels = dev.y[valid,1:]
        mask = labels >= 0
        val = metrics(labels[mask], probs[mask])
        history.append(dict(epoch=epoch, seconds=round(time.monotonic()-start,2), **val))
        if val['auc'] > best:
            best, best_epoch = val['auc'], epoch
            tmp = folder / 'model.tmp'
            torch.save(dict(fold=fold, config=cfg, dev_sha256=meta['dev']['sha256'], epoch=epoch, state=model.state_dict()), tmp)
            tmp.replace(folder / 'best.pt')
            np.savez_compressed(folder / 'valid_predictions.npz', p=probs, rows=valid)
        save_json(folder / 'history.json', history)
        print(f"fold={fold} epoch={epoch} val_auc={val['auc']:.6f} best_epoch={best_epoch} elapsed={history[-1]['seconds']}s", flush=True)
        if epoch - best_epoch >= cfg['patience']:
            break
    save_json(folder / 'train.json', dict(fold=fold, config=cfg, best_epoch=best_epoch, epochs_run=epoch,
        validation=history[best_epoch], checkpoint_sha256=sha(folder/'best.pt'), dev_sha256=meta['dev']['sha256'],
        valid_predictions_sha256=sha(folder/'valid_predictions.npz'), train_sequences=len(train), validation_sequences=len(valid),
        device=str(args.device), token_limit=args.token_limit, elapsed_seconds=history[-1]['seconds']))


def test(args, meta):
    folds = []
    for fold in range(5):
        folder = args.out / f'fold{fold}'
        report = json.loads((folder/'train.json').read_text())
        assert report['fold'] == fold and report['config'] == CONFIGS[fold]
        assert report['dev_sha256'] == meta['dev']['sha256']
        assert report['checkpoint_sha256'] == sha(folder/'best.pt')
        assert report['valid_predictions_sha256'] == sha(folder/'valid_predictions.npz')
        folds.append(report)
    path = args.data / 'test.npz'
    assert sha(path) == meta['test']['sha256']
    data = Data(path, args.device)
    preds = []
    for report in folds:
        fold = report['fold']
        model = KTST(meta, CONFIGS[fold]['model']).to(args.device)
        ckpt = torch.load(args.out / f'fold{fold}' / 'best.pt', map_location=args.device, weights_only=True)
        assert (ckpt['epoch'], ckpt['fold'], ckpt['config'], ckpt['dev_sha256']) == (report['best_epoch'], fold, CONFIGS[fold], meta['dev']['sha256'])
        model.load_state_dict(ckpt['state'])
        preds.append(predict(model, data, np.arange(len(data.y)), args.token_limit))
    pred_path = args.out / 'test_predictions.npz'
    np.savez_compressed(pred_path, p=np.stack(preds))
    result = dict(model='KTST (mean)', upstream_commit=SOURCE, configs_sha256=sha(HERE/'configs.json'),
        network_sha256=sha(HERE/'network.py'), runner_sha256=sha(HERE/'run.py'), dev_sha256=meta['dev']['sha256'],
        test_sha256=sha(path), predictions_sha256=sha(pred_path), predictions_shape=list(np.shape(preds)),
        validation=summarize([f['validation'] for f in folds]), test=score_archive(path,pred_path), folds=folds)
    save_json(args.out / 'result.json', result)
    print(json.dumps(result['test']), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('operation', choices=['train','test'])
    ap.add_argument('--fold', type=int, choices=range(5))
    ap.add_argument('--data', type=Path, default=DATA)
    ap.add_argument('--out', type=Path, default=HERE/'runs')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--token-limit', type=int, default=6144)
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    meta = json.loads((args.data/'meta.json').read_text())
    assert meta['dev']['sha256'] == sha(args.data/'dev.npz')
    if args.operation == 'train':
        dev = Data(args.data/'dev.npz', args.device)
        for fold in (range(5) if args.fold is None else [args.fold]):
            train(args, fold, dev, meta)
    else:
        test(args, meta)


if __name__ == '__main__':
    main()
