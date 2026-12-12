"""Fixed per-question evaluation shared with external baseline probability archives."""
import argparse
import json
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def metrics(y, p):
    p=np.asarray(p,dtype=float)
    if p.shape!=y.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError("Invalid probabilities")
    return {"auc": float(roc_auc_score(y,p)), "logloss": float(log_loss(y,p,labels=[0,1])),
            "accuracy":float(((p>=.5)==y).mean()), "n":len(y)}


def summarize(folds):
    return {name:float(np.mean([f[name] for f in folds])) for name in ("auc","logloss","accuracy")} | {
        "auc_sd":float(np.std([f["auc"] for f in folds],ddof=1)), "folds":folds}


def score_archive(data_path, predictions):
    with np.load(data_path) as d, np.load(predictions) as out:
        y=d["y"][:,1:]
        p=out["p"]
        if p.shape==(5,y.shape[0],y.shape[1]+1):
            p=p[:,:,1:]
        if p.shape!=(5,*y.shape):
            raise ValueError(f"Expected five ordered predictions of shape {y.shape}, got {p.shape}")
        mask=y>=0
        return summarize([metrics(y[mask],fold[mask]) for fold in p])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data"); ap.add_argument("predictions")
    args=ap.parse_args()
    print(json.dumps(score_archive(args.data,args.predictions),indent=2))
