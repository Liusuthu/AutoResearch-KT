"""Causal features. Population aggregates use training students only, cross-fitted for fit rows."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEYS = ["qid", "skill_set", "transition", "after_result"]
HISTORY = ["attempts", "wins", "ability", "recent3", "recent10", "previous", "streak",
           "skill_attempts", "skill_wins", "skill_rate", "skill_gap", "skill_last", "skill_recent",
           "item_attempts", "item_rate", "same_skill", "n_skills"]
NAMES = HISTORY + [key + suffix for key in KEYS for suffix in ("_rate", "_support")]


def frame(path):
    with np.load(path) as ds:
        rows = []
        for qs, cs, ys, fold in zip(ds["q"], ds["c"], ds["y"], ds["fold"]):
            skills, items = {}, {}
            wins, streak, prev_q, prev_y = 0, 0, 0, 0
            recent3 = recent10 = 0.65
            prev_cs = set()
            for t, (q, kc, y) in enumerate(zip(qs, cs, ys)):
                if y < 0:
                    break
                q, y = int(q), int(y)
                codes = tuple(int(k) for k in kc if k > 0)
                states = [skills.get(k, (0, 0, -1, .65, .65)) for k in codes]
                ni, wi = items.get(q, (0, 0))
                if t:
                    n = len(codes)
                    rows.append((fold, y, q, "_".join(map(str,codes)), prev_q*100000+q, 2*q+prev_y,
                                 t, wins, (wins+2)/(t+3), recent3, recent10, prev_y, streak,
                                 sum(s[0] for s in states)/n, sum(s[1] for s in states)/n,
                                 sum((s[1]+2)/(s[0]+3) for s in states)/n,
                                 sum(t-s[2] if s[2]>=0 else 201 for s in states)/n,
                                 sum(s[3] for s in states)/n, sum(s[4] for s in states)/n,
                                 ni, (wi+2)/(ni+3), bool(prev_cs.intersection(codes)), n))
                for k,(nk,wk,_,_,rk) in zip(codes,states):
                    skills[k] = (nk+1,wk+y,t,y,.7*rk+.3*y)
                items[q] = (ni+1,wi+y)
                wins += y
                streak = streak+1 if y and streak>0 else streak-1 if not y and streak<0 else (1 if y else -1)
                recent3 = .6*recent3+.4*y
                recent10 = .9*recent10+.1*y
                prev_q,prev_y,prev_cs = q,y,set(codes)
    return pd.DataFrame.from_records(rows,columns=["fold","y",*KEYS,*HISTORY])


def encoded(train, others):
    out = others[HISTORY].to_numpy(np.float32,copy=True)
    pieces = [out]
    prior = float(train.y.mean())
    for k in KEYS:
        group = train.groupby(k,sort=False).y.agg(["sum","count"])
        support = others[k].map(group["count"]).fillna(0).to_numpy()
        success = others[k].map(group["sum"]).fillna(0).to_numpy()
        pieces.append(np.column_stack(((success+12*prior)/(support+12),np.log1p(support))))
    return np.column_stack(pieces).astype(np.float32)


def make_cache(final=False):
    from prepare import DATA, sha
    import hashlib, json, os, tempfile
    meta = json.loads((DATA/"meta.json").read_text())
    for name in (["dev", "test"] if final else ["dev"]):
        if sha(DATA/(name+".npz")) != meta[name]["sha256"]:
            raise ValueError("Input mismatch for "+name)
    fingerprint=hashlib.sha256((sha(Path(__file__))+meta["dev"]["sha256"]+(meta["test"]["sha256"] if final else "")).encode()).hexdigest()[:16]
    root=ROOT/"data"/"cache"/fingerprint
    root.mkdir(parents=True,exist_ok=True)
    if all((root/f"{i}.npz").is_file() for i in range(5)):
        return root
    dev = frame(DATA/"dev.npz")
    test = frame(DATA/"test.npz") if final else None
    for fold in range(5):
        fit = dev.loc[dev.fold!=fold].reset_index(drop=True)
        hold = test if final else dev.loc[dev.fold==fold]
        X = np.empty((len(fit),len(NAMES)),dtype=np.float32)
        for group in fit.fold.unique():
            mask=fit.fold==group
            X[mask]=encoded(fit.loc[~mask],fit.loc[mask])
        with tempfile.NamedTemporaryFile(dir=root,suffix=".npz",delete=False) as f:
            np.savez(f,X=X,y=fit.y.to_numpy(np.int8),V=encoded(fit,hold),v=hold.y.to_numpy(np.int8))
        os.replace(f.name,root/f"{fold}.npz")
    return root
