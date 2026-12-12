"""Prepare the ASSIST09 corrected collapsed release with pyKT's student split."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "private"
RAW_SHA = "162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da"
RAW_URL = "https://drive.usercontent.google.com/download?id=1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE&export=download&confirm=t"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(raw):
    if sha(raw) != RAW_SHA:
        raise ValueError("Unexpected raw file. Use the corrected collapsed ASSISTments release.")
    cols = ["order_id", "user_id", "problem_id", "skill_id", "correct"]
    df = pd.read_csv(raw, usecols=cols, dtype=str, encoding="latin1").dropna()
    if df.order_id.duplicated().any() or not df.correct.isin(["0", "1"]).all():
        raise ValueError("Expected one binary answer per attempt")
    # Stable string order and first-appearance student order match the pyKT preprocessor.
    groups = {uid: g.sort_values("order_id", kind="stable") for uid, g in df.groupby("user_id", sort=False) if len(g) >= 3}
    shuffled = pd.Series(list(groups)).sample(frac=1, random_state=1024)
    ndev = len(shuffled) - int(len(shuffled) * 0.2)
    dev = shuffled.iloc[:ndev].sample(frac=1, random_state=1024)
    fold_of = {u: f for f, us in enumerate(np.array_split(dev.to_numpy(), 5)) for u in us}
    qcodes = {x: i+1 for i, x in enumerate(sorted(df.problem_id.unique()))}
    cids = sorted({c for ks in df.skill_id.unique() for c in ks.split("_")})
    ccodes = {x: i+1 for i, x in enumerate(cids)}
    skills = {ks: [ccodes[x] for x in ks.split("_")] for ks in df.skill_id.unique()}
    maxc = max(map(len, skills.values()))
    meta = dict(raw_sha256=RAW_SHA, n_questions=len(qcodes), n_concepts=len(ccodes), max_concepts=maxc, max_length=200,
                split_seed=1024, pykt_commit="ccbaf37b07e3e7ff7b2415475b2faacb967d54ea")
    DATA.mkdir(parents=True, exist_ok=True)
    for name, students in [("dev", dev), ("test", shuffled.iloc[ndev:])]:
        chunks=[]
        for uid in students:
            g=groups[uid]
            for pos in range(0,len(g)-2,200):
                chunk=g.iloc[pos:pos+200]
                chunks.append((uid,chunk))
        q=np.zeros((len(chunks),200),np.int32)
        c=np.zeros((*q.shape,maxc),np.int16)
        y=np.full(q.shape,-1,np.int8)
        uids=np.zeros(len(q),np.int32)
        folds=np.zeros(len(q),np.int8)
        for i,(uid,chunk) in enumerate(chunks):
            uids[i]=int(uid)
            folds[i]=fold_of.get(uid,-1)
            n=len(chunk)
            q[i,:n]=chunk.problem_id.map(qcodes)
            y[i,:n]=chunk.correct.astype(int)
            for t,ks in enumerate(chunk.skill_id):
                codes=skills[ks]
                c[i,t,:len(codes)]=codes
        path=DATA / (name+".npz")
        tmp=DATA / (name+".new.npz")
        np.savez_compressed(tmp,q=q,c=c,y=y,uid=uids,fold=folds)
        tmp.replace(path)
        meta[name]=dict(students=len(students),sequences=len(q),predictions=int((y[:,1:]>=0).sum()),
                        sha256=sha(path))
    temp=DATA/"meta.new"
    temp.write_text(json.dumps(meta,indent=2)+"\n")
    temp.replace(DATA/"meta.json")
    print(json.dumps(meta,indent=2))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw",type=Path,help="Existing official CSV to use instead of downloading")
    args=ap.parse_args()
    if args.raw:
        prepare(args.raw)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            response=requests.get(RAW_URL,timeout=90)
            response.raise_for_status()
            path=Path(tmp)/"assist09.csv"
            path.write_bytes(response.content)
            prepare(path)
