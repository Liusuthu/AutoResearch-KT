"""Evaluate an editable model/feature recipe without executing generated Python."""
import argparse
import ast
import json
import operator
import warnings
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from features import NAMES, make_cache
from score import metrics, summarize

OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,
     ast.Div:lambda a,b:np.divide(a,np.where(np.abs(b)<1e-6,1e-6,b))}
FUN={"abs":np.abs,"log1p":lambda x:np.log1p(np.maximum(x,0)),"sqrt":lambda x:np.sqrt(np.maximum(x,0)),
     "minimum":np.minimum,"maximum":np.maximum,"clip":np.clip}


def recipe(path):
    body=ast.parse(Path(path).read_text()).body
    if len(body)!=1 or not isinstance(body[0],ast.Assign) or len(body[0].targets)!=1 or getattr(body[0].targets[0],"id",None)!="RECIPE":
        raise ValueError("train.py must contain a single assignment RECIPE = {...}")
    spec=ast.literal_eval(body[0].value)
    if set(spec)!={"use","derive","models"} or not set(spec["use"])<=set(NAMES):
        raise ValueError("Unknown input names or recipe keys")
    if len(spec["use"])+len(spec["derive"])==0 or not 1<=len(spec["models"])<=3:
        raise ValueError("Invalid recipe size")
    return spec


def term(node, fields):
    if isinstance(node,ast.Name): return fields[node.id]
    if isinstance(node,ast.Constant) and type(node.value) in (float,int) and abs(node.value)<=1e5: return node.value
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub): return -term(node.operand,fields)
    if isinstance(node,ast.BinOp) and type(node.op) in OPS: return OPS[type(node.op)](term(node.left,fields),term(node.right,fields))
    if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUN and not node.keywords:
        return FUN[node.func.id](*(term(a,fields) for a in node.args))
    raise ValueError("Unsupported feature expression")


def design(X,spec):
    fields=dict(zip(NAMES,X.T))
    cols=[fields[k] for k in spec["use"]]
    for name,expr in spec["derive"].items():
        if name in fields or len(expr)>350: raise ValueError("Invalid derived feature")
        with np.errstate(all="ignore"):
            result=term(ast.parse(expr,mode="eval").body,fields)
        fields[name]=np.clip(np.broadcast_to(result,(len(X),)),-1e6,1e6)
        cols.append(fields[name])
    a=np.column_stack(cols).astype(np.float32)
    if not np.isfinite(a).all(): raise ValueError("Non-finite feature")
    return a


BOUNDS={"hist":{"max_iter":(1,200),"max_leaf_nodes":(2,63),"learning_rate":(.005,.4),"min_samples_leaf":(5,500),"l2_regularization":(0,100),"max_bins":(8,255),"max_depth":(1,15)},
        "extra":{"n_estimators":(1,80),"min_samples_leaf":(5,500),"max_depth":(1,25),"max_features":(.1,1.)},
        "logit":{"C":(.0001,100)}}


def estimator(cfg):
    kind=cfg["type"]; params=cfg["params"]
    if not 0<float(cfg["weight"])<=100: raise ValueError("weight must be in (0,100]")
    for k,v in params.items():
        lo,hi=BOUNDS[kind][k]
        if type(v) not in (int,float) or not lo<=v<=hi: raise ValueError(f"Invalid parameter {k}")
    if kind=="hist":return HistGradientBoostingClassifier(early_stopping=False,random_state=1024,**params)
    if kind=="extra":return ExtraTreesClassifier(random_state=1024,n_jobs=1,**params)
    if kind=="logit":return make_pipeline(StandardScaler(),LogisticRegression(solver="lbfgs",max_iter=200,**params))
    raise ValueError("Unknown learner")


def evaluate(path, final=False):
    spec=recipe(path)
    root=make_cache(final)
    folds=[]; probs=[]
    with threadpool_limits(limits=1):
        for fold in range(5):
            with np.load(root/f"{fold}.npz") as data:
                X=design(data["X"],spec); V=design(data["V"],spec)
                preds=[]; weights=[]
                for cfg in spec["models"]:
                    learner=estimator(cfg).fit(X,data["y"])
                    preds.append(learner.predict_proba(V)[:,1]); weights.append(cfg["weight"])
                p=np.average(preds,axis=0,weights=weights)
                folds.append(metrics(data["v"],p))
                if final: probs.append(p)
    return summarize(folds),probs


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("--test-predictions",type=Path)
    args=ap.parse_args()
    result,probs=evaluate(args.source,args.test_predictions is not None)
    if args.test_predictions:
        from prepare import DATA
        with np.load(DATA/"test.npz") as d: mask=d["y"][:,1:]>=0
        dense=np.full((5,*mask.shape),np.nan)
        dense[:,mask]=np.stack(probs)
        np.savez_compressed(args.test_predictions,p=dense)
    print(json.dumps(result))
