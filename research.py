"""Shared experiment configuration, candidate snapshots, scoring and round ledger."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
API="https://api.longcat.chat/openai/v1/chat/completions"


def dump(path,obj):
    tmp=path.with_suffix(path.suffix+".new")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def read(path): return json.loads(path.read_text())
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def git(repo,*args,input=None):
    return subprocess.check_output(["git","-c","user.name=Auto Research","-c","user.email=research@localhost",
                                    "-C",str(repo),*args],input=input,text=True).strip()


def archive(repo,path,number,parent):
    blob=git(repo,"hash-object","-w",str(path.resolve()))
    tree=git(repo,"mktree",input=f"100644 blob {blob}\ttrain.py\n")
    args=["commit-tree",tree,"-m",f"Round {number}"]
    if parent: args+=["-p",parent]
    commit=git(repo,*args)
    git(repo,"update-ref",f"refs/rounds/r{number:02d}",commit)
    return commit


def check_archive(repo, row, source):
    recorded = git(repo, "rev-parse", f"{row['commit']}:train.py")
    if git(repo, "hash-object", str(source.resolve())) != recorded:
        raise ValueError(f"Round {row['round']} snapshot differs from its recorded Git blob")


def assess(path,timeout,final=None):
    cmd=[sys.executable,str(ROOT/"evaluate.py"),str(path)]
    if final: cmd+=["--test-predictions",str(final)]
    env=os.environ.copy()
    env.pop("LONGCAT_API_KEY",None)
    env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    result=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=timeout)
    if result.returncode: raise ValueError((result.stderr.splitlines() or ["Evaluation failed"])[-1][:320])
    return json.loads(result.stdout.strip())


def ledger(run,rows):
    fields=["round","status","auc","seconds","commit","hypothesis","error"]
    path=run/"results.tsv.new"
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore",delimiter="\t")
        w.writeheader();w.writerows(rows)
    path.replace(run/"results.tsv")


def config(args):
    files=["program.md","train.py","features.py","evaluate.py","prepare.py","score.py","research.py"]
    return {"rounds":args.rounds,"model":args.model,"timeout":args.timeout,"policy":"strict mean validation AUC improvement",
            "hashes":{s:digest(ROOT/s) for s in files},"data":read(ROOT/"data/private/meta.json")}
