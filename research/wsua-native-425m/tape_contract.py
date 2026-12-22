#!/usr/bin/env python3
"""Matched FineWeb-Edu GQA/CMT training on one Blackwell, with native independent logits."""
import argparse, contextlib, fcntl, hashlib, json, math, mmap, os, pathlib, shutil, signal, sys, time, zipfile
from array import array
from itertools import pairwise
import torch
from torch import nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "models"))
VOC=6400
BUDGET=425_000_000
TAPE_SHA="9f04e2bb262a56fc91afa815b2683928c7b02bb0c0a15722db417c9c59c6af4c"
TOKENIZER_SHA="d98595c6aef70d95f72748582fb9b4f53d76dd58c1ae1dd702ad7c84e1caf5e4"
FILES=("receipt.json","train.u16le","train.offsets.u64le","validation.u16le","validation.offsets.u64le")
EXPECTED={"cog":20141434,"set":19907073}
STOP=False

def stop(signum, frame):
    global STOP
    STOP=True
def need(x,msg):
    if not x: raise ValueError(msg)
def sha(p):
    with p.open("rb") as fd: return hashlib.file_digest(fd,"sha256").hexdigest()
def stamp(event,**kw): print(json.dumps({"event":event,**kw},allow_nan=False),flush=True)
def durable(obj,path,pt=False):
    temp=path.with_suffix(path.suffix+".part")
    with temp.open("wb") as f:
        if pt:torch.save(obj,f)
        else:f.write((json.dumps(obj,indent=2,allow_nan=False)+"\n").encode())
        f.flush();os.fsync(f.fileno())
    os.replace(temp,path)
    fd=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)

def tape_dir(path, out):
    if path.is_dir():return path
    need(path.is_file() and zipfile.is_zipfile(path),"choose the exact staged tape directory or ZIP")
    dest=out/"verified-tape"
    dest.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(path) as z:
        names={}
        for name in FILES:
            candidates=[v for v in z.infolist() if not v.is_dir() and pathlib.PurePosixPath(v.filename).name==name]
            need(len(candidates)==1,"missing or ambiguous ZIP member "+name)
            names[name]=candidates[0]
        need(names["receipt.json"].file_size<50_000,"unexpected ZIP receipt size")
        rd=z.read(names["receipt.json"])
        need(hashlib.sha256(rd).hexdigest()==TAPE_SHA,"ZIP receipt digest mismatch")
        pins=json.loads(rd)["files"]
        for n in FILES:
            d=dest/n
            if d.is_file():continue
            size=len(rd) if n=="receipt.json" else pins[n]["bytes"]
            need(names[n].file_size==size,"ZIP member size mismatch: "+n)
            temp=d.with_suffix(d.suffix+".part")
            with temp.open("wb") as target,z.open(names[n]) as source:
                shutil.copyfileobj(source,target,length=1<<20)
                target.flush();os.fsync(target.fileno())
            os.replace(temp,d)
    return dest

def tape_admit(path):
    need(sys.byteorder=="little","tape requires a little-endian host")
    rd=sha(path/"receipt.json")
    need(rd==TAPE_SHA,"wrong 425M candidate receipt")
    r=json.loads((path/"receipt.json").read_text());p=r["partitions"];q=r["packing"]
    need(r["mode"]=="pinned-local-parquet" and r["tokenizer"]["sha256"]==TOKENIZER_SHA and r["tokenizer"]["vocabulary"]==VOC
         and p["train"]["targets"]==BUDGET and p["validation"]["targets"]==1_000_000
         and q["byte_exact_roundtrip"] is True and q["benchmark_contamination_screen"]["n_words"]==16
         and r["partition"]["group_mode"]=="hostname" and r["partition"]["group_overlap"]==0
         and q["target_count"]=="sum(doc_tokens - 1); no BOS, EOS, masking or cross-document targets","wrong tape protocol")
    for n in FILES[1:]:
        f=path/n;ref=r["files"][n]
        need(f.stat().st_size==ref["bytes"] and sha(f)==ref["sha256"],"bad tape payload: "+n)
    groups={}
    for group,m in p.items():
        o=array("Q")
        with (path/(group+".offsets.u64le")).open("rb") as f:
            o.fromfile(f,m["documents"]+1)
            need(f.read(1)==b"","trailing offsets")
        need(o[0]==0 and o[-1]==m["tokens"] and (path/(group+".u16le")).stat().st_size==2*o[-1]
             and o[-1]-len(o)+1==m["targets"] and all(b-a>=2 for a,b in pairwise(o)),"bad partition offsets: "+group)
        groups[group]=o
    stamp("tape_verified",receipt_sha256=rd,targets=p["train"]["targets"],documents=p["train"]["documents"],
          validation_targets=p["validation"]["targets"])
    return groups["train"]

def cursor_valid(o,j,pos,done):
    if j==len(o)-1:return pos==o[-1] and done==o[-1]-len(o)+1
    return 0<=j<len(o)-1 and o[j]<=pos<o[j+1]-1 and done==pos-j

def make_batch(mm,o,j,pos,done,ctx,batch,budget=BUDGET):
    """Real tokens per document-local row. The next unscored target begins at returned cursor."""
    xx=[]; yy=[]; lengths=[]
    while len(lengths)<batch and done<budget and j<len(o)-1:
        n=min(ctx,o[j+1]-1-pos,budget-done)
        need(n>0,"invalid tape cursor")
        block=array("H");block.frombytes(mm[2*pos:2*(pos+n+1)])
        need(len(block)==n+1 and min(block)>=3 and max(block)<VOC,"invalid token IDs")
        xx.append(list(block[:-1])+[0]*(ctx-n))
        yy.append(list(block[1:])+[-100]*(ctx-n))
        lengths.append(n);done+=n;pos+=n
        if pos==o[j+1]-1:j+=1;pos=o[j]
    return xx,yy,lengths,(j,pos,done)

