"""Joint decomposition model with validation on new genes in new donors."""
import itertools
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
from data import check, old, root, sha, src, work

grid=list(itertools.product([32,64],[.001,.0003]))
def gpu(a):
    return torch.as_tensor(a,device="cuda")

def extract(y,genes,cells):
    block=y[np.ix_(genes,cells)].T.copy()
    mean=np.nanmean(block,axis=0)
    if not np.isfinite(mean).all():
        raise ValueError("empty gene")
    return gpu(mean),gpu(block-mean)

def fit(x,feat,train,labels,ix,seed,epochs,valid=None):
    rank,lr=grid[ix]
    old.set_global_seed(seed)
    net=old.FamilyInductiveModel(x,*[a.shape[1] for a in feat],hidden=128,rank=rank).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=1e-5)
    rng=np.random.default_rng(old.derive_seed(seed,"decomp-batches"))
    keep={"res":[],"mean":[]}
    active=list(keep)
    trace=[]
    means,res=(a.float() for a in labels)
    assert len(train)==len(means) and len(res)==len(feat[0])
    for ep in range(1,epochs+1):
        net.train()
        rows=rng.permutation(len(res))
        for start in range(0,len(rows),64):
            ci=gpu(rows[start:start+64])
            gi=gpu(np.sort(rng.choice(len(train),6000,replace=False)))
            opt.zero_grad(set_to_none=True)
            mu,out=net(*(f[ci] for f in feat),gene_subset=train[gi])
            target=res[ci[:,None],gi[None,:]]
            ok=torch.isfinite(target)
            loss=torch.where(ok,out-target,0.).square().sum()/ok.sum().clamp_min(1)+(mu-means[gi]).square().mean()
            loss.backward()
            opt.step()
        if not torch.isfinite(loss).item():
            raise ValueError("nonfinite loss")
        if valid is None:
            continue
        vfeat,vids,(vm,vr)=valid
        net.eval()
        with torch.inference_mode():
            mu,out=net(*vfeat,gene_subset=vids)
            if not (torch.isfinite(out).all() & torch.isfinite(mu).all()).item():
                raise ValueError("nonfinite predictions")
            p=out.double().masked_fill(~torch.isfinite(vr),float("nan"))
            scores={"mean":(mu.double()-vm).square().mean().item(),
                    "res":(p-p.nanmean(0)-vr).square().nanmean().item()}
        trace.append(scores)
        for key in tuple(active):
            keep[key].append((scores[key],ix,ep))
            if ep-min(keep[key])[2]>=5:
                active.remove(key)
        if not active:
            break
    return net,{k:min(v) for k,v in keep.items() if v},trace

def stage(c,name,cf):
    tc=cf==c
    vc=cf==(c+1)%5
    inner=name=="inner"
    a=np.flatnonzero(~(tc|vc) if inner else ~tc)
    b=np.flatnonzero(vc if inner else tc)
    with np.load(work/f"{name}{c}.npz") as z:
        np.testing.assert_array_equal(a,z["ids"])
        ff=[gpu(z[k]) for k in ("mut","expr","lin")]
    return a,[f[gpu(a)] for f in ff],b,[f[gpu(b)] for f in ff]

def run(slot,count):
    manifest=json.loads(Path("inputs.json").read_text())
    for n,h in manifest["files"].items():
        check(n,h)
    for n in ["roster.npz","prot.npy","esm.npy","y.npy"]:
        check(src/n,manifest["original_inputs"][n])
    for n,h in manifest['source'].items():
        if n.startswith("code/"):
            check(root/n,h)
    meta=dict(data=sha("inputs.json"),program=sha(__file__),torch=str(torch.__version__))
    with np.load(src/"roster.npz") as z:
        folds,comp=z["fold"],z["component"]
    cf=np.load(work/"cf.npy")
    y=np.load(src/"y.npy",mmap_mode="r")
    bank={emb:gpu(np.load(src/(emb+".npy"))) for emb in ["prot","esm"]}
    out=Path("jobs")
    out.mkdir(exist_ok=True)
    print("worker",slot,os.environ["CUDA_VISIBLE_DEVICES"],torch.cuda.get_device_name(),flush=True)
    last=None
    for j,(c,g,ss,ts,emb) in enumerate(itertools.product(range(5),range(5),range(42,45),range(42,45),bank)):
        if j%count!=slot:
            continue
        name=f"{emb}_s{ss}t{ts}g{g}c{c}"
        f=out/(name+".npz")
        report=out/(name+".json")
        if report.exists():
            prev=json.loads(report.read_text())
            assert prev["meta"]==meta and prev["digest"]==sha(f)
            continue
        if c!=last:
            a,af,b,bf=stage(c,"inner",cf)
            d,df,e,ef=stage(c,"refit",cf)
            last=c
        fold=folds[ss-42]
        test=np.flatnonzero(fold==g)
        val=np.flatnonzero(fold==(g+1)%5)
        inner=np.flatnonzero((fold!=g)&(fold!=(g+1)%5))
        train=np.flatnonzero(fold!=g)
        assert not set(comp[train])&set(comp[test])
        assert not set(comp[inner])&set(comp[val])
        valid=bf,gpu(val),extract(y,val,b)
        tr=extract(y,inner,a)
        traces=[]
        candidates={"res":[],"mean":[]}
        for ix in range(len(grid)):
            seed=old.derive_seed(ts,"cross-inner",ss,g,c,ix)
            net,rec,history=fit(bank[emb],af,gpu(inner),tr,ix,seed,30,valid)
            del net
            for k in candidates:
                candidates[k].append(rec[k])
            traces.append(dict(seed=seed,history=history))
        best={k:min(v) for k,v in candidates.items()}
        targets=extract(y,train,d)
        pred={}
        for k,(_,ix,ep) in best.items():
            seed=old.derive_seed(ts,"cross-refit",ss,g,c,ix)
            net,_,_=fit(bank[emb],df,gpu(train),targets,ix,seed,ep)
            net.eval()
            with torch.inference_mode():
                _,p=net(*ef,gene_subset=gpu(test))
                pred[k]=p.T.contiguous().cpu().numpy()
                assert np.isfinite(pred[k]).all()
            del net
        np.savez(f,gene=test,cell=e,**pred)
        tmp=report.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(name=name,meta=meta,traces=traces,best=best,digest=sha(f)),allow_nan=False))
        tmp.replace(report)
        print(name,best,flush=True)

if __name__=="__main__":
    run(int(sys.argv[1]),int(sys.argv[2]))
