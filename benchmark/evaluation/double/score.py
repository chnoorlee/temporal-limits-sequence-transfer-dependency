"""Check every prediction, refit choice, paired mask and old consensus before scoring."""
import csv
import json
from pathlib import Path
import numpy as np
from replay import write,OUT,replay
from data import check,src,work,previous,sha

def audit(rec):
    assert len(rec["traces"])==4 and set(rec["best"])=={"mean","res"}
    for k in rec['best']:
        choices=[]
        for ix,tr in enumerate(rec["traces"]):
            visited=[]
            for ep,row in enumerate(tr["history"],1):
                visited.append((row[k],ix,ep))
                if ep-min(visited)[2]>=5:
                    break
            assert len(visited)==30 or len(visited)-min(visited)[2]>=5
            choices.append(min(visited))
        assert list(min(choices))==rec['best'][k]

def center(x,ok):
    arr=np.where(ok,x,0.)
    n=ok.sum(1,keepdims=True)
    assert (n>0).all()
    return np.where(ok,arr-arr.sum(1,keepdims=True)/n,0.)

def terms(p,y):
    ss=lambda a:np.einsum("ij,ij->i",a,a)
    return np.stack([ss(y),ss(p-y),ss(p),np.einsum('ij,ij->i',p,y)])

def metric(stats):
    sst,sse,p2,xy=stats
    scale=np.sqrt(sst*p2)
    r=np.divide(xy,scale,out=np.full_like(scale,np.nan),where=scale>0)
    return dict(r2=1-sse.sum()/sst.sum(),r=np.nanmean(r),n_r=int(np.isfinite(r).sum())),r

def blocks(p,y,cf):
    stats=[]
    for c in range(5):
        i=np.flatnonzero(cf==c)
        obs=y[:,i]
        ok=np.isfinite(obs)
        stats.append(terms(center(p[:,i],ok),center(obs,ok)))
    return np.array(stats)

def main():
    OUT.mkdir(exist_ok=True)
    for line in Path("frozen.sha256").read_text().splitlines():
        digest,name=line.split()
        check(name,digest)
    manifest=json.loads(Path("inputs.json").read_text())
    for f,h in manifest['files'].items():
        check(f,h)
    for f in ['roster.npz','y.npy']:
        check(src/f,manifest['original_inputs'][f])
    y=np.load(src/"y.npy")
    ok=np.isfinite(y)
    assert y.shape==(17765,1103) and ok.sum()==19455759
    with np.load(src/"roster.npz") as z:
        folds,comp=z["fold"],z["component"]
    cf=np.load(work/"cf.npy")
    rng=np.random.default_rng(16122026)
    order=np.empty(len(cf),dtype=int)
    for c in range(5):
        ids=np.flatnonzero(cf==c)
        order[ids]=rng.permutation(ids)
    assert len(set(order))==1103 and np.array_equal(cf[order],cf)
    old={r["model"]:r for r in csv.DictReader((previous/"results/consensus.csv").open())}
    records=[]
    grid=[]
    byfold=[]
    reference=[]
    sel=[]
    keys=["mean","res"]
    models={}
    checksum=sha("inputs.json")
    program=sha("cross.py")
    for emb in ["prot","esm"]:
        total={k:np.zeros_like(y) for k in keys}
        for ss,fold in enumerate(folds,42):
            for ts in range(42,45):
                pred={k:np.full_like(y,np.nan) for k in keys}
                seen=np.zeros(y.shape,dtype="u1")
                for c in range(5):
                    for g in range(5):
                        name=f"{emb}_s{ss}t{ts}g{g}c{c}"
                        f=Path('jobs')/(name+".npz")
                        rec=json.loads(f.with_suffix(".json").read_text())
                        assert rec["name"]==name and rec["meta"]["program"]==program and rec["meta"]["data"]==checksum
                        check(f,rec["digest"])
                        audit(rec)
                        with np.load(f) as z:
                            a,b=z["gene"],z["cell"]
                            np.testing.assert_array_equal(a,np.flatnonzero(fold==g))
                            np.testing.assert_array_equal(b,np.flatnonzero(cf==c))
                            assert not set(comp[a]) & set(comp[fold!=g])
                            loc=np.ix_(a,b)
                            seen[loc]+=1
                            for k in keys:
                                pred[k][loc]=z[k]
                                mse,ix,ep=rec["best"][k]
                                sel.append(dict(name=name,selector=k,index=ix,epoch=ep,val_mse=mse))
                        records.append(dict(name=name,digest=rec["digest"]))
                assert (seen==1).all()
                for k in keys:
                    assert np.isfinite(pred[k]).all()
                    total[k]+=pred[k]
                    scores,_=metric(blocks(pred[k],y,cf).sum(0))
                    grid.append(dict(model=emb+"_"+k,split=ss,training=ts,**scores))
                print("checked",emb,ss,ts,flush=True)
        for k in keys:
            total[k]/=9
            models[emb+"_"+k]=total[k]
            before=np.load(previous/"jobs"/(emb+"_joint")/("consensus_"+k+".npy"))
            assert before.shape==y.shape and np.isfinite(before).all()
            base=old[emb+"_joint_"+k]
            prior=metric(terms(np.where(ok,before,0.),center(y,ok)))[0]['r2']
            assert abs(prior-float(base['r2']))<1.e-10
            models[emb+"_seen_"+k]=before
        models[emb+"_shuffled"]=total["res"][:,order]
    assert len(records)==450 and len(set(x["name"] for x in records))==450
    print("All jobs verified",flush=True)
    errors=[]
    corrs=[]
    ref=center(y,ok)
    sst=None
    for name,p in models.items():
        stats=blocks(p,y,cf)
        for c,terms_c in enumerate(stats):
            byfold.append(dict(model=name,fold=c,pairs=ok[:,cf==c].sum(),**metric(terms_c)[0]))
        all_stats=stats.sum(0)
        if sst is not None:
            np.testing.assert_array_equal(all_stats[0],sst)
        sst=all_stats[0]
        errors.append(all_stats[1])
        corrs.append(metric(all_stats)[1])
        # Global observed gene reference, no adjustment to the raw crossed predictions.
        err=terms(np.where(ok,p,0.),ref)
        reference.append(dict(model=name,r2=1-err[1].sum()/err[0].sum()))
    for name,data in [("files",records),("grid",grid),("folds",byfold),("uncentered",reference),("selection",sel)]:
        write(name+".csv",data)
    np.savez_compressed(OUT/"summary.npz",component=comp,n=ok.sum(1),names=list(models),
                        sst=sst,sse=np.array(errors).T,r=np.array(corrs).T)
    replay()
    print("Complete",flush=True)

if __name__=="__main__":
    main()
