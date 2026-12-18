"""Cell-specific slope/intercept for a single cross-fitted predicted mean."""
from pathlib import Path
import sys
import numpy as np
from replay import OUT, NAMES, N_BOOT, SEED, write_csv
from aggregate import score
def fit():
    sys.path.insert(0,str(Path("../rank").resolve()))
    from calibrate import inner_predictions
    from inputs import MLP, read_oof, SEEDS
    d=read_oof()
    with np.load("inputs/roster.npz") as z:
        for k in ("gene","component","fold"):
            np.testing.assert_array_equal(d[k],z[k])
    y=np.load("inputs/y.npy")
    np.testing.assert_allclose(d["target"],np.nanmean(y,axis=1),rtol=0,atol=1.e-9)
    r=y-np.nanmean(y,axis=1,keepdims=True)
    pred=np.zeros_like(r)
    for si,(seed,fold) in enumerate(zip(SEEDS,d["fold"],strict=True)):
        cube=inner_predictions(Path("../rank/inner"),seed,fold)
        for test in range(5):
            tr=fold!=test
            x=cube[test,tr,0]
            z=r[tr]
            mask=np.isfinite(z)
            ok=mask.astype(float)
            n=ok.sum(axis=0)
            xm=x@ok/n
            ym=np.nanmean(z,axis=0)
            b=(x@np.nan_to_num(z)-n*xm*ym)/((x*x)@ok-n*xm*xm)
            a=ym-b*xm
            for c in (0,200,800,1102):
                valid=mask[:,c]
                design=np.column_stack((np.ones(valid.sum()),x[valid]))
                coefs=np.linalg.lstsq(design,z[valid,c],rcond=None)[0]
                np.testing.assert_allclose(coefs,[a[c],b[c]],rtol=0,atol=1.e-10)
            outer=d[MLP][si].mean(axis=0)[~tr]
            candidate=a+outer[:,None]*b
            pred[~tr]+=candidate-candidate.mean(axis=1,keepdims=True)
    pred/=len(SEEDS)
    se,p,_=score(pred,r)
    np.savez_compressed(OUT/"affine.npz",gene=d["gene"],sse=se,pearson=p)
    print("OOF affine fit complete",flush=True)

def report():
    with np.load(OUT/"sufficient.npz") as z,np.load(OUT/"affine.npz") as w:
        np.testing.assert_array_equal(w["gene"],z["gene"])
        _,idx=np.unique(z["component"],return_inverse=True)
        assert z["model"].tolist()==NAMES and z["sse"].shape==(len(NAMES),len(idx))
        raw=np.column_stack((z["sst"],w["sse"],w["pearson"],z["sse"].T,np.ones(len(idx))))
    assert np.isfinite(raw).all()
    arr=np.column_stack([np.bincount(idx,weights=v) for v in raw.T])
    rng=np.random.default_rng(SEED)
    segments=[arr.sum(axis=0,keepdims=True)]
    for start in range(0,N_BOOT,32):
        ix=rng.integers(len(arr),size=(min(32,N_BOOT-start),len(arr)))
        segments.append(arr[ix].sum(axis=1))
    sums=np.vstack(segments)
    scores=1-sums[:,1]/sums[:,0]
    metrics={"affine_r2":scores,"affine_pearson":sums[:,2]/sums[:,-1]}
    for j,name in enumerate(NAMES):
        metrics[name+"_minus_affine"]=(sums[:,1]-sums[:,j+3])/sums[:,0]
    rows=[]
    for name,values in metrics.items():
        lo,hi=np.percentile(values[1:],[2.5,97.5])
        rows.append(dict(metric=name,estimate=values[0],low=lo,high=hi))
    write_csv("affine.csv",rows)

if __name__=="__main__":
    if "--replay" not in sys.argv:
        fit()
    report()
