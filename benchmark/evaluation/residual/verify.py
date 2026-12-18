"""Independent validation on the analysis host of the selected folds, consensus and reported statistics."""
from pathlib import Path
import json
import csv
import numpy as np
import scipy
from scipy.stats import spearmanr
from replay import NAMES, OUT

def verify():
    with np.load("inputs/roster.npz") as z:
        folds=z["fold"]
    y=np.load("inputs/y.npy")
    resid=y-np.nanmean(y,axis=1)[:,None]
    den=np.nansum(resid**2)
    idx=np.r_[np.arange(15),np.linspace(16,len(y)-1,24,dtype=int),np.argsort(np.isfinite(y).sum(1))[:10]]
    checked={}
    with open(OUT/"consensus.csv") as handle:
        rows=list(csv.DictReader(handle))
    with np.load(OUT/"sufficient.npz") as z:
        for i,name in enumerate(NAMES):
            estimates=np.zeros((len(idx),y.shape[1]))
            for j,fold in enumerate(folds):
                for f in range(5):
                    batch=fold[idx]==f
                    if name=="cell_shift":
                        b=np.nanmean(resid[fold!=f],axis=0)
                        estimates[batch]+=(b-np.mean(b))/3
                    else:
                        folder,key=name.rsplit("_",1)
                        for t in [42,43,44]:
                            with np.load(Path("jobs")/folder/f"s{j+42}t{t}f{f}.npz") as shard:
                                loc=np.searchsorted(shard["test"],idx[batch])
                                np.testing.assert_array_equal(shard["test"][loc],idx[batch])
                                estimates[batch]+=shard[key][loc].astype(float)/9
            if name!="cell_shift":
                full=np.load(Path("jobs")/folder/f"consensus_{key}.npy")
                np.testing.assert_allclose(estimates,full[idx],rtol=0,atol=1e-12)
                value=1-np.nansum((full-resid)**2)/den
                assert name==rows[i]["model"]
                np.testing.assert_allclose(value,float(rows[i]["r2"]),rtol=0,atol=1e-12)
            for pred,k in zip(estimates,idx,strict=True):
                keep=np.isfinite(resid[k])
                a,b=pred[keep],resid[k,keep]
                np.testing.assert_allclose(np.sum((a-b)**2),z["sse"][i,k],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(np.corrcoef(a,b)[0,1],z["pearson"][i,k],atol=1.e-11,rtol=0)
                # Exact ties depend on float summation order, use the saved consensus for ranks.
                val=a if name=="cell_shift" else full[k,keep]
                np.testing.assert_allclose(spearmanr(val,b).statistic,z["spearman"][i,k],atol=1.e-11,rtol=0)
            checked[name]=len(set(idx))
    info=dict(verified_genes=checked,full_score_checks=6,files=len(list(Path("jobs").glob("*/*.json"))),
              observations=int(np.isfinite(y).sum()),numpy=np.__version__,scipy=scipy.__version__)
    print(info,flush=True)
    (OUT/"verification.json").write_text(json.dumps(info,indent=2))

if __name__=="__main__":
    verify()
