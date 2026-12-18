"""Independently check the two 24Q4 inputs and recompute shift by subtraction."""
import os
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
p=Path(os.environ["BENCHMARK"])/"BiB_revision_20261209/Neural/run/oof_predictions.npz"
with p.open("rb") as f:
    sha=hashlib.file_digest(f,"sha256").hexdigest()
assert sha=="82b3829ef3ddffd3d06c4cd76cd6bb240659468f2428c7216e0b4e5267140556"
y=np.load("inputs/y.npy")
m=np.nanmean(y,axis=1)
with np.load(p) as o,np.load("inputs/roster.npz") as z:
    for k in ("gene","component","fold"):
        np.testing.assert_array_equal(o[k],z[k])
    error=float(np.max(np.abs(o["target"]-m)))
    print("Maximum gene mean difference",error)
    assert error<1e-9
    folds=z["fold"]
a=y-m[:,None]
sums=np.nansum(a,axis=0)
n=np.isfinite(a).sum(axis=0)
estimate=np.zeros_like(y)
for fold in folds:
    for j in range(5):
        held=a[fold==j]
        b=(sums-np.nansum(held,axis=0))/(n-np.isfinite(held).sum(axis=0))
        estimate[fold==j]+=b-b.mean()
estimate/=3
den=np.nansum(a*a)
base_sse=np.nansum((a-estimate)**2)
base_r2=1-base_sse/den
with open("results/consensus.csv") as f:
    baseline=next(row for row in csv.DictReader(f) if row["model"]=="cell_shift")
np.testing.assert_allclose(base_r2,float(baseline["r2"]),rtol=0,atol=1.e-12)
with open("results/cell_shift_contrasts.csv") as f:
    contrasts=list(csv.DictReader(f))
assert len(contrasts)==6
for row in contrasts:
    group,key=row["model"].rsplit("_",1)
    e=np.load(Path("jobs")/group/f"consensus_{key}.npy")
    sse=np.nansum((a-e)**2)
    for metric,target in [("delta_r2",(base_sse-sse)/den),("r2_vs_shift",1-sse/base_sse)]:
        np.testing.assert_allclose(target,float(row[metric]),atol=1e-12,rtol=0)
record=dict(oof=sha,genes=len(m),max_error_gene_mean=error,folds_identical=True,components_identical=True,
            finite_observations=int(n.sum()),cell_shift=base_r2,contrast_checks=len(contrasts))
print(record)
Path("results/crosscheck.json").write_text(json.dumps(record,indent=2))
