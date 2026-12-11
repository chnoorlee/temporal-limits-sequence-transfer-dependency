"""Independently verify the completed splits, selections, consensus scores and neighbour arithmetic."""
import csv
import json
from pathlib import Path
import numpy as np
from simple_bounded import bounded_knn, MATCH, EVIDENCE
from alignment import inputs
HERE=Path(__file__).resolve().parent
gene,comp,y,fold,ref=inputs()
for label in ["simple","neural","identity"]:
    with np.load(HERE/f"{label}_oof.npz") as a:
        np.testing.assert_array_equal(gene,a["gene"])
        np.testing.assert_array_equal(comp,a["component"])
        np.testing.assert_array_equal(fold,a["fold"])
        np.testing.assert_allclose(ref,a["reference"],atol=1e-13,rtol=0)
        data=a["prediction"]
        rows=list(csv.DictReader((HERE/f"{label}_scores.csv").open()))
        for j,row in enumerate(rows):
            assert a["method"][j]==row["method"]
            for d,design in enumerate(("component","random")):
                pooled=np.sum(data[d,:,:,j],axis=0)/3
                assert np.isfinite(pooled).all()
                e=pooled-y
                e_base=np.mean(ref[d],axis=0)-y
                r2=1.-np.dot(e,e)/np.dot(e_base,e_base)
                np.testing.assert_allclose(r2,float(row[design+"_r2"]),atol=1e-13,rtol=0)
                if np.std(pooled)>0:
                    np.testing.assert_allclose(np.corrcoef(pooled,y)[0,1],float(row[design+"_pearson"]),atol=1e-12,rtol=0)
for i in range(3):
    for f in range(5):
        train=fold[0,i]!=f
        assert not set(comp[train]).intersection(comp[~train])
local=json.loads((HERE/"simple_ridge_selection.json").read_text())
prior=json.loads((EVIDENCE/"prott5/run_01/run.json").read_text())["jobs"]
assert [(j["split"],j["fold"],j["selected"]["config"]) for j in local if j["scheme"]=="component"]==[(j["seed"],j["test_fold"],j["heads"]["prott5_ridge"]["selected"]["config"]) for j in prior]
with np.load(MATCH) as data:
    x=data["matrix"][np.random.default_rng(71).choice(len(gene),240,replace=False)].astype(np.float64)
x/=np.linalg.norm(x,axis=1,keepdims=True)
train=np.arange(240)<180
query=~train
params=[(5,0.03),(20,0.1),(50,0.3)]
output=bounded_knn(x,y[:240],train,query,params)
similarity=x[query]@x[train].T
for k,t in params:
    nearest=np.argsort(-similarity,axis=1,kind="stable")[:,:k]
    weight=np.exp(np.take_along_axis(similarity,nearest,axis=1)/t)
    expected=(weight*y[:180][nearest]).sum(axis=1)/weight.sum(axis=1)
    np.testing.assert_allclose(expected,output[(k,t)],atol=1e-13,rtol=0)
print("Verified complete predictions, five models, six split rosters, fifteen selected alphas and cosine arithmetic.")
