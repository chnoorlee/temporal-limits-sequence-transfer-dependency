"""Replay and check the five split contrasts using three public NPZ archives and NumPy.

Run: python replay_split_results.py [directory-of-archives]
Requires simple_oof.npz, neural_oof.npz, identity_oof.npz and the combined results
CSV. No source sequences, original embeddings, training data, or GPU are required.
"""
import argparse
import csv
import sys
from pathlib import Path
import numpy as np

DRAWS=5_000
SEED=260206
SCHEMES=("component","random")
FIELDS=("method","component_n","component_r2","component_mse","component_pearson",
        "random_n","random_r2","random_mse","random_pearson","delta_r2","delta_low",
        "delta_high","component_covered","random_covered")

def load_public(path):
    cohort=None
    predictions=[]
    methods=[]
    coverage=[]
    for kind in ("simple","neural","identity"):
        with np.load(path/f"{kind}_oof.npz",allow_pickle=False) as record:
            roster={key:record[key] for key in ("gene","component","target","fold","reference","split","scheme")}
            if cohort is None:
                cohort=roster
            else:
                for field in cohort:
                    np.testing.assert_array_equal(roster[field],cohort[field])
            np.testing.assert_array_equal(roster["scheme"],SCHEMES)
            np.testing.assert_array_equal(roster["split"],[42,43,44])
            cube=record["prediction"]
            names=record["method"].tolist()
            assert cube.shape==(2,3,len(roster["gene"]),len(names)) and np.isfinite(cube).all()
            if kind=="neural":
                np.testing.assert_array_equal(record["training_seed"],[42,43,44])
                np.testing.assert_array_equal(record["cube"].mean(axis=2),cube[:,:,:,0])
            if kind=="identity":
                coverage+=list((record["donor"]>=0).mean(axis=(1,2)).T)
            else:
                coverage+=[None]*len(names)
            predictions.append(cube.mean(axis=1))
            methods.extend(names)
    for s in range(2):
        for i in range(3):
            fold=cohort["fold"][s,i]
            assert set(fold)==set(range(5))
            for f in range(5):
                te=fold==f
                if s==0:
                    assert not set(cohort["component"][te])&set(cohort["component"][~te])
                observed_reference=cohort["reference"][s,i,te]
                np.testing.assert_allclose(observed_reference,cohort["target"][~te].mean(),rtol=0,atol=1e-13)
    assert len(methods)==len(set(methods))==5
    return cohort,np.concatenate(predictions,axis=-1),methods,coverage

def contrast_intervals(square,ref_square,component):
    _,index=np.unique(component,return_inverse=True)
    count=index.max()+1
    blocks=np.stack([np.bincount(index,weights=x) for scheme in range(2)
        for x in [*square[scheme].T,ref_square[scheme]]],axis=1).reshape(count,2,-1)
    rng=np.random.default_rng(SEED)
    deltas=np.empty((DRAWS,square.shape[-1]))
    for start in range(0,DRAWS,16):
        stop=min(start+16,DRAWS)
        sums=blocks[rng.integers(count,size=(stop-start,count))].sum(axis=1)
        scores=1-sums[:,:,:-1]/sums[:,:,[-1]]
        deltas[start:stop]=scores[:,1]-scores[:,0]
    return np.quantile(deltas,[.025,.975],axis=0)

def replay(directory):
    cohort,pred,methods,coverage=load_public(directory)
    y=cohort["target"]
    losses=(pred-y[None,:,None])**2
    reference_losses=(cohort["reference"].mean(axis=1)-y)**2
    intervals=contrast_intervals(losses,reference_losses,cohort["component"])
    expected={row["method"]:row for row in csv.DictReader(
        (directory/"simple_neural_identity_scores.csv").open(encoding="utf8"))}
    assert set(methods)==set(expected)
    rows=[]
    for m,method in enumerate(methods):
        row={"method":method}
        for s,scheme in enumerate(SCHEMES):
            mse=losses[s,:,m].mean()
            row[scheme+"_n"]=len(y)
            row[scheme+"_r2"]=1-mse/reference_losses[s].mean()
            row[scheme+"_mse"]=mse
            row[scheme+"_pearson"]=np.corrcoef(pred[s,:,m],y)[0,1]
            if coverage[m] is not None: row[scheme+"_covered"]=coverage[m][s]
        row["delta_r2"]=row["random_r2"]-row["component_r2"]
        row["delta_low"],row["delta_high"]=intervals[:,m]
        for field,value in row.items():
            if field!="method":
                np.testing.assert_allclose(float(expected[method][field]),value,rtol=0,atol=1e-12)
        rows.append(row)
    writer=csv.DictWriter(sys.stdout,fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path,nargs="?",default=Path(__file__).resolve().parent)
    replay(parser.parse_args().directory)
