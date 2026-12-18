"""Paired whole-component bootstrap on compact residual sufficient statistics."""
import csv
from pathlib import Path
import numpy as np

NAMES=["prot_joint_mean","prot_joint_res","prot_pure_res","esm_joint_mean","esm_joint_res","esm_pure_res","cell_shift"]
OUT=Path("results")
SEED=20261215
N_BOOT=5000

def write_csv(file,rows):
    with (OUT/file).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def interval_report():
    with np.load(OUT/"sufficient.npz",allow_pickle=False) as z:
        assert z["model"].tolist()==NAMES and np.isfinite(z["sse"]).all()
        comp,index=np.unique(z["component"],return_inverse=True)
        sse,r,rho=z["sse"],z["pearson"],z["spearman"]
        assert len(set(z["gene"]))==17765 and z["n"].sum()==19455759
        raw=np.column_stack([z["sst"],sse.T,np.nan_to_num(r.T),np.isfinite(r.T),
                             np.nan_to_num(rho.T),np.isfinite(rho.T)])
    sums=np.column_stack([np.bincount(index,weights=col) for col in raw.T])
    def metrics(a):
        e,p,n,sp,sn=np.split(a[:,1:],5,axis=1)
        return np.stack([1-e/a[:,:1],p/n,sp/sn],axis=-1)
    point=metrics(sums.sum(axis=0,keepdims=True))[0]
    samples=[]
    rng=np.random.default_rng(SEED)
    for start in range(0,N_BOOT,32):
        ix=rng.integers(len(comp),size=(min(N_BOOT-start,32),len(comp)))
        samples.append(metrics(sums[ix].sum(axis=1)))
    boot=np.concatenate(samples)
    assert np.isfinite(boot).all() and boot.shape==(N_BOOT,len(NAMES),3)
    def summarize(values,draws):
        row={}
        for i,col in enumerate(["r2","pearson","spearman"]):
            lo,hi=np.percentile(draws[:,i],[2.5,97.5])
            row.update({col:values[i],col+"_lo":lo,col+"_hi":hi})
        return row
    rows=[]
    for i,name in enumerate(NAMES):
        item=summarize(point[i],boot[:,i])
        rows.append(dict(model=name,components=len(comp),genes=len(index),n_pearson=np.isfinite(r[i]).sum(),
                         n_spearman=np.isfinite(rho[i]).sum(),**item,
                         criterion_met=bool(item["r2"]>0 and item["r2_lo"]>0 and item["pearson"]>=0.05)))
    write_csv("consensus.csv",rows)
    contrasts=[]
    for i,j in [(1,0),(2,1),(4,3),(5,4),(0,3),(1,4),(2,5)]:
        contrasts.append(dict(first=NAMES[i],second=NAMES[j],
             **summarize(point[i]-point[j],boot[:,i]-boot[:,j])))
    write_csv("contrasts.csv",contrasts)
    controls=[]
    for i,name in enumerate(NAMES[:-1]):
        delta=boot[:,i,0]-boot[:,-1,0]
        diff=point[i,0]-point[-1,0]
        lo,hi=np.percentile(delta,[2.5,97.5])
        low,high=np.percentile(delta/(1-boot[:,-1,0]),[2.5,97.5])
        controls.append(dict(model=name,delta_r2=diff,lo=lo,hi=hi,
                             r2_vs_shift=diff/(1-point[-1,0]),lo_vs_shift=low,hi_vs_shift=high))
    write_csv("cell_shift_contrasts.csv",controls)
    print("Validated",len(comp),"components,",N_BOOT,"paired bootstrap replicates",flush=True)

if __name__=="__main__":
    interval_report()
