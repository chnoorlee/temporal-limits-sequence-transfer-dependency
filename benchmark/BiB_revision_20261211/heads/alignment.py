"""Evaluate a training-only identity neighbour under fixed thresholds."""
from pathlib import Path
import csv
import gzip
import hashlib
import json
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HITS=ROOT/"DepPLM-paper/results/family_holdout_v1/homology_hits.tsv.gz"
TABLE1=ROOT/"BiB_revision_20261206/Evidence/supplemental_baselines/run_02/predictions.npz"
S21=ROOT/"BiB_revision_20261209/Neural/run/oof_predictions.npz"
def inputs():
    with np.load(S21) as a, np.load(TABLE1) as b:
        keep=np.isin(b["gene"],a["gene"])
        gene,comp,y=a["gene"],a["component"],a["target"]
        fold=b["fold"][:,:,keep]
        for key in ["gene","component","target"]:
            np.testing.assert_array_equal(a[key],b[key][keep])
        np.testing.assert_array_equal(fold[0],a["fold"])
        np.testing.assert_array_equal(b["scheme"],["component","random"])
    ref=np.empty(fold.shape)
    for idx in np.ndindex(fold.shape[:2]):
        for f in range(5):
            test=fold[idx]==f
            ref[idx][test]=y[~test].mean()
    return gene,comp,y,fold,ref

def main():
    gene,comp,y,fold,ref=inputs()
    with HITS.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()=="60b6a81866513ab7ccfbd73b29841eec478b19532e48dd419e0b8a9346694b8e"
    rows={g:i for i,g in enumerate(gene)}
    neighbors=[[] for _ in gene]
    with gzip.open(HITS,"rt") as fh:
        for edge in csv.DictReader(fh,delimiter="\t"):
            a,b=edge["gene_a"],edge["gene_b"]
            identity=float(edge["pident_percent"])
            if a==b or a not in rows or b not in rows or identity<20: continue
            if min(float(edge["coverage_a"]),float(edge["coverage_b"]))<.8: continue
            tie=(-identity,-float(edge["bits"]),-int(edge["alignment_length"]))
            neighbors[rows[a]].append((*tie,b,rows[b]))
            neighbors[rows[b]].append((*tie,a,rows[a]))
    pred=np.broadcast_to(ref[:,:,:,None],(*ref.shape,2)).copy()
    donor=np.full(pred.shape,-1,dtype=np.int32)
    for g,hits in enumerate(neighbors):
        for nid,*_,j in sorted(hits):
            crossing=(fold[:,:,g]!=fold[:,:,j])
            for m,minid in enumerate((20,30)):
                if -nid < minid: continue
                usable=crossing & (donor[:,:,g,m]<0)
                donor[:,:,g,m][usable]=j
                pred[:,:,g,m][usable]=y[j]
    assert (donor[0,:,:,1]==-1).all()
    np.savez_compressed(HERE/"identity_oof.npz", gene=gene,component=comp,target=y,fold=fold,
                       reference=ref,method=["identity_20","identity_30"],prediction=pred,donor=donor,
                       scheme=["component","random"],split=[42,43,44])
    print("Eligible-neighbour fraction by split:",(donor>=0).mean(axis=2).tolist())
if __name__=="__main__": main()
