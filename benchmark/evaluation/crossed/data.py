"""Freeze source checksums, donor assignments and cell transforms. Run on the analysis host."""
import csv
import json
import os
import sys
from pathlib import Path
import numpy as np

previous = Path(os.environ["PREV"])
sys.path.insert(0,str(previous))
from prepare import old,root,sha
import corrected_protocol as cp

src = previous/"inputs"
case = Path.cwd().name
assert case in ("pure","seen","B","C")
work = Path("features")
def indices(cf,c,inner):
    val=cf==(c+1)%5
    test=cf==c
    train=~(test|val) if inner else ~test
    if case=="seen":
        orig=train.sum()
        eligible=np.flatnonzero(~(test|val))
        omit=np.random.default_rng(20261300+c).choice(eligible,test.sum(),replace=False)
        train[omit]=False
        train[test]=True
        assert train.sum()==orig and train[test].all()
    else:
        assert not train[test].any()
    if inner:
        assert not train[val].any()
    return train
def check(path, digest):
    if sha(path)!=digest:
        raise RuntimeError(f"digest mismatch: {path}")

def main():
    check("PLAN.md",Path("plan.sha256").read_text().split()[0])
    check(previous/"provenance.json","338e31b49c147acfa7c02b0f67fc20337bf528e3c5cfe1e287f03b438c05feda")
    check(previous/"prepare.py","d34527d54076ffc3f31d2a107b6429dc3b2c7aa97a946b970b485d5cab7f5b32")
    manifest=json.loads((previous/"provenance.json").read_text())
    for name,h in manifest["source"].items():
        check(root/name,h)
    for name in ["roster.npz","y.npy","prot.npy","esm.npy"]:
        check(src/name,manifest["processed"][name])
    with np.load(src/"roster.npz") as z:
        cells=z['cell'].astype(str)
        genes,comp,folds=z["gene"],z["component"],z["fold"]
    assert len(cells)==len(set(cells))==1103 and len(set(genes))==len(genes)==17765
    assert len(set(comp))==11574 and folds.shape==(3,len(genes))
    for f in folds:
        assert len(set(zip(comp,f)))==len(set(comp)) and set(f)==set(range(5))
    want=set(cells)
    with (root/"data/depmap/Model.csv").open() as fh:
        records=[r for r in csv.DictReader(fh) if r["ModelID"] in want]
    donors={r["ModelID"]:r["PatientID"].strip() for r in records}
    assert set(donors)==want and len(records)==len(want)
    assert not {d.lower() for d in donors.values()} & {"","nan","na","none","unknown","null"}
    patients=np.array([donors[x] for x in cells])
    ordered=np.random.default_rng({"B":20261217,"C":20261218}.get(case,20261216)).permutation(sorted(set(patients)))
    assign={d:i%5 for i,d in enumerate(ordered)}
    cf=np.array([assign[d] for d in patients])
    assert len(ordered)==1061 and len(set(zip(patients,cf)))==len(ordered)
    work.mkdir(exist_ok=True)
    np.save(work/"cf.npy",cf)
    with Path("folds.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["cell_index","group_index","fold"])
        ix={d:i for i,d in enumerate(ordered)}
        writer.writerows((i,ix[d],cf[i]) for i,d in enumerate(patients))
    base=old.load_base_data(pilot=False,seed=42,pilot_cells=0,pilot_genes=0)
    np.testing.assert_array_equal(cells,base.cell_ids)
    geneidx={g:i for i,g in enumerate(base.genes)}
    np.testing.assert_array_equal(base.gene_effect[[geneidx[g] for g in genes]],np.load(src/"y.npy"))
    report=[]
    for c in range(5):
        test=cf==c
        val=cf==(c+1)%5
        for stage,train in [("inner",~(test|val)),("refit",~test)]:
            train=indices(cf,c,stage=="inner")
            ids=np.flatnonzero(train)
            overlap=len(set(patients[test]) & set(patients[train]))
            assert overlap==(len(set(patients[test])) if case=="seen" else 0)
            assert not set(patients[val]) & set(patients[test])
            if stage=="inner":
                assert not set(patients[val]) & set(patients[train])
            pc=cp.fit_expression_pca(base.expression_raw,ids,n_components=128,seed=42)
            mut=cp.fit_mutation_features(base.mutations_by_cell,base.genes,ids,top_n=5000)
            lin=cp.fit_lineage_one_hot(base.lineages,ids)
            arrays=[np.asarray(a,dtype='f4') for a in (mut.matrix,pc.transform(base.expression_raw),lin.transform(base.lineages))]
            assert all(np.isfinite(x).all() and len(x)==1103 for x in arrays)
            np.savez(work/f"{stage}{c}.npz",ids=ids,mut=arrays[0],expr=arrays[1],lin=arrays[2])
            rec=dict(stage=stage,fold=c,fit=len(ids),test=int(test.sum()),donors=len(set(patients[test])),
                     fit_donors=len(set(patients[train])),test_overlap=overlap,dimensions=[a.shape[1] for a in arrays],
                     unseen_lineage=int((arrays[2][test].sum(1)==0).sum()))
            report.append(rec)
            print(rec,flush=True)
    paths=[*sorted(work.glob('*.np*')),Path('folds.csv'),Path('data.py'),Path('PLAN.md')]
    Path("inputs.json").write_text(json.dumps(dict(files={str(p):sha(p) for p in paths},checks=report,
            original_provenance=sha(previous/"provenance.json"),original_inputs=manifest["processed"],
            source=manifest["source"]),indent=2))
if __name__=="__main__":
    main()
