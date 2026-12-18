"""Freeze both input pipelines and the exact gene/cell roster. Run from this folder."""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch

root = Path(os.environ.get("DEPPROJ",Path.home() / "depplm_bib_20261203"))
sys.path.insert(0,str(root / "code"))
import run_family_inductive_experiment as old
from run_family_holdout_experiment import derive_seeded_family_assignments

def sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    d = Path("inputs")
    d.mkdir(exist_ok=True)
    m = root / "supplemental_prott5/matched"
    p = root / "data/processed"
    esm = "esm2_t33_650M_residue_chunked"
    manifest = root / "results/family_holdout_v1/identity_30/fold_manifest.tsv"
    files = [m / "matched_prott5.npz",m / "match_manifest.tsv",m / "match_audit.json",manifest]
    files += [p / f for f in ("gene_effect.npy","cell_lines.txt","genes.txt","lineages.txt","gene_seqs.fa","ppi_graph.npz",esm+".npy",esm+".names.txt")]
    files += sorted((root/"data/depmap").glob("*.csv"))
    files += [root / "code" / (name+".py") for name in ("run_corrected_experiments","corrected_protocol","family_inductive","models","run_family_holdout_experiment","run_family_inductive_experiment")]
    records = {str(f.relative_to(root)):sha(f) for f in files}
    audit = json.loads((m / "match_audit.json").read_text())
    for f,k in [(files[0],"matched_matrix"),(files[1],"match_manifest"),(p/"genes.txt","gene_roster"),(p/"gene_seqs.fa","fasta")]:
        assert records[str(f.relative_to(root))]==audit[k+"_sha256"]
    base=old.load_base_data(pilot=False,seed=42,pilot_cells=0,pilot_genes=0)
    assert base.gene_effect.shape==(17768,1103)
    with (m/"match_manifest.tsv").open() as f:
        rows = list(csv.DictReader(f,delimiter="\t"))
    np.testing.assert_array_equal(base.genes, [r["gene"] for r in rows])
    keep = np.array([r["status"]=="included" for r in rows])
    genes = np.array(base.genes)[keep]
    assert len(set(genes))==len(genes)==17765
    with np.load(m / "matched_prott5.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(genes,z["gene"])
        prot=z["matrix"]
    np.testing.assert_array_equal((p/(esm+".names.txt")).read_text().splitlines(),base.genes)
    for name,mat in [("prot",prot),("esm",np.load(p/(esm+".npy"))[keep])]:
        np.save(d/(name+".npy"),old._unit_embeddings(mat,name).astype("f4"))
    splits=[]
    comp=None
    for seed in [42,43,44]:
        assign = derive_seeded_family_assignments(manifest,base.genes,split_seed=seed)
        np.testing.assert_array_equal([a.gene for a in assign],base.genes)
        current=np.asarray([a.component_id for a in assign])[keep]
        if comp is not None:
            np.testing.assert_array_equal(comp,current)
        comp=current
        folds=np.asarray([a.fold for a in assign])[keep]
        assert set(folds)==set(range(5))
        assert len(set(zip(comp,folds)))==len(set(comp))
        splits.append(folds)
    y=base.gene_effect[keep].astype("f8")
    assert np.isfinite(y).any(axis=1).all()
    np.save(d/"y.npy", y)
    np.savez(d/"roster.npz",gene=genes,component=comp,fold=splits,cell=base.cell_ids)
    print("input",y.shape,np.isfinite(y).sum(),len(set(comp)),flush=True)
    for seed in [42,43,44]:
        fd=old.fit_family_preprocessing(base,seed=old.derive_seed(seed,"family-inductive-preprocessing"),n_expr_pc=128,top_mut=5000)
        feat=[np.asarray(a,dtype="f4") for a in (fd.mutation.matrix,fd.expression,fd.lineage)]
        assert all(np.isfinite(x).all() and len(x)==1103 for x in feat)
        print(seed,[x.shape for x in feat],flush=True)
        np.savez(d/f"features{seed}.npz",mut=feat[0],expr=feat[1],lin=feat[2])
    rec = dict(source=records,processed={f.name:sha(f) for f in sorted(d.iterdir())},plan=sha("PLAN.md"),
               prepare=sha("prepare.py"),torch=str(torch.__version__),numpy=np.__version__,python=sys.version)
    Path("provenance.json").write_text(json.dumps(rec,indent=2))
if __name__=="__main__":
    main()
