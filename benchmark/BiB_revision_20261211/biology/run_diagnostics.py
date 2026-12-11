"""Recompute status-stratified performance and matched error-tail GO enrichment."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom, pearsonr


MODELS = {'ProtT5 MLP': 'prott5_decomp_mean_only', 'ProtT5 Ridge': 'prott5_ridge'}
TAIL_SIZE = 500


def load_panels(repo):
    neural = repo / 'benchmark/BiB_revision_20261209/Neural'
    with np.load(neural / 'run/oof_predictions.npz') as f:
        panels = {'24Q4': pd.DataFrame(dict(gene=f['gene'], obs=f['target'], ref=f['reference'].mean(axis=0),
                                            **{label: f[key].mean(axis=tuple(range(f[key].ndim-1)))
                                               for label, key in MODELS.items()})).set_index('gene', verify_integrity=True)}
    with np.load(neural / 'Temporal/panel_predictions.npz') as f:
        for size in (258, 183):
            panels[f'26Q3-{size}'] = pd.DataFrame(dict(gene=f[f'gene_{size}'], obs=f[f'observed_mean_{size}'],
                                                         ref=f[f'reference_{size}'], **{label: f[f'{key}_{size}']
                                                         for label, key in MODELS.items()})).set_index('gene', verify_integrity=True)
    for panel in panels.values():
        assert np.isfinite(panel.to_numpy()).all()
    return panels


def read_status(path):
    entries = pd.read_csv(path).iloc[:, 0]
    ids = entries.str.extract(r'^(.+) \((\d+)\)$')
    assert ids.notna().all().all() and not ids[0].duplicated().any() and not ids[1].duplicated().any()
    return set(ids[0])


def status_analysis(panels, labels, out):
    scores, gains, counts = [], [], []
    for release, panel in panels.items():
        group_flag = panel.index.isin(labels)
        counts.append(dict(panel=release, list_total=len(labels), list_matched=int(group_flag.sum()),
                           list_unmatched=len(labels)-int(group_flag.sum()),
                           unmatched_symbols='|'.join(sorted(labels-set(panel.index)))))
        for model in MODELS:
            y, p = panel.obs.to_numpy(), panel[model].to_numpy()
            within_sst, within_sse, between_sst, mean_bias_sse = 0., 0., 0., 0.
            for label, mask in [('all', np.ones(len(y), dtype=bool)), ('common essential', group_flag),
                                ('unlisted', ~group_flag)]:
                a, b = y[mask], p[mask]
                observed_sst = np.square(a-a.mean()).sum()
                ref_sst = np.square(a-panel.ref.to_numpy()[mask]).sum()
                sse = np.square(a-b).sum()
                centered_sse = np.square((a-a.mean())-(b-b.mean())).sum()
                scores.append(dict(panel=release, predictor=model, status=label, n=len(a), observed_mean=a.mean(),
                                   predicted_mean=b.mean(), pearson_r=pearsonr(a,b).statistic,
                                   r2_group_centered=1-sse/observed_sst, r2_benchmark_ref=1-sse/ref_sst,
                                   r2_both_centered=1-centered_sse/observed_sst,
                                   mae=np.abs(a-b).mean(), mean_error=(b-a).mean()))
                if label != 'all':
                    within_sst += observed_sst
                    within_sse += centered_sse
                    between_sst += len(a)*(a.mean()-y.mean())**2
                    mean_bias_sse += len(a)*(a.mean()-b.mean())**2
            total_sst = np.square(y-y.mean()).sum()
            total_sse = np.square(y-p).sum()
            np.testing.assert_allclose([within_sst+between_sst,within_sse+mean_bias_sse], [total_sst,total_sse])
            gains.append(dict(panel=release,predictor=model,between_status_variance_fraction=between_sst/total_sst,
                              between_gain_over_total_sst=(between_sst-mean_bias_sse)/total_sst,
                              within_gain_over_total_sst=(within_sst-within_sse)/total_sst,
                              pooled_r2_centered=1-total_sse/total_sst,
                              within_status_both_centered_r2=1-within_sse/within_sst))
    pd.DataFrame(scores).to_csv(out/'status_scores.csv',index=False)
    pd.DataFrame(gains).to_csv(out/'status_decomposition.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'status_mapping.csv',index=False)


def load_go(target_dir):
    annotation = defaultdict(set)
    for parquet in sorted(target_dir.glob('*.parquet')):
        frame = pd.read_parquet(parquet, columns=['approvedSymbol','go'])
        for symbol, records in zip(frame.approvedSymbol, frame.go):
            if isinstance(symbol,str) and isinstance(records,(list, tuple, np.ndarray)):
                terms = {r['id'] for r in records if r.get('aspect')=='P'}
                if terms:
                    annotation[symbol].update(terms)
    assert annotation
    return annotation


def go_analysis(frame, annotation, model, names, legacy=False):
    annotated = set(frame.index) & set(annotation)
    by_term = defaultdict(set)
    for gene in annotated:
        for term in annotation[gene]:
            by_term[term].add(gene)
    terms = sorted(term for term in by_term if len(by_term[term])>=10)
    K = np.array([len(by_term[t]) for t in terms]); N = len(annotated)
    residuals = (frame[model]-frame.obs).sort_index()
    dfs, tails, membership = [], {}, []
    for direction in ['positive','negative']:
        tail = residuals.sort_values(ascending=direction=='negative',kind='stable').iloc[:TAIL_SIZE]
        tails[direction] = set(tail.index)
        selected = set(tail.index) & annotated; n = len(selected)
        a = np.array([len(selected & by_term[t]) for t in terms]); b=n-a; c=K-a; d=N-n-c
        with np.errstate(divide='ignore', invalid='ignore'):
            odds = (a*d)/(b*c)
        p = hypergeom.sf(a-1, N, K, n)
        use = a>0 if legacy else np.ones(len(a),dtype=bool)
        df = pd.DataFrame(dict(model=model,direction=direction,go_id=terms,go_name=[names.get(t,'') for t in terms],
                               selected_with_term=a,selected_total=n,background_with_term=K,background_total=N,
                               odds_ratio=odds,p_value=p)).loc[use].copy()
        df['q_value'] = false_discovery_control(df.p_value,method='bh')
        dfs.append(df.sort_values(['p_value','go_id']))
        for gene, err in tail.items():
            membership.append(dict(model=model, direction=direction,gene=gene,residual=err,
                                   annotated=gene in annotated, translation='GO:0006412' in annotation.get(gene,set()),
                                   cytoplasmic_translation='GO:0002181' in annotation.get(gene,set())))
    return pd.concat(dfs,ignore_index=True), tails, membership


def go_outputs(repo,target_dir,go_terms,panels,out):
    archive = json.loads((repo/'results/diagnostics/go/go_enrichment_named.json').read_text())
    names = pd.read_parquet(go_terms, columns=['id','label']).set_index('id',verify_integrity=True)['label'].to_dict()
    annotation = load_go(target_dir)
    with np.load(repo/'results/campaign/consensus-predictions.npz') as f:
        native=pd.DataFrame({'gene':f['gene_ids'],'8M three-base':f['family_distance_stack_gene_mean_prediction']}).set_index('gene',verify_integrity=True)
    with np.load(repo/'benchmark/BiB_revision_20261206/Evidence/supplemental_baselines/run_02/predictions.npz') as f:
        native['obs'] = pd.Series(f['target'],index=f['gene'])
    assert np.isfinite(native.to_numpy()).all()
    historical, _, _ = go_analysis(native,annotation,'8M three-base',names,legacy=True)
    historic_rows=0
    for key, direction in [('overpredicted','positive'),('underpredicted','negative')]:
        table=historical.loc[historical.direction==direction].set_index('go_id')
        for r in archive['terms'][key]:
            for metric in ['selected_with_term','selected_total','background_with_term','background_total','odds_ratio','p_value','q_value']:
                val=r[metric]
                if val is None:
                    assert not np.isfinite(table.loc[r['go_id'],metric]);continue
                np.testing.assert_allclose(table.loc[r['go_id'], metric],val,rtol=1e-10,atol=0)
            historic_rows+=1
    matched = panels['24Q4'].join(native.rename(columns={'obs':'historic_obs'}), how='inner',validate='one_to_one')
    np.testing.assert_allclose(matched.obs,matched.historic_obs,atol=1e-10,rtol=0)
    tables, tails, members = {}, {}, []
    for model in ['8M three-base','ProtT5 MLP']:
        tables[model],tails[model],m = go_analysis(matched,annotation,model,names)
        members.extend(m)
    allterms = pd.concat(tables.values(),ignore_index=True)
    allterms.to_csv(out/'go_full.csv',index=False)
    selected = allterms.groupby(['model','direction'],sort=False).head(3)[['direction','go_id']].drop_duplicates()
    selected.merge(allterms,on=['direction','go_id'],validate='one_to_many').to_csv(out/'go_figure.csv',index=False)
    allterms.loc[allterms.go_id.isin(['GO:0006412','GO:0002181','GO:0000398','GO:0006334'])].to_csv(out/'go_terms_of_interest.csv',index=False)
    pd.DataFrame(members).to_csv(out/'go_tail_membership.csv',index=False)
    overlap=[]
    for direction in ['positive','negative']:
        a=tails['8M three-base'][direction]; b=tails['ProtT5 MLP'][direction]
        overlap.append(dict(direction=direction,shared=len(a&b),union=len(a|b),jaccard=len(a&b)/len(a|b)))
    pd.DataFrame(overlap).to_csv(out/'go_tail_overlap.csv',index=False)
    return {'historical_rows_matched':historic_rows,'historical_genes':len(native),'matched_genes':len(matched),
            'annotated_background':int(allterms.background_total.iloc[0]),'go_term_family_size':allterms.go_id.nunique(),
            'genes_excluded_by_matching':sorted(set(native.index)-set(matched.index))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ['repo','target-dir','go-terms','common-24q4','out']:
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    expected = json.loads(Path(__file__).with_name('input_hashes.json').read_text(encoding='utf-8'))
    for group, root in [('repo',args.repo),('target',args.target_dir)]:
        for filename, digest in expected[group].items():
            if hashlib.sha256((root/filename).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Input checksum mismatch: {filename}')
    for group, path in [('common',args.common_24q4),('terms',args.go_terms)]:
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected[group]:
            raise ValueError(f'Input checksum mismatch: {path.name}')
    if {f.name for f in args.target_dir.glob('*.parquet')} != set(expected['target']):
        raise ValueError('The target directory must contain exactly the three expected Parquet shards.')
    panels=load_panels(args.repo)
    status_analysis(panels,read_status(args.common_24q4),args.out)
    audit=go_outputs(args.repo,args.target_dir,args.go_terms,panels,args.out)
    (args.out/'go_audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
