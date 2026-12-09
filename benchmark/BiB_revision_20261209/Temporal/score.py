"""Score archived 24Q4 predictors on a pinned later DepMap release."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.stats import spearmanr

from temporal_26q3_validation import parse_gene_headers, regression_metrics


ARCHIVE_ASSETS = {
    'results/campaign/consensus-predictions.npz': '3acfa5cfeffdc730bc43e30ef9b8a1e35c37d36fd02b614ac64c63288e72eb02',
    'results/diagnostics/temporal_gene_residuals.tsv': '31578b0fbe85d03b0c5af39120b4924c94f030fce63eb5cc918247fe21f22f00',
}
ROSTERS = {
    258: ('new_26q3_model_ids.txt', 'f6cbf7ea0f713a5b7328e1eea5c022132e043e255b4ff6a6ab126de5ae593b01'),
    183: ('temporal_183_absent_full_24q4_ids.txt', '7b45803c4e7996b9ecf7a036890fbedfe61490c152be07ccda1db1d31c196839'),
    75: ('temporal_75_previously_24q4_labeled_ids.txt', 'd60868440242f5ad30c9e4b7d8180aeeb3d369ba6c5061390d558acf64a4e42a'),
}
RAW_SHA = '1e0c492944a7297c0eda179081a1e81a1cfe41a97628facd7eddbdda1a7504ee'
RIDGE_SHA = '77bb9cbf47d1e495326fddb9229782258d1a3c67308fe3c980f15b2f4855ca88'
CAMPAIGN_METHOD = 'family_distance_stack_gene_mean_prediction'
CAMPAIGN_BASELINE = 'consensus_per_job_selected_baseline_gene_mean_prediction'
CAMPAIGN_REF = 'consensus_global_train_mean_prediction'


def digest(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def position(reference, items):
    lookup = {name: i for i, name in enumerate(reference)}
    require(len(lookup) == len(reference), 'duplicate identifiers in reference')
    return np.array([lookup[name] for name in items], dtype=int)


def load_history(archive):
    with zipfile.ZipFile(archive) as handle:
        members = {}
        for member, expected in ARCHIVE_ASSETS.items():
            members[member] = handle.read(member)
            require(hashlib.sha256(members[member]).hexdigest() == expected, f'digest mismatch for {member}')
    with np.load(io.BytesIO(members['results/campaign/consensus-predictions.npz']), allow_pickle=False) as handle:
        campaign = dict(handle)
    rows = list(csv.DictReader(io.StringIO(members['results/diagnostics/temporal_gene_residuals.tsv'].decode()), delimiter='\t'))
    genes = np.array([row['gene'] for row in rows])
    components = np.array([row['component_id'] for row in rows])
    outcome = np.array([float(row['observed_mean']) for row in rows])
    require(len(genes) == len(np.unique(genes)) == 17070, 'unexpected historical gene roster')
    require(len(np.unique(components)) == 11434 and np.isfinite(outcome).all(), 'invalid historical endpoint')
    indices = position(campaign['gene_ids'], genes)
    require(np.array_equal(campaign['component_ids'][indices], components), 'component mismatch')
    for key, column in ((CAMPAIGN_METHOD, 'method_prediction'), (CAMPAIGN_BASELINE, 'baseline_prediction'), (CAMPAIGN_REF, 'global_prediction')):
        archived = np.array([float(row[column]) for row in rows])
        require(np.array_equal(campaign[key][indices], archived), f'campaign predictions disagree for {key}')
    return campaign, (genes, outcome)


def load_rosters(directory):
    rosters = {}
    for count, (filename, expected) in ROSTERS.items():
        path = directory / filename
        require(digest(path) == expected, f'digest mismatch for {filename}')
        roster = path.read_text(encoding='utf-8').splitlines()
        require(len(roster) == len(set(roster)) == count, f'invalid {count}-ID list')
        rosters[count] = roster
    absent, prior, full = (set(rosters[count]) for count in (183, 75, 258))
    require(not (absent & prior) and absent | prior == full, 'rosters must be disjoint and exhaust the 258')
    return rosters


def aggregate_raw(path, rosters, campaign_genes):
    import pandas as pd

    require(path.stat().st_size == 497139964 and digest(path) == RAW_SHA, 'raw 26Q3 file does not match canonical receipt')
    header = pd.read_csv(path, index_col=0, nrows=0)
    require(len(header.columns) == 18434, 'unexpected raw matrix column count')
    symbols, _, positions = parse_gene_headers(list(header.columns), r'^(?P<symbol>.+?) \((?P<entrez>\d+)\)$')
    symbol_set = set(symbols)
    genes = np.array([gene for gene in campaign_genes if gene in symbol_set])
    columns = positions[position(symbols, genes)]
    observed_ids = []
    selected_ids = []
    selected_chunks = []
    with pd.read_csv(path, index_col=0, low_memory=False, chunksize=24) as reader:
        for chunk in reader:
            observed_ids.extend(chunk.index)
            selected = chunk.index.isin(rosters[258])
            selected_ids.extend(chunk.index[selected])
            if selected.any():
                selected_chunks.append(chunk.loc[selected].iloc[:, columns].to_numpy(dtype=np.float32))
    require(len(observed_ids) == len(set(observed_ids)) == 1361, 'unexpected raw matrix row count or duplicate ModelIDs')
    values_258 = np.concatenate(selected_chunks)
    outputs = {}
    for n in (258, 183):
        selected = np.isin(selected_ids, rosters[n])
        require(int(selected.sum()) == n, 'raw matrix lacks one or more fixed cohort IDs')
        values = values_258[selected].astype(np.float64)
        finite = np.isfinite(values)
        counts = finite.sum(axis=0)
        eligible = (counts * 5 >= 4 * n)
        means = np.where(finite, values, 0).sum(axis=0)[eligible] / counts[eligible]
        outputs[n] = (genes[eligible], means)
    return outputs


def summarize(pred, target, reference):
    result = regression_metrics(pred, target, reference)
    result['spearman'] = float(spearmanr(pred, target).statistic)
    return result


def paired(predictions, target, reference, components, pairs):
    identifiers, block = np.unique(components, return_inverse=True)
    errors = {name: np.square(prediction - target) for name, prediction in predictions.items()}
    denom = np.bincount(block, weights=np.square(reference - target))
    contrasts = np.column_stack([np.bincount(block, weights=errors[b] - errors[a]) for a, b in pairs])
    rng = np.random.default_rng(20261029)
    intervals = np.empty((5000, len(pairs)))
    for start in range(0, len(intervals), 64):
        stop = min(start + 64, len(intervals))
        rows = rng.integers(0, identifiers.size, size=(stop - start, identifiers.size))
        denominator = denom[rows].sum(axis=1)
        require(np.all(denominator > 0), 'zero reference error in bootstrap draw')
        intervals[start:stop] = contrasts[rows].sum(axis=1) / denominator[:, None]
    low, high = np.quantile(intervals, [0.025, 0.975], axis=0)
    return {f'{a}_minus_{b}': {'delta_r2': float(contrasts[:, i].sum() / denom.sum()), 'ci95': [float(low[i]), float(high[i])]} for i, (a, b) in enumerate(pairs)}


def score_campaign(campaign, genes, target):
    indexes = position(campaign['gene_ids'], genes)
    preds = {'distance_stack': campaign[CAMPAIGN_METHOD][indexes], 'selected_baseline': campaign[CAMPAIGN_BASELINE][indexes]}
    ref = campaign[CAMPAIGN_REF][indexes]
    components = campaign['component_ids'][indexes]
    return {
        'genes': len(genes), 'components': len(np.unique(components)),
        'metrics': {method: summarize(pred, target, ref) for method, pred in preds.items()},
        'contrasts': paired(preds, target, ref, components, [('distance_stack', 'selected_baseline')]),
    }


def score_ridge(ridge, campaign, genes, target):
    avail = np.isin(genes, ridge['gene'])
    genes, target = genes[avail], target[avail]
    rows = position(ridge['gene'], genes)
    comps = ridge['component'][rows]
    require(np.array_equal(comps, campaign['component_ids'][position(campaign['gene_ids'], genes)]), 'Ridge component join mismatch')
    reference_by_seed = ridge['reference'][:, rows]
    fused_reference = reference_by_seed.mean(axis=0)
    methods = ridge['method']
    pred_by_seed = ridge['prediction'][:, rows, :]
    predictions = dict(zip(methods, pred_by_seed.mean(axis=0).T))
    return {
        'genes': len(genes), 'components': len(np.unique(comps)),
        'metrics': {method: summarize(pred, target, fused_reference) for method, pred in predictions.items()},
        'contrasts': paired(predictions, target, fused_reference, comps, [('prott5_ridge', 'esm2_650m_ridge'), ('prott5_ridge', 'dipeptide_aac_length_ridge')]),
        'by_seed': {
            str(seed): {method: summarize(pred, target, ref) for method, pred in zip(methods, predictors.T)}
            for seed, ref, predictors in zip(ridge['seed'], reference_by_seed, pred_by_seed)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--ridge', type=Path, required=True)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    receipt = json.loads((here / 'freeze.json').read_text(encoding='utf-8'))
    for name, expected in receipt['local_inputs'].items():
        require(digest(here / name) == expected, f'frozen file changed: {name}')
    rosters = load_rosters(here / 'rosters')
    campaign, archived = load_history(args.bundle)
    require(digest(args.ridge) == RIDGE_SHA, 'Ridge prediction digest mismatch')
    with np.load(args.ridge, allow_pickle=False) as handle:
        ridge = dict(handle)
    require(list(ridge['seed']) == [42, 43, 44], 'unexpected Ridge split seeds')
    cohorts = {258: archived}
    raw_replay = None
    if args.raw is not None:
        cohorts = aggregate_raw(args.raw, rosters, campaign['gene_ids'])
        require(np.array_equal(cohorts[258][0], archived[0]), 'raw replay gene roster differs')
        raw_replay = float(np.max(np.abs(cohorts[258][1] - archived[1])))
        require(raw_replay < 1e-12, 'raw replay gene means differ')
    result = {
        'scope': 'retrospective same-platform scoring with archived 24Q4 predictors and no 26Q3 fitting',
        'freeze_sha256': digest(here / 'freeze.json'), 'ridge_sha256': RIDGE_SHA,
        'raw_sha256': RAW_SHA if args.raw else None, 'raw_replay_max_gene_mean_error': raw_replay,
        'subset_183_status': 'scored' if args.raw else 'blocked_missing_pinned_raw_matrix',
        'bootstrap': {'unit': 'sequence component', 'replicates': 5000, 'seed': 20261029},
        'cohorts': {},
    }
    for n, (genes, target) in cohorts.items():
        result['cohorts'][str(n)] = {
            'model_count': n, 'campaign': score_campaign(campaign, genes, target),
            'matched_ridge': score_ridge(ridge, campaign, genes, target),
        }
    if 183 in cohorts:
        common = np.intersect1d(cohorts[258][0], cohorts[183][0])
        result['campaign_same_genes_sensitivity'] = {
            str(n): score_campaign(campaign, common, target[position(genes, common)])
            for n, (genes, target) in cohorts.items()
        }
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')


if __name__ == '__main__':
    main()
