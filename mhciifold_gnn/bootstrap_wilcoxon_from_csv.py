"""
MHCIIFold-GNN -- TABLES S8 AND S9 FROM THE PER-ALLELE TEST CSVs
===============================================================
Protein-level bootstrap CIs (S8), pairwise significance (S9) and the spread
of the per-epitope AUCs, computed from

    output_data/<HLA>_test_final.csv

the per-allele peptide tables the rest of the package reads, rather than from
the evaluate_on_test_set.py pickle.

Why: the pickle stores only the finished per-epitope `Ratio`, with no group
sizes or counts, so a decoys-only denominator can be neither selected nor
recovered from it. Starting one step further back -- at the CSVs -- the ratios
are formed here, so the decoys-only denominator is applied directly.

Derived from visualization.py, with the ablation sweep, the XGBoost model,
MARIA, ESM2 and all plotting removed. What is kept is the scoring block and
the per-epitope ranking, unchanged:

    MHCIIFold-GNN              geomean(peptide-aware, peptide-agnostic)
    MHCIIFold-GNN+NetMHCIIpan  geomean of that with Rank / 100
    NetMHCIIpan                Rank
    FCM                        Geomean_FCM

The two MHCIIFold-GNN scores are read from the parquets the scoring step wrote,
not from the CSVs' stored GeoMean_letter / GeoMean_conf columns. The CSVs supply
the peptides, the epitope groups, the labels, and NetMHCIIpan's and FCM's own
scores. --score-dir points at the parquets; it defaults to --csv-dir.

Four models, so the combination stays the two-value geomean of the GNN score
against NetMHCIIpan (GNN and NetMHCIIpan at half weight each), exactly as
visualization.py builds it.

PATHS: as elsewhere in the package, inputs come from input_data/ and the
per-allele tables from output_data/, both resolved next to this script, so a
checkout runs without editing anything. --csv-dir and --known-csv override.

Runs as a script or as a single Jupyter cell.

    python bootstrap_wilcoxon_from_csv.py [--n-boot 1000] [--n-perm 100000]
                                          [--seed 0] [--ci 95]
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon, spearmanr

# protein_assignment.py and manuscript_tables.py sit next to this script.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protein_assignment as pa                                # noqa: E402
import manuscript_tables as mt                                 # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

# The per-allele peptide tables, as evaluate_on_test_set.py reads them.
CSV_TMPL = '{hla}_test_final.csv'
PEPTIDE_COL = 'Peptide'

# Every known (epitope, allele) pair, so the other true epitopes of an allele
# are kept out of each epitope's decoy group.
KNOWN_CSV = 'known_epitopes_per_allele.csv'

# Model labels, spelled as visualization.py spells them.
NET, FCM = ' NetMHCIIPan', 'FCM'
GNN, COMB = 'MHCIIFold-GNN', 'MHCIIFold-GNN+NetMHCIIPan'
MODELS = [('min_value_combination', COMB),
          ('min_value_GNN', GNN),
          ('Rank', NET),
          ('Geomean_FCM', FCM)]
CUSTOM_ORDER = [NET, FCM, GNN, COMB]
PAIR_ORDER = [COMB, GNN, NET, FCM]
SUBSETS = ['DRB1', 'non-DRB1', 'all']

# Peptides only ever present as a 1503 artefact, as in visualization.py.
C1503 = ['TKLRELSELSLLSLYGIHKQ', 'GVLQGITSWGSEPCALPERP']


# =====================================================================================
#   1) Command line
# =====================================================================================
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--n-boot', type=int, default=1000,
                    help='bootstrap resamples of the protein set (default 1000)')
parser.add_argument('--n-perm', type=int, default=100000,
                    help='sign-flip permutations (default 100000)')
parser.add_argument('--seed', type=int, default=0, help='RNG seed (default 0)')
parser.add_argument('--ci', type=float, default=95,
                    help='bootstrap interval width in percent (default 95)')
parser.add_argument('--score-dir', default=None,
                    help='where the model score parquets are '
                         '(default: the same place as the CSVs)')
parser.add_argument('--csv-dir', default=OUTPUT_DIR,
                    help='directory holding the <HLA>_test_final.csv tables '
                         '(default: output_data/)')
parser.add_argument('--known-csv', default=None,
                    help='known_epitopes_per_allele.csv (default: input_data/)')
parser.add_argument('--fasta', default=None,
                    help='NetMHCIIpan_eval.fasta (default: input_data/)')
parser.add_argument('--hlas', nargs='+', default=None,
                    help='score only these alleles (default: the whole test panel)')
parser.add_argument('--ensemble', action='store_true',
                    help='build the MHCIIFold-GNN score from the ensemble of '
                         'model pairs ensemble_scoring.py scored, instead of '
                         'the single released pair')
parser.add_argument('--ensemble-dir', default=None,
                    help='where the <HLA>_epitope_test_ensemble.parquet files '
                         'are (default: --score-dir)')
parser.add_argument('--combine', default='arith', choices=('arith', 'geo'),
                    help='how the members are averaged (default: arith)')
parser.add_argument('--ensemble-level', default='score',
                    choices=('score', 'metric'),
                    help="where the averaging happens: 'score' averages the "
                         "members into one score and ranks that once; 'metric' "
                         "ranks each member separately and averages the "
                         "per-epitope ratios (default: score)")
args = parser.parse_args()
if args.score_dir is None:
    args.score_dir = args.csv_dir
if args.ensemble_dir is None:
    args.ensemble_dir = args.score_dir

# Imported only when asked for, so a sandbox without the module still runs the
# single-model analysis.
if args.ensemble:
    import ensemble_scoring as ens                             # noqa: E402

MEMBERS_USED = {}
# Separator for the per-member helper columns metric level adds to a table.
SEP = '::'

FASTA_PATH = args.fasta or os.path.join(INPUT_DIR, 'NetMHCIIpan_eval.fasta')
KNOWN_PATH = args.known_csv or os.path.join(INPUT_DIR, KNOWN_CSV)


# =====================================================================================
#   2) Test panel
# =====================================================================================
test_HLAs = ['DRB1_1202', 'DRB1_0301', 'DRB1_0408', 'DRB1_0803', 'DRB1_0818', 'DRB1_1103',
             'DRB1_1404', 'DRB1_1405', 'DRB1_0101', 'DRB1_0102', 'DRB1_0302', 'DRB1_0401',
             'DRB1_0402', 'DRB1_0403', 'DRB1_0701', 'DRB1_1101', 'DRB1_0407', 'DRB1_1001',
             'DRB1_1501', 'DRB1_1601', 'DRB1_1602', 'DRB1_1301', 'DRB1_1503', 'DRB1_1302',
             'DRB1_1303']
test_other_HLAs = ['DRB3_0202', 'DRB3_0301', 'DRB4_0101', 'DRB5_0101',
                   'HLA-DPA10103-DPB10201', 'HLA-DPA10201-DPB10501', 'HLA-DPA10301-DPB10402',
                   'HLA-DQA10101-DQB10201', 'HLA-DQA10101-DQB10501', 'HLA-DQA10103-DQB10601',
                   'HLA-DQA10103-DQB10603', 'HLA-DQA10301-DQB10201', 'HLA-DQA10301-DQB10301',
                   'HLA-DQA10301-DQB10302', 'HLA-DQA10401-DQB10402', 'HLA-DQA10501-DQB10201',
                   'HLA-DQA10501-DQB10202', 'HLA-DQA10501-DQB10301']
test_sqq = args.hlas if args.hlas else test_HLAs + test_other_HLAs

print(f'csv dir     : {args.csv_dir}')
print(f'alleles      : {len(test_sqq)}')
print(f'gnn score   : ' + (f'ensemble of model pairs ({args.combine} mean at '
                           f'the {args.ensemble_level} level) from '
                           f'{args.ensemble_dir}'
                           if args.ensemble else 'the single released pair'))


# =====================================================================================
#   3) Known epitopes per allele
# =====================================================================================
known_epitopes = pd.read_csv(KNOWN_PATH)
print(f'known pairs : {len(known_epitopes)}')


def known_epitopes_of(HLA):
    """All known true epitopes (`Original` sequences) of one allele."""
    name = f'DRB1_{HLA}' if len(HLA) == 4 else HLA
    return known_epitopes.loc[known_epitopes['HLA'] == name, 'Original']


# =====================================================================================
#   4) Scoring, exactly as visualization.py builds it
# =====================================================================================
def build_scores(a, hla):
    a = a.copy()
    a[PEPTIDE_COL] = a[PEPTIDE_COL].astype(str).str.strip()
    a['Original'] = a['Original'].astype(str).str.strip()

    if args.ensemble:
        # Every member is reduced to its own sqrt(aware * agnostic) on this
        # table and the members are averaged, so the only difference from the
        # single-model branch below is the averaging. Rank-normalised against
        # the same table the frank ratio is computed in, as always.
        member_df = ens.load_members(hla, args.ensemble_dir)
        if member_df is None:
            return None
        if args.ensemble_level == 'metric':
            # Each member keeps its own column; the ratios are averaged per
            # epitope further down, after each member has been ranked.
            cols = ens.member_scores(a[PEPTIDE_COL], member_df)
            if not len(cols.columns):
                return None
            MEMBERS_USED[hla] = list(cols.columns)
            for m in cols.columns:
                a[f'_m_gnn{SEP}{m}'] = cols[m]
            a['min_value_GNN'] = cols.mean(axis=1)   # only for the coverage line
        else:
            col, used, n_partial = ens.combine(a[PEPTIDE_COL], member_df,
                                               args.combine)
            if not used:
                return None
            a['min_value_GNN'] = col
            MEMBERS_USED[hla] = used
            if n_partial:
                print(f'[warn] {hla}: {n_partial} peptide(s) scored by some but '
                      f'not all {len(used)} members')
    else:
        # The two model scores come from the parquets this run's scoring step
        # wrote, never from the CSV's stored GeoMean_letter / GeoMean_conf
        # columns. Mapped by peptide, so an unscored peptide becomes NaN and
        # keeps its row: the group size, and every frank denominator, is
        # unchanged.
        g_all = model_scores(hla, 'all_aa')
        g_only = model_scores(hla, 'only_HLA_aa')
        if g_all is None or g_only is None:
            return None

        # Each model's output is rank-normalised WITHIN this allele's table
        # before the two are combined, so neither model's scale dominates the
        # geometric mean. The ranking is per allele, so a peptide's score
        # depends on the other rows of its own table; the frank ratio is
        # computed within that same table, so the comparison stays internally
        # consistent.
        a['min_value_GNN'] = (rank_normalise(a[PEPTIDE_COL].map(g_all))
                              * rank_normalise(a[PEPTIDE_COL].map(g_only))) ** (1 / 2)
    # The combination: geomean of that against NetMHCIIpan's Rank.
    a['min_value_combination'] = (a['min_value_GNN'] * (a['Rank'] / 100)) ** (1 / 2)
    return a


def rank_normalise(series):
    """Ranks WITHIN one allele's table, scaled to (0, 1].

    Ties share a rank and unscored peptides stay NaN, so the group sizes --
    and every frank denominator -- are untouched.
    """
    r = series.rank(method='average', ascending=True)
    return r / r.max()


def model_scores(hla, aa_set):
    """AA -> GeoMean from the parquet the scoring step wrote, or None."""
    # test_mhciifold_gnn.py drops the DRB1_ prefix when it names these, so
    # both spellings are tried, exactly as evaluate_on_test_set.py does.
    keys = [hla[5:]] if hla.startswith('DRB1_') else []
    keys.append(hla)
    for key in keys:
        path = os.path.join(args.score_dir,
                            f'{key}_epitope_test_released_{aa_set}.parquet')
        if os.path.exists(path):
            break
    else:
        return None
    d = pd.read_parquet(path)[['AA', 'GeoMean']].copy()
    d['AA'] = d['AA'].astype(str).str.strip()
    return d.drop_duplicates(subset='AA', keep='first').set_index('AA')['GeoMean']


def comparison_set(group):
    """The rows the epitope is ranked against: the decoys only.

    The frank ratio divides by the number of negatives in the group. The
    epitope is in neither the count nor the denominator, so a perfect epitope
    scores 0 and an AUC of 1.
    """
    return group[group['score'] == 0]


def sequence_reconstructer(df, original, peptide_col=PEPTIDE_COL):
    """Stitch overlapping kmers back into contiguous sequences, labelled 'class'.

    Kept local rather than imported: protein_assignment.sequence_reconstructer
    takes no column argument, and the cluster copy may be older than this
    script. Same algorithm as the copy there and in visualization.py.
    """
    used, groups = set(), []
    df = df.reset_index(drop=True)

    for idx in range(len(df)):
        if idx in used:
            continue
        sequence = df.loc[idx, peptide_col]
        current_group = [idx]
        used.add(idx)

        last_kmer = sequence                                   # extend forward
        while True:
            match = df[~df.index.isin(used)
                       & df[peptide_col].str.startswith(last_kmer[1:])]
            if match.empty:
                break
            next_idx, next_kmer = match.index[0], match.iloc[0][peptide_col]
            sequence += next_kmer[-1]
            current_group.append(next_idx)
            used.add(next_idx)
            last_kmer = next_kmer

        first_kmer = df.loc[current_group[0], peptide_col]     # extend backward
        while True:
            match = df[~df.index.isin(used)
                       & df[peptide_col].str.endswith(first_kmer[:-1])]
            if match.empty:
                break
            prev_idx, prev_kmer = match.index[0], match.iloc[0][peptide_col]
            sequence = prev_kmer[0] + sequence
            current_group.insert(0, prev_idx)
            used.add(prev_idx)
            first_kmer = prev_kmer

        groups.append({'reconstructed_sequence': sequence, 'indices': current_group})

    df['class'] = -1
    for class_id, group in enumerate(groups):
        for idx in group['indices']:
            df.at[idx, 'class'] = class_id + 1
    return df


def compute_ratios(grouped, score_col, df_label, HLA, others_all, out):
    """Within-group frank ratio, as visualization.py computes it.

    The other known epitopes of this allele are dropped from a group so a
    second true binder cannot act as a decoy. A decoy tied with the epitope
    counts against it. Groups with more than one positive are split into
    contiguous stretches and each stretch ranked separately.
    """
    for original, group in grouped:
        score_1_row = group[group['score'] == 1]
        others = others_all[others_all != original]

        if len(score_1_row) > 1:
            group = sequence_reconstructer(group, original, PEPTIDE_COL)
            for ccc, group2 in group.groupby('class'):
                s1 = group2[group2['score'] == 1]
                group2 = group2[~group2[PEPTIDE_COL].isin(others)]
                if len(s1) == 0 or len(group2) == 0:
                    continue
                comp2 = comparison_set(group2)
                if len(comp2) == 0:
                    continue
                v = s1[score_col].iloc[0]
                out.append({'Label': HLA, 'Original': f'{original}_{ccc}',
                            'Ratio': (comp2[score_col] <= v).sum() / len(comp2),
                            'df': df_label})
            continue

        if len(score_1_row) == 0:
            continue
        group = group[~group[PEPTIDE_COL].isin(others)]
        if len(group) == 0:
            continue
        comp = comparison_set(group)
        if len(comp) == 0:
            continue
        v = score_1_row[score_col].iloc[0]
        out.append({'Label': HLA, 'Original': original,
                    'Ratio': (comp[score_col] <= v).sum() / len(comp),
                    'df': df_label})


ratios_per_hla, missing = {}, []
for HLA in test_sqq:
    path = os.path.join(args.csv_dir, CSV_TMPL.format(hla=HLA))
    if not os.path.exists(path):
        missing.append(HLA)
        continue

    a = build_scores(pd.read_csv(path), HLA)
    if a is None:
        missing.append(HLA)
        continue
    if HLA == 'DRB1_1503':
        a = a[a['Original'].isin(C1503)]
    if a.empty:
        continue

    grouped = a.groupby('Original')
    others_all = known_epitopes_of(HLA)
    out = []
    if args.ensemble and args.ensemble_level == 'metric':
        # NetMHCIIpan and FCM are single scores: one ratio each.
        for score_col, label in MODELS:
            if label in (GNN, COMB):
                continue
            compute_ratios(grouped, score_col, label, HLA, others_all, out)
        # The GNN rows: one ratio per member per epitope, then averaged. The
        # combination is formed per member too, so both rows rest on the same
        # single-model quantity.
        per_member = []
        for m in MEMBERS_USED.get(HLA, []):
            a['_m_gnn'] = a[f'_m_gnn{SEP}{m}']
            a['_m_comb'] = (a['_m_gnn'] * (a['Rank'] / 100)) ** (1 / 2)
            g_m = a.groupby('Original')   # regrouped: the columns are new
            for score_col, label in (('_m_comb', COMB), ('_m_gnn', GNN)):
                compute_ratios(g_m, score_col, label, HLA, others_all, per_member)
        if per_member:
            pm = pd.DataFrame(per_member)
            agg = (pm.groupby(['Label', 'Original', 'df'], as_index=False)
                     .agg(Ratio=('Ratio', 'mean'), n_members=('Ratio', 'size')))
            short = agg[agg['n_members'] < len(MEMBERS_USED.get(HLA, []))]
            if len(short):
                print(f'[warn] {HLA}: {len(short)} epitope/model row(s) averaged '
                      f'over fewer than {len(MEMBERS_USED[HLA])} members')
            out.extend(agg[['Label', 'Original', 'Ratio', 'df']].to_dict('records'))
    else:
        for score_col, label in MODELS:
            compute_ratios(grouped, score_col, label, HLA, others_all, out)
    if out:
        ratios_per_hla[HLA] = pd.DataFrame(out)

if missing:
    print(f'[warn] no CSV for {len(missing)} alleles: {missing[:5]}'
          f'{" ..." if len(missing) > 5 else ""}')
if not ratios_per_hla:
    raise SystemExit('no allele could be scored -- check --csv-dir')

if args.ensemble:
    _all = sorted({m for ms in MEMBERS_USED.values() for m in ms})
    _n = {len(ms) for ms in MEMBERS_USED.values()}
    print(f'ensemble    : {len(_all)} member(s)  {", ".join(_all)}')
    if len(_n) > 1:
        print(f'[warn] the member count varies by allele: {sorted(_n)} -- the '
              f'alleles are not all averaged over the same models')

combined_df = pd.concat(ratios_per_hla.values(), ignore_index=True)

# Report 1 - ratio so it reads like an AUC (higher is better), as in
# visualization.py.
everything_df = combined_df.copy()
everything_df['Ratio'] = 1 - everything_df['Ratio']
everything_df['Label'] = everything_df['Label'].astype(str).str.strip()
everything_df['Original'] = everything_df['Original'].astype(str).str.strip()

print(f'\nscored {everything_df["Label"].nunique()} alleles, '
      f'{len(everything_df) // everything_df["df"].nunique()} epitopes per model')


# =====================================================================================
#   5) Source protein per epitope
# =====================================================================================
def build_protein_table(hlas, fasta_path):
    """(Label, Original) -> protein_id, from the master70 CSVs.

    protein_assignment.build_protein_table reads <HLA>_test_final.csv with a
    'Peptide' column, so the walk is done here against these CSVs instead. The
    matching itself is still that module's, so the protein ids agree with the
    other analyses.
    """
    by_pair, prot_id = pa.load_proteins(fasta_path)
    rows, unmapped, missing = [], set(), []

    for HLA in hlas:
        path = os.path.join(args.csv_dir, CSV_TMPL.format(hla=HLA))
        if not os.path.exists(path):
            missing.append(HLA)
            continue

        a = pd.read_csv(path)
        a[PEPTIDE_COL] = a[PEPTIDE_COL].astype(str).str.strip()
        a['Original'] = a['Original'].astype(str).str.strip()
        if HLA == 'DRB1_1503':
            a = a[a['Original'].isin(C1503)]

        for original, group in a.groupby('Original'):
            if int((group['score'] == 1).sum()) > 1:        # split into classes
                g = sequence_reconstructer(group, original, PEPTIDE_COL)
                class_peptides = {c: sub[PEPTIDE_COL].tolist()
                                  for c, sub in g.groupby('class')}
                assigned = pa.resolve_group_proteins(class_peptides, original, HLA,
                                                     by_pair, prot_id, unmapped)
                for c, pid in assigned.items():
                    rows.append({'Label': HLA, 'Original': f'{original}_{c}',
                                 'protein_id': pid})
                continue

            assigned = pa.resolve_group_proteins({0: group[PEPTIDE_COL].tolist()}, original,
                                                 HLA, by_pair, prot_id, unmapped)
            rows.append({'Label': HLA, 'Original': original,
                         'protein_id': assigned[0]})

    table = pd.DataFrame(rows, columns=['Label', 'Original', 'protein_id'])
    n_ok = int(table['protein_id'].notna().sum())
    print(f'[prot] {n_ok}/{len(table)} (epitope, allele) groups assigned, '
          f'{table["protein_id"].nunique()} distinct proteins')
    if unmapped:
        print(f'[prot][warn] {len(unmapped)} (epitope, allele) pairs are not in the '
              f'FASTA and get no protein, e.g. {sorted(unmapped)[:3]}')
    return table


protein_table = build_protein_table(sorted(ratios_per_hla), FASTA_PATH)
everything_df = pa.attach_protein_id(everything_df, protein_table)


# =====================================================================================
#   6) Statistics
#
#   bootstrap_ci and permutation_test are copies of the ones in
#   bootstrap_protein_ci.py and wilcoxon_permutation_test.py, so this script
#   stands on its own for the notebook. If either is changed there, change it
#   here too.
# =====================================================================================
def subset_of(df, name):
    is_drb1 = df['Label'].str.contains('DRB1', na=False)
    if name == 'DRB1':
        return df[is_drb1]
    if name == 'non-DRB1':
        return df[~is_drb1]
    return df


def bootstrap_ci(df, n_boot, seed, ci):
    """Percentile CI of each model's mean AUC, resampling PROTEINS with replacement."""
    d = df.dropna(subset=['protein_id', 'Ratio'])
    if d.empty:
        return None

    agg = d.groupby(['protein_id', 'df'])['Ratio'].agg(['sum', 'count'])
    sums = agg['sum'].unstack('df')
    counts = agg['count'].unstack('df').fillna(0)
    sums = sums.reindex(columns=counts.columns).fillna(0)

    methods = list(counts.columns)
    S = sums.to_numpy(dtype=float)
    C = counts.to_numpy(dtype=float)
    n_prot = S.shape[0]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_prot, size=(n_boot, n_prot))
    num = S[idx].sum(axis=1)
    den = C[idx].sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        boot = np.where(den > 0, num / den, np.nan)

    lo_q, hi_q = (100 - ci) / 2, 100 - (100 - ci) / 2
    out = pd.DataFrame({
        'df': methods,
        'n_epitopes': [int((d['df'] == m).sum()) for m in methods],
        'n_proteins': n_prot,
        'mean': [d.loc[d['df'] == m, 'Ratio'].mean() for m in methods],
        'boot_mean': boot.mean(axis=0),
        'ci_lower': np.nanpercentile(boot, lo_q, axis=0),
        'ci_upper': np.nanpercentile(boot, hi_q, axis=0),
    })
    key = lambda m: str(m).replace(' ', '').lower()
    order = [m for c in CUSTOM_ORDER for m in methods if key(m) == key(c)]
    order += [m for m in methods if m not in order]
    out['df'] = pd.Categorical(out['df'], categories=order, ordered=True)
    return out.sort_values('df').reset_index(drop=True)


def make_wide(src, keys):
    wide = (src.pivot_table(index=keys, columns='df', values='Ratio', aggfunc='mean')
               .reset_index())
    wide.columns.name = None
    return wide


def paired(wide, c1, c2, keys):
    if wide is None or c1 not in wide.columns or c2 not in wide.columns:
        return pd.DataFrame(columns=keys + ['Ratio_x', 'Ratio_y'])
    return (wide[keys + [c1, c2]].dropna()
            .rename(columns={c1: 'Ratio_x', c2: 'Ratio_y'}))


def permutation_test(d, prot, n_perm, rng):
    """Sign-flip permutation in which whole proteins flip together."""
    r = rankdata(np.abs(d))
    codes, uniq = pd.factorize(prot)
    n_prot = len(uniq)

    A = np.bincount(codes, weights=r * (d > 0), minlength=n_prot)
    B = np.bincount(codes, weights=r * (d < 0), minlength=n_prot)

    W_obs = A.sum()
    flips = rng.random((n_perm, n_prot)) < 0.5
    W_perm = A.sum() + flips @ (B - A)

    A_count = int((W_perm > W_obs).sum()) + 1
    return A_count / (n_perm + 1), n_prot


# =====================================================================================
#   7) S8
# =====================================================================================
boot_tables = []
for subset in SUBSETS:
    sub = subset_of(everything_df, subset)
    table = bootstrap_ci(sub, args.n_boot, args.seed, args.ci)
    if table is None:
        print(f'[warn] subset {subset!r} is empty, skipped')
        continue
    boot_tables.append(table.assign(subset=subset))

if not boot_tables:
    raise SystemExit('no subset could be bootstrapped')
boot_all = pd.concat(boot_tables, ignore_index=True)


# =====================================================================================
#   8) S9
# =====================================================================================
perm_rows = []
for case in SUBSETS:
    src = subset_of(everything_df, case)
    if len(src) == 0:
        continue

    csv_wide = make_wide(src, ['Label', 'Original'])
    prot_wide = make_wide(src.dropna(subset=['protein_id']),
                          ['Label', 'Original', 'protein_id'])

    key = lambda m: str(m).replace(' ', '').lower()
    models = [c for m in PAIR_ORDER for c in csv_wide.columns if key(c) == key(m)]
    models += [m for m in src['df'].unique()
               if m in csv_wide.columns and m not in models]
    rng = np.random.default_rng(args.seed)

    for c1, c2 in itertools.combinations(models, 2):
        ddd_csv = paired(csv_wide, c1, c2, ['Label', 'Original'])
        p = np.nan
        if len(ddd_csv):
            try:
                _, p = wilcoxon(ddd_csv['Ratio_x'], ddd_csv['Ratio_y'])
            except ValueError as e:
                print(f'   [wilcoxon] {c1} vs {c2}: {e}')

        ddd = paired(prot_wide, c1, c2, ['Label', 'Original', 'protein_id'])
        two_sided, n_prot = np.nan, 0
        if len(ddd):
            d = (ddd['Ratio_x'] - ddd['Ratio_y']).to_numpy(dtype=float)
            ratio, n_prot = permutation_test(
                d, ddd['protein_id'].to_numpy(), args.n_perm, rng)
            two_sided = min(1.0, 2 * min(ratio, 1 - ratio))

        perm_rows.append({'case': case, 'method_1': c1, 'method_2': c2,
                          'n_pairs': len(ddd), 'n_pairs_csv': len(ddd_csv),
                          'n_proteins': n_prot,
                          'wilcoxon_p': p, 'perm_p_two_sided': two_sided})
        print(f'[{case}] {c1} vs {c2}: n={len(ddd_csv)} epitopes, '
              f'wilcoxon p={p:.3e}, perm p={two_sided:.5f}')

perm_results = pd.DataFrame(perm_rows)

bad = perm_results[perm_results['n_pairs'] != perm_results['n_pairs_csv']]
if len(bad):
    print('\n[warn] n_pairs differs from n_pairs_csv (epitopes missing from the FASTA):')
    print(bad[['case', 'method_1', 'method_2', 'n_pairs', 'n_pairs_csv']]
          .to_string(index=False))


# =====================================================================================
#   9) The tables
# =====================================================================================
print(mt.banner('S8', 'Protein-level bootstrap analysis across allele subsets'))
print(mt.table_s8(boot_all,
                  n_boot=args.n_boot, ci=args.ci))

print(mt.banner('S9', 'Protein-level permutation analysis of pairwise model '
                      'comparisons'))
print(mt.table_s9(perm_results, n_perm=args.n_perm))

# =====================================================================================
#   Spread of the per-epitope AUCs
# =====================================================================================
# Standard deviation of the per-epitope AUC, per model and allele subset. A
# model can match another on the mean while being far less consistent across
# epitopes, which the mean and its CI do not show. std is unaffected by the
# 1 - ratio flip, so this is the same number whether the column holds the frank
# ratio or the AUC.
std_rows = {}
for subset in SUBSETS:
    sub = subset_of(everything_df, subset)
    std_rows[mt.subset_display(subset)] = (
        sub.groupby('df', dropna=False)['Ratio'].std().to_dict())

std_table = pd.DataFrame(std_rows)
std_table = std_table.reindex([m for m in CUSTOM_ORDER if m in std_table.index]
                              + [m for m in std_table.index
                                 if m not in CUSTOM_ORDER])

n_rows = {mt.subset_display(sb): subset_of(everything_df, sb)
          .groupby('df', dropna=False)['Ratio'].size().to_dict()
          for sb in SUBSETS}
n_table = pd.DataFrame(n_rows).reindex(std_table.index)

bar = '=' * 78
print(f'\n{bar}')
print('Standard deviation of the per-epitope AUC')
print(bar)
cols = list(std_table.columns)
w = max(len(mt.display(i)) for i in std_table.index)
print(f'{"Model":<{w}}' + ''.join(f'{c:>14}' for c in cols))
print('-' * (w + 14 * len(cols)))
for m in std_table.index:
    line = f'{mt.display(m):<{w}}'
    for c in cols:
        v = std_table.loc[m, c]
        line += f'{("%.3f" % v) if pd.notna(v) else "--":>14}'
    print(line)
print('-' * (w + 14 * len(cols)))
print('Epitopes per model: ' + ', '.join(
    f'{c} {int(n_table[c].dropna().iloc[0]) if n_table[c].notna().any() else 0}'
    for c in cols))
print('Lower is more consistent across epitopes.')


os.makedirs(OUTPUT_DIR, exist_ok=True)
p1 = os.path.join(OUTPUT_DIR, 'bootstrap_from_csv.csv')
p2 = os.path.join(OUTPUT_DIR, 'wilcoxon_permutation_from_csv.csv')
p3 = os.path.join(OUTPUT_DIR, 'auc_std_from_csv.csv')
boot_all.to_csv(p1, index=False)
perm_results.to_csv(p2, index=False)
std_table.to_csv(p3)
print(f'\n[out]  {p1}\n[out]  {p2}\n[out]  {p3}')
