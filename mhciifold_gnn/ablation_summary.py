"""
MHCIIFold-GNN -- ABLATION SUMMARY
=================================

What does each part of the model actually contribute? Every ablation variant is
the same architecture retrained with one thing removed or changed, and is scored
on the held-out test alleles exactly as the released model is. A variant whose
mean AUC drops is one whose missing piece mattered.

Typical variants, by the directory name under input_data/ablation/:

    baseline          the full model, for reference
    no_plddt          pLDDT dropped from the node features
    no_contactprob    AlphaFold3 contact probability dropped from the edges
    no_af3            both AF3 confidences dropped
    no_aa             amino-acid identity dropped
    gnndims_1.5x      wider GNN
    gnndims_0.5x      narrower GNN
    arithmean         windows combined by arithmetic instead of geometric mean

Each variant needs BOTH released-model score sets, peptide-aware (`all_aa`) and
peptide-agnostic (`only_HLA_aa`), since the MHCIIFold-GNN score is the geometric
mean of the two rank-normalised scores. A variant missing either is reported and
skipped rather than scored on half the model.

Results are given for three allele subsets -- DRB1, non-DRB1 and all -- with
variants ordered from highest to lowest mean AUC within each one.

SCORING
-------
Identical to evaluate_on_test_set.py, so the numbers sit on the same scale: each
true epitope is ranked within its own decoy group, other known epitopes of the
allele are kept out of that group, groups with several positives are split into
contiguous classes, and the reported value is 1 - ratio.

WHAT IT READS
-------------
    input_data/ablation/<version>/train_GNN_model_epoch70_regular22_<version>.pth
    input_data/ablation/<version>/train_GNN_model_epoch300_regular22_<version>.pth
                                                       per-variant weights
    input_data/alpha_9mers_<HLA>_epitopes_...pkl       the graphs they score
    output_data/<HLA>_test_final.csv                   the peptide groups
    input_data/known_epitopes_per_allele.csv           the decoy-group filter

COMMAND LINE
------------
    python ablation_summary.py [--versions A B ...] [--root DIR]
                               [--sort-by MODEL] [--save-rows]

OUTPUT
------
    ablation_summary.csv in output_data/ -- one row per
    (version, subset, model)
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd
from scipy import stats

# protein_assignment.py sits next to this script; make that work whatever
# directory the script is launched from. sequence_reconstructer lives there.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from protein_assignment import sequence_reconstructer, TEST_HLAS   # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

ABLATION_ROOT = os.path.join(INPUT_DIR, 'ablation')
AA_SETS = ['all_aa', 'only_HLA_aa']

GNN = 'MHCIIFold-GNN'
MODELS = [GNN]

SUBSETS = ['DRB1', 'non-DRB1', 'all']

# DRB1_1503 is restricted to these two epitopes, as everywhere else.
C1503 = ['TKLRELSELSLLSLYGIHKQ', 'GVLQGITSWGSEPCALPERP']

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--scores-dir', default=None,
                    help='read scores from this cache instead of loading '
                         'models; score_unit.py fills it, one file per '
                         '(variant, aa_set).')
parser.add_argument('--versions', nargs='+', default=None,
                    help='variants to score (default: every directory under --root)')
parser.add_argument('--root', default=ABLATION_ROOT,
                    help=f'directory holding one subdirectory per variant '
                         f'(default: {ABLATION_ROOT})')
parser.add_argument('--sort-by', default=GNN,
                    help=f'model whose mean AUC orders the variants (default: {GNN})')
parser.add_argument('--save-rows', action='store_true',
                    help='also write the per-epitope AUCs')
args = parser.parse_args()


# =====================================================================================
#   1) Inputs
# =====================================================================================
known_path = os.path.join(INPUT_DIR, 'known_epitopes_per_allele.csv')
if not os.path.exists(known_path):
    raise SystemExit(f'not found: {known_path}\nSee input_data/required_input_files.txt.')
known_epitopes = pd.read_csv(known_path)


def known_epitopes_of(hla):
    """All known true epitopes of one allele, so they do not act as decoys."""
    return known_epitopes.loc[known_epitopes['HLA'] == hla, 'Original'].unique()


def discover_versions(root):
    if not os.path.isdir(root):
        raise SystemExit(f'ablation root not found: {root}\n'
                         f'See input_data/required_input_files.txt.')
    return sorted(d for d in os.listdir(root)
                  if os.path.isdir(os.path.join(root, d))
                  and glob.glob(os.path.join(root, d, '*.pth')))


def peptides_of(hla):
    """Every peptide in one allele's test table, for the scorer to build."""
    t = tables.get(hla)
    if t is None:
        return []
    col = 'AA' if 'AA' in t.columns else 'Peptide'
    return list(dict.fromkeys(t[col].astype(str).str.strip()))


def load_version_scores(root, version, aa_set):
    """HLA -> Series(AA -> score) for one variant and aa_set.

    Scored from the variant's own checkpoint -- the peptide-aware model at
    epoch 70, the peptide-agnostic at epoch 300 -- against the graph pickles in
    input_data/, so the numbers in this table are reproducible from the weights
    that ship with the package.

    With --scores-dir, a unit already scored by score_unit.py is read from
    that cache instead of being recomputed; the cache holds scores only, so
    the table is still built here from those numbers.
    """
    if args.scores_dir:
        import score_unit
        path = os.path.join(args.scores_dir,
                            score_unit.cache_name('s11', version, aa_set))
        if os.path.exists(path):
            with open(path, 'rb') as f:
                payload = pickle.load(f)
            scores, why = payload.get('scores'), payload.get('reason')
            print(f'   [{version}/{aa_set}] read from --scores-dir', flush=True)
            return (scores, why) if scores else (None, why or 'empty cache file')

    import ablation_scoring as ab
    return ab.score_version(root, INPUT_DIR, version, aa_set,
                            sorted(tables), peptides_of)


def _load_version_scores_from_parquet(root, version, aa_set):
    """Superseded. Kept so an archived run of per-variant parquets can still
    be read by calling this directly.

    The parquet name is matched on its `_<aa_set>.parquet` ending, so both the
    released naming and the longer `..._epoch<N>_regular22_<version>_<aa_set>`
    naming are picked up. The allele is the part before `_epitope`.
    """
    d = os.path.join(root, version)
    files = sorted(glob.glob(os.path.join(d, f'*_{aa_set}.parquet')))
    if not files:
        return None, f'no *_{aa_set}.parquet under {d}'

    out = {}
    for path in files:
        label = os.path.basename(path).split('_epitope', 1)[0]
        if len(label) == 4:                       # bare "0408" means DRB1
            label = 'DRB1_' + label
        if label not in TEST_HLAS:
            continue

        df = pd.read_parquet(path)
        # Key on the allele, not on an optional HLA column: a parquet without
        # that column would otherwise skip the restriction silently.
        if label == 'DRB1_1503':
            df = df[df['Original'].isin(C1503)]
        if not len(df):
            continue

        need = {'AA', 'Original', 'score', 'GeoMean'}
        if not need <= set(df.columns):
            return None, f'{os.path.basename(path)} is missing {sorted(need - set(df.columns))}'

        # One value per peptide: the parquet repeats an AA once per Original and
        # the score is identical each time, so the first is kept (unique_aa in
        # visualization.py). The scores are MAPPED onto the per-allele table, so
        # only this lookup is needed -- never a join.
        df = df[['AA', 'GeoMean']].copy()
        df['AA'] = df['AA'].astype(str).str.strip()
        out[label] = (df.drop_duplicates(subset='AA', keep='first')
                        .set_index('AA')['GeoMean'])
    if not out:
        return None, f'no test allele matched under {d}'
    return out, None


# =====================================================================================
#   2) Scoring -- the same rules as evaluate_on_test_set.py
# =====================================================================================
def load_test_table(hla):
    """One allele's <HLA>_test_final.csv, every row kept."""
    path = os.path.join(OUTPUT_DIR, f'{hla}_test_final.csv')
    if not os.path.exists(path):
        return None
    a = pd.read_csv(path)
    need = {'Original', 'score'}
    if not need <= set(a.columns):
        return None
    a = a.copy()
    # AA and Peptide are different columns and are used for different things:
    # the scores and the other-epitope filter key on AA, while
    # sequence_reconstructer stitches the kmer windows in Peptide. Neither is
    # overwritten with the other.
    if 'AA' not in a.columns and 'Peptide' not in a.columns:
        return None
    # <HLA>_test_final.csv ships with Peptide only. evaluate_on_test_set.py
    # maps the parquets' AA index onto that same column, so where there is no
    # separate AA the two roles are the same sequence and Peptide serves both.
    if 'AA' not in a.columns:
        a['AA'] = a['Peptide']
    elif 'Peptide' not in a.columns:
        a['Peptide'] = a['AA']
    a['AA'] = a['AA'].astype(str).str.strip()
    a['Peptide'] = a['Peptide'].astype(str).str.strip()
    a['Original'] = a['Original'].astype(str).str.strip()
    # DRB1_1503 is restricted to two epitopes in the parquets, so the table has
    # to be restricted too. Leaving it whole would leave every other 1503 group
    # with no scores at all, and an all-NaN group scores a spurious 1.0.
    if hla == 'DRB1_1503':
        a = a[a['Original'].isin(C1503)]
    return a if len(a) else None


def build_table(a, all_aa_scores, only_hla_scores):
    """Map one variant's two score sets onto the allele's table.

    The scores are MAPPED onto the per-allele table by peptide, never joined:
    every row of that table stays, and a peptide the variant has no score for
    becomes NaN rather than disappearing. The frank ratio divides by the size of
    the group, so dropping rows here would silently change the denominator.
    Each model's scores are rank-normalised within this allele's table before
    the geometric mean, so neither model's scale dominates. The ranking is per
    allele and the frank ratio is computed within that same table.
    """
    t = a.copy()
    for src, col in (('GeoMean_all_abl', all_aa_scores),
                     ('GeoMean_only_hla_abl', only_hla_scores)):
        t[src] = t['AA'].map(col)

    if t['GeoMean_all_abl'].notna().sum() == 0 or \
       t['GeoMean_only_hla_abl'].notna().sum() == 0:
        return None

    # Each model's output is rank-normalised WITHIN this allele's table before
    # the two are combined, so neither model's scale dominates the geometric
    # mean. The ranking is per allele, so a peptide's score depends on the
    # other rows of its own table; the frank ratio is computed within that
    # same table, so the comparison stays internally consistent.
    t[GNN] = (rank_normalise(t['GeoMean_only_hla_abl'])
              * rank_normalise(t['GeoMean_all_abl'])) ** (1 / 2)
    return t


def rank_normalise(series):
    """Ranks WITHIN one allele's table, scaled to (0, 1].

    Ties share a rank and unscored peptides stay NaN, so the group sizes --
    and every frank denominator -- are untouched.
    """
    r = series.rank(method='average', ascending=True)
    return r / r.max()


def coverage(t):
    """(scored peptides, total) for one mapped table."""
    return int(t[GNN].notna().sum()), len(t)


def comparison_set(group):
    """The rows the epitope is ranked against: the decoys only.

    The frank ratio divides by the number of negatives in the group. The
    epitope is in neither the count nor the denominator, so a perfect epitope
    scores 0 and an AUC of 1.
    """
    return group[group['score'] == 0]


def frank_ratios(a, score_col, hla):
    """Per-epitope AUC, identical to evaluate_on_test_set.py's compute_ratios.

    The epitope is ranked within its whole group: it stays in the comparison
    set and in its own denominator, and a decoy tied with it counts against it.

    Peptides this variant produced no score for are dropped rather than ranked.
    An unscored decoy is NaN, and `NaN <= v` is False, so leaving it in would
    keep it in the denominator while it could never count against the epitope;
    an unscored positive makes `v` NaN, which would score the whole group a
    spurious 1.0. With complete coverage neither case arises and the numbers
    are unchanged.
    """
    others = pd.Series(known_epitopes_of(hla))
    out, n_empty, n_no_pos, n_unscored = [], 0, 0, 0

    for original, group in a.groupby('Original'):
        score_1_row = group[group['score'] == 1]
        other_epitopes = others[others != original]

        if len(score_1_row) > 1:                  # split into contiguous classes
            group = sequence_reconstructer(group, original)
            for _, group2 in group.groupby('class'):
                s1 = group2[group2['score'] == 1]
                group2 = group2[~group2['AA'].isin(other_epitopes)]
                if len(s1) == 0:
                    n_no_pos += 1
                    continue
                if len(group2) == 0:
                    n_empty += 1
                    continue
                v = s1[score_col].iloc[0]
                if pd.isna(v):
                    n_unscored += 1
                    continue
                comp2 = comparison_set(group2).dropna(subset=[score_col])
                if len(comp2) == 0:
                    n_empty += 1
                    continue
                out.append(1 - (comp2[score_col] <= v).sum() / len(comp2))
            continue

        if len(score_1_row) == 0:
            n_no_pos += 1
            continue

        group = group[~group['AA'].isin(other_epitopes)]
        if len(group) == 0:
            n_empty += 1
            continue
        v = score_1_row[score_col].iloc[0]
        if pd.isna(v):
            n_unscored += 1
            continue
        comp = comparison_set(group).dropna(subset=[score_col])
        if len(comp) == 0:
            n_empty += 1
            continue
        out.append(1 - (comp[score_col] <= v).sum() / len(comp))

    return out, n_empty, n_no_pos, n_unscored


def mean_ci(values, confidence=0.95):
    s = pd.Series(values, dtype=float).dropna()
    n = len(s)
    if n == 0:
        return dict(n=0, mean=np.nan, lo=np.nan, hi=np.nan)
    mean = s.mean()
    h = stats.sem(s) * stats.norm.ppf((1 + confidence) / 2.) if n > 1 else 0.0
    return dict(n=n, mean=mean, lo=mean - h, hi=mean + h)


def in_subset(hla, name):
    is_drb1 = 'DRB1' in hla
    return is_drb1 if name == 'DRB1' else (not is_drb1) if name == 'non-DRB1' else True


# =====================================================================================
#   3) Run every variant
# =====================================================================================
# The per-allele tables are the thing being scored: every variant's scores are
# mapped onto them, so they are loaded once and reused.
tables = {h: t for h, t in ((h, load_test_table(h)) for h in TEST_HLAS)
          if t is not None}
if not tables:
    present = [h for h in TEST_HLAS
               if os.path.exists(os.path.join(OUTPUT_DIR, f'{h}_test_final.csv'))]
    if not present:
        raise SystemExit(f'no <HLA>_test_final.csv under {OUTPUT_DIR}')
    sample = os.path.join(OUTPUT_DIR, f'{present[0]}_test_final.csv')
    cols = list(pd.read_csv(sample, nrows=0).columns)
    raise SystemExit(
        f'{len(present)} <HLA>_test_final.csv found under {OUTPUT_DIR}, but none '
        f'is usable.\nNeeded: Original, score, and AA or Peptide.\n'
        f'{os.path.basename(sample)} has: {cols}')
print(f'[in]   {len(tables)} allele table(s)')

versions = args.versions or [v for v in discover_versions(args.root)
                             if v != 'baseline']
if not versions:
    raise SystemExit(f'no variant directories under {args.root}')
print(f'[in]   {len(versions)} variant(s): {versions}\n')

# Not trained ablations: alternative ways of combining the released model's two
# score sets, both computed in this run from the released weights (the all_aa
# parquet is the peptide-aware score, the only_HLA_aa one the agnostic score).
DERIVED = {
    'arithmean_2model':  lambda L, C: (L + C) / 2,
    'max_2model':        lambda L, C: pd.concat([L, C], axis=1).max(axis=1),
    'peptide_aware_only': lambda L, C: L,
}


def released_scores(hla, aa_set):
    """AA -> GeoMean for the released model, from the parquet THIS RUN wrote.

    Not the GeoMean_letter / GeoMean_conf columns of <HLA>_test_final.csv:
    those are stored values from an earlier run, and nothing else in this
    package reads them any more.
    """
    # test_mhciifold_gnn.py drops the DRB1_ prefix when it names these, so
    # both spellings are tried, exactly as the other readers do.
    keys = [hla[5:]] if hla.startswith('DRB1_') else []
    keys.append(hla)
    for key in keys:
        path = os.path.join(OUTPUT_DIR,
                            f'{key}_epitope_test_released_{aa_set}.parquet')
        if os.path.exists(path):
            break
    else:
        return None
    d = pd.read_parquet(path)[['AA', 'GeoMean']].copy()
    d['AA'] = d['AA'].astype(str).str.strip()
    return d.drop_duplicates(subset='AA', keep='first').set_index('AA')['GeoMean']


def derived_table(hla, combine):
    """One allele's table scored with an alternative two-model combination.

    Same rule as build_table: every row of the table is kept, and a peptide
    with no score becomes NaN rather than disappearing, so the frank
    denominator is unchanged.

    The two score sets come from the parquets this run produced from the
    released weights -- the aware model (all_aa) and the agnostic one
    (only_HLA_aa) -- so these rows are computed, not read from a stored
    column.
    """
    a = tables.get(hla)
    if a is None:
        return None
    g_all = released_scores(hla, 'all_aa')
    g_only = released_scores(hla, 'only_HLA_aa')
    if g_all is None or g_only is None:
        return None

    t = a.copy()
    key = t['AA'].astype(str).str.strip()
    # Rank-normalised within this allele's table before combining, to match
    # how every other score in this package is combined.
    t[GNN] = combine(rank_normalise(key.map(g_all)),
                     rank_normalise(key.map(g_only)))
    if t[GNN].notna().sum() == 0:
        return None
    return t


rows, per_epitope, notes = [], [], {}

for version in versions:
    letter, err1 = load_version_scores(args.root, version, 'all_aa')
    conf, err2 = load_version_scores(args.root, version, 'only_HLA_aa')
    if err1 or err2:
        notes[version] = [e for e in (err1, err2) if e]
        print(f'[skip] {version}: {notes[version][0]}')
        continue

    shared = sorted(set(letter) & set(conf) & set(tables))
    if not shared:
        notes[version] = ['no allele has all_aa, only_HLA_aa and a test table']
        print(f'[skip] {version}: {notes[version][0]}')
        continue

    dropped = sorted((set(letter) | set(conf)) - set(shared))
    v_notes = []
    if dropped:
        v_notes.append(f'{len(dropped)} allele(s) incomplete, dropped: '
                       f'{", ".join(dropped[:6])}{" ..." if len(dropped) > 6 else ""}')

    tagged = {m: [] for m in MODELS}
    n_epitopes, tot_empty, tot_no_pos, tot_unscored = 0, 0, 0, 0
    cov_ok, cov_all = 0, 0
    for hla in shared:
        a = build_table(tables[hla], letter[hla], conf[hla])
        if a is None:
            continue
        n_epitopes += int((a['score'] == 1).sum())
        c_ok, c_all = coverage(a)
        cov_ok += c_ok
        cov_all += c_all
        for m in MODELS:
            vals, se, snp, sun = frank_ratios(a, m, hla)
            tagged[m] += [(hla, v) for v in vals]
            if m == MODELS[0]:
                tot_empty += se
                tot_no_pos += snp
                tot_unscored += sun

    if tot_empty:
        v_notes.append(f'{tot_empty} group(s) empty after excluding other epitopes')
    if tot_no_pos:
        v_notes.append(f'{tot_no_pos} group(s) had no positive row')
    if tot_unscored:
        v_notes.append(f'{tot_unscored} group(s) skipped: this variant has no '
                       f'score for the true epitope')
    if cov_all and cov_ok < cov_all:
        v_notes.append(f'scored {cov_ok}/{cov_all} peptides '
                       f'({100 * cov_ok / cov_all:.1f}%); unscored peptides are '
                       f'dropped, not counted in any denominator')
    if v_notes:
        notes[version] = v_notes

    for sub in SUBSETS:
        n_hlas = len([h for h in shared if in_subset(h, sub)])
        for m in MODELS:
            vals = [v for h, v in tagged[m] if in_subset(h, sub)]
            ci = mean_ci(vals)
            rows.append({'version': version, 'subset': sub, 'model': m,
                         'alleles': n_hlas, 'n': ci['n'], 'mean': ci['mean'],
                         'ci_lower': ci['lo'], 'ci_upper': ci['hi']})
    if args.save_rows:
        for m in MODELS:
            for h, v in tagged[m]:
                per_epitope.append({'version': version, 'Label': h,
                                    'model': m, 'Ratio': v})

    print(f'[ok]   {version}: {len(shared)} alleles, {n_epitopes} epitopes')


# The three re-combinations of the released model's own two score sets.
for version, combine in DERIVED.items():
    tagged = {m: [] for m in MODELS}
    n_epitopes, n_alleles_used = 0, 0
    for hla in sorted(tables):
        a = derived_table(hla, combine)
        if a is None:
            continue
        n_alleles_used += 1
        n_epitopes += int((a['score'] == 1).sum())
        for m in MODELS:
            vals, _, _, _ = frank_ratios(a, m, hla)
            tagged[m] += [(hla, v) for v in vals]

    if not n_alleles_used:
        notes[version] = ['no allele had both released-weight parquets (all_aa and only_HLA_aa) in output_data']
        print(f'[skip] {version}: {notes[version][0]}')
        continue

    for sub in SUBSETS:
        n_hlas = len([h for h, _ in {k: 1 for k, _ in tagged[MODELS[0]]}.items()
                      if in_subset(h, sub)])
        for m in MODELS:
            vals = [v for h, v in tagged[m] if in_subset(h, sub)]
            ci = mean_ci(vals)
            rows.append({'version': version, 'subset': sub, 'model': m,
                         'alleles': n_hlas, 'n': ci['n'], 'mean': ci['mean'],
                         'ci_lower': ci['lo'], 'ci_upper': ci['hi']})
    if args.save_rows:
        for m in MODELS:
            for h, v in tagged[m]:
                per_epitope.append({'version': version, 'Label': h,
                                    'model': m, 'Ratio': v})

    print(f'[ok]   {version}: {n_alleles_used} alleles, {n_epitopes} epitopes')

if not rows:
    raise SystemExit('no variant could be scored')

summary = pd.DataFrame(rows)


# =====================================================================================
#   4) The table
# =====================================================================================
if args.sort_by not in MODELS:
    raise SystemExit(f'--sort-by must be one of {MODELS}')

for sub in SUBSETS:
    tab = summary[summary['subset'] == sub]
    if tab.empty:
        continue

    order = (tab[tab['model'] == args.sort_by]
             .sort_values('mean', ascending=False)['version'].tolist())
    order += [v for v in tab['version'].unique() if v not in order]

    n_alleles = int(tab['alleles'].max())
    print(f'\n===== {sub}: mean AUC with 95% CI by ablation variant '
          f'({n_alleles} alleles) =====')
    print(f'(ordered by {args.sort_by.strip()}, highest first)')

    header = (f'{"variant":<18} {"n":>5}  '
              + '  '.join(f'{m.strip():^26}' for m in MODELS))
    print(header)
    print('-' * len(header))
    for v in order:
        g = tab[tab['version'] == v].set_index('model')
        n = int(g['n'].max())
        cells = []
        for m in MODELS:
            if m not in g.index or not np.isfinite(g.loc[m, 'mean']):
                cells.append(' ' * 26)
                continue
            r = g.loc[m]
            cells.append(f'{r["mean"]:.4f} [{r["ci_lower"]:.4f}, {r["ci_upper"]:.4f}]'
                         .center(26))
        print(f'{v:<18} {n:>5}  ' + '  '.join(cells))

if notes:
    print('\nnotes')
    for version, ns in notes.items():
        for n in ns:
            print(f'  [{version}] {n}')

out_csv = os.path.join(OUTPUT_DIR, 'ablation_summary.csv')
summary.to_csv(out_csv, index=False)
print(f'\n[out]  {out_csv}')

if args.save_rows and per_epitope:
    p = os.path.join(OUTPUT_DIR, 'ablation_per_epitope.csv')
    pd.DataFrame(per_epitope).to_csv(p, index=False)
    print(f'[out]  {p}')


# =====================================================================================
#   Manuscript table
# =====================================================================================
import os as _os, sys as _sys                                      # noqa: E402
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import manuscript_tables as mt                                     # noqa: E402

print(mt.banner('S11', 'Ablation analysis of MHCIIFold-GNN across allele subsets'))
print(mt.table_s11(summary, model=args.sort_by))
