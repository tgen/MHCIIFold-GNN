"""
MHCIIFold-GNN -- EFFECT OF UNEXPECTED PEPTIDE ORIENTATION
=========================================================

AlphaFold3 sometimes places a peptide in the binding groove the wrong way
round. An epitope is scored from several 9mer windows, and `% Unexpected` is
the fraction of its windows that came out in the unexpected orientation. If
those predictions are what the structure-based models get wrong, the models
should do better on the epitopes with a low fraction.

This sweeps a threshold t over that fraction. At each t only the epitopes with

    % Unexpected <= t

are kept, and every model is re-scored on that subset. t = 0 keeps only the
epitopes whose windows were all oriented as expected; t = 1 keeps everything,
so the last row reproduces the headline numbers.

NetMHCIIpan is sequence-based and never sees a structure, so its curve is the
control: if the structure-based models improve at low t while NetMHCIIpan does
not, orientation is the reason. Three models are compared -- NetMHCIIpan,
MHCIIFold-GNN and FCM -- and the combination is left out, since mixing a
structure-based score with a sequence-based one would blur exactly the contrast
this table is after. `--models` with no names brings every model back in.

Thresholds that keep exactly the same epitopes as the previous one are dropped,
since they would repeat the row unchanged. Within each row the model with the
highest mean AUC is marked.

WHAT IT READS
-------------
    the evaluate_on_test_set.py pickle          per-epitope AUC rows
    input_data/epitope_unexpected_orientation.csv   Label, Original, % Unexpected

COMMAND LINE
------------
    python orientation_threshold_analysis.py [--step 0.05] [--min-pairs 2]
                                             [--models A B ...] [--plot]
                                             [--n-hlas N] [--model-seed S]
                                             [--results PATH]

OUTPUT
------
    orientation_threshold_analysis.csv in output_data/ -- one row per
    (subset, threshold, model)
    orientation_threshold_<subset>.png -- the CI plot, with --plot

NOTE ON PATHS: the orientation CSV is read from input_data/; the
evaluate_on_test_set.py pickle and every output live in output_data/. Both
folders sit next to this script.
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

ORIENTATION_CSV = os.path.join(INPUT_DIR, 'epitope_unexpected_orientation.csv')
FILTER_COL = '% Unexpected'
PAIR = ['Label', 'Original']

# Model display order, as in evaluate_on_test_set.py.
CUSTOM_ORDER = [' NetMHCIIPan', 'FCM', 'MHCIIFold-GNN', 'MHCIIFold-GNN+NetMHCIIPan']
COLORS = {' NetMHCIIPan': '#4C78A8', 'MHCIIFold-GNN': '#54A24B',
          'FCM': '#F58518', 'MHCIIFold-GNN+NetMHCIIPan': '#B279A2'}

SUBSETS = ['DRB1', 'Non-DRB1', 'All']

# The three models the table compares. The combination is left out on purpose:
# the question here is whether the STRUCTURE-based models suffer when the
# predicted orientation is wrong, with sequence-based NetMHCIIpan as the
# control. --models overrides this; --models '' uses every model present.
TABLE_MODELS = [' NetMHCIIPan', 'MHCIIFold-GNN', 'FCM']

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--step', type=float, default=0.05,
                    help='threshold step from 0 to 1 (default 0.05)')
parser.add_argument('--min-pairs', type=int, default=2,
                    help='a threshold needs at least this many epitopes (default 2)')
parser.add_argument('--models', nargs='*', default=None,
                    help=f'models to compare (default: {TABLE_MODELS}). '
                         f'Pass with no names to use every model present.')
parser.add_argument('--plot', action='store_true', help='draw the CI plots')
parser.add_argument('--n-hlas', type=int, default=32,
                    help='allele-panel size of the run to read (default 32)')
parser.add_argument('--model-seed', type=int, default=3,
                    help='replicate of the run to read (default 3)')
parser.add_argument('--results', default=None,
                    help='path to the evaluate_on_test_set.py pickle')
args = parser.parse_args()

RESULTS_PKL = args.results or os.path.join(
    OUTPUT_DIR, 'test_14_pepseq_hlas_fixed',
    f'test_results_nhlas{args.n_hlas}_seed{args.model_seed}.pkl')

if not args.plot:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402


# =====================================================================================
#   1) Per-epitope AUCs
# =====================================================================================
if not os.path.exists(RESULTS_PKL):
    raise SystemExit(f'results pickle not found: {RESULTS_PKL}\n'
                     f'Run evaluate_on_test_set.py first, or pass --results.')

with open(RESULTS_PKL, 'rb') as f:
    payload = pickle.load(f)

# 'everything' holds Label / Original / Ratio / df, with Ratio ALREADY flipped
# to an AUC (higher is better) by evaluate_on_test_set.py.
everything_df = payload['everything'].copy()
everything_df['Original'] = everything_df['Original'].astype(str).str.strip()
everything_df['Label'] = everything_df['Label'].astype(str).str.strip()

# The repo spells the models ' NetMHCIIPan'; a results file may spell the same
# model 'NetMHCIIpan'. Resolve every constant against the names actually present.
_key = lambda m: str(m).replace(' ', '').lower()
_present = {_key(m): m for m in everything_df['df'].unique()}
canon = lambda m: _present.get(_key(m), m)
CUSTOM_ORDER = [canon(m) for m in CUSTOM_ORDER]
COLORS = {canon(k): v for k, v in COLORS.items()}
TABLE_MODELS = [canon(m) for m in TABLE_MODELS]

# --models absent -> the three table models; --models with no names -> all.
wanted = TABLE_MODELS if args.models is None else [canon(m) for m in args.models]
if wanted:
    missing = set(wanted) - set(everything_df['df'])
    if missing:
        raise SystemExit(f'models not in the results: {sorted(missing)}\n'
                         f'present: {sorted(everything_df["df"].unique())}')
    everything_df = everything_df[everything_df['df'].isin(wanted)]

print(f'[in]   {RESULTS_PKL}')
print(f'[in]   {len(everything_df)} rows, {everything_df["Label"].nunique()} alleles, '
      f'models: {sorted(everything_df["df"].unique())}')


# =====================================================================================
#   2) The unexpected-orientation fraction
# =====================================================================================
if not os.path.exists(ORIENTATION_CSV):
    raise SystemExit(f'orientation table not found: {ORIENTATION_CSV}\n'
                     f'See input_data/required_input_files.txt.')

orient = pd.read_csv(ORIENTATION_CSV)
missing = {*PAIR, FILTER_COL} - set(orient.columns)
if missing:
    raise SystemExit(f'{ORIENTATION_CSV}: missing columns {sorted(missing)}; '
                     f'it has {list(orient.columns)}')

orient = orient[PAIR + [FILTER_COL]].copy()
orient['Label'] = orient['Label'].astype(str).str.strip()
orient['Original'] = orient['Original'].astype(str).str.strip()
orient = orient.drop_duplicates(subset=PAIR)          # so the merge cannot fan out

# The fraction is expected on 0-1. A table on 0-100 would silently keep
# everything at every threshold, so it is rescaled rather than misread.
if orient[FILTER_COL].max() > 1.5:
    print(f'[orient] {FILTER_COL} looks like 0-100, dividing by 100')
    orient[FILTER_COL] = orient[FILTER_COL] / 100.0

n_before = len(everything_df)
everything_df = everything_df.merge(orient, on=PAIR, how='left')
assert len(everything_df) == n_before, 'the orientation merge changed the row count'

# Epitopes split into plan-B classes are stored as PEPTIDE_1, PEPTIDE_2. If the
# orientation table lists the unsplit peptide, those rows miss; retry on the
# stripped name for the ones that did.
unmatched = everything_df[FILTER_COL].isna()
if unmatched.any():
    stripped = (everything_df.loc[unmatched, 'Original']
                .str.replace(r'_\d+$', '', regex=True))
    lookup = orient.set_index(PAIR)[FILTER_COL]
    keys = pd.MultiIndex.from_arrays([everything_df.loc[unmatched, 'Label'], stripped])
    filled = lookup.reindex(keys).to_numpy()
    everything_df.loc[unmatched, FILTER_COL] = filled
    n_fixed = int(np.sum(~pd.isna(filled)))
    if n_fixed:
        print(f'[orient] {n_fixed} rows matched after stripping the class suffix')

n_null = int(everything_df[FILTER_COL].isna().sum())
n_pairs_null = int(everything_df.loc[everything_df[FILTER_COL].isna(), PAIR]
                   .drop_duplicates().shape[0])
if n_null:
    print(f'[orient][warn] {n_pairs_null} (epitope, allele) pairs have no '
          f'{FILTER_COL} and are left out of every threshold')

unexp = everything_df.dropna(subset=[FILTER_COL]).groupby(PAIR)[FILTER_COL].first()
print(f'[orient] {len(unexp)} epitopes with a fraction, '
      f'min {unexp.min():.3f}, median {unexp.median():.3f}, max {unexp.max():.3f}')


# =====================================================================================
#   3) The threshold sweep
# =====================================================================================
def mean_ci(series, confidence=0.95):
    """Mean with a normal-approximation confidence interval."""
    s = series.dropna()
    n = len(s)
    mean = s.mean()
    h = (stats.sem(s) * stats.norm.ppf((1 + confidence) / 2.0)) if n > 1 else 0.0
    return mean, mean - h, mean + h


def subset_mask(df, name):
    is_drb1 = df['Label'].str.startswith('DRB1')
    if name == 'DRB1':
        return is_drb1
    if name == 'Non-DRB1':
        return ~is_drb1
    return pd.Series(True, index=df.index)


thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.step), 4)
models = [m for m in CUSTOM_ORDER if m in set(everything_df['df'])]
models += [m for m in everything_df['df'].unique() if m not in models]

rows = []
for sub_name in SUBSETS:
    d = everything_df[subset_mask(everything_df, sub_name)]
    u = d.dropna(subset=[FILTER_COL]).groupby(PAIR)[FILTER_COL].first()
    if u.empty:
        print(f'[warn] subset {sub_name!r} has no epitope with a fraction, skipped')
        continue

    last_n = None
    for t in thresholds:
        keep = u.index[u <= t]
        if len(keep) < args.min_pairs:
            continue
        # A threshold that keeps the same epitopes as the one before would
        # repeat the row unchanged, so only changes are reported.
        if last_n is not None and len(keep) == last_n:
            continue
        last_n = len(keep)

        kept = d.set_index(PAIR).loc[keep].reset_index()
        for m in models:
            vals = kept.loc[kept['df'] == m, 'Ratio']
            if vals.dropna().empty:
                continue
            mean, lo, hi = mean_ci(vals)
            rows.append({'subset': sub_name, 'threshold': float(t), 'df': m,
                         'n': int(vals.dropna().shape[0]),
                         'mean': mean, 'ci_lower': lo, 'ci_upper': hi})

if not rows:
    raise SystemExit('no threshold retained enough epitopes -- check the '
                     f'{FILTER_COL} column')

summary = pd.DataFrame(rows)


# =====================================================================================
#   4) The table
# =====================================================================================
def fmt(mean, lo, hi, best):
    cell = f'{mean:.3f} [{lo:.3f}, {hi:.3f}]'
    return f'*{cell}*' if best else f' {cell} '


for sub_name in SUBSETS:
    tab = summary[summary['subset'] == sub_name]
    if tab.empty:
        continue

    print(f'\n===== {sub_name}: mean AUC with 95% CI by orientation threshold =====')
    print('(epitopes kept: % Unexpected <= threshold; '
          '*starred* = highest mean in the row)')

    present = [m for m in models if m in set(tab['df'])]
    header = f'{"thresh":>7} {"n":>5}  ' + '  '.join(f'{m.strip():^26}' for m in present)
    print(header)
    print('-' * len(header))

    for t, grp in tab.groupby('threshold'):
        g = grp.set_index('df')
        best = g['mean'].idxmax()
        n = int(g['n'].max())
        cells = []
        for m in present:
            if m not in g.index:
                cells.append(' ' * 26)
                continue
            r = g.loc[m]
            cells.append(f'{fmt(r["mean"], r["ci_lower"], r["ci_upper"], m == best):^26}')
        print(f'{t:>7.2f} {n:>5}  ' + '  '.join(cells))

out_csv = os.path.join(OUTPUT_DIR, 'orientation_threshold_analysis.csv')
summary.to_csv(out_csv, index=False)
print(f'\n[out]  {out_csv}')


# =====================================================================================
#   5) The CI plot
# =====================================================================================
if args.plot:
    for sub_name in SUBSETS:
        tab = summary[summary['subset'] == sub_name]
        if tab.empty:
            continue
        ts = sorted(tab['threshold'].unique())
        present = [m for m in models if m in set(tab['df'])]
        offsets = np.linspace(-0.2, 0.2, max(len(present), 1))

        fig, ax = plt.subplots(figsize=(max(10, len(ts) * 1.3), 6))
        for m, dx in zip(present, offsets):
            s = tab[tab['df'] == m].set_index('threshold')
            xs = [i + dx for i, t in enumerate(ts) if t in s.index]
            rr = [s.loc[t] for t in ts if t in s.index]
            ax.errorbar(xs, [r['mean'] for r in rr],
                        yerr=[[r['mean'] - r['ci_lower'] for r in rr],
                              [r['ci_upper'] - r['mean'] for r in rr]],
                        fmt='o', color=COLORS.get(m), capsize=3, markersize=5,
                        elinewidth=1.2, label=m.strip())

        ns = tab.groupby('threshold')['n'].max()
        top = ax.get_ylim()[1]
        for i, t in enumerate(ts):
            ax.annotate(f'n={int(ns.loc[t])}', (i, top), ha='center', va='bottom',
                        fontsize=8, color='0.4', annotation_clip=False)

        ax.set_xticks(range(len(ts)))
        ax.set_xticklabels([f'{t:g}' for t in ts])
        ax.set_xlabel('% Unexpected threshold  (epitopes kept: % Unexpected <= t)')
        ax.set_ylabel('Mean AUC (95% CI)')
        ax.set_title(sub_name, fontsize=13, fontweight='bold', pad=22)
        ax.grid(axis='y', alpha=0.3)
        for i in range(len(ts) - 1):
            ax.axvline(i + 0.5, color='0.9', lw=0.8, zorder=0)
        ax.legend(frameon=False, ncol=len(present), loc='upper right')
        ax.margins(x=0.02)
        fig.tight_layout()
        path = os.path.join(OUTPUT_DIR, f'orientation_threshold_{sub_name}.png')
        fig.savefig(path, dpi=200, bbox_inches='tight')
        print(f'[out]  {path}')
        plt.show()
        plt.close(fig)


# =====================================================================================
#   Manuscript table
# =====================================================================================
import os as _os, sys as _sys                                      # noqa: E402
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import manuscript_tables as mt                                     # noqa: E402

# The per-epitope ratios come from the pickle already computed, so the
# denominator is whichever one evaluate_on_test_set.py used: the negatives.
print(mt.banner('S10', 'Effect of unexpected peptide orientation on predictive '
                       'performance'))
print(mt.table_s10(summary, models=wanted))
