"""Learning curve: test AUC as the training panel grows.

Two sweeps, reported side by side on the held-out test set.

  MHCIIFold-GNN        trained on panels of 15, 20, 24 and 34 HLAs, five
                       seeds each (10, 20, 30, 40, 50).

  NetMHCIIpan-rebuilt  a NetMHCIIpan model retrained on each panel. It has no
                       seed axis: 15 model configurations (hidden dim 20/40/60
                       x seed 0-4) are trained per panel and their predicted
                       scores are AVERAGED into one ensemble score, which is
                       then scored once. Panels whose runs collapsed average
                       only the models that trained (see TRAINED_MODELS).

Both are evaluated at the epoch chosen on VALIDATION, never on test. That
choice was made once, when the sweeps were run, and is now FROZEN IN THE
SHIPPED FILES rather than recomputed here:

  1. every run folder in input_data/learning_curve/ holds exactly ONE
     checkpoint, and its filename carries the epoch that validation picked
     -- an epoch PAIR for the GNN (one folder per aa_set), a single test
     epoch for each NetMHCIIpan model;
  2. this script reads those epochs off the filenames and scores the test
     set by running the peptides through the checkpoints themselves.

So no validation sweep, and no precomputed score file, is needed to
reproduce the curve. Scores are computed here, from the weights.

THE TWO KINDS OF NetMHCIIpan RUN FOLDER
---------------------------------------
A run folder is named

    netmhciipan_model_<II>_14_pepseq_hlas_fixed_<tag>_hd<H>_seed<S>_new_split

and <tag> comes in two shapes, which carry DIFFERENT training panels while the
files INSIDE them share identical names:

    <N>netmhciipan_hlas          exactly N netmhciipan alleles
    <N>netmhciipan_hlas_999      the base panel (original 20 + every DP/DQ
    999netmhciipan_hlas          allele) and, for N != 999, N-20 extensions

So the panel cannot be read from a file name -- it is the folder that decides.
Panels 1, 6, 10 and 20 exist only in the first shape; 999 and 21..31 are taken
from the '999' shape, which is the one these results use.

WHAT IT READS
-------------
  MHCIIFold-GNN (scored from weights; no validation data, no score parquets)
    input_data/learning_curve/gnn_results/<run>/train_GNN_model_epoch<E>_*.pth
    input_data/<HLA>_graphs_th5.pkl            (the same graphs as the main test)

  NetMHCIIpan-rebuilt (scored from weights; no validation data, no prediction CSVs)
    input_data/learning_curve/netmhciipan_rebuilt/<run>/<run>_epoch<NNN>.pt
    input_data/pseudosequence.2023.dat

  Both
    output_data/<HLA>_test_final.csv
    input_data/known_epitopes_per_allele.csv

WHAT IT PRINTS
--------------
    per subset (DRB1, non-DRB1, all): MHCIIFold-GNN per panel over its seeds,
    and NetMHCIIpan-rebuilt per panel

WHAT IT WRITES
--------------
    learning_curve_gnn_per_seed.csv, learning_curve_gnn_summary.csv,
    learning_curve_nmp.csv   in output_data/

USAGE
-----
    python learning_curve_summary.py [--subset SUB]
                                     [--keep-failed] [--skip-gnn] [--skip-nmp]

NOTE ON PATHS: the sweeps live outside the repo, so their roots are arguments.
known_epitopes_per_allele.csv is read from input_data/, the per-allele test
tables and every output from output_data/.
"""

import argparse
import glob
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protein_assignment as pa  # noqa: E402

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

# The learning-curve sweeps stay where they were produced: they are too large
# to ship in input_data/. Each is overridable on the command line.

VERSION = 'baseline'
GNN_LABEL = 'MHCIIFold-GNN-new'
NMP_LABEL = 'Netmhciipan-rebuilt'
NMP_SCORE_COL = 'nmp_rebuilt_score'

# The sweep definitions live in lc_defs so the parallel workers in
# score_unit.py use the exact same panels, seeds, failed runs and
# folder names. A second copy here is what let FAILED_RUNS drift.
from lc_defs import (FIXED_PEPSEQ_HLAS, FULL_DP_DQ_N, GNN_PANELS,
                     GNN_SEEDS, AA_SETS, FAILED_RUNS, NMP_PANELS,
                     nmp_model_config, nmp_run_name, gnn_run_name)

SUBSETS = ['DRB1', 'non-DRB1', 'all']

# Model selection is made on the DRB1 validation alleles ONLY, and the epoch
# pair it picks is then applied unchanged to all three reported subsets. The
# subset being reported must never change which epoch was chosen, or DRB1,
# non-DRB1 and Full would each be scored at a different checkpoint and would
# not be comparable.
SELECTION_SUBSET = 'DRB1'



# =====================================================================================
#   1) Command line
# =====================================================================================
parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--scores-dir', default=None,
                    help='read scores from this cache instead of loading models; '
                         'score_unit.py fills it, one file per sweep unit. A unit '
                         'with no cache file is scored here as usual.')
parser.add_argument('--subset', default=None, choices=SUBSETS,
                    help='score only this allele subset (default: all three)')
parser.add_argument('--keep-failed', action='store_true',
                    help='keep the (panel, seed) runs whose training collapsed')
parser.add_argument('--skip-gnn', action='store_true', help='skip the GNN sweep')
parser.add_argument('--gnn-level', default='metric', choices=('metric', 'score'),
                    help="where the GNN seeds are averaged. 'metric' (default, "
                         "the published behaviour) computes an AUC per seed and "
                         "averages those. 'score' averages the seeds' scores "
                         "first and computes ONE AUC, which is how the "
                         "NetMHCIIpan arm beside it has always worked and how "
                         "the main --ensemble run works.")
parser.add_argument('--gnn-seeds-per-panel', type=int, default=None,
                    help='OFF by default, and normally left off: every panel '
                         'ensembles all of its own surviving seeds. Set it only '
                         'to force the same number of seeds at every panel (the '
                         'lowest-numbered ones); panels with fewer are skipped.')
parser.add_argument('--no-seed0-in-curve', '--no-released-in-curve',
                    dest='no_released_in_curve', action='store_true',
                    help='drop seed0 (the packaged pair) from the 34-HLA point '
                         'of the '
                         'score-level GNN curve. By default it is included, so '
                         'that point ensembles exactly the members the main '
                         '--ensemble run uses and the two agree.')
parser.add_argument('--skip-nmp', action='store_true', help='skip the NetMHCIIpan sweep')
args = parser.parse_args()

SUBSETS_RUN = [args.subset] if args.subset else SUBSETS


# =====================================================================================
#   2) Scoring, identical to the notebook
# =====================================================================================
known_path = os.path.join(INPUT_DIR, 'known_epitopes_per_allele.csv')
if not os.path.exists(known_path):
    raise SystemExit(f'not found: {known_path}\nSee input_data/required_input_files.txt.')
known_epitopes = pd.read_csv(known_path)


def mean_ci(series, confidence=0.95):
    n = len(series)
    mean = series.mean()
    h = stats.sem(series) * stats.norm.ppf((1 + confidence) / 2.) if n > 1 else 0
    return pd.Series({'mean': mean, 'ci_lower': mean - h, 'ci_upper': mean + h})


def rank_normalise(series):
    r = series.rank(method='average', ascending=True)
    return r / r.max()


def comparison_set(group):
    """The rows the epitope is ranked against: the decoys only.

    The frank ratio divides by the number of negatives in the group. The
    epitope is in neither the count nor the denominator, so a perfect epitope
    scores 0 and an AUC of 1.
    """
    return group[group['score'] == 0]


def compute_ratios(grouped, score_col, hla, ratios):
    """Within-group frank ratio, exactly as the notebook computes it.

    The other known epitopes of this allele are removed from a group so a second
    true binder cannot act as a decoy. The epitope is then ranked within its
    whole group: it stays in the comparison set and in its own denominator, and
    a decoy tied with it counts against it (`<=`). Same rule as
    evaluate_on_test_set.py and ablation_summary.py.
    """
    hla_name = f'DRB1_{hla}' if len(hla) == 4 else hla
    others_all = known_epitopes.loc[known_epitopes['HLA'] == hla_name, 'Original']

    for original, group in grouped:
        score_1_row = group[group['score'] == 1]
        others = others_all[others_all != original]

        if len(score_1_row) > 1:          # plan B: split into contiguous classes
            group = pa.sequence_reconstructer(group, original)
            for ccc, group2 in group.groupby('class'):
                s1 = group2[group2['score'] == 1]
                group2 = group2[~group2['AA'].isin(others)]
                if len(group2) == 0 or len(s1) == 0:
                    continue
                v = s1[score_col].iloc[0]
                if pd.isna(v):
                    continue
                comp2 = comparison_set(group2).dropna(subset=[score_col])
                if len(comp2) == 0:
                    continue
                ratios.append({'Label': hla, 'Original': f'{original}_{ccc}',
                               'Ratio': (comp2[score_col] <= v).sum() / len(comp2)})
            continue

        if len(score_1_row) == 0:
            continue
        v = score_1_row[score_col].iloc[0]
        if pd.isna(v):
            continue
        group = group[~group['AA'].isin(others)]
        if len(group) == 0:
            continue
        comp = comparison_set(group).dropna(subset=[score_col])
        if len(comp) == 0:
            continue
        ratios.append({'Label': hla, 'Original': original,
                       'Ratio': (comp[score_col] <= v).sum() / len(comp)})


def subset_of(df, name):
    is_drb1 = df['Label'].astype(str).str.contains('DRB1', na=False)
    if name == 'DRB1':
        return df[is_drb1]
    if name == 'non-DRB1':
        return df[~is_drb1]
    return df


def summarise(ratio_rows, sub_name):
    """Ratio rows -> (mean AUC, ci_lower, ci_upper, n) on one subset."""
    ev = pd.DataFrame(ratio_rows)
    if ev.empty:
        return None
    ev = subset_of(ev, sub_name)
    if ev.empty:
        return None
    auc = 1 - ev['Ratio']             # frank ratio -> AUC, higher is better
    ci = mean_ci(auc)
    return float(ci['mean']), float(ci['ci_lower']), float(ci['ci_upper']), len(auc)


# =====================================================================================
#   3) The test tables, one per allele, built once
# =====================================================================================
# DRB1_1503 is restricted to these two epitopes, as in every other script.
C1503 = ['TKLRELSELSLLSLYGIHKQ', 'GVLQGITSWGSEPCALPERP']


def load_test_tables():
    """HLA -> its <HLA>_test_final.csv, prepared the way the notebook prepares `a`."""
    out = {}
    for hla in pa.TEST_HLAS:
        path = os.path.join(OUTPUT_DIR, f'{hla}_test_final.csv')
        if not os.path.exists(path):
            continue
        a = pd.read_csv(path)
        a['AA'] = a['AA'].astype(str).str.strip() if 'AA' in a.columns else \
            a['Peptide'].astype(str).str.strip()
        a['Peptide'] = a['Peptide'].astype(str).str.strip()
        a['Original'] = a['Original'].astype(str).str.strip()
        if hla == 'DRB1_1503':
            a = a[a['Original'].isin(C1503)]
            if a.empty:
                continue
        out[hla] = a
    return out


base_a = load_test_tables()
if not base_a:
    raise SystemExit(f'no <HLA>_test_final.csv under {OUTPUT_DIR}')
print(f'[in]   {len(base_a)} allele(s) with a test table')
print(f'[in]   GNN seeds averaged at the {args.gnn_level} level'
      + (f', {args.gnn_seeds_per_panel} seed(s) per panel'
         if args.gnn_seeds_per_panel else ''))
if args.gnn_level == 'score':
    # Each panel ensembles every seed whose training did not collapse, so the
    # counts differ by panel. Printed so the caption can state them.
    _counts = {p: len([s for s in GNN_SEEDS
                       if args.keep_failed or (p, s) not in FAILED_RUNS])
               for p in GNN_PANELS}
    print('[in]   seeds ensembled per panel: '
          + ', '.join(f'{p}:{c}' for p, c in _counts.items() if c))


# =====================================================================================
#   4) MHCIIFold-GNN: best epoch pair on validation, then one test evaluation
# =====================================================================================
LC_GNN_DIR = os.path.join(INPUT_DIR, 'learning_curve', 'gnn_results')

RUN_STEM = ('netmhciipan_train_included_only_peptide_conf_meansigmoid_new_order'
            '_new_set{n}_with_nethmciipan_weights_{aa}_and_yes_res_con_FCM'
            '_14_pepseq_hlas_fixed_seed{s}')
_EPOCH_RE = re.compile(r'epoch0*(\d+)')


def gnn_run_dir(aa_set, n_hlas, seed):
    return os.path.join(LC_GNN_DIR, RUN_STEM.format(n=n_hlas, aa=aa_set, s=seed))


def gnn_checkpoint(aa_set, n_hlas, seed):
    """(path, epoch) of this run's single checkpoint, or (None, reason).

    The epoch comes from the checkpoint's own filename. No parquet is read,
    opened or needed: the shipped run folders may still contain the score
    parquets from the original sweep, but nothing here uses them.
    """
    d = gnn_run_dir(aa_set, n_hlas, seed)
    found = [(f, int(_EPOCH_RE.search(os.path.basename(f)).group(1)))
             for f in sorted(glob.glob(os.path.join(d, '*.pth')))
             if _EPOCH_RE.search(os.path.basename(f))]
    if len(found) == 1:
        return found[0]
    if not found:
        return None, f'no checkpoint in {d}'
    return None, (f'{len(found)} checkpoints in {d}: '
                  f'epochs {sorted(e for _, e in found)}')


def gnn_best_epoch_pairs(sub_name=SELECTION_SUBSET):
    """(panel, seed) -> (epoch_all_aa, epoch_only_HLA_aa).

    The pair is no longer recomputed on validation. Each shipped run folder
    holds exactly one checkpoint, and its epoch IS the choice made on the DRB1
    validation alleles when the sweep was run, so reading it off that
    filename preserves the selection without shipping the validation sweep.
    """
    out = {}
    for n_hlas in GNN_PANELS:
        for seed in GNN_SEEDS:
            ca, ea = gnn_checkpoint('all_aa', n_hlas, seed)
            co, eo = gnn_checkpoint('only_HLA_aa', n_hlas, seed)
            if ca is not None and co is not None:
                out[(n_hlas, seed)] = (ea, eo)
    return out


_GNN_CACHE = {}
_GNN_PREFETCHED = set()


def _cache_path(kind, *parts):
    """The file score_unit.py writes for one unit, or None if no cache dir."""
    if not args.scores_dir:
        return None
    import score_unit
    return os.path.join(args.scores_dir, score_unit.cache_name(kind, *parts))


def _load_cached(kind, key, *parts):
    """Fill _GNN_CACHE[key] from the cache file if it is there. -> bool"""
    path = _cache_path(kind, *parts)
    if not path or not os.path.exists(path):
        return False
    with open(path, 'rb') as f:
        payload = pickle.load(f)
    scores, why = payload.get('scores'), payload.get('reason')
    _GNN_CACHE[key] = (scores, why) if scores else (None, why or 'empty cache file')
    return True


def _peptides_of(hla):
    return list(dict.fromkeys(base_a[hla]['AA'].astype(str).str.strip()))


def _prefetch_gnn(aa_set):
    """Score every run of one aa_set in a single pass over the alleles.

    The graphs depend only on (cfg, aa_set), never on which run's weights are
    being applied, so they are built once here and shared by all ~16 runs
    rather than rebuilt per checkpoint.
    """
    import ablation_scoring as ab

    want, from_cache = {}, 0
    for n_hlas in GNN_PANELS:
        for seed in GNN_SEEDS:
            if (n_hlas, seed) in FAILED_RUNS and not args.keep_failed:
                continue
            if _load_cached('s12gnn', (aa_set, n_hlas, seed),
                            f'n{n_hlas}', f'seed{seed}', aa_set):
                from_cache += 1
                continue
            ckpt, epoch = gnn_checkpoint(aa_set, n_hlas, seed)
            if ckpt is None:
                _GNN_CACHE[(aa_set, n_hlas, seed)] = (None, epoch)   # epoch = reason
            else:
                want[(n_hlas, seed)] = ckpt
    if from_cache:
        print(f'   [gnn/{aa_set}] {from_cache} run(s) read from --scores-dir',
              flush=True)

    scored = ab.score_checkpoints(list(want.values()), INPUT_DIR, ab.CFG[VERSION],
                                  aa_set, sorted(base_a), _peptides_of,
                                  tag=f'gnn/{aa_set}')
    for key, ckpt in want.items():
        got = scored.get(ckpt)
        _GNN_CACHE[(aa_set,) + key] = ((got, None) if got
                                       else (None, 'no allele could be scored'))
    _GNN_PREFETCHED.add(aa_set)


def gnn_scores(aa_set, n_hlas, seed):
    """HLA -> Series(AA -> score) for one run, scored from its checkpoint."""
    if aa_set not in _GNN_PREFETCHED:
        _prefetch_gnn(aa_set)
    return _GNN_CACHE.get((aa_set, n_hlas, seed), (None, 'run not in the sweep'))


# The packaged pair is a model of the 34-allele panel (seed 3), trained on the
# same data as that panel's sweep seeds. It is not a sweep run, so it has no run
# folder and cannot come through gnn_scores(); its scores are read from the
# parquets test_mhciifold_gnn.py wrote instead. Including it at this panel makes
# the last point of the score-level curve ensemble the same five members as the
# main --ensemble run, so Table S12's final GNN cell and the headline agree.
RELEASED_PANEL = 34
RELEASED_ID = 'seed0'          # the packaged pair, labelled as a seed
_RELEASED_CACHE = {}


def released_scores(aa_set, hla):
    """AA -> GeoMean for the packaged pair on one allele, or None if absent."""
    key = (aa_set, hla)
    if key in _RELEASED_CACHE:
        return _RELEASED_CACHE[key]
    hqq = hla[5:] if hla.startswith('DRB1_') else hla
    path = os.path.join(OUTPUT_DIR,
                        f'{hqq}_epitope_test_released_{aa_set}.parquet')
    out = None
    if os.path.exists(path):
        df = pd.read_parquet(path)[['AA', 'GeoMean']]
        df['AA'] = df['AA'].astype(str).str.strip()
        out = df.drop_duplicates(subset='AA', keep='first').set_index('AA')['GeoMean']
    _RELEASED_CACHE[key] = out
    return out


def released_score_column(hla, a):
    """The packaged pair's score on one allele's table, as a seed's would be."""
    g_all = released_scores('all_aa', hla)
    g_only = released_scores('only_HLA_aa', hla)
    if g_all is None or g_only is None:
        return None
    return (rank_normalise(a['AA'].map(g_all))
            * rank_normalise(a['AA'].map(g_only))) ** (1 / 2)


def member_order(members):
    """Seeds ascending, then seed0, so mixed sets stay sortable."""
    return sorted(members, key=lambda m: (m == RELEASED_ID, str(m)))


def panel_seeds(n_hlas, best):
    """The seeds of one panel that are usable and have a run folder.

    --gnn-seeds-per-panel truncates every panel to the same number, lowest
    seed first. Without it a score-level curve would ensemble 4 models at one
    panel and 3 at the next, and since ensembling more models helps, part of
    the curve's shape would be ensemble size rather than training-set size.
    """
    seeds = [s for s in GNN_SEEDS
             if (args.keep_failed or (n_hlas, s) not in FAILED_RUNS)
             and (n_hlas, s) in best]
    k = args.gnn_seeds_per_panel
    if k is not None:
        seeds = sorted(seeds)[:k] if len(seeds) >= k else []
    return seeds


def gnn_score_column(hla, a, n_hlas, seed):
    """One seed's MHCIIFold-GNN score on one allele's table, or None.

    Rank-normalised within this allele's table before the two aa sets are
    combined, as everywhere else in the pipeline.
    """
    s_all, _ = gnn_scores('all_aa', n_hlas, seed)
    s_only, _ = gnn_scores('only_HLA_aa', n_hlas, seed)
    if s_all is None or s_only is None:
        return None
    g_all, g_only = s_all.get(hla), s_only.get(hla)
    if g_all is None or g_only is None:
        return None
    return (rank_normalise(a['AA'].map(g_all))
            * rank_normalise(a['AA'].map(g_only))) ** (1 / 2)


def run_gnn_score_level(sub_name, best):
    """One AUC per panel, from the seeds' AVERAGED scores.

    The seeds are treated as one ensemble: their scores are averaged per
    peptide and the frank ratio is computed once on that average. This is the
    same estimator the NetMHCIIpan arm has always used (it averages its 15
    models' predicted_score and scores the result once) and the same one the
    main --ensemble run uses, so the two columns of Table S12 and the headline
    all finally measure the same thing.

    There is no seed spread to report here: the ensemble is one predictor, so
    the interval is the epitope-level CI of that predictor.
    """
    rows = []
    for n_hlas in GNN_PANELS:
        seeds = panel_seeds(n_hlas, best)
        if not seeds:
            print(f'   [gnn] panel={n_hlas}: skipped -- no usable seed'
                  + (f' (need {args.gnn_seeds_per_panel})'
                     if args.gnn_seeds_per_panel else ''))
            continue

        ratios, n_hla_ok, used_seeds = [], 0, set()
        for hla, a in base_a.items():
            cols = {}
            for seed in seeds:
                col = gnn_score_column(hla, a, n_hlas, seed)
                if col is not None:
                    cols[seed] = col
            if n_hlas == RELEASED_PANEL and not args.no_released_in_curve:
                col = released_score_column(hla, a)
                if col is not None:
                    cols[RELEASED_ID] = col
            if not cols:
                continue
            used_seeds |= set(cols)
            t = a.copy()
            # The members averaged BEFORE ranking: one score, one AUC.
            t['min_value_new'] = pd.DataFrame(cols).mean(axis=1)
            compute_ratios(t.groupby('Original'), 'min_value_new', hla, ratios)
            n_hla_ok += 1

        if not ratios:
            print(f'   [gnn] panel={n_hlas}: skipped -- no allele could be scored')
            continue
        sc = summarise(ratios, sub_name)
        if sc is None:
            continue
        m, lo, hi, n = sc
        # seed=-1 marks an ensembled row, so the per-seed CSV stays readable.
        rows.append({'subset': sub_name, 'n_hlas': n_hlas, 'seed': -1,
                     'n_members': len(used_seeds),
                     'members': ','.join(str(s) for s in member_order(used_seeds)),
                     'n_alleles': n_hla_ok, 'n_epitopes': n,
                     'mean': m, 'ci_lower': lo, 'ci_upper': hi})
        print(f'   [gnn] {sub_name:9s} panel={n_hlas:3d} ENSEMBLE of '
              f'{len(used_seeds)} member(s) {member_order(used_seeds)} '
              f'n={n:4d} mean={m:.6f}', flush=True)
    return rows


def run_gnn(sub_name):
    # Note the argument is NOT passed on: the epoch pair comes from the DRB1
    # validation alleles for every reported subset.
    best = gnn_best_epoch_pairs()
    if args.gnn_level == 'score':
        return run_gnn_score_level(sub_name, best)

    # The metric path is left exactly as published: it iterates every seed and
    # applies its own guards, so --gnn-seeds-per-panel (a score-level concern)
    # cannot perturb a number that is already in the manuscript.
    rows, missing = [], []

    for n_hlas in GNN_PANELS:
        for seed in GNN_SEEDS:
            if (n_hlas, seed) in FAILED_RUNS and not args.keep_failed:
                continue
            if (n_hlas, seed) not in best:
                missing.append((n_hlas, seed, 'no pruned run folder'))
                continue
            ep_all, ep_only = best[(n_hlas, seed)]

            s_all, why_a = gnn_scores('all_aa', n_hlas, seed)
            s_only, why_b = gnn_scores('only_HLA_aa', n_hlas, seed)
            if s_all is None or s_only is None:
                missing.append((n_hlas, seed, why_a or why_b))
                continue

            ratios, n_hla_ok = [], 0
            for hla, a in base_a.items():
                g_all, g_only = s_all.get(hla), s_only.get(hla)
                if g_all is None or g_only is None:
                    continue
                t = a.copy()
                # Rank-normalised within this allele's table before
                # combining, as elsewhere in the pipeline.
                t['_all'] = rank_normalise(t['AA'].map(g_all))
                t['_only'] = rank_normalise(t['AA'].map(g_only))
                t['min_value_new'] = (t['_all'] * t['_only']) ** (1 / 2)
                compute_ratios(t.groupby('Original'), 'min_value_new', hla, ratios)
                n_hla_ok += 1

            if not ratios:
                missing.append((n_hlas, seed, 'no allele could be scored'))
                continue
            sc = summarise(ratios, sub_name)
            if sc is None:
                continue
            m, lo, hi, n = sc
            rows.append({'subset': sub_name, 'n_hlas': n_hlas, 'seed': seed,
                         'epoch_all_aa': ep_all, 'epoch_only_HLA_aa': ep_only,
                         'n_alleles': n_hla_ok, 'n_epitopes': n,
                         'mean': m, 'ci_lower': lo, 'ci_upper': hi})
            print(f'   [gnn] {sub_name:9s} panel={n_hlas:3d} seed={seed:3d} '
                  f'epochs=({ep_all},{ep_only}) n={n:4d} mean={m:.6f}', flush=True)

    for n_hlas, seed, why in missing:
        print(f'   [gnn] panel={n_hlas} seed={seed}: skipped -- {why}')
    return rows


# =====================================================================================
#   5) NetMHCIIpan-rebuilt: best epoch per model, ensemble, one test evaluation
# =====================================================================================
LC_NMP_DIR = os.path.join(INPUT_DIR, 'learning_curve', 'netmhciipan_rebuilt')

_NMP_FEATURES = None
_NMP_CACHE = {}


def nmp_features():
    """The encoded test peptides, built once and shared by every checkpoint."""
    global _NMP_FEATURES
    if _NMP_FEATURES is None:
        import nmp_scoring as nmp
        _NMP_FEATURES = nmp.TestFeatures(INPUT_DIR, base_a)
        print(f'   [nmp] featurised {len(_NMP_FEATURES)} test peptide(s)', flush=True)
    return _NMP_FEATURES


def nmp_best_epochs(sub_name=SELECTION_SUBSET):
    """(model_index, n_hlas, arm) -> the shipped checkpoint's epoch.

    Nothing is chosen here any more. Each run folder ships exactly one
    checkpoint and its epoch IS the choice made on the DRB1 validation
    alleles when the sweep was run, so reading it off the filename preserves
    the selection without shipping the validation sweep.
    """
    import nmp_scoring as nmp
    out = {}
    for n_hlas, arm, models in NMP_PANELS:
        for mi in models:
            run = nmp_run_name(mi, n_hlas, arm)
            ckpt, epoch = nmp.find_checkpoint(os.path.join(LC_NMP_DIR, run))
            if ckpt is not None:
                out[(mi, n_hlas, arm)] = epoch
    return out


def nmp_ensemble(n_hlas, arm, models, epochs):
    """Average predicted_score over this panel's models, scored from weights.

    Every model scores the SAME TestFeatures in the same order, so the rows
    line up by construction -- the alignment check the CSV reader needed is
    no longer meaningful.
    """
    import nmp_scoring as nmp

    # The ensemble does not depend on the subset, but run_nmp() is called once
    # per subset -- without this the ~156 models would be scored three times.
    ck = (n_hlas, arm)
    if ck in _NMP_CACHE:
        return _NMP_CACHE[ck]

    path = _cache_path('s12nmp', f'n{n_hlas}', arm)
    if path and os.path.exists(path):
        with open(path, 'rb') as f:
            payload = pickle.load(f)
        if payload.get('frame') is None:
            _NMP_CACHE[ck] = (None, payload.get('reason') or 'empty cache file')
        else:
            _NMP_CACHE[ck] = ((payload['frame'], payload.get('used', {})), None)
        print(f'   [nmp] n={n_hlas} ({arm}): read from --scores-dir', flush=True)
        return _NMP_CACHE[ck]

    feats = nmp_features()
    ref, scores, used = None, [], {}
    for mi in models:
        run = nmp_run_name(mi, n_hlas, arm)
        ckpt, epoch = nmp.find_checkpoint(os.path.join(LC_NMP_DIR, run))
        if ckpt is None:
            _NMP_CACHE[ck] = (None, f'model {mi}: {epoch}')
            return _NMP_CACHE[ck]
        df = nmp.score_checkpoint(ckpt, feats)
        if ref is None:
            ref = df
        scores.append(df['predicted_score'].to_numpy(dtype=float))
        used[mi] = epoch

    out = ref.copy()
    out['predicted_score'] = np.mean(np.vstack(scores), axis=0)
    _NMP_CACHE[ck] = ((out, used), None)
    return _NMP_CACHE[ck]


def run_nmp(sub_name):
    epochs = nmp_best_epochs()
    print(f'   [nmp] {sub_name}: {len(epochs)} shipped checkpoint(s)')
    rows = []

    for n_hlas, arm, models in NMP_PANELS:
        got, err = nmp_ensemble(n_hlas, arm, models, epochs)
        if got is None:
            print(f'   [nmp] n={n_hlas} ({arm}): skipped -- {err}')
            continue
        nmp_df, used = got

        ratios, n_hla_ok = [], 0
        for hla, a in base_a.items():
            sub = nmp_df[nmp_df['real_HLA'] == hla]
            if not len(sub):
                continue
            score_map = (sub.drop_duplicates(subset='Peptide', keep='first')
                            .assign(Peptide=lambda d: d['Peptide'].astype(str).str.strip())
                            .set_index('Peptide')['predicted_score'])
            col = a['AA'].map(score_map)
            if col.notna().sum() == 0:
                continue
            t = a.copy()
            # a raw sigmoid output, rank-normalised like the other raw scores
            t[NMP_SCORE_COL] = rank_normalise(col)
            compute_ratios(t.groupby('Original'), NMP_SCORE_COL, hla, ratios)
            n_hla_ok += 1

        if not ratios:
            print(f'   [nmp] n={n_hlas} ({arm}): skipped -- nothing mapped onto the '
                  f'test tables')
            continue
        sc = summarise(ratios, sub_name)
        if sc is None:
            continue
        m, lo, hi, n = sc
        rows.append({'subset': sub_name, 'arm': arm, 'nmp_n': n_hlas,
                     'n_models': len(used), 'n_alleles': n_hla_ok, 'n_epitopes': n,
                     'mean': m, 'ci_lower': lo, 'ci_upper': hi})
        print(f'   [nmp] {sub_name:9s} n={n_hlas:4d} ({arm:5s}) '
              f'models={len(used):2d} n={n:4d} mean={m:.6f}', flush=True)
    return rows


# =====================================================================================
#   6) Run, print, save
# =====================================================================================
gnn_rows, nmp_rows = [], []
for sub_name in SUBSETS_RUN:
    print(f'\n##### {sub_name}')
    if not args.skip_gnn:
        gnn_rows += run_gnn(sub_name)
    if not args.skip_nmp:
        nmp_rows += run_nmp(sub_name)

gnn = pd.DataFrame(gnn_rows)
nmp = pd.DataFrame(nmp_rows)
if gnn.empty and nmp.empty:
    raise SystemExit('nothing could be scored')

os.makedirs(OUTPUT_DIR, exist_ok=True)
summary_rows = []

for sub_name in SUBSETS_RUN:
    if not gnn.empty:
        g = gnn[gnn['subset'] == sub_name]
        if not g.empty:
            if args.gnn_level == 'score':
                # One ensembled row per panel: there is no seed spread, so the
                # interval is the epitope-level CI of the ensemble itself.
                agg = (g.groupby('n_hlas')
                         .agg(n_seeds=('n_members', 'max'), mean=('mean', 'mean'),
                              lo=('ci_lower', 'mean'), hi=('ci_upper', 'mean'),
                              n_epitopes=('n_epitopes', 'max'))
                         .reset_index())
            else:
                agg = (g.groupby('n_hlas')
                         .agg(n_seeds=('seed', 'size'), mean=('mean', 'mean'),
                              lo=('mean', 'min'), hi=('mean', 'max'),
                              n_epitopes=('n_epitopes', 'max'))
                         .reset_index())
            agg['subset'] = sub_name
            summary_rows.append(agg)
            _what = ('ensemble AUC per panel (seeds averaged BEFORE ranking)'
                     if args.gnn_level == 'score' else
                     'mean test AUC by panel (AUC per seed, then averaged)')
            print(f'\n===== MHCIIFold-GNN, {sub_name}: {_what} =====')
            _lohi = ('ci_lower', 'ci_upper') if args.gnn_level == 'score' \
                else ('min', 'max')
            print(f'{"panel":>6} {"seeds":>6} {"epitopes":>9} {"mean AUC":>9} '
                  f'{_lohi[0]:>8} {_lohi[1]:>8}')
            for _, r in agg.iterrows():
                print(f'{int(r["n_hlas"]):6d} {int(r["n_seeds"]):6d} '
                      f'{int(r["n_epitopes"]):9d} {r["mean"]:9.4f} '
                      f'{r["lo"]:8.4f} {r["hi"]:8.4f}')

    if not nmp.empty:
        n = nmp[nmp['subset'] == sub_name]
        if not n.empty:
            print(f'\n===== {NMP_LABEL}, {sub_name}: mean test AUC by panel =====')
            print(f'{"nmp_n":>6} {"arm":>6} {"models":>7} {"epitopes":>9} '
                  f'{"mean AUC":>9} {"ci_lower":>9} {"ci_upper":>9}')
            for _, r in n.sort_values(['arm', 'nmp_n']).iterrows():
                print(f'{int(r["nmp_n"]):6d} {r["arm"]:>6} {int(r["n_models"]):7d} '
                      f'{int(r["n_epitopes"]):9d} {r["mean"]:9.4f} '
                      f'{r["ci_lower"]:9.4f} {r["ci_upper"]:9.4f}')

if not gnn.empty:
    p1 = os.path.join(OUTPUT_DIR, 'learning_curve_gnn_per_seed.csv')
    gnn.sort_values(['subset', 'n_hlas', 'seed']).to_csv(p1, index=False)
    print(f'\n[out]  {p1}')
    if summary_rows:
        p2 = os.path.join(OUTPUT_DIR, 'learning_curve_gnn_summary.csv')
        pd.concat(summary_rows, ignore_index=True).to_csv(p2, index=False)
        print(f'[out]  {p2}')

if not nmp.empty:
    p3 = os.path.join(OUTPUT_DIR, 'learning_curve_nmp.csv')
    nmp.sort_values(['subset', 'arm', 'nmp_n']).to_csv(p3, index=False)
    print(f'[out]  {p3}')


# =====================================================================================
#   Manuscript table
# =====================================================================================
import os as _os, sys as _sys                                      # noqa: E402
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import manuscript_tables as mt                                     # noqa: E402

print(mt.banner('S12', 'Performance across increasing training-set sizes and '
                       'numbers of unique HLA alleles'))
print(mt.table_s12(gnn, nmp, gnn_note=(
    mt.GNN_NOTE_SCORE if args.gnn_level == 'score' else
    mt.GNN_NOTE_METRIC + '\nNOTE the NetMHCIIpan column averages its models '
    'BEFORE ranking, so the two columns are not the same estimator; '
    '--gnn-level score makes them match.')))
