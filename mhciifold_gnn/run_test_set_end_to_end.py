"""
MHCIIFold-GNN -- SCORE THE TEST SET AND REPORT, IN ONE RUN
===========================================================
Scores every test allele with the peptide-aware and peptide-agnostic models,
evaluates them, and prints mean AUC with a 95% confidence interval for DRB1,
non-DRB1 and all alleles, for MHCIIFold-GNN and for every comparison model.

Every MHCIIFold-GNN number is computed in this run from the model weights. The
per-allele test tables supply the peptides, the epitope groups, the labels, and
NetMHCIIpan's and FCM's own scores; their stored GeoMean_letter / GeoMean_conf
columns are never read.

Nothing is left on disk. test_mhciifold_gnn.py writes one parquet per allele
and evaluate_on_test_set.py reads them back, so the two are run inside a
temporary sandbox that is deleted at the end: a directory of symlinks to
input_data and to the per-allele test tables, plus a scratch output_data the
parquets and the results pickle go into. The repository's own output_data is
never written to.

The packaged weights are used, so no epoch is chosen here and the test labels
influence nothing.

Paths are resolved next to this script -- input_data/ and output_data/ -- so
there is nothing to edit.

After the evaluation it runs the two downstream analyses in the same sandbox
and lets each print its own manuscript-formatted table:

    S8 / S9   bootstrap_wilcoxon_from_csv.py     protein-level bootstrap CIs
                                                 and pairwise permutation
    S10       orientation_threshold_analysis.py  unexpected peptide orientation
    S11       ablation_summary.py                ablation variants
    S12       learning_curve_summary.py          training-set size sweep

S11 reads input_data/ablation/; S12 reads the sweep directories its own
defaults point at. Neither depends on the scoring step above, so both are run
with their own defaults and a failure in either is reported without stopping
the run.

    python run_test_set_end_to_end.py [--keep-temp] [--bs N] [--skip-analyses]
                                      [--n-boot N] [--n-perm N] [--step S]
                                      [--ensemble [--ensemble-panel 34]
                                                  [--ensemble-seeds 10,20,30,40]
                                                  [--ensemble-no-seed0]
                                                  [--combine arith|geo]]

--keep-temp leaves the sandbox in place and prints where, for debugging.

AVERAGING SEVERAL MODEL PAIRS  (--ensemble)
-------------------------------------------
By default every MHCIIFold-GNN number comes from the one packaged model pair,
so the result rests on whichever pair happened to be packaged -- and Table S12
shows how much a retrain moves the answer. --ensemble instead scores the test
set with SEVERAL pairs and averages them:

    the packaged pair                               (seed 3)
    every usable learning-curve seed of the panel   (--ensemble-panel, default
                                                     34: seeds 10, 20, 30, 40;
                                                     seed 50 is in
                                                     lc_defs.FAILED_RUNS)

giving five pairs by default -- five seeds of the one 34-allele panel, since
the sweep uses seeds 10..50 and the packaged pair is seed 3. Each pair is
reduced to its own sqrt(aware * agnostic) on the allele's table, exactly as
the single pair is, and the pairs are then averaged -- so the ranking, the
group sizes and the metric are all untouched and only the score being ranked
changes. All the members being replicates of one panel is what makes the plain
mean the right thing: it is variance reduction, not the pooling of models that
saw different training data.

--ensemble-panel has to name the panel the packaged pair came from, because
nothing in the code records it: the packaged weights are loaded from
input_data/ by name, and the `nhlas32` in the results-pickle filename below is
a label carried over from the retraining-era naming rather than a record of
the training panel.

WHICH TABLES CHANGE. The summary below, S8, S9 and S10 all follow the averaged
score (S10 automatically, since it reads the evaluation's pickle). S11 and S12
do NOT, by design: S11 compares model VARIANTS, so averaging seeds into it
would mix the two axes it is separating, and S12 is per-seed by definition.
The packaged pair is still scored on its own first, because S11's derived rows
read those parquets and because it is the single-model reference to compare
against. The ensemble pickle is written under a separate name
(test_results_..._ens.pkl), so the two modes never overwrite each other.
"""
import argparse
import glob
import os
import pickle
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

AA_SETS = ('all_aa', 'only_HLA_aa')

# Printed in this order; whatever else turns up is appended.
MODEL_ORDER = [' NetMHCIIPan', 'FCM', 'MHCIIFold-GNN',
               'MHCIIFold-GNN+NetMHCIIPan']
DISPLAY = {
    ' NetMHCIIPan': 'NetMHCIIpan',
    'FCM': 'FCM',
    'MHCIIFold-GNN': 'MHCIIFold-GNN',
    'MHCIIFold-GNN+NetMHCIIPan': 'MHCIIFold-GNN + NetMHCIIpan',
}
SUBSETS = ('DRB1', 'non-DRB1', 'all')

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--bs', type=int, default=None,
                    help='batch size for scoring (default: the scorer chooses)')
parser.add_argument('--work-dir', default=None,
                    help='use this directory as the sandbox instead of a temp one, '
                         'and keep it. The parquets this run scores stay there, so '
                         'a later S11/S12 can read THIS run\'s scores rather than '
                         'whatever is in the repository output_data.')
parser.add_argument('--skip-s11-s12', action='store_true',
                    help='run everything except the ablation and learning-curve '
                         'steps, which submit_pipeline.sh farms out to an array')
parser.add_argument('--keep-temp', action='store_true',
                    help='do not delete the sandbox; print its path')
parser.add_argument('--skip-analyses', action='store_true',
                    help='score and evaluate only; no S8/S9/S10')
parser.add_argument('--n-boot', type=int, default=1000,
                    help='bootstrap resamples for S8 (default: 1000)')
parser.add_argument('--n-perm', type=int, default=100000,
                    help='permutations for S9 (default: 100000)')
parser.add_argument('--seed', type=int, default=0,
                    help='RNG seed for S8/S9 (default: 0)')
parser.add_argument('--step', type=float, default=0.05,
                    help='threshold step for S10 (default: 0.05)')
parser.add_argument('--non-drb1', action='store_true',
                    help='score only the non-DRB1 alleles (DRB3/4/5, DP, DQ)')
parser.add_argument('--ensemble', action='store_true',
                    help='score the test set with an ENSEMBLE of model pairs -- '
                         'the packaged pair plus the learning-curve seeds of '
                         '--ensemble-panel -- and average them. S8, S9, S10 and '
                         'the summary all use the averaged score; S11 and S12 '
                         'are unaffected by design.')
parser.add_argument('--ensemble-panel', type=int, default=34,
                    help='learning-curve panel the ensemble seeds come from '
                         '(default: 34, the largest panel the GNN has training '
                         'data for)')
parser.add_argument('--ensemble-seeds', default=None,
                    help='comma-separated seeds (default: every seed of that '
                         'panel whose training did not collapse)')
parser.add_argument('--pepseq-only', action='store_true',
                    help='ALSO score the PepSeq-only arm and print Tables S4, '
                         'S5 and S6 with both training regimes. Needs the '
                         'weights train_pepseq_only.py writes under '
                         'pepseq_only_model_weights/. Implies --ensemble; the '
                         'augmented arm is unaffected and still drives S8, S9, '
                         'S10, S11 and S12.')
parser.add_argument('--ensemble-no-seed0', '--ensemble-no-released',
                    dest='ensemble_no_released', action='store_true',
                    help='leave the packaged pair out, for an ensemble drawn '
                         'from one training panel only')
parser.add_argument('--combine', default='arith', choices=('arith', 'geo'),
                    help='how ensemble members are averaged (default: arith)')
parser.add_argument('--ensemble-level', default='score',
                    choices=('score', 'metric'),
                    help="where the members are averaged. 'score' (default) "
                         "averages them into one score and computes one AUC "
                         "from it -- the ensemble is the model. 'metric' "
                         "computes an AUC per member and averages those, which "
                         "estimates the expected performance of a SINGLE model. "
                         "Both write separate pickles, so they can be compared.")
parser.add_argument('--s12-level', default=None, choices=('metric', 'score'),
                    help="S12's MHCIIFold-GNN column: 'metric' (the published "
                         "default) is one AUC per seed, averaged; 'score' "
                         "averages the seeds' scores first and computes one "
                         "AUC, matching the NetMHCIIpan column beside it and "
                         "the --ensemble headline. Left unset, S12 keeps its "
                         "own default.")
parser.add_argument('--s12-seeds-per-panel', type=int, default=None,
                    help='OFF by default: each panel ensembles all of its own '
                         'surviving seeds. Set it only to force an equal seed '
                         'count at every panel.')
parser.add_argument('--skip-builder-check', action='store_true',
                    help='skip the one-allele check that the ensemble and the '
                         'packaged scorer build identical graphs')
parser.add_argument('--strict', action='store_true',
                    help="rank with < instead of <=: a tied decoy no longer "
                         "counts against the epitope, and the epitope no longer "
                         "counts itself")
args = parser.parse_args()

# --pepseq-only is a second ENSEMBLE pass, so it cannot be asked for without
# one. Turning --ensemble on here rather than erroring keeps the common case
# to a single flag.
if args.pepseq_only:
    args.ensemble = True


def need(path, what):
    if not os.path.exists(path):
        raise SystemExit(f'{what} not found: {path}')
    return path


need(INPUT_DIR, 'input_data')
need(OUTPUT_DIR, 'output_data')
for script in ('test_mhciifold_gnn.py', 'evaluate_on_test_set.py',
               'protein_assignment.py'):
    need(os.path.join(SCRIPT_DIR, script), script)


# =====================================================================================
#   1) A sandbox the two scripts can write into
# =====================================================================================
if args.work_dir:
    tmp = os.path.abspath(args.work_dir)
    os.makedirs(tmp, exist_ok=True)
else:
    tmp = tempfile.mkdtemp(prefix='mhciifold_test_')
print(f'sandbox : {tmp}')

GRAPH_PREFIX = 'alpha_9mers_'
GRAPH_SUFFIX = '_epitopes_AA_level_GNN_5_with_letters.pkl'


def is_drb1_graph(name):
    """A DRB1 graph pickle? (DRB1_0405 and the bare 0405 spelling both count.)"""
    if not (name.startswith(GRAPH_PREFIX) and name.endswith(GRAPH_SUFFIX)):
        return False
    hla = name[len(GRAPH_PREFIX):-len(GRAPH_SUFFIX)]
    return hla.startswith('DRB1_') or (hla.isdigit() and len(hla) == 4)


if args.non_drb1:
    # input_data is rebuilt as per-file links so the DRB1 graph pickles can be
    # left out. The scorer scores whatever pickles it finds, so dropping them
    # here is what restricts the run -- everything else is linked through
    # untouched.
    sandbox_in = os.path.join(tmp, 'input_data')
    os.makedirs(sandbox_in)
    n_skipped = 0
    for name in os.listdir(INPUT_DIR):
        if is_drb1_graph(name):
            n_skipped += 1
            continue
        os.symlink(os.path.join(INPUT_DIR, name), os.path.join(sandbox_in, name))
    n_kept = len([n for n in os.listdir(sandbox_in)
                  if n.startswith(GRAPH_PREFIX) and n.endswith(GRAPH_SUFFIX)])
    print(f'alleles : non-DRB1 only -- {n_kept} graph pickle(s), '
          f'{n_skipped} DRB1 left out')
else:
    os.symlink(INPUT_DIR, os.path.join(tmp, 'input_data'))

# output_data has to be writable, so it is a real directory holding links to
# the per-allele tables the evaluation reads.
sandbox_out = os.path.join(tmp, 'output_data')
os.makedirs(sandbox_out)
n_tables = 0
for name in os.listdir(OUTPUT_DIR):
    if name.endswith('_test_final.csv'):
        os.symlink(os.path.join(OUTPUT_DIR, name), os.path.join(sandbox_out, name))
        n_tables += 1
print(f'tables  : {n_tables} <HLA>_test_final.csv')
if n_tables == 0:
    shutil.rmtree(tmp, ignore_errors=True)
    raise SystemExit(f'no <HLA>_test_final.csv under {OUTPUT_DIR}')

for script in ('test_mhciifold_gnn.py', 'evaluate_on_test_set.py',
               'protein_assignment.py', 'manuscript_tables.py',
               'bootstrap_wilcoxon_from_csv.py',
               'orientation_threshold_analysis.py',
               'ablation_summary.py', 'ablation_scoring.py',
               'learning_curve_summary.py', 'nmp_scoring.py',
               # lc_defs.py is imported by learning_curve_summary.py, so S12
               # cannot even start without it in the sandbox.
               'lc_defs.py', 'ensemble_scoring.py'):
    src = os.path.join(SCRIPT_DIR, script)
    if os.path.exists(src):
        os.symlink(src, os.path.join(tmp, script))

# ensemble_scoring.py resolves the PepSeq-only weights next to itself, so the
# directory is linked into the sandbox exactly as input_data is.
PEPSEQ_WEIGHTS = os.environ.get(
    'PEPSEQ_ONLY_WEIGHTS_DIR',
    os.path.join(SCRIPT_DIR, 'pepseq_only_model_weights'))
if os.path.isdir(PEPSEQ_WEIGHTS):
    os.symlink(PEPSEQ_WEIGHTS, os.path.join(tmp, 'pepseq_only_model_weights'))
    print(f'pepseq  : {PEPSEQ_WEIGHTS}')
elif args.pepseq_only:
    shutil.rmtree(tmp, ignore_errors=True)
    raise SystemExit(
        f'--pepseq-only needs the PepSeq-only weights, and there is no '
        f'directory at\n  {PEPSEQ_WEIGHTS}\n'
        f'Train them with train_pepseq_only.py, or set '
        f'PEPSEQ_ONLY_WEIGHTS_DIR.')


def run(label, argv, fatal=True):
    """Run one step in the sandbox.

    fatal=True  a non-zero exit ends the whole run (scoring, evaluation).
    fatal=False a non-zero exit is reported and the pipeline carries on, so a
                failing downstream table does not cost you the summary. The
                sandbox is only torn down by the finally block, never here.
    """
    print(f'\n{"=" * 78}\n{label}\n{"=" * 78}', flush=True)
    r = subprocess.run([sys.executable, '-u'] + argv, cwd=tmp)
    if r.returncode != 0:
        if fatal:
            raise SystemExit(f'{label} failed with exit code {r.returncode}')
        print(f'\n[warn] {label} exited with code {r.returncode}; continuing',
              flush=True)
    return r.returncode


try:
    # ------------------------------------------------------- 2) score, both models
    for aa_set in AA_SETS:
        argv = [os.path.join(tmp, 'test_mhciifold_gnn.py'), aa_set]
        if args.bs:
            argv.append(str(args.bs))
        run(f'scoring: {aa_set}', argv)

    # ------------------------------------------- 2b) the rest of the ensemble
    # The packaged pair was already scored above (S11 needs those parquets for
    # its derived rows, and they are the single-model reference). This step
    # scores every member -- packaged pair included, so one code path produces
    # all of them -- and writes one parquet per allele holding their raw
    # scores. Fatal: with --ensemble there is no table to print without it.
    # The ensemble reaches the packaged weights through
    # ablation_scoring.build_graphs, while step 2 above used
    # test_mhciifold_gnn.py's own feature builder. For the baseline
    # configuration the two should produce identical graphs; this confirms it
    # on one real allele against the parquet just written, which is the only
    # point in the run where both are available. One allele, so it is cheap,
    # and fatal, because every ensemble number depends on it.
    if args.ensemble and not args.skip_builder_check:
        run('checking the two feature builders agree',
            [os.path.join(tmp, 'ensemble_scoring.py'), '--self-check'])

    if args.ensemble:
        ens_argv = [os.path.join(tmp, 'ensemble_scoring.py'),
                    '--panel', str(args.ensemble_panel)]
        if args.ensemble_seeds:
            ens_argv += ['--seeds', args.ensemble_seeds]
        if args.ensemble_no_released:
            ens_argv.append('--no-seed0')
        run(f'ensemble scoring: panel {args.ensemble_panel}', ens_argv)

    # --------------------------------------------------------------- 3) evaluate
    eval_argv = [os.path.join(tmp, 'evaluate_on_test_set.py')]
    if args.strict:
        eval_argv.append('--strict')
    if args.ensemble:
        eval_argv += ['--ensemble', '--combine', args.combine,
                      '--ensemble-level', args.ensemble_level]
    run('evaluating', eval_argv)

    # S12 scores both sweeps from the checkpoints shipped under
    # input_data/learning_curve/, so there is nothing to point it at -- it
    # reads INPUT_DIR directly. Report what is there so a missing half is
    # visible before the step runs rather than inside its output.
    lc_root = os.path.join(INPUT_DIR, 'learning_curve')
    lc_dirs = []
    for label, sub, pat in (('MHCIIFold-GNN', 'gnn_results', '*.pth'),
                            ('NetMHCIIpan-rebuilt', 'netmhciipan_rebuilt', '*.pt')):
        d = os.path.join(lc_root, sub)
        if not os.path.isdir(d):
            print(f'S12      : no {sub}/ under input_data/learning_curve; '
                  f'the {label} sweep will be skipped')
            continue
        runs = [r for r in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, r))]
        with_ckpt = sum(bool(glob.glob(os.path.join(d, r, pat))) for r in runs)
        print(f'S12      : {label}: {with_ckpt}/{len(runs)} run folder(s) '
              f'hold a checkpoint')

    # S10 is pointed at the pickle this run just wrote, rather than left to
    # find it by name. evaluate_on_test_set.py suffixes each mode so they
    # cannot overwrite each other, so the suffix is rebuilt here. Keep the two
    # in step.
    _ENS_SUFFIX = ('' if not args.ensemble else
                   '_ens' if args.ensemble_level == 'score' else '_ensmetric')
    results_pkl = os.path.join(
        sandbox_out, 'test_14_pepseq_hlas_fixed',
        f'test_results_nhlas32_seed3{_ENS_SUFFIX}.pkl')

    # --------------------------------------------- 3b) the downstream analyses
    # Each prints its own manuscript-formatted table, so nothing is
    # reformatted here. S8/S9 build their ratios from the per-allele CSVs; S10
    # reads the pickle the evaluation just wrote; S11 and S12 read their own
    # inputs and do not depend on the scoring. None is required for the summary
    # below, so a failure in one is reported and the run continues.
    if not args.skip_analyses:
        for label, argv in (
            ('S8 + S9: protein-level bootstrap and permutation',
             [os.path.join(tmp, 'bootstrap_wilcoxon_from_csv.py'),
              '--n-boot', str(args.n_boot), '--n-perm', str(args.n_perm),
              '--seed', str(args.seed)]
             + (['--ensemble', '--combine', args.combine,
                 '--ensemble-level', args.ensemble_level]
                if args.ensemble else [])),
            ('S10: unexpected peptide orientation',
             [os.path.join(tmp, 'orientation_threshold_analysis.py'),
              '--step', str(args.step), '--results', results_pkl]),
        ) + ((
            ('S11: ablation analysis',
             [os.path.join(tmp, 'ablation_summary.py')]),
            ('S12: learning curve across training-set sizes',
             [os.path.join(tmp, 'learning_curve_summary.py')] + lc_dirs
             + (['--gnn-level', args.s12_level] if args.s12_level else [])
             + (['--gnn-seeds-per-panel', str(args.s12_seeds_per_panel)]
                if args.s12_seeds_per_panel else [])),
        ) if not args.skip_s11_s12 else ()):
            run(label, argv, fatal=False)
        if args.skip_s11_s12:
            print('\nS11 and S12 skipped (--skip-s11-s12); they run as an array')

    # --------------------------------------------- 3c) the PepSeq-only arm
    # A second ensemble pass over the same tables and the same graphs, with the
    # weights trained on the 14 PepSeq alleles alone. Every output it writes
    # carries a _pepseq_only suffix, so nothing the augmented arm produced --
    # the parquets S12 reads, the pickle S10 reads, S8's and S9's CSVs -- is
    # touched. S8, S9, S11 and S12 are reported for the augmented arm only, so
    # the bootstrap and the permutation test are skipped here.
    if args.pepseq_only:
        run('PepSeq-only: ensemble scoring',
            [os.path.join(tmp, 'ensemble_scoring.py'), '--arm', 'pepseq_only'])
        run('PepSeq-only: evaluating',
            [os.path.join(tmp, 'evaluate_on_test_set.py'),
             '--ensemble', '--arm', 'pepseq_only',
             '--combine', args.combine,
             '--ensemble-level', args.ensemble_level]
            + (['--strict'] if args.strict else []))
        if not args.skip_analyses:
            run('PepSeq-only: Wilcoxon and SD (for Tables S5 and S6)',
                [os.path.join(tmp, 'bootstrap_wilcoxon_from_csv.py'),
                 '--seed', str(args.seed), '--skip-boot', '--skip-perm',
                 '--ensemble', '--arm', 'pepseq_only',
                 '--combine', args.combine,
                 '--ensemble-level', args.ensemble_level], fatal=False)

    # ------------------------------------------------- 4) the per-subset summary
    # The pickle this run wrote, when it is there. Falling back to whatever
    # the directory holds is only for an older run; with --work-dir the
    # directory can hold BOTH modes' pickles, and the single-model one sorts
    # first, so the fallback alone would read the wrong table.
    pkl_dir = os.path.dirname(results_pkl)
    if os.path.exists(results_pkl):
        pkls = [results_pkl]
    else:
        pkls = ([os.path.join(pkl_dir, f) for f in sorted(os.listdir(pkl_dir))
                 if f.endswith('.pkl')] if os.path.isdir(pkl_dir) else [])
    if not pkls:
        raise SystemExit('the evaluation wrote no results pickle')

    with open(pkls[0], 'rb') as f:
        payload = pickle.load(f)

    ev = payload['everything'].copy()
    ev['Label'] = ev['Label'].astype(str).str.strip()
    is_drb1 = ev['Label'].str.contains('DRB1', na=False)

    def mean_ci(s, confidence=0.95):
        s = pd.Series(s, dtype=float).dropna()
        n = len(s)
        if n == 0:
            return np.nan, np.nan, np.nan, 0
        m = float(s.mean())
        h = float(stats.sem(s) * stats.norm.ppf((1 + confidence) / 2.0)) if n > 1 else 0.0
        return m, m - h, m + h, n

    models = [m for m in MODEL_ORDER if m in set(ev['df'])]
    models += [m for m in ev['df'].unique() if m not in models]

    rows = []
    for sub in SUBSETS:
        d = ev[is_drb1] if sub == 'DRB1' else ev[~is_drb1] if sub == 'non-DRB1' else ev
        for m in models:
            mean, lo, hi, n = mean_ci(d.loc[d['df'] == m, 'Ratio'])
            rows.append({'Alleles': sub, 'Model': DISPLAY.get(m, str(m).strip()),
                         'n': n, 'alleles': d['Label'].nunique(),
                         'mean': mean, 'ci_lower': lo, 'ci_upper': hi})
    summary = pd.DataFrame(rows)

    _members = sorted({m for ms in payload.get('members', {}).values()
                       for m in ms})

    print(f'\n{"=" * 78}')
    print('TEST SET -- mean AUC with 95% CI   [ratio divides by the negatives]'
          + ('   [strict: ranked with <]' if args.strict else ''))
    if payload.get('ensemble'):
        _lvl = payload.get('ensemble_level', 'score')
        print(f'MHCIIFold-GNN is the {payload.get("ensemble_combine")} mean of '
              f'{len(_members)} model pair(s): {", ".join(_members)}')
        print('averaged at the ' + ('SCORE level (one AUC from the averaged '
                                    'score; the ensemble is the model)'
                                    if _lvl == 'score' else
                                    'METRIC level (AUC per member, then '
                                    'averaged; expected single-model '
                                    'performance)'))
        print('NetMHCIIpan and FCM are their own single scores, as always.')
    print('=' * 78)
    w = max(len(r['Model']) for r in rows)
    print(f'{"Alleles":<10} {"Model":<{w}} {"alleles":>8} {"n":>6} '
          f'{"Mean AUC":>9} {"CI lower":>9} {"CI upper":>9}')
    print('-' * (10 + w + 36))
    last = None
    for r in rows:
        if last is not None and r['Alleles'] != last:
            print('-' * (10 + w + 36))
        last = r['Alleles']
        print(f'{r["Alleles"]:<10} {r["Model"]:<{w}} {r["alleles"]:>8} {r["n"]:>6} '
              f'{r["mean"]:>9.3f} {r["ci_lower"]:>9.3f} {r["ci_upper"]:>9.3f}')
    print('-' * (10 + w + 36))

    # ------------------------------------- 5) Tables S4, S5, S6 across arms
    # The only three tables with a training-regime axis. Built here because
    # they are the only place two runs of the pipeline have to meet.
    if args.pepseq_only:
        import manuscript_tables as mt

        def _summary_of(pkl):
            if not os.path.exists(pkl):
                print(f'[warn] {os.path.basename(pkl)} not found; '
                      f'the PepSeq-only rows will be missing')
                return None
            with open(pkl, 'rb') as fh:
                pay = pickle.load(fh)
            e = pay['everything'].copy()
            e['Label'] = e['Label'].astype(str).str.strip()
            drb1 = e['Label'].str.contains('DRB1', na=False)
            out = []
            for sub in SUBSETS:
                d = e[drb1] if sub == 'DRB1' else e[~drb1] if sub == 'non-DRB1' else e
                for m in [m for m in MODEL_ORDER if m in set(e['df'])]:
                    mean, lo, hi, nn = mean_ci(d.loc[d['df'] == m, 'Ratio'])
                    out.append({'Alleles': sub, 'Model': m, 'mean': mean,
                                'ci_lower': lo, 'ci_upper': hi, 'n': nn})
            return pd.DataFrame(out)

        def _read(name):
            path = os.path.join(sandbox_out, name)
            if not os.path.exists(path):
                print(f'[warn] {name} not found')
                return None
            return pd.read_csv(path)

        pepseq_pkl = os.path.join(
            sandbox_out, 'test_14_pepseq_hlas_fixed',
            f'test_results_nhlas32_seed3{_ENS_SUFFIX}_pepseq_only.pkl')
        summaries = {'augmented': summary,
                     'pepseq_only': _summary_of(pepseq_pkl)}

        wil = {'augmented': _read('wilcoxon_permutation_from_csv.csv'),
               'pepseq_only': _read('wilcoxon_permutation_from_csv_pepseq_only.csv')}
        std = {}
        for arm, name in (('augmented', 'auc_std_from_csv.csv'),
                          ('pepseq_only', 'auc_std_from_csv_pepseq_only.csv')):
            path = os.path.join(sandbox_out, name)
            std[arm] = pd.read_csv(path, index_col=0) if os.path.exists(path) else None

        print(mt.banner('S4', 'Mean AUC (95% CI) across prediction methods'))
        print(mt.table_s4(summaries))

        print(mt.banner('S5', 'Paired two-tailed Wilcoxon signed-rank test '
                              'p-values'))
        print(mt.table_s5(wil))

        print(mt.banner('S6', 'Standard deviation of epitope-level AUC values'))
        print(mt.table_s6(std))

        # NetMHCIIpan and FCM never see a GNN weight, so their cells must be
        # the same in both arms. A difference means the arms read each other's
        # files, which would silently corrupt every number above.
        looks = {a: {(mt.display(r['Model']), mt.subset_display(r['Alleles'])):
                     r['mean'] for _, r in df.iterrows()}
                 for a, df in summaries.items() if df is not None}
        complaints = mt.check_arms(looks, 'Table S4 mean')
        if complaints:
            print('\n[ARM CHECK] cells that must match between arms do NOT:')
            for c in complaints:
                print(f'  {c}')

finally:
    if args.work_dir:
        print(f'\nwork dir kept: {tmp}')
        print('S11/S12 can now read this run\'s scores from '
              f'{os.path.join(tmp, "output_data")}')
    elif args.keep_temp:
        print(f'\nsandbox kept: {tmp}')
    else:
        shutil.rmtree(tmp, ignore_errors=True)
        print('\nsandbox removed; nothing was written to the repository')
