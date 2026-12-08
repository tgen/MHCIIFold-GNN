"""
MHCIIFold-GNN -- MULTI-MODEL (SEED ENSEMBLE) SCORING
====================================================

The packaged result is one model pair: the peptide-aware and peptide-agnostic
weights in input_data/. The learning-curve sweep, though, trained the SAME
architecture several times over at each panel size, one run per seed, and those
checkpoints ship in input_data/learning_curve/gnn_results/. At the panel this
module defaults to (34 HLAs -- the largest the GNN has training data for) four
of the five seeds trained successfully, so five model pairs are available in
total once the packaged pair (seed0) is included.

This module scores the test peptides with EVERY one of those pairs and lets the
evaluation average them, which takes the seed variance that Table S12 exposes
out of the headline number instead of leaving the result resting on whichever
single pair happened to be packaged.

WHAT COUNTS AS A MEMBER
-----------------------
A member is a PAIR of checkpoints, peptide-aware and peptide-agnostic, because
the MHCIIFold-GNN score is the geometric mean of the two. A run that ships only
one side is dropped and reported, never scored on half the model -- the same
rule ablation_summary.py applies to its variants.

    released      input_data/peptide_aware_model_train_weights.pth
                  input_data/peptide_agnostic_model_train_weights.pth
                  (the packaged models: the same panel as the members
                  below, seed 3 -- a seed the sweep itself does not use)

    n34_seed<S>   input_data/learning_curve/gnn_results/<run>/*.pth
                  (one checkpoint per run folder; the epoch in its filename is
                  the one validation chose when the sweep was run, so no
                  validation data is needed and no test label is touched)

The seeds in lc_defs.FAILED_RUNS are excluded by default: their training
collapsed, and averaging a collapsed member in would drag the mean. --keep-failed
overrides that, for diagnosis only.

So all the members are seeds of ONE training panel, which is what makes
averaging them straightforward: it is variance reduction over replicates, not
the pooling of models that saw different data. Nothing in the code ties the
packaged weights to a panel -- they are loaded from input_data/ by name, and
the `nhlas32` in the results-pickle filename is a label inherited from the
retraining-era naming, not a record of the training panel -- so --panel must
be set to the panel the packaged pair actually came from. It defaults to 34.
--no-seed0 drops the packaged pair, which is also the way to check that
assumption: if the sweep holds a seed-3 run folder for the panel, then
`--seeds 3,...  --no-seed0` reproduces the same member set the other way
round and the two runs should agree.

WHAT THIS WRITES, AND WHY IT IS RAW
-----------------------------------
One parquet per allele,

    output_data/<HLA>_epitope_test_ensemble.parquet
        AA                          the peptide
        <member>::all_aa            that member's RAW peptide-aware GeoMean
        <member>::only_HLA_aa       that member's RAW peptide-agnostic GeoMean

Raw, deliberately. Every score in this package is rank-normalised WITHIN the
allele table it is being evaluated against, and the consumers are the only
place that knows which table that is -- evaluate_on_test_set.py restricts
DRB1_1503 to two epitopes before it ranks, for instance, so ranking here
would give that allele a different rank base. So this module only scores, and
combine() below does the ranking and the averaging on the consumer's own table.
Both consumers call that one function, so the ensemble is defined in exactly
one place.

HOW A MEMBER'S SCORES BECOME ONE SCORE
--------------------------------------
Per member, exactly as the single-model pipeline does it:

    s_m = sqrt( rank_norm(aware_m) * rank_norm(agnostic_m) )

and then across members:

    min_value_GNN = mean_m(s_m)                 (--combine arith, the default)

An arithmetic mean, because the members are replicates of one model and the
averaging is variance reduction over them -- not independent evidence being
pooled, which is what the geometric means inside the pipeline are for. The
s_m are already on the rank scale (0, 1], so their mean is too, and
`sqrt(min_value_GNN * Rank/100)` stays the same two-way geometric mean against
NetMHCIIpan that it was. --combine geo is available for comparison.

Polarity is unchanged throughout: LOW = binder.

COMMAND LINE
------------
    python ensemble_scoring.py [--panel 34] [--seeds 10,20,30,40]
                               [--no-seed0] [--keep-failed]
                               [--batch-size 256] [--out-dir DIR]

    python ensemble_scoring.py --self-check [--hla DRB1_0101]

--self-check rescores the packaged member (seed0) through this module and compares it
against the parquet test_mhciifold_gnn.py wrote for the same allele. The two
code paths build their features differently (this one via
ablation_scoring.build_graphs, which also serves the ablation variants), so
this is the check that they agree. Run it once before trusting a table.

NOTE ON PATHS: input_data/ and output_data/ are resolved next to this file, as
everywhere else in the package.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

AA_SETS = ('all_aa', 'only_HLA_aa')

# Column separator in the parquet. '::' cannot occur in a member id or in an
# aa_set, so <member>::<aa_set> splits unambiguously however a member is named.
SEP = '::'
# The augmented arm's name, kept as a module constant for the callers that
# already import it. parquet_name(arm) is the general form.
PARQUET_NAME = '{hla}_epitope_test_ensemble.parquet'

# The packaged pair is one member like any other, so it is labelled as a seed
# rather than as "released": the ensemble then reads as a set of seeds in the
# logs and in the members column. The .pth file names are unchanged.
RELEASED_ID = 'seed0'
RELEASED_WEIGHTS = {
    'all_aa':      'peptide_aware_model_train_weights.pth',
    'only_HLA_aa': 'peptide_agnostic_model_train_weights.pth',
}

# =====================================================================================
#   TRAINING ARMS
# =====================================================================================
# Two sets of weights, scored by exactly the same code on exactly the same
# graphs and tables. The arm decides only WHICH checkpoints are loaded and what
# the outputs are called -- nothing about the metric, the ranking or the group
# sizes changes between them.
#
#   augmented     the packaged pair + the learning-curve seeds of --panel.
#                 Trained on 14 PepSeq alleles + NetMHCIIpan non-DRB1 alleles.
#   pepseq_only   the runs under PEPSEQ_ONLY_WEIGHTS_DIR, trained on the 14
#                 PepSeq alleles alone (train_pepseq_only.py).
#
# The parquet name carries the arm so a pepseq_only pass can never overwrite an
# augmented one: both arms write into the same output_data, and the augmented
# parquets are what S12's packaged member and S8/S9/S10 read.
ARM_AUGMENTED = 'augmented'
ARM_PEPSEQ_ONLY = 'pepseq_only'
ARMS = (ARM_AUGMENTED, ARM_PEPSEQ_ONLY)

# Written by train_pepseq_only.py as <root>/pepseq_only_<aa_set>_seed<seed>/*.pth
PEPSEQ_ONLY_WEIGHTS_DIR = os.environ.get(
    'PEPSEQ_ONLY_WEIGHTS_DIR',
    os.path.join(SCRIPT_DIR, 'pepseq_only_model_weights'))
PEPSEQ_RUN_FMT = 'pepseq_only_{aa_set}_seed{seed}'


def parquet_name(arm=ARM_AUGMENTED):
    """The ensemble parquet template for one arm.

    The augmented name is left exactly as it was, so nothing already on disk
    or already read by another script changes meaning.
    """
    if arm == ARM_AUGMENTED:
        return '{hla}_epitope_test_ensemble.parquet'
    return '{hla}_epitope_test_ensemble_' + arm + '.parquet'

# The panel the ensemble is taken from: 34 is the largest the GNN has training
# data for, and the row of Table S12 these runs correspond to.
DEFAULT_PANEL = 34

# The feature configuration the packaged models and the learning-curve runs
# were all trained with. ablation_scoring.CFG['baseline'] is the same dict the
# baseline ablation variant uses, which is what makes its graph builder
# reusable here.
CFG_KEY = 'baseline'

# DRB1_1503 is restricted to these two epitopes, as in every other script.
C1503 = ['TKLRELSELSLLSLYGIHKQ', 'GVLQGITSWGSEPCALPERP']

_EPOCH_RE = re.compile(r'epoch0*(\d+)')
_COL_RE = re.compile(r'^(?P<member>.+)' + re.escape(SEP) +
                     r'(?P<aa_set>all_aa|only_HLA_aa)$')


# =====================================================================================
#   1) Which members exist
# =====================================================================================
def member_id(panel, seed):
    return f'n{panel}_seed{seed}'


def default_seeds(panel, keep_failed=False):
    """The seeds of one panel whose training did not collapse."""
    import lc_defs
    return [s for s in lc_defs.GNN_SEEDS
            if keep_failed or (panel, s) not in lc_defs.FAILED_RUNS]


def lc_checkpoint(panel, seed, aa_set):
    """(path, epoch) of one learning-curve run's single checkpoint, or (None, reason).

    The epoch is read off the filename rather than chosen here: it IS the
    choice validation made when the sweep was run. Same rule as
    learning_curve_summary.gnn_checkpoint, so the ensemble member is the very
    model Table S12 reports for that (panel, seed).
    """
    import lc_defs
    d = os.path.join(INPUT_DIR, 'learning_curve', 'gnn_results',
                     lc_defs.gnn_run_name(panel, seed, aa_set))
    found = [(f, int(_EPOCH_RE.search(os.path.basename(f)).group(1)))
             for f in sorted(glob.glob(os.path.join(d, '*.pth')))
             if _EPOCH_RE.search(os.path.basename(f))]
    if len(found) == 1:
        return found[0]
    if not found:
        return None, f'no checkpoint in {d}'
    return None, (f'{len(found)} checkpoints in {d}: '
                  f'epochs {sorted(e for _, e in found)}')


def pepseq_seeds(weights_root):
    """Seeds that have a run folder for BOTH aa sets, ascending."""
    per_aa = {}
    for aa_set in AA_SETS:
        found = set()
        pattern = os.path.join(weights_root,
                               PEPSEQ_RUN_FMT.format(aa_set=aa_set, seed='*'))
        stem = PEPSEQ_RUN_FMT.format(aa_set=aa_set, seed='')
        for d in glob.glob(pattern):
            tail = os.path.basename(d)[len(stem):]
            if tail.isdigit():
                found.add(int(tail))
        per_aa[aa_set] = found
    return sorted(set.intersection(*per_aa.values())) if per_aa else []


def pepseq_checkpoint(weights_root, seed, aa_set):
    """(path, epoch) of that run's single checkpoint, or (None, reason).

    Exactly as lc_checkpoint does for the sweep: the epoch comes from the
    file name, and more than one checkpoint in a folder is an error rather
    than a guess.
    """
    d = os.path.join(weights_root, PEPSEQ_RUN_FMT.format(aa_set=aa_set, seed=seed))
    found = [(f, int(_EPOCH_RE.search(os.path.basename(f)).group(1)))
             for f in sorted(glob.glob(os.path.join(d, '*.pth')))
             if _EPOCH_RE.search(os.path.basename(f))]
    if len(found) == 1:
        return found[0]
    if not found:
        return None, f'no checkpoint in {d}'
    return None, (f'{len(found)} checkpoints in {d}: '
                  + ', '.join(os.path.basename(f) for f, _ in found))


def discover_pepseq_members(weights_root=None, seeds=None, verbose=True):
    """The PepSeq-only arm's members, in the same shape discover_members returns.

    There is no packaged PepSeq-only pair in input_data/, so every member comes
    from a run folder under `weights_root`. Whatever seeds are present and
    complete become members, so adding another seed needs no code change.
    """
    weights_root = weights_root or PEPSEQ_ONLY_WEIGHTS_DIR
    if not os.path.isdir(weights_root):
        raise SystemExit(
            f'no PepSeq-only weights directory at {weights_root}.\n'
            f'Train them with train_pepseq_only.py, or point '
            f'PEPSEQ_ONLY_WEIGHTS_DIR at the folder that holds the\n'
            f'  {PEPSEQ_RUN_FMT.format(aa_set="<aa_set>", seed="<seed>")}/ run folders.')

    seeds = pepseq_seeds(weights_root) if seeds is None else list(seeds)
    members, dropped = [], []
    for seed in seeds:
        paths, epochs, why = {}, {}, None
        for aa_set in AA_SETS:
            ckpt, info = pepseq_checkpoint(weights_root, seed, aa_set)
            if ckpt is None:
                why = f'{aa_set}: {info}'
                break
            paths[aa_set], epochs[aa_set] = ckpt, info
        mid = f'pepseq_seed{seed}'
        if why is None:
            members.append((mid, paths, epochs))
        else:
            dropped.append((mid, why))

    if verbose:
        print(f'[ens]  arm {ARM_PEPSEQ_ONLY}, weights {weights_root}')
        print(f'[ens]  seeds {seeds}')
        for mid, _, epochs in members:
            ep = ', '.join(f'{aa}={epochs[aa]}' for aa in AA_SETS)
            print(f'[ens]  member {mid:14s} epochs: {ep}')
        for mid, why in dropped:
            print(f'[ens]  [skip] {mid}: {why}')
    return members, dropped


def discover_members(panel=DEFAULT_PANEL, seeds=None, include_released=True,
                     keep_failed=False, verbose=True):
    """[(member_id, {aa_set: ckpt}, {aa_set: epoch})], plus the dropped ones.

    A member needs BOTH aa_sets. One-sided runs are returned in `dropped` with
    the reason rather than being half-scored.
    """
    seeds = default_seeds(panel, keep_failed) if seeds is None else list(seeds)

    wanted = []
    if include_released:
        wanted.append((RELEASED_ID,
                       {aa: os.path.join(INPUT_DIR, f) for aa, f in RELEASED_WEIGHTS.items()},
                       {aa: None for aa in AA_SETS}))
    for seed in seeds:
        paths, epochs, why = {}, {}, None
        for aa_set in AA_SETS:
            ckpt, info = lc_checkpoint(panel, seed, aa_set)
            if ckpt is None:
                why = f'{aa_set}: {info}'
                break
            paths[aa_set], epochs[aa_set] = ckpt, info
        wanted.append((member_id(panel, seed), paths, epochs) if why is None
                      else (member_id(panel, seed), why, None))

    members, dropped = [], []
    for mid, paths, epochs in wanted:
        if not isinstance(paths, dict):
            dropped.append((mid, paths))
            continue
        gone = [aa for aa, p in paths.items() if not os.path.exists(p)]
        if gone:
            dropped.append((mid, f'checkpoint missing for {", ".join(gone)}'))
            continue
        members.append((mid, paths, epochs))

    if verbose:
        print(f'[ens]  panel {panel}, seeds {seeds}'
              f'{", seed0 included" if include_released else ", seed0 excluded"}')
        for mid, _, epochs in members:
            ep = ', '.join(f'{aa}=' + ('packaged' if epochs[aa] is None else str(epochs[aa]))
                           for aa in AA_SETS)
            print(f'[ens]  member {mid:14s} epochs: {ep}')
        for mid, why in dropped:
            print(f'[ens]  [skip] {mid}: {why}')
        print(f'[ens]  {len(members)} member(s) usable')
    return members, dropped


# =====================================================================================
#   2) The tables, and which spelling each allele's graph pickle uses
# =====================================================================================
def load_test_tables(output_dir=OUTPUT_DIR):
    """HLA -> (test table, peptide column), prepared as the summary scripts do."""
    import protein_assignment as pa

    out = {}
    for hla in pa.TEST_HLAS:
        path = os.path.join(output_dir, f'{hla}_test_final.csv')
        if not os.path.exists(path):
            continue
        a = pd.read_csv(path)
        if 'Original' not in a.columns:
            continue
        col = 'AA' if 'AA' in a.columns else 'Peptide'
        if col not in a.columns:
            continue
        a = a.copy()
        a[col] = a[col].astype(str).str.strip()
        a['Original'] = a['Original'].astype(str).str.strip()
        if hla == 'DRB1_1503':
            a = a[a['Original'].isin(C1503)]
        if len(a):
            out[hla] = (a, col)
    return out


def pickle_spellings(hlas, th, input_dir=INPUT_DIR):
    """{spelling_used_on_disk: HLA}, plus the alleles with no graph pickle.

    The graph pickles are named either alpha_9mers_DRB1_0818_... or with the
    bare number alpha_9mers_0405_..., and test_mhciifold_gnn.py accepts both.
    ablation_scoring builds the pickle name straight from the allele it is
    given, so the spelling is resolved here and the resolved one is handed to
    it -- otherwise a bare-number allele would silently be left out of the
    ensemble while the packaged run scored it.
    """
    import ablation_scoring as ab

    found, missing = {}, []
    for hla in hlas:
        cands = [hla] + ([hla[5:]] if hla.startswith('DRB1_') else [])
        for c in cands:
            if os.path.exists(os.path.join(input_dir, ab.pickle_name(c, th))):
                found[c] = hla
                break
        else:
            missing.append(hla)
    return found, missing


# =====================================================================================
#   3) Scoring every member
# =====================================================================================
def score_members(members, tables, batch_size=256, input_dir=INPUT_DIR):
    """{member: {HLA: Series(AA -> raw GeoMean)}} per aa_set.

    Returns {aa_set: {member: {HLA: Series}}}.

    One pass per aa_set, not one per member: ablation_scoring.score_checkpoints
    builds each allele's graphs once and pushes them through every loaded
    model, and the graphs depend only on (cfg, aa_set). Five members therefore
    cost two graph-building passes and ten forward passes, rather than ten of
    each.
    """
    import ablation_scoring as ab

    cfg = ab.CFG[CFG_KEY]
    spellings, no_pickle = pickle_spellings(sorted(tables), cfg['th'], input_dir)
    if no_pickle:
        print(f'[ens]  [warn] no graph pickle for {len(no_pickle)} allele(s): '
              f'{no_pickle[:5]}{" ..." if len(no_pickle) > 5 else ""}', flush=True)
    if not spellings:
        raise SystemExit(f'no test allele has a th={cfg["th"]} graph pickle in {input_dir}')

    def peptides_of(spelling):
        a, col = tables[spellings[spelling]]
        return list(dict.fromkeys(a[col]))

    out = {}
    for aa_set in AA_SETS:
        ckpts = {mid: paths[aa_set] for mid, paths, _ in members}
        # A checkpoint reused by two members would collapse in this dict, so
        # the scoring is keyed by path and fanned back out to member ids below.
        scored = ab.score_checkpoints(list(ckpts.values()), input_dir, cfg, aa_set,
                                      sorted(spellings), peptides_of,
                                      batch_size=batch_size, tag=f'ens/{aa_set}')
        per_member = {}
        for mid, path in ckpts.items():
            got = scored.get(path)
            if not got:
                print(f'[ens]  [warn] {mid}/{aa_set}: nothing scored', flush=True)
                continue
            # back to the allele spelling the evaluation uses
            per_member[mid] = {spellings[s]: v for s, v in got.items() if s in spellings}
        out[aa_set] = per_member
    return out


def write_parquets(scores, tables, out_dir=OUTPUT_DIR, arm=ARM_AUGMENTED):
    """One ensemble parquet per allele, named for the arm. -> (n_written, members)."""
    members = sorted({m for per in scores.values() for m in per})
    # Both sides or nothing: the score is a geometric mean of the pair, so a
    # member scored on only one aa_set is dropped rather than half-used.
    complete = [m for m in members
                if all(m in scores[aa] for aa in AA_SETS)]
    half = [m for m in members if m not in complete]
    for m in half:
        print(f'[ens]  [skip] {m}: scored on only one aa_set, dropped', flush=True)
    if not complete:
        raise SystemExit('no member scored both aa_sets')

    os.makedirs(out_dir, exist_ok=True)
    n_written = 0
    for hla, (a, col) in sorted(tables.items()):
        frame = {}
        for m in complete:
            for aa_set in AA_SETS:
                s = scores[aa_set][m].get(hla)
                if s is not None:
                    frame[f'{m}{SEP}{aa_set}'] = s
        if not frame:
            continue
        df = pd.DataFrame(frame)
        df.index.name = 'AA'
        df = df.reset_index()
        # Written under the stripped spelling, as every other parquet in the
        # package is, which is how the evaluation looks them up.
        key = hla[5:] if hla.startswith('DRB1_') else hla
        path = os.path.join(out_dir, parquet_name(arm).format(hla=key))
        df.to_parquet(path, index=False)
        n_written += 1
        got = sorted({c.split(SEP)[0] for c in frame})
        print(f'[ens]  {hla}: {len(df)} peptides, {len(got)} member(s) '
              f'-> {os.path.basename(path)}', flush=True)
        if len(got) != len(complete):
            print(f'[ens]  [warn] {hla}: missing member(s) '
                  f'{sorted(set(complete) - set(got))}', flush=True)
    return n_written, complete


# =====================================================================================
#   4) What the consumers call
# =====================================================================================
def load_members(hla, ensemble_dir=OUTPUT_DIR, arm=ARM_AUGMENTED):
    """The member frame for one allele, indexed by AA, or None if there is none.

    `arm` picks which ensemble parquet is read, so a consumer always gets the
    arm it asked for rather than whichever pass ran last.
    """
    keys = ([hla[5:]] if hla.startswith('DRB1_') else []) + [hla]
    for key in keys:
        path = os.path.join(ensemble_dir, parquet_name(arm).format(hla=key))
        if os.path.exists(path):
            break
    else:
        return None
    df = pd.read_parquet(path)
    if 'AA' not in df.columns:
        return None
    df['AA'] = df['AA'].astype(str).str.strip()
    return df.drop_duplicates(subset='AA', keep='first').set_index('AA')


def members_in(member_df):
    """The member ids a frame holds both aa_sets for, in a stable order."""
    seen = {}
    for c in member_df.columns:
        m = _COL_RE.match(str(c))
        if m:
            seen.setdefault(m.group('member'), set()).add(m.group('aa_set'))
    return sorted(m for m, aa in seen.items() if set(AA_SETS) <= aa)


def rank_normalise(series):
    """Ranks WITHIN one allele's table, scaled to (0, 1].

    A local copy, as in every other script here: ties share a rank and
    unscored peptides stay NaN, so the group sizes -- and every frank
    denominator -- are untouched.
    """
    r = series.rank(method='average', ascending=True)
    return r / r.max()


def member_scores(peptides, member_df, members=None):
    """One column per member: that member's MHCIIFold-GNN score on this table.

    DataFrame indexed like `peptides`, column per member id. This is the shared
    half of the two averaging levels:

      score level   average these columns into one score, then compute one
                    frank ratio from it -- the ensemble IS the model
      metric level  compute a frank ratio from each column separately, then
                    average the ratios -- the expected performance of ONE model

    Members whose columns are entirely unscored here are left out, so a caller
    never averages in a column of NaN.
    """
    members = members_in(member_df) if members is None else list(members)
    cols = {}
    for m in members:
        mapped = [rank_normalise(peptides.map(member_df[f'{m}{SEP}{aa}']))
                  for aa in AA_SETS]
        s = (mapped[0] * mapped[1]) ** (1 / 2)
        if s.notna().any():
            cols[m] = s
    return pd.DataFrame(cols, index=peptides.index)


def combine(peptides, member_df, combine_how='arith', members=None):
    """The ensembled MHCIIFold-GNN score, aligned to `peptides`.

    `peptides` is the peptide column of the table being evaluated, so the
    rank-normalisation below is against THAT table -- which is the invariant
    the whole pipeline rests on, and the reason the parquet holds raw scores.

    Returns (Series, members_used, n_partial) where n_partial counts peptides
    that some but not all members scored. Every member scores the same graph
    pickles from the same peptide list, so n_partial should be 0; a non-zero
    count means the members do not cover the same peptides and the mean would
    be taken over a different set per peptide, which the caller reports.
    """
    stacked = member_scores(peptides, member_df, members)
    used = list(stacked.columns)
    if not used:
        return pd.Series(np.nan, index=peptides.index), [], 0

    n_have = stacked.notna().sum(axis=1)
    n_partial = int(((n_have > 0) & (n_have < len(used))).sum())

    if combine_how == 'geo':
        out = np.exp(np.log(stacked + 1e-10).mean(axis=1, skipna=True))
        out = out.where(n_have > 0)
    else:
        out = stacked.mean(axis=1, skipna=True)
    return out, used, n_partial


# =====================================================================================
#   5) Self-check against test_mhciifold_gnn.py's own parquet
# =====================================================================================
def self_check(hla=None, out_dir=OUTPUT_DIR, batch_size=256):
    """Rescore seed0 here and diff it against the packaged parquet.

    This module reaches the packaged weights through
    ablation_scoring.build_graphs, while test_mhciifold_gnn.py has its own
    feature builder. For the baseline configuration the two should produce
    identical node and edge tables; this is what proves it on real data.
    """
    tables = load_test_tables(out_dir)
    if not tables:
        raise SystemExit(f'no <HLA>_test_final.csv under {out_dir}')

    if hla is None:
        for cand in sorted(tables):
            key = cand[5:] if cand.startswith('DRB1_') else cand
            if all(os.path.exists(os.path.join(
                    out_dir, f'{key}_epitope_test_released_{aa}.parquet'))
                    for aa in AA_SETS):
                hla = cand
                break
    if hla is None:
        raise SystemExit(
            f'nothing to compare against: no allele in {out_dir} has both\n'
            f'  <HLA>_epitope_test_released_all_aa.parquet\n'
            f'  <HLA>_epitope_test_released_only_HLA_aa.parquet\n\n'
            f'test_mhciifold_gnn.py writes those, and the end-to-end driver\n'
            f'writes them into a sandbox it deletes, so the repository\n'
            f'output_data/ never holds them. Either:\n'
            f'  - let run_test_set_end_to_end.py run this check itself (it does,\n'
            f'    right after the scoring step, unless --skip-builder-check), or\n'
            f'  - keep a run\'s sandbox with --work-dir W and point this at it:\n'
            f'        python ensemble_scoring.py --self-check --out-dir W/output_data')
    if hla not in tables:
        raise SystemExit(f'{hla} has no test table')
    print(f'[check] allele: {hla}')

    members, _ = discover_members(include_released=True, seeds=[], verbose=False)
    scores = score_members(members, {hla: tables[hla]}, batch_size=batch_size)

    key = hla[5:] if hla.startswith('DRB1_') else hla
    worst = 0.0
    for aa_set in AA_SETS:
        mine = scores[aa_set].get(RELEASED_ID, {}).get(hla)
        path = os.path.join(out_dir, f'{key}_epitope_test_released_{aa_set}.parquet')
        if mine is None or not os.path.exists(path):
            print(f'[check] {aa_set}: nothing to compare ({"no score" if mine is None else path})')
            continue
        ref = pd.read_parquet(path)[['AA', 'GeoMean']]
        ref['AA'] = ref['AA'].astype(str).str.strip()
        ref = ref.drop_duplicates(subset='AA', keep='first').set_index('AA')['GeoMean']
        common = mine.index.intersection(ref.index)
        if not len(common):
            print(f'[check] {aa_set}: no peptide in common')
            continue
        d = (mine.loc[common].astype(float) - ref.loc[common].astype(float)).abs()
        worst = max(worst, float(d.max()))
        print(f'[check] {aa_set}: {len(common)} peptide(s) compared, '
              f'max |diff| {d.max():.3e}, mean |diff| {d.mean():.3e}, '
              f'pearson {mine.loc[common].corr(ref.loc[common]):.8f}')
        only_mine, only_ref = len(mine.index.difference(ref.index)), len(ref.index.difference(mine.index))
        if only_mine or only_ref:
            print(f'[check] {aa_set}: {only_mine} peptide(s) only here, '
                  f'{only_ref} only in the packaged parquet '
                  f'(the two take their peptide list from different files)')
    print('\nMATCH' if worst < 1e-5 else
          '\nMISMATCH -- the two feature builders disagree; do NOT trust a table yet')
    return worst


# =====================================================================================
#   6) Command line
# =====================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--arm', default=ARM_AUGMENTED, choices=ARMS,
                   help=f'which weights to ensemble. {ARM_AUGMENTED} (default): '
                        f'the packaged pair plus the learning-curve seeds of '
                        f'--panel. {ARM_PEPSEQ_ONLY}: the runs under '
                        f'PEPSEQ_ONLY_WEIGHTS_DIR, trained on the 14 PepSeq '
                        f'alleles alone. The scoring is identical either way; '
                        f'only the checkpoints and the output name differ.')
    p.add_argument('--weights-dir', default=None,
                   help=f'the PepSeq-only run folders (--arm {ARM_PEPSEQ_ONLY} '
                        f'only). Default: $PEPSEQ_ONLY_WEIGHTS_DIR.')
    p.add_argument('--panel', type=int, default=DEFAULT_PANEL,
                   help=f'learning-curve panel to take the seeds from (default {DEFAULT_PANEL})')
    p.add_argument('--seeds', default=None,
                   help='comma-separated seeds (default: every seed of the panel '
                        'whose training did not collapse)')
    p.add_argument('--no-seed0', '--no-released', dest='no_released',
                   action='store_true',
                   help='leave the packaged model pair out, for an ensemble of '
                        'one training panel only')
    p.add_argument('--keep-failed', action='store_true',
                   help='keep the seeds in lc_defs.FAILED_RUNS (diagnosis only)')
    p.add_argument('--batch-size', type=int, default=256,
                   help='inference batch size; never changes the scores (default 256)')
    p.add_argument('--out-dir', default=OUTPUT_DIR,
                   help='where the per-allele tables are and the parquets go '
                        '(default: output_data/)')
    p.add_argument('--allow-single', action='store_true',
                   help='permit an ensemble of one member (debugging; the '
                        'result is the single-model score)')
    p.add_argument('--self-check', action='store_true',
                   help='rescore seed0 and diff it against the packaged '
                        'parquet, then exit')
    p.add_argument('--hla', default=None, help='allele for --self-check')
    args = p.parse_args()

    if args.self_check:
        if args.arm != ARM_AUGMENTED:
            # The check diffs the packaged pair against the parquet
            # test_mhciifold_gnn.py wrote with its own builder. That compares
            # the two FEATURE BUILDERS, which are the same code for every arm,
            # and the PepSeq-only arm has no packaged pair to diff. Running it
            # once on the augmented arm therefore covers both.
            print(f'[check] nothing to check for --arm {args.arm}: the builder '
                  f'check is arm-independent and runs on {ARM_AUGMENTED}')
            raise SystemExit(0)
        worst = self_check(args.hla, args.out_dir, args.batch_size)
        raise SystemExit(0 if worst < 1e-5 else 1)

    seeds = ([int(s) for s in args.seeds.split(',') if s.strip()]
             if args.seeds else None)
    if args.arm == ARM_PEPSEQ_ONLY:
        members, dropped = discover_pepseq_members(args.weights_dir, seeds)
    else:
        members, dropped = discover_members(args.panel, seeds,
                                            include_released=not args.no_released,
                                            keep_failed=args.keep_failed)
    if not members:
        raise SystemExit('no usable ensemble member; nothing to score')
    if len(members) < 2 and not args.allow_single:
        # Asking for an ensemble and silently getting one member would produce
        # the single-model table under an ensemble heading, after hours of
        # scoring. Fail here instead, where the reason is still visible.
        where = (f'{args.weights_dir or PEPSEQ_ONLY_WEIGHTS_DIR} holds the '
                 f'pepseq_only_<aa_set>_seed<seed> run folders'
                 if args.arm == ARM_PEPSEQ_ONLY else
                 f'input_data/learning_curve/gnn_results/ holds the panel '
                 f'{args.panel} run folders')
        raise SystemExit(
            f'only {len(members)} member resolved ({members[0][0]}), so this '
            f'would be the single-model run under an ensemble label. Check that '
            f'{where}, or pass --allow-single if one member is really what you '
            f'want.')

    tables = load_test_tables(args.out_dir)
    if not tables:
        raise SystemExit(f'no <HLA>_test_final.csv under {args.out_dir}')
    print(f'[ens]  {len(tables)} allele table(s)', flush=True)

    scores = score_members(members, tables, batch_size=args.batch_size)
    n_written, complete = write_parquets(scores, tables, args.out_dir, args.arm)
    print(f'[ens]  {n_written} allele parquet(s) written, '
          f'{len(complete)} member(s): {", ".join(complete)}')
    if dropped:
        print(f'[ens]  {len(dropped)} member(s) dropped: '
              f'{", ".join(m for m, _ in dropped)}')


if __name__ == '__main__':
    main()
