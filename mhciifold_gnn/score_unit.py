"""
MHCIIFold-GNN -- SCORE ONE UNIT OF S11 / S12, FOR PARALLEL RUNS
================================================================

S11 and S12 score ~200 checkpoints. Run serially that is hours; the work is
embarrassingly parallel, so this script computes ONE unit and writes its
scores to a cache directory. ablation_summary.py and learning_curve_summary.py
then read that cache with --scores-dir and build the tables without loading a
single model.

    python score_unit.py manifest [<scores_dir>] [<kinds>]
        list the units, one per line. <kinds> is a comma-separated
        subset of s11,s12gnn,s12nmp -- so 's11' lists only the
        ablation units.
    python score_unit.py s11   <version> <aa_set>        <scores_dir>
    python score_unit.py s12gnn <panel> <seed> <aa_set>  <scores_dir>
    python score_unit.py s12nmp <panel> <arm>            <scores_dir>

Each writes exactly one pickle, named by CACHE_NAME below, holding either
{HLA: Series(AA -> score)} or, for the NetMHCIIpan arm, the ensembled
prediction frame. A unit whose output already exists is skipped, so a failed
array can be resubmitted without redoing the finished work.

The cache is scores only. Every ratio, CI and table is still computed by the
summary scripts, from these numbers, exactly as in a serial run.
"""
import os
import pickle
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

VERSION = 'baseline'


def cache_name(kind, *parts):
    """The one filename a unit owns. Shared with the summary scripts."""
    return f'{kind}_' + '_'.join(str(p) for p in parts) + '.pkl'


def _tables():
    """HLA -> its test table, prepared as the summary scripts prepare it."""
    import pandas as pd
    import protein_assignment as pa

    C1503 = ['TKLRELSELSLLSLYGIHKQ', 'GVLQGITSWGSEPCALPERP']
    out = {}
    for hla in pa.TEST_HLAS:
        path = os.path.join(OUTPUT_DIR, f'{hla}_test_final.csv')
        if not os.path.exists(path):
            continue
        a = pd.read_csv(path)
        a['AA'] = (a['AA'] if 'AA' in a.columns else a['Peptide']).astype(str).str.strip()
        if hla == 'DRB1_1503':
            a = a[a['Original'].isin(C1503)]
            if a.empty:
                continue
        out[hla] = a
    return out


def run_s11(version, aa_set, dest):
    import ablation_scoring as ab

    tables = _tables()

    def peptides_of(hla):
        return list(dict.fromkeys(tables[hla]['AA']))

    scores, why = ab.score_version(os.path.join(INPUT_DIR, 'ablation'), INPUT_DIR,
                                   version, aa_set, sorted(tables), peptides_of)
    return {'scores': scores, 'reason': why}


def run_s12gnn(panel, seed, aa_set, dest):
    import ablation_scoring as ab

    tables = _tables()
    import lc_defs as defs
    d = os.path.join(INPUT_DIR, 'learning_curve', 'gnn_results',
                     defs.gnn_run_name(panel, seed, aa_set))

    import glob
    import re
    found = [(f, int(re.search(r'epoch0*(\d+)', os.path.basename(f)).group(1)))
             for f in sorted(glob.glob(os.path.join(d, '*.pth')))
             if re.search(r'epoch0*(\d+)', os.path.basename(f))]
    if len(found) != 1:
        return {'scores': None,
                'reason': f'{len(found)} checkpoint(s) in {d}'}
    ckpt, epoch = found[0]

    def peptides_of(hla):
        return list(dict.fromkeys(tables[hla]['AA']))

    scores, why = ab.score_checkpoint(ckpt, INPUT_DIR, ab.CFG[VERSION], aa_set,
                                      sorted(tables), peptides_of,
                                      tag=f'n{panel}_seed{seed}/{aa_set}')
    return {'scores': scores, 'reason': why, 'epoch': epoch}


def run_s12nmp(panel, arm, dest):
    import numpy as np
    import nmp_scoring as nmp
    import lc_defs as defs

    tables = _tables()
    feats = nmp.TestFeatures(INPUT_DIR, tables)

    models = defs.models_for(panel, arm)
    root = os.path.join(INPUT_DIR, 'learning_curve', 'netmhciipan_rebuilt')

    ref, scores, used = None, [], {}
    for mi in models:
        run = defs.nmp_run_name(mi, panel, arm)
        ckpt, epoch = nmp.find_checkpoint(os.path.join(root, run))
        if ckpt is None:
            return {'frame': None, 'reason': f'model {mi}: {epoch}'}
        df = nmp.score_checkpoint(ckpt, feats)
        if ref is None:
            ref = df
        scores.append(df['predicted_score'].to_numpy(dtype=float))
        used[mi] = epoch

    out = ref.copy()
    out['predicted_score'] = np.mean(np.vstack(scores), axis=0)
    return {'frame': out, 'used': used, 'reason': None}


def manifest(dest=None, only=None):
    """One line per unit: the arguments this script takes, minus the dest.

    Printed in a fixed order so a SLURM array index always names the same
    unit. With a dest, units whose cache file already exists are left out,
    so a partly finished sweep can be resubmitted as a smaller array.
    """
    import glob

    import lc_defs as defs

    lines = []
    for d in sorted(glob.glob(os.path.join(INPUT_DIR, 'ablation', '*'))):
        if not os.path.isdir(d) or not glob.glob(os.path.join(d, '*.pth')):
            continue
        v = os.path.basename(d)
        for aa in defs.AA_SETS:
            lines.append((f's11 {v} {aa}', cache_name('s11', v, aa)))
    for panel, seed, aa in defs.gnn_units():
        lines.append((f's12gnn {panel} {seed} {aa}',
                      cache_name('s12gnn', f'n{panel}', f'seed{seed}', aa)))
    for panel, arm in defs.nmp_units():
        lines.append((f's12nmp {panel} {arm}', cache_name('s12nmp', f'n{panel}', arm)))

    if only:
        keep = tuple(k.strip() for k in only.split(',') if k.strip())
        lines = [(l, n) for l, n in lines if l.split()[0] in keep]
    if dest:
        lines = [(l, n) for l, n in lines if not os.path.exists(os.path.join(dest, n))]
    return [l for l, _ in lines]


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == 'manifest':
        for line in manifest(sys.argv[2] if len(sys.argv) > 2 else None,
                             sys.argv[3] if len(sys.argv) > 3 else None):
            print(line)
        return

    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    kind = sys.argv[1]

    if kind == 's11':
        version, aa_set, dest = sys.argv[2], sys.argv[3], sys.argv[4]
        name, fn, args = cache_name('s11', version, aa_set), run_s11, (version, aa_set)
    elif kind == 's12gnn':
        panel, seed, aa_set, dest = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
        name = cache_name('s12gnn', f'n{panel}', f'seed{seed}', aa_set)
        fn, args = run_s12gnn, (int(panel), int(seed), aa_set)
    elif kind == 's12nmp':
        panel, arm, dest = sys.argv[2], sys.argv[3], sys.argv[4]
        name = cache_name('s12nmp', f'n{panel}', arm)
        fn, args = run_s12nmp, (int(panel), arm)
    else:
        raise SystemExit(f'unknown unit kind {kind!r}')

    os.makedirs(dest, exist_ok=True)
    path = os.path.join(dest, name)
    if os.path.exists(path):
        print(f'already done: {path}')
        return

    print(f'unit   : {kind} {" ".join(str(a) for a in args)}')
    print(f'writing: {path}', flush=True)
    payload = fn(*args, dest)

    tmp = path + f'.tmp{os.getpid()}'
    with open(tmp, 'wb') as f:
        pickle.dump(payload, f, protocol=4)
    os.replace(tmp, path)                  # atomic: a reader never sees a part file
    print('done', flush=True)


if __name__ == '__main__':
    main()
