"""
MHCIIFold-GNN -- ipTM VERSUS BINDING LABEL
==========================================

Does AlphaFold3's own confidence in the peptide-MHC interface separate binders
from non-binders? If it did, the GNN would be adding little over a number AF3
already hands us.

ipTM scores the predicted interface of one complex. Peptides longer than 9
residues are predicted as overlapping 9mer windows, so a peptide's value is the
MEAN ipTM of its windows, and a peptide is used only when EVERY window was
predicted -- the same all-or-nothing rule the scoring scripts use.

Three data sources are kept apart, because they are labelled differently and
cover different alleles:

    pepseq        in-house PepSeq binding data     (training)
    netmhciipan   NetMHCIIpan 4.3 binding affinity (training)
    epitopes      validation + test epitopes and their decoys

WHAT IT PRODUCES
----------------
1. Mean ipTM by label and source                  (one boxplot)
2. Mean ipTM per allele, binder vs non-binder     (one boxplot per source)
3. FCM vs mean ipTM per peptide                   (one scatter per source)
4. The same scatter, one small panel per allele   (grid per source)

FCM is the structure confidence the GNN itself uses, rebuilt here from the
per-atom pLDDT pickles:

    conf = 1 - residue_pLDDT / 100      averaged over a 9mer's 9 peptide residues
    FCM  = geometric mean of that over the peptide's windows

so FCM and ipTM point OPPOSITE WAYS: lower FCM and higher ipTM both mean more
confident. A NEGATIVE correlation is the two metrics agreeing.

LABEL CONVENTION
----------------
The network is trained against `1 - y`, so a binder is label 0 everywhere in
this repository (see the README). LABEL_BINDER below keeps that.

COMMAND LINE
------------
    python iptm_vs_labels.py [--value-key iptm] [--no-fcm] [--no-plot]
                             [--save-tables]

NOTE ON PATHS: the pickles and the peptide CSVs are read from input_data/;
every figure and table is written to output_data/. Both folders sit next to
this script.
"""
import argparse
import glob
import os
import pickle
import re
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

IPTM_GLOB = os.path.join(INPUT_DIR, 'iptm', '*_iptm.pkl')
PLDDT_TRAIN_GLOB = os.path.join(INPUT_DIR, 'plddt', 'train', '*_peptide_plddt_train.pkl')
PLDDT_EPI_GLOBS = [
    os.path.join(INPUT_DIR, 'plddt', 'validation_test', '*_peptide_plddt_validation.pkl'),
    os.path.join(INPUT_DIR, 'plddt', 'validation_test', '*_peptide_plddt_test.pkl'),
]

# source -> (peptide CSV, peptide column)
SOURCES = OrderedDict([
    ('pepseq',      ('pepseq_drb1_binding_data.csv',        'peptide')),
    ('netmhciipan', ('netmhciipan_ba_peptides_full.csv',    'peptide')),
    ('epitopes',    ('external_validation_and_test_set.csv', 'AA')),
])
NICE_NAME = {'pepseq': 'PepSeq', 'netmhciipan': 'NetMHCIIpan BA data',
             'epitopes': 'Epitopes'}

LABEL_BINDER, LABEL_NONBINDER = 0, 1
LABEL_NAME = {LABEL_BINDER: 'Binder', LABEL_NONBINDER: 'Nonbinder'}
HUE_ORDER = ['Binder', 'Nonbinder']
COLOR = {'Binder': 'tab:orange', 'Nonbinder': 'tab:blue'}

WINDOW = 9
SHOW_N_ISSUES = 15

parser = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--value-key', default='iptm',
                    help="which value in the pickles ('iptm', 'ptm', "
                         "'ranking_score', ...). Default iptm.")
parser.add_argument('--no-fcm', action='store_true',
                    help='skip the FCM comparison (figures 3 and 4)')
parser.add_argument('--no-plot', action='store_true',
                    help='save the figures without opening a window')
parser.add_argument('--save-tables', action='store_true',
                    help='also write the per-peptide tables as CSV')
args = parser.parse_args()

if args.no_plot:
    matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
import seaborn as sns                                              # noqa: E402
from scipy.stats import pearsonr, spearmanr                        # noqa: E402

VALUE_LABEL = f'Mean {args.value_key}'


# =====================================================================================
#   1) Allele names
# =====================================================================================
_DPQ_RE = re.compile(
    r'^(?:HLA[-_]?)?(D[PQ]A1)[-_]?(\d{2})[-_]?(\d{2})[-_]?(D[PQ]B1)[-_]?(\d{2})[-_]?(\d{2})$',
    re.IGNORECASE)
_HLA_PREFIX_RE = re.compile(r'^hla[-_]?(?=\d{4}$|DRB[1345][-_]?\d{4}$)', re.IGNORECASE)
_DRB_RE = re.compile(r'^(DRB[1345])[-_]?(\d{4})$', re.IGNORECASE)


def normalize_hla(raw):
    """Pickle key -> the spelling the peptide CSVs use.

        0401                 -> DRB1_0401     bare 4 digits mean DRB1
        DRB3_0101            -> DRB3_0101     a non-DRB1 gene keeps its name
        hla0102_epitopes     -> DRB1_0102     suffix off, then the 'hla' prefix
        DPA1_01_03DPB1_02_01 -> HLA-DPA10103-DPB10201
    """
    n = str(raw).strip()
    low = n.lower()
    for suf in ('_epitopes', '-epitopes', '.epitopes', 'epitopes'):
        if low.endswith(suf):
            n = n[:len(n) - len(suf)]
            break
    n = n.strip('_-. ')

    m = _DPQ_RE.match(n)
    if m:
        a, a1, a2, b, b1, b2 = m.groups()
        return f'HLA-{a.upper()}{a1}{a2}-{b.upper()}{b1}{b2}'

    n = _HLA_PREFIX_RE.sub('', n)
    if re.match(r'^\d{4}$', n):
        return 'DRB1_' + n
    m = _DRB_RE.match(n)
    if m:
        return f'{m.group(1).upper()}_{m.group(2)}'
    return n


def source_of(filename):
    """Which data source a pickle belongs to, from its file name."""
    low = os.path.basename(filename).lower()
    if 'netmhciipan' in low:
        return 'netmhciipan'
    if 'epitopes' in low:
        return 'epitopes'
    return 'pepseq'          # pepseqTrain and overlap_peptides carry neither word


# =====================================================================================
#   2) ipTM of every 9mer
# =====================================================================================
files = sorted(glob.glob(IPTM_GLOB))
if not files:
    raise SystemExit(f'nothing matched {IPTM_GLOB}\n'
                     f'See input_data/required_input_files.txt.')

NINEMERS = {s: OrderedDict() for s in SOURCES}
for path in files:
    src = source_of(path)
    with open(path, 'rb') as fh:
        obj = pickle.load(fh)
    for raw_hla, peps in obj.items():
        bucket = NINEMERS[src].setdefault(normalize_hla(raw_hla), {})
        for pep, summary in peps.items():
            # the extractor stored the whole summary dict; take the one value
            value = summary[args.value_key] if isinstance(summary, dict) else summary
            bucket[pep.upper()] = float(value)

print(f'{len(files)} pickle(s) in {os.path.dirname(IPTM_GLOB)}')
for src in SOURCES:
    n_pep = sum(len(v) for v in NINEMERS[src].values())
    print(f'  {src:<12} {len(NINEMERS[src]):2d} alleles, {n_pep:8d} 9mers')


# =====================================================================================
#   3) Per-peptide tables
# =====================================================================================
def label_map_for(df, name):
    """How this table stores the truth. Guessing wrong would silently invert the
    analysis, so an unrecognised column raises instead."""
    if 'status' in df.columns:
        unknown = set(df['status'].dropna().astype(str)) - {'binder', 'nonbinder'}
        if unknown:
            raise SystemExit(f'{name}: unexpected status values {sorted(unknown)}')
        return 'status', {'binder': LABEL_BINDER, 'nonbinder': LABEL_NONBINDER}

    for col in ('score', 'label', 'Label'):
        if col in df.columns:
            vals = set(pd.to_numeric(df[col], errors='coerce').dropna().unique())
            if not vals <= {0.0, 1.0}:
                raise SystemExit(f'{name}: {col!r} is not 0/1, it holds {sorted(vals)[:8]}')
            return col, {1.0: LABEL_BINDER, 0.0: LABEL_NONBINDER}   # score 1 = binder

    raise SystemExit(f'{name}: no status/score/label column; columns are {list(df.columns)}')


def peptide_mean(peptide, nine_mers):
    """Mean ipTM over the peptide's windows, or (None, the first missing window).

    Every window must be present, the same all-or-nothing rule the scoring
    scripts apply.
    """
    if len(peptide) < WINDOW:
        return None, f'<{WINDOW} aa'
    vals = []
    for i in range(len(peptide) - WINDOW + 1):
        w = peptide[i:i + WINDOW]
        v = nine_mers.get(w)
        if v is None:
            return None, w
        vals.append(v)
    return vals, None


TABLES, report = {}, {'no_rows': [], 'dropped': [], 'too_short': [], 'conflicting': []}

for src, (csv_name, pep_col) in SOURCES.items():
    csv_path = os.path.join(INPUT_DIR, csv_name)
    if not os.path.exists(csv_path):
        raise SystemExit(f'{src}: {csv_path} not found\n'
                         f'See input_data/required_input_files.txt.')

    print('=' * 74)
    print(f'{src.upper()}   <- {csv_name}')

    df = pd.read_csv(csv_path, index_col=0) if src == 'epitopes' else pd.read_csv(csv_path)
    if pep_col not in df.columns:
        raise SystemExit(f'{src}: no {pep_col!r} column; columns are {list(df.columns)}')

    lab_col, lab_map = label_map_for(df, src)
    print(f'rows {len(df)}   label column {lab_col!r}   mapping {lab_map}')

    rows = []
    for hla, nine in NINEMERS[src].items():
        sub = df[df['HLA'] == hla]
        if not len(sub):
            report['no_rows'].append((src, hla))
            print(f'  {hla:<24}  no rows in the table')
            continue

        seen = OrderedDict()                     # first row wins for a repeat
        for pep, lab in zip(sub[pep_col].astype(str), sub[lab_col]):
            pep = pep.strip()
            if pep in seen:
                if seen[pep] != lab:
                    report['conflicting'].append((src, hla, pep, [seen[pep], lab]))
                continue
            seen[pep] = lab

        n_ok = n_drop = 0
        for pep, lab in seen.items():
            vals, missing = peptide_mean(pep.upper(), nine)
            if vals is None:
                key = 'too_short' if missing == f'<{WINDOW} aa' else 'dropped'
                report[key].append((src, hla, pep) if key == 'too_short'
                                   else (src, hla, pep, missing))
                n_drop += 1
                continue

            key = lab.strip() if isinstance(lab, str) else float(lab)
            if key not in lab_map:
                report['dropped'].append((src, hla, pep, f'unmapped label {lab!r}'))
                n_drop += 1
                continue

            rows.append({'HLA': hla, 'Peptide': pep, 'n_9mers': len(vals),
                         'iptm_mean': float(np.mean(vals)), 'Label': lab_map[key]})
            n_ok += 1

        print(f'  {hla:<24}  {len(seen):6d} peptides -> {n_ok:6d} kept, {n_drop:5d} dropped')

    TABLES[src] = pd.DataFrame(
        rows, columns=['HLA', 'Peptide', 'n_9mers', 'iptm_mean', 'Label'])

print('=' * 74)
print('RESULT')
for src in SOURCES:
    d = TABLES[src]
    if len(d):
        nb = int((d['Label'] == LABEL_BINDER).sum())
        print(f'  {src:<12} {len(d):7d} peptides, {d["HLA"].nunique():2d} alleles   '
              f'binders {nb:6d}, nonbinders {len(d) - nb:6d}')
    else:
        print(f'  {src:<12} EMPTY')

for label, key in (('alleles with no rows in their table', 'no_rows'),
                   ('peptides dropped -- a 9mer window was missing', 'dropped'),
                   ('peptides shorter than the window', 'too_short'),
                   ('same peptide with two labels (first kept)', 'conflicting')):
    items = report[key]
    if items:
        print(f'\n{label}: {len(items)}')
        for it in items[:SHOW_N_ISSUES]:
            print(f'   {it}')
        if len(items) > SHOW_N_ISSUES:
            print(f'   ... and {len(items) - SHOW_N_ISSUES} more')

if not any(len(d) for d in TABLES.values()):
    raise SystemExit('every table is empty -- check that the pickles and the '
                     'peptide CSVs use the same allele spelling')


# =====================================================================================
#   4) FCM, rebuilt from the per-atom pLDDT pickles
# =====================================================================================
# Heavy atoms per residue; AF3 writes no hydrogens. The C-terminal residue
# carries one extra, OXT.
HEAVY = {'G': 4, 'A': 5, 'S': 6, 'C': 6, 'P': 7, 'T': 7, 'V': 7, 'D': 8, 'N': 8,
         'I': 8, 'L': 8, 'M': 8, 'E': 9, 'Q': 9, 'K': 9, 'H': 10, 'F': 11,
         'R': 11, 'Y': 12, 'W': 14}


def window_value(ninemer, atom_plddts):
    """Mean of (1 - residue_pLDDT/100) over a 9mer's residues.

    The pickles hold the peptide chain's ATOM pLDDTs in order, so each residue's
    value is recovered by cutting the list at the heavy-atom count its letter
    predicts. A 9mer whose atom count does not match is not used.
    """
    seq = ninemer.upper()
    if any(c not in HEAVY for c in seq):
        return None, 'non-standard residue'
    sizes = [HEAVY[c] for c in seq]
    sizes[-1] += 1                                        # OXT
    if sum(sizes) != len(atom_plddts):
        return None, f'atoms {len(atom_plddts)} != expected {sum(sizes)}'

    res, i = [], 0
    for n in sizes:
        res.append(float(np.mean(atom_plddts[i:i + n])))
        i += n
    return float((1.0 - np.asarray(res) / 100.0).mean()), None


def load_window_values(patterns):
    """{HLA: {9mer: window value}}, one pickle at a time so the atom lists never
    all sit in memory at once."""
    if isinstance(patterns, str):
        patterns = [patterns]
    out, n_ok, bad = {}, 0, {}
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, 'rb') as fh:
                obj = pickle.load(fh)
            for hla, peps in obj.items():
                bucket = out.setdefault(normalize_hla(hla), {})
                for k, atoms in peps.items():
                    key = k.upper()
                    if key in bucket:
                        continue            # same 9mer in validation AND test
                    v, why = window_value(key, atoms)
                    if v is None:
                        reason = ('atom-count mismatch' if why.startswith('atoms')
                                  else why)
                        bad[reason] = bad.get(reason, 0) + 1
                        continue
                    bucket[key] = v
                    n_ok += 1
    return out, n_ok, bad


def peptide_fcm(peptide, wv):
    """Geometric mean over the peptide's windows; NaN unless every one is usable."""
    pep = peptide.upper()
    if len(pep) < WINDOW:
        return np.nan
    vals = []
    for i in range(len(pep) - WINDOW + 1):
        v = wv.get(pep[i:i + WINDOW])
        if v is None:
            return np.nan
        vals.append(v)
    return float(np.exp(np.mean(np.log(vals))))


HAVE_FCM = False
if not args.no_fcm:
    found = glob.glob(PLDDT_TRAIN_GLOB) + [p for g in PLDDT_EPI_GLOBS for p in glob.glob(g)]
    if not found:
        print(f'\n[fcm] no pLDDT pickles under {os.path.join(INPUT_DIR, "plddt")} '
              f'-- figures 3 and 4 skipped')
    else:
        print('\nloading train pLDDT pickles ...')
        WV_TRAIN, n_tr, bad_tr = load_window_values(PLDDT_TRAIN_GLOB)
        print(f'  {len(WV_TRAIN)} alleles, {n_tr} usable 9mers, '
              f'unusable: {bad_tr or "none"}')

        print('loading validation + test pLDDT pickles ...')
        WV_EPI, n_ep, bad_ep = load_window_values(PLDDT_EPI_GLOBS)
        print(f'  {len(WV_EPI)} alleles, {n_ep} usable 9mers, '
              f'unusable: {bad_ep or "none"}')

        for nm, n_ok, bad in (('train', n_tr, bad_tr), ('epitopes', n_ep, bad_ep)):
            n_bad = sum(bad.values())
            if n_ok + n_bad and n_bad / float(n_ok + n_bad) > 0.01:
                print(f'[warn] {nm}: {100.0 * n_bad / (n_ok + n_bad):.1f}% of 9mers '
                      f'failed the atom-count check -- the residue split is not '
                      f'holding for this data, treat its FCM with suspicion')

        store_of = {'pepseq': WV_TRAIN, 'netmhciipan': WV_TRAIN, 'epitopes': WV_EPI}
        print('')
        for src in SOURCES:
            d, store = TABLES[src], store_of[src]
            d['FCM'] = [peptide_fcm(p, store.get(h, {}))
                        for h, p in zip(d['HLA'], d['Peptide'])]
            n_nan = int(d['FCM'].isna().sum())
            no_hla = sorted(set(d['HLA']) - set(store))
            extra = f'   alleles with no pLDDT pickle: {no_hla}' if no_hla else ''
            print(f'{src:<12} {len(d):7d} rows, FCM for {len(d) - n_nan:7d} '
                  f'({n_nan} without){extra}')
        HAVE_FCM = True


# =====================================================================================
#   5) Figures
# =====================================================================================
sns.reset_defaults()
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 11,
                     'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9})


def finish(fig, name):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches='tight')
    print(f'[out]  {path}')
    if not args.no_plot:
        plt.show()
    plt.close(fig)


PLOT_DF = pd.concat([TABLES[s].assign(Source=s) for s in SOURCES], ignore_index=True)
PLOT_DF['Class'] = PLOT_DF['Label'].map(LABEL_NAME)

print('\n===== mean ipTM by label and source =====')
print(PLOT_DF.groupby(['Class', 'Source'])['iptm_mean']
      .agg(['count', 'median', 'mean']).to_string())

# --- 1) one box per (label, source) -------------------------------------------
fig = plt.figure(figsize=(8, 6))
sns.boxplot(data=PLOT_DF, x='Class', y='iptm_mean', hue='Source',
            order=HUE_ORDER, hue_order=list(SOURCES), showfliers=False)
plt.xlabel('')
plt.ylabel(VALUE_LABEL)
plt.title(f'{VALUE_LABEL} by label and data source')
plt.legend(title='Source', loc='best')
plt.tight_layout()
finish(fig, 'iptm_by_label_and_source.png')

# --- 2) per allele ------------------------------------------------------------
MAX_PER_ROW, WIDTH_PER_HLA, ROW_HEIGHT = 90, 0.5, 4.0
for src in SOURCES:
    d = TABLES[src]
    if not len(d):
        continue
    d = d.copy()
    d['Class'] = d['Label'].map(LABEL_NAME)

    counts = (d.groupby(['HLA', 'Class']).size().unstack(fill_value=0)
              .reindex(columns=HUE_ORDER, fill_value=0))
    # An allele missing a class draws one lonely box against a gap, which reads
    # as a missing bar rather than a missing class.
    keep = counts[(counts >= 1).all(axis=1)].index.tolist()
    dropped = [h for h in counts.index if h not in keep]
    if dropped:
        print(f'[{src}] {len(dropped)} allele(s) without both classes, not plotted: '
              f'{dropped}')
    if not keep:
        continue

    d = d[d['HLA'].isin(keep)]
    order = sorted(keep)
    chunks = [order[i:i + MAX_PER_ROW] for i in range(0, len(order), MAX_PER_ROW)]
    width = max(8, WIDTH_PER_HLA * min(len(order), MAX_PER_ROW) * 1.4)

    fig, axes = plt.subplots(len(chunks), 1, figsize=(width, ROW_HEIGHT * len(chunks)),
                             sharey=True, squeeze=False)
    for ax, chunk in zip(axes.ravel(), chunks):
        sns.boxplot(data=d[d['HLA'].isin(chunk)], x='HLA', y='iptm_mean', hue='Class',
                    order=chunk, hue_order=HUE_ORDER, showfliers=False, ax=ax)
        ax.set_xlabel('')
        ax.set_ylabel(VALUE_LABEL)
        ax.tick_params(axis='x', rotation=45)
        for lbl in ax.get_xticklabels():
            lbl.set_ha('right')
        if ax is axes.ravel()[0]:                      # one legend for the figure
            ax.legend(title='', loc='best')
        elif ax.get_legend() is not None:
            ax.get_legend().remove()

    fig.suptitle(f'{NICE_NAME[src]} -- {VALUE_LABEL.lower()} per allele, '
                 f'binder vs nonbinder')
    fig.tight_layout()
    finish(fig, f'iptm_per_hla_{src}.png')

# --- 3) FCM vs ipTM, one figure per source ------------------------------------
if HAVE_FCM:
    MAX_POINTS_PER_CLASS, SEED = 40000, 0
    rng = np.random.default_rng(SEED)
    print('\n===== FCM vs mean ipTM (lines and correlations use EVERY row) =====')

    for src in SOURCES:
        d = TABLES[src].dropna(subset=['FCM', 'iptm_mean']).copy()
        d['Class'] = d['Label'].map(LABEL_NAME)
        if len(d) < 3:
            print(f'  {src:<12} too few rows to plot ({len(d)})')
            continue

        fig, ax = plt.subplots(figsize=(9, 7))
        size = 16 if len(d) < 2000 else (8 if len(d) < 20000 else 4)
        alpha = 0.6 if len(d) < 2000 else (0.35 if len(d) < 20000 else 0.2)

        for cls in ('Nonbinder', 'Binder'):            # binders drawn on top
            s = d[d['Class'] == cls]
            if not len(s):
                continue
            if len(s) > MAX_POINTS_PER_CLASS:          # for the ink only
                s = s.iloc[rng.choice(len(s), MAX_POINTS_PER_CLASS, replace=False)]
            ax.scatter(s['FCM'], s['iptm_mean'], s=size, alpha=alpha, label=cls,
                       color=COLOR[cls], rasterized=True, linewidths=0)

        x = d['FCM'].to_numpy(float)
        y = d['iptm_mean'].to_numpy(float)
        lines = []
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.linspace(x.min(), x.max(), 100)
        ax.plot(xs, slope * xs + intercept, color='black', lw=2,
                label=f'fit (all)  y = {slope:.3f}x + {intercept:.3f}')
        lines.append(f'all        r={pearsonr(x, y)[0]:+.3f}  '
                     f'rho={spearmanr(x, y)[0]:+.3f}  n={len(d)}')

        for cls in ('Binder', 'Nonbinder'):            # a trend in only one class
            s = d[d['Class'] == cls]
            if len(s) < 3:
                continue
            sx, sy = s['FCM'].to_numpy(float), s['iptm_mean'].to_numpy(float)
            sl, ic = np.polyfit(sx, sy, 1)
            sxs = np.linspace(sx.min(), sx.max(), 100)   # not extrapolated
            ax.plot(sxs, sl * sxs + ic, color=COLOR[cls], lw=2, ls='--',
                    label=f'fit ({cls})')
            lines.append(f'{cls:<10} r={pearsonr(sx, sy)[0]:+.3f}  '
                         f'rho={spearmanr(sx, sy)[0]:+.3f}  n={len(s)}')

        print(f'  {NICE_NAME[src]}')
        for ln in lines:
            print(f'      {ln}')

        ax.set_title(f'{NICE_NAME[src]}  --  FCM vs {VALUE_LABEL.lower()} per peptide')
        ax.set_xlabel('FCM  (gmean of 1 - pLDDT/100; LOWER = more confident)')
        ax.set_ylabel(f'{VALUE_LABEL}  (HIGHER = more confident)')
        ax.text(0.02, 0.98, '\n'.join(lines), transform=ax.transAxes, va='top',
                fontsize=9, family='monospace',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        leg = ax.legend(loc='lower right', markerscale=4, framealpha=0.9)
        for h in getattr(leg, 'legend_handles', getattr(leg, 'legendHandles', [])):
            h.set_alpha(1)
        fig.tight_layout()
        finish(fig, f'fcm_vs_iptm_{src}.png')

# --- 4) the same scatter, one small panel per allele --------------------------
if HAVE_FCM:
    NCOLS, PANEL_W, PANEL_H = 6, 2.7, 2.5
    SPLIT = {'epitopes': 2}            # many alleles make one unreadably tall figure

    for src in SOURCES:
        d = TABLES[src].dropna(subset=['FCM', 'iptm_mean']).copy()
        d['Class'] = d['Label'].map(LABEL_NAME)
        hlas = list(d['HLA'].value_counts().index)     # best-populated first
        if not hlas:
            continue
        print(f'\n{NICE_NAME[src]}: {len(hlas)} alleles in the per-allele grid')

        n_parts = max(1, int(SPLIT.get(src, 1)))
        per_part = int(np.ceil(len(hlas) / float(n_parts)))
        parts = [hlas[i:i + per_part] for i in range(0, len(hlas), per_part)]

        for ip, part in enumerate(parts, start=1):
            nrow = int(np.ceil(len(part) / float(NCOLS)))
            fig, axes = plt.subplots(nrow, NCOLS,
                                     figsize=(PANEL_W * NCOLS, PANEL_H * nrow),
                                     sharex=True, sharey=True, squeeze=False)
            flat = axes.ravel()

            for ax, hla in zip(flat, part):
                g = d[d['HLA'] == hla]
                for cls in ('Nonbinder', 'Binder'):
                    s = g[g['Class'] == cls]
                    if len(s):
                        ax.scatter(s['FCM'], s['iptm_mean'], s=6, alpha=0.5,
                                   color=COLOR[cls], rasterized=True, linewidths=0)

                gx, gy = g['FCM'].to_numpy(float), g['iptm_mean'].to_numpy(float)
                # both need two distinct values per axis; an allele whose FCMs are
                # all equal makes spearmanr undefined and polyfit singular
                if np.ptp(gx) > 0 and np.ptp(gy) > 0:
                    rho_txt = f'rho={spearmanr(gx, gy)[0]:+.2f}'
                    sl, ic = np.polyfit(gx, gy, 1)
                    gxs = np.linspace(gx.min(), gx.max(), 50)
                    ax.plot(gxs, sl * gxs + ic, color='black', lw=1.3)
                else:
                    rho_txt = 'rho n/a'

                n_bin = int((g['Class'] == 'Binder').sum())
                ax.set_title(f'{hla}\n{rho_txt}  n={len(g)} ({n_bin} bind)', fontsize=8)
                ax.tick_params(labelsize=7)

            for ax in flat[len(part):]:
                ax.set_visible(False)

            # sharex hides tick labels above a drawn panel, which leaves a ragged
            # last row's columns with no x axis at all; give each column its back
            for col in range(NCOLS):
                drawn = [r * NCOLS + col for r in range(nrow)
                         if r * NCOLS + col < len(part)]
                if drawn:
                    flat[drawn[-1]].tick_params(axis='x', labelbottom=True, labelsize=7)

            fig.supxlabel('FCM  (lower = more confident)', fontsize=11)
            fig.supylabel(f'{VALUE_LABEL}  (higher = more confident)', fontsize=11)
            handles = [plt.Line2D([], [], marker='o', ls='', color=COLOR[c], label=c)
                       for c in HUE_ORDER]
            handles.append(plt.Line2D([], [], color='black', lw=1.3,
                                      label='least-squares fit'))

            part_txt = '' if len(parts) == 1 else f'  (part {ip} of {len(parts)})'
            fig.suptitle(f'{NICE_NAME[src]}  --  FCM vs {VALUE_LABEL.lower()}, '
                         f'per allele{part_txt}', fontsize=13, y=0.995)
            head = 0.6 / (PANEL_H * nrow)
            fig.tight_layout(rect=[0, 0, 1, 1 - head])
            fig.legend(handles=handles, loc='upper center', ncol=3, fontsize=9,
                       frameon=False, bbox_to_anchor=(0.5, 1 - head * 0.45))
            suffix = '' if len(parts) == 1 else f'_part{ip}'
            finish(fig, f'fcm_vs_iptm_by_hla_{src}{suffix}.png')


# =====================================================================================
#   6) Tables
# =====================================================================================
if args.save_tables:
    for src in SOURCES:
        path = os.path.join(OUTPUT_DIR, f'iptm_peptides_{src}.csv')
        TABLES[src].to_csv(path, index=False)
        print(f'[out]  {path}')
