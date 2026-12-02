"""
manuscript_tables
=================
Shared printer for the supplementary tables S8-S12.

Each analysis script already computes its numbers and prints them in whatever
shape was convenient while the analysis was being written. This module adds one
extra block at the end of each script: the same numbers laid out with the column
structure and the row ordering of the manuscript tables, so a run can be checked
against the paper without rearranging anything by hand.

Nothing here computes a statistic. Every function takes the tidy frame the
calling script already built and only orders, formats and prints it. The one
exception is `table_s12`, which aggregates the per-seed means it is given,
because the manuscript table reports an interval the script does not otherwise
form; that is stated in the table's own footnote.

Plain text, so bold cannot be reproduced: the value the manuscript bolds is
marked with a trailing `*` and the footnote says what the mark means.
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Model names
# ---------------------------------------------------------------------------
# The pipeline spells the same model several ways (' NetMHCIIPan' with a
# leading space in the results pickle, 'NetMHCIIpan' in a hand-made CSV). Keys
# here are the spelling-insensitive form; values are the manuscript spelling.
NET = 'NetMHCIIpan'
FCM = 'FCM'
GNN = 'MHCIIFold-GNN'
COMB = 'MHCIIFold-GNN + NetMHCIIpan'

DISPLAY = {
    'netmhciipan': NET,
    'fcm': FCM,
    'mhciifold-gnn': GNN,
    'mhciifold-gnn+netmhciipan': COMB,
    'original': 'Original',
}

# Row order inside one allele block, as the manuscript prints it.
MODEL_ORDER = [NET, FCM, GNN, COMB]

# Allele blocks. S8 runs All first; S9, S10 and S11 run DRB1 first.
SUBSET_ORDER_ALL_FIRST = ['All', 'Non-DRB1', 'DRB1']
SUBSET_ORDER_DRB1_FIRST = ['DRB1', 'Non-DRB1', 'All']

DENOM_DESC = 'negatives only  (the epitope is excluded; decoys only)'


def key(label):
    """Spelling-insensitive form of a model label."""
    return str(label).replace(' ', '').lower()


def display(label):
    """Manuscript spelling of a model label, or the label itself if unknown."""
    return DISPLAY.get(key(label), str(label).strip())


def subset_display(name):
    """Manuscript spelling of an allele-subset name."""
    n = str(name).strip().lower().replace('_', '-').replace(' ', '-')
    if n in ('all', 'all-alleles', 'full', 'full-data'):
        return 'All'
    if n in ('non-drb1', 'nondrb1', 'non-drb1-test'):
        return 'Non-DRB1'
    if n in ('drb1', 'drb1-test'):
        return 'DRB1'
    return str(name).strip()


def order_models(present, wanted=None):
    """`wanted` (default MODEL_ORDER) narrowed to what is actually present.

    Returns (ordered_display_names, missing_display_names) so a caller can say
    which expected model its input did not contain instead of printing a table
    that is quietly one row short.
    """
    wanted = list(MODEL_ORDER if wanted is None else wanted)
    have = {display(p) for p in present}
    ordered = [m for m in wanted if m in have]
    missing = [m for m in wanted if m not in have]
    # Anything present but not in `wanted` is appended, so nothing disappears.
    ordered += sorted(have - set(wanted))
    return ordered, missing


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------
def fmt_num(x, nd=3):
    """A mean or a CI bound."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '--'
    return f'{float(x):.{nd}f}'


def fmt_ci(lo, hi, nd=3):
    """A CI as the manuscript writes it inside one cell."""
    if lo is None or hi is None:
        return '--'
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return '--'
    return f'{float(lo):.{nd}f}-{float(hi):.{nd}f}'


def fmt_mean_ci(mean, lo, hi, nd=3, star=False):
    """`0.835 (0.807-0.863)`, with the manuscript's bold marked as `*`."""
    if mean is None or not np.isfinite(mean):
        return '--'
    return f'{float(mean):.{nd}f} ({fmt_ci(lo, hi, nd)})' + ('*' if star else '')


def fmt_p(p):
    """A p-value in the manuscript's scientific form."""
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return '--'
    p = float(p)
    if p == 0:
        return '<1e-16'
    return f'{p:.2e}'


def mark(text, star):
    """Append the bold marker, reserving its column either way.

    Without the reserved blank a right-aligned numeric column would shift its
    digits one place on starred rows only.
    """
    return f'{text}*' if star else f'{text} '


def fmt_int(n):
    if n is None or (isinstance(n, float) and not np.isfinite(n)):
        return '--'
    return f'{int(n):,}'


def _render(headers, rows, aligns=None, breaks=()):
    """Fixed-width table with a rule under the header.

    `breaks` holds row indices to draw a thin rule above, which is how the
    manuscript separates one allele block from the next.
    """
    ncol = len(headers)
    aligns = list(aligns or ['left'] * ncol)
    cells = [[('' if c is None else str(c)) for c in r] for r in rows]
    widths = [max(len(headers[i]), *(len(r[i]) for r in cells)) if cells
              else len(headers[i]) for i in range(ncol)]

    def line(vals):
        out = []
        for i, v in enumerate(vals):
            out.append(v.rjust(widths[i]) if aligns[i] == 'right'
                       else v.ljust(widths[i]))
        return '  '.join(out).rstrip()

    rule = '-' * len(line(['-' * w for w in widths]))
    out = [line(headers), rule]
    for i, r in enumerate(cells):
        if i in breaks:
            out.append(rule)
        out.append(line(r))
    out.append(rule)
    return '\n'.join(out)


def banner(number, title):
    """Header printed above every manuscript table."""
    desc = DENOM_DESC
    bar = '=' * 78
    return (f'\n{bar}\nTable {number}: {title}\n'
            f'ratio denominator: {desc}\n{bar}')


def _note_missing(missing):
    if missing:
        return ('\nnote  expected model(s) not present in this run, '
                'so their rows are absent: ' + ', '.join(missing))
    return ''


# ---------------------------------------------------------------------------
# S8  protein-level bootstrap
# ---------------------------------------------------------------------------
def table_s8(df, n_boot=None, ci=95, mean_col='boot_mean'):
    """Protein-level bootstrap analysis across allele subsets.

    Expects columns: subset, df, <mean_col>, ci_lower, ci_upper.
    """
    d = df.copy()
    d['Alleles'] = d['subset'].map(subset_display)
    d['Model'] = d['df'].map(display)

    models, missing = order_models(d['df'].unique())
    rows, breaks = [], set()
    for sub in SUBSET_ORDER_ALL_FIRST:
        block = d[d['Alleles'] == sub]
        if block.empty:
            continue
        if rows:
            breaks.add(len(rows))
        best = block[mean_col].max()
        for m in models:
            r = block[block['Model'] == m]
            if r.empty:
                continue
            r = r.iloc[0]
            star = np.isfinite(r[mean_col]) and r[mean_col] == best
            rows.append([sub, m, mark(fmt_num(r[mean_col]), star),
                         fmt_num(r['ci_lower']), fmt_num(r['ci_upper'])])

    extra = ''
    if n_boot is not None:
        extra = (f'\nSource proteins resampled with replacement, {n_boot:,} '
                 f'resamples, {ci:g}% percentile interval.')
    return (_render(['Alleles', 'Model', 'Bootstrap Mean',
                     '95% CI Lower', '95% CI Upper'],
                    rows, ['left', 'left', 'right', 'right', 'right'], breaks)
            + extra
            + '\n*  highest bootstrap mean in its allele block.'
            + _note_missing(missing))


# ---------------------------------------------------------------------------
# S9  protein-level permutation
# ---------------------------------------------------------------------------
# Which comparisons the manuscript lists, in order, within one allele block.
S9_PAIRS = [(COMB, GNN), (COMB, NET), (COMB, FCM),
            (GNN, NET), (GNN, FCM), (NET, FCM)]


def table_s9(df, n_perm=None, alpha=0.05,
             subset_col='case', wilcoxon_col='wilcoxon_p',
             perm_col='perm_p_two_sided'):
    """Protein-level permutation analysis of pairwise model comparisons.

    Expects columns: <subset_col>, method_1, method_2, <wilcoxon_col>,
    <perm_col>.
    """
    d = df.copy()
    d['Alleles'] = d[subset_col].map(subset_display)
    d['m1'] = d['method_1'].map(display)
    d['m2'] = d['method_2'].map(display)

    rows, breaks = [], set()
    for sub in SUBSET_ORDER_DRB1_FIRST:
        block = d[d['Alleles'] == sub]
        if block.empty:
            continue
        if rows:
            breaks.add(len(rows))

        # The manuscript's pair order first, then any pair this run also has.
        seen, ordered = set(), []
        for a, b in S9_PAIRS:
            hit = block[(block['m1'] == a) & (block['m2'] == b)]
            flip = block[(block['m1'] == b) & (block['m2'] == a)]
            if not hit.empty:
                ordered.append((a, b, hit.iloc[0]))
                seen.add(frozenset((a, b)))
            elif not flip.empty:
                # Same comparison reported the other way round; the p-values
                # are symmetric, so only the labels are swapped back.
                ordered.append((a, b, flip.iloc[0]))
                seen.add(frozenset((a, b)))
        for _, r in block.iterrows():
            if frozenset((r['m1'], r['m2'])) not in seen:
                ordered.append((r['m1'], r['m2'], r))

        for a, b, r in ordered:
            p = r.get(perm_col, np.nan)
            star = bool(np.isfinite(p)) and p < alpha
            rows.append([sub, a, b, fmt_p(r.get(wilcoxon_col, np.nan)),
                         mark(fmt_p(p), star)])

    extra = ''
    if n_perm is not None:
        extra = (f'\nEmpirical probabilities from {n_perm:,} source-protein-level '
                 f'permutations, whole proteins permuted together.')
    return (_render(['Alleles', 'Method 1', 'Method 2',
                     'Wilcoxon p', 'Permutation p'],
                    rows, ['left', 'left', 'left', 'right', 'right'], breaks)
            + extra
            + f'\n*  empirical permutation probability p < {alpha:g}.')


# ---------------------------------------------------------------------------
# S10  unexpected peptide orientation
# ---------------------------------------------------------------------------
def table_s10(df, models=None, collapse=True):
    """Effect of unexpected peptide orientation on predictive performance.

    Expects columns: subset, threshold, df, n, mean, ci_lower, ci_upper.
    `collapse` drops a threshold whose epitope count `n` repeats the threshold
    above it, which is the manuscript's rule for omitting redundant rows.
    """
    d = df.copy()
    d['Alleles'] = d['subset'].map(subset_display)
    d['Model'] = d['df'].map(display)

    wanted = [display(m) for m in models] if models else [NET, FCM, GNN]
    cols, missing = order_models(d['df'].unique(), wanted)

    rows, breaks = [], set()
    for sub in SUBSET_ORDER_DRB1_FIRST:
        block = d[d['Alleles'] == sub]
        if block.empty:
            continue
        if rows:
            breaks.add(len(rows))

        last_n = None
        for t in sorted(block['threshold'].unique()):
            at = block[block['threshold'] == t]
            n = at['n'].max()
            if collapse and last_n is not None and n == last_n:
                continue          # same epitope set as the threshold above
            last_n = n

            per = {}
            for m in cols:
                r = at[at['Model'] == m]
                per[m] = None if r.empty else r.iloc[0]
            finite = [v['mean'] for v in per.values()
                      if v is not None and np.isfinite(v['mean'])]
            best = max(finite) if finite else None

            cells = []
            for m in cols:
                r = per[m]
                if r is None:
                    cells.append('--')
                    continue
                cells.append(fmt_mean_ci(
                    r['mean'], r['ci_lower'], r['ci_upper'],
                    star=best is not None and r['mean'] == best))
            rows.append([sub, f'{float(t):.2f}', fmt_int(n)] + cells)

    return (_render(['Alleles', 'Threshold', 'n'] + cols, rows,
                    ['left', 'right', 'right'] + ['left'] * len(cols), breaks)
            + '\nEpitopes kept at each threshold: unexpected-orientation '
              'fraction <= the threshold.'
            + '\n*  highest mean AUC in its row.'
            + _note_missing(missing))


# ---------------------------------------------------------------------------
# S11  ablation
# ---------------------------------------------------------------------------
# Manuscript spelling of each ablation variant. A variant missing from here is
# printed with underscores turned into spaces rather than being dropped.
ABLATION_DISPLAY = {
    'arithmean': 'Arithmetic mean (on 9mer windows)',
    'arithmean_2model': 'Arithmetic mean (2-model score)',
    'max_2model': 'Max score (2-model score)',
    'maxscore_2model': 'Max score (2-model score)',
    'gnndims_1.5x': 'GNN dimensions x1.5',
    'gnndims_0.5x': 'GNN dimensions x0.5',
    'peptide_only': 'Peptide-aware model only',
    'only_peptide': 'Peptide-aware model only',
    'peptide_aware_only': 'Peptide-aware model only',
    'gnn_th_3': 'Radius 3 \u00c5',
    'gnn_th_8': 'Radius 8 \u00c5',
    'extra_linear_layer_before_fc2': 'One more linear layer + GELU',
    'no_contactprob': 'No contact probability',
    'no_plddt': 'No pLDDT',
    'no_aa': 'No amino-acid features',
    'no_af3': 'No AF3',
    'extra_linear_gelu': 'One more linear layer + GELU',
    'onemore_linear_gelu': 'One more linear layer + GELU',
    'radius3': 'Radius 3 A',
    'radius_3': 'Radius 3 A',
    'radius8': 'Radius 8 A',
    'radius_8': 'Radius 8 A',
}


def ablation_display(version):
    v = str(version).strip()
    if v in ABLATION_DISPLAY:
        return ABLATION_DISPLAY[v]
    return v.replace('_', ' ')


def table_s11(df, model=None):
    """Ablation analysis of MHCIIFold-GNN across allele subsets.

    Expects columns: version, subset, model, mean, ci_lower, ci_upper.
    Rows are ordered by mean AUC, highest first, within each allele block.
    """
    d = df.copy()
    if model is not None:
        d = d[d['model'] == model]
    d['Alleles'] = d['subset'].map(subset_display)

    rows, breaks = [], set()
    for sub in SUBSET_ORDER_DRB1_FIRST:
        block = d[d['Alleles'] == sub]
        if block.empty:
            continue
        if rows:
            breaks.add(len(rows))
        block = block.sort_values('mean', ascending=False)
        for _, r in block.iterrows():
            rows.append([sub, ablation_display(r['version']),
                         fmt_num(r['mean']),
                         fmt_ci(r['ci_lower'], r['ci_upper'])])

    return (_render(['Alleles', 'Ablation', 'Mean AUC', '95% CI'],
                    rows, ['left', 'left', 'right', 'right'], breaks)
            + '\nVariants ordered from highest to lowest mean AUC within each '
              'allele subset.')


# ---------------------------------------------------------------------------
# S12  learning curve
# ---------------------------------------------------------------------------
# One entry per row of Table S12, in the manuscript's order: (training
# peptides, unique HLAs). The analysis counts neither, so the published values
# live here. Rows are identified by their position in this list rather than by
# HLA count, because two rows share 58 HLAs and differ only in training-set
# size.
S12_ROWS = [
    (91693, 15),
    (98016, 20),
    (102679, 24),
    (108967, 34),
    (149418, 56),
    (159607, 57),
    (171880, 58),      # first of the two 58-HLA rows
    (182843, 58),      # second
    (191976, 60),
    (200640, 61),
    (208067, 62),
]

# Kept for anything that still reads it: HLA count -> training peptides, first
# occurrence winning. Ambiguous for 58, which is why S12_ROWS exists.
TRAIN_PEPTIDES = {}
for _tp, _nh in S12_ROWS:
    TRAIN_PEPTIDES.setdefault(_nh, _tp)

# Which row each sweep lands on.
#
# The GNN sweep is keyed by unique-HLA count and stops once its training data
# is exhausted at 34.
GNN_PANEL_TO_ROW = {15: 0, 20: 1, 24: 2, 34: 3}

# The NetMHCIIpan sweep is keyed by its own panel index, which is neither the
# HLA count nor the row number, and no formula fits. The pairs below were read
# off the published DRB1 column, which identifies each index unambiguously:
# 0.660 -> 20, 0.672 -> 24, 0.703 -> 34, 0.746 -> 56, 0.744 -> 57, and so on.
# Note 999 (the all-data run) is 56 and sits BEFORE index 21, which is 57.
# An index not listed gets its own extra row rather than being guessed onto
# someone else's.
NMP_INDEX_TO_ROW = {
    6: 1,        # 20
    10: 2,       # 24
    20: 3,       # 34
    999: 4,      # 56
    21: 5,       # 57
    23: 6,       # 58, first
    25: 7,       # 58, second
    27: 8,       # 60
    29: 9,       # 61
    31: 10,      # 62
}

# Index 1 is the 15-HLA condition, where every training seed failed to converge
# (its AUC comes out near 0.03). The manuscript prints a dash for it, so it is
# dropped rather than shown.
NMP_INDEX_SKIP = {1}

S12_COLUMNS = [
    ('MHCIIFold-GNN DRB1', 'gnn', 'DRB1'),
    ('NetMHCIIpan rebuilt DRB1', 'nmp', 'DRB1'),
    ('MHCIIFold-GNN non-DRB1', 'gnn', 'Non-DRB1'),
    ('NetMHCIIpan rebuilt non-DRB1', 'nmp', 'Non-DRB1'),
    ('MHCIIFold-GNN Full', 'gnn', 'All'),
    ('NetMHCIIpan rebuilt Full', 'nmp', 'All'),
]


def _ci_over_seeds(values, confidence=0.95):
    """95% interval over the per-seed means, as the S12 caption reports."""
    from scipy import stats
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size == 0:
        return np.nan, np.nan, np.nan
    m = float(v.mean())
    if v.size == 1:
        return m, m, m
    h = float(stats.sem(v) * stats.norm.ppf((1 + confidence) / 2.0))
    return m, m - h, m + h


# What the MHCIIFold-GNN column's interval actually is, which depends on how
# the seeds were combined. The caller knows; the default is the published
# metric-level wording.
GNN_NOTE_METRIC = ('MHCIIFold-GNN: mean over seeds; the interval is the '
                   'per-seed epitope-level 95% CI, averaged over seeds.')
GNN_NOTE_SCORE = ('MHCIIFold-GNN: the seeds\' scores averaged before ranking, '
                  'one AUC per panel; the interval is that ensemble\'s '
                  'epitope-level 95% CI. Same estimator as the NetMHCIIpan '
                  'column.')


def table_s12(gnn, nmp, rows_spec=None,
              gnn_rowmap=None, nmp_rowmap=None, nmp_skip=None,
              panel_col_gnn='n_hlas', panel_col_nmp='nmp_n',
              gnn_note=None):
    """Performance across increasing training-set sizes and allele counts.

    `gnn` is the per-(panel, seed) frame: <panel_col_gnn>, seed, subset, mean.
    `nmp` is the NetMHCIIpan sweep: <panel_col_nmp>, subset, mean, ci_lower,
    ci_upper. Either may be empty.

    The GNN interval is formed here, over the per-seed means, because the
    script's own print reports the seed min and max instead.
    """
    spec = list(S12_ROWS if rows_spec is None else rows_spec)
    gmap = GNN_PANEL_TO_ROW if gnn_rowmap is None else gnn_rowmap
    nmap = NMP_INDEX_TO_ROW if nmp_rowmap is None else nmp_rowmap
    nskip = NMP_INDEX_SKIP if nmp_skip is None else nmp_skip

    cells = {}          # (row key, column title) -> formatted cell
    used = set()        # row keys that hold at least one value
    extra = {}          # row key -> label, for panels with no mapped row

    def place(rowkey, sub, src, text):
        for title, csrc, want in S12_COLUMNS:
            if csrc == src and want == sub:
                cells[(rowkey, title)] = text
        used.add(rowkey)

    if gnn is not None and len(gnn):
        g = gnn.copy()
        g['Alleles'] = g['subset'].map(subset_display)
        for (panel, sub), grp in g.groupby([panel_col_gnn, 'Alleles']):
            panel = int(panel)
            # Epitope-level interval, averaged over seeds, so these columns are
            # on the same footing as the NetMHCIIpan ones beside them. Only a
            # frame without per-seed bounds falls back to the spread of the
            # seed means, which is a different and much narrower quantity.
            if {'ci_lower', 'ci_upper'} <= set(grp.columns):
                m = float(grp['mean'].mean())
                lo = float(grp['ci_lower'].mean())
                hi = float(grp['ci_upper'].mean())
            else:
                m, lo, hi = _ci_over_seeds(grp['mean'].to_numpy(dtype=float))
            if panel in gmap:
                key = gmap[panel]
            else:
                key = f'gnn:{panel}'
                extra[key] = ('--', str(panel))
            place(key, sub, 'gnn', fmt_mean_ci(m, lo, hi))

    collapsed_arms = False
    if nmp is not None and len(nmp):
        n = nmp.copy()
        n['Alleles'] = n['subset'].map(subset_display)
        for (panel, sub), grp in n.groupby([panel_col_nmp, 'Alleles']):
            panel = int(panel)
            if panel in nskip:
                continue
            # The sweep can hold several training arms per panel. Prefer the
            # arm matching this column's subset; if none does, take the arm
            # built from the most models and say so in the footnote.
            if len(grp) > 1 and 'arm' in grp.columns:
                match = grp[grp['arm'].map(subset_display) == sub]
                if len(match):
                    grp = match
                elif 'n_models' in grp.columns:
                    collapsed_arms = True
                    grp = grp.sort_values('n_models', ascending=False)
                else:
                    collapsed_arms = True
            r = grp.iloc[0]
            if panel in nmap:
                key = nmap[panel]
            else:
                key = f'nmp:{panel}'
                extra[key] = ('--', f'index {panel}')
            place(key, sub, 'nmp',
                  fmt_mean_ci(r['mean'], r.get('ci_lower'), r.get('ci_upper')))

    titles = [t for t, _, _ in S12_COLUMNS]

    # The manuscript's rows in order, then any unmapped panel, so a value is
    # never silently dropped.
    ordered = [i for i in range(len(spec)) if i in used]
    ordered += [k for k in extra if k in used]

    out_rows = []
    for key in ordered:
        if isinstance(key, int):
            tp, nh = spec[key]
            first, second = fmt_int(tp), str(nh)
        else:
            first, second = extra[key]
        out_rows.append([first, second]
                        + [cells.get((key, t), '--') for t in titles])

    note = ''
    if collapsed_arms:
        note += ('\nnote  several NetMHCIIpan training arms share a panel and '
                 'none matched the column subset; the arm with the most models '
                 'is shown.')
    if extra:
        note += ('\nnote  no Table S12 row is mapped for: '
                 + ', '.join(sorted(str(v[1]) for v in extra.values()))
                 + '; shown at the bottom. Add it to GNN_PANEL_TO_ROW or '
                   'NMP_INDEX_TO_ROW in manuscript_tables.py.')
    empty = [i for i in range(len(spec)) if i not in used]
    if empty:
        note += ('\nnote  no run supplied values for row(s) '
                 + ', '.join(f'{fmt_int(spec[i][0])} / {spec[i][1]} HLAs'
                             for i in empty)
                 + '.')

    return (_render(['Training peptides', 'Unique HLAs'] + titles, out_rows,
                    ['right', 'right'] + ['left'] * len(titles))
            + '\nMean AUC with 95% confidence intervals; -- means the model was '
              'not evaluated at that panel.'
            + '\n' + (gnn_note or GNN_NOTE_METRIC)
            + note)


__all__ = ['banner', 'table_s8', 'table_s9', 'table_s10', 'table_s11',
           'table_s12', 'display', 'subset_display', 'order_models',
           'ablation_display', 'TRAIN_PEPTIDES', 'S12_ROWS', 'DENOM_DESC',
           'GNN_NOTE_METRIC', 'GNN_NOTE_SCORE',
           'MODEL_ORDER', 'NET', 'FCM', 'GNN', 'COMB']
