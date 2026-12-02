"""
MHCIIFold-GNN -- EPITOPE -> SOURCE PROTEIN ASSIGNMENT
=====================================================

Shared helper. Both protein-aware analyses import it:

    bootstrap_protein_ci.py     resamples proteins with replacement
    wilcoxon_permutation_test.py  flips the sign of whole proteins

WHY A SHARED MODULE
-------------------
Several test epitopes are cut from the same source protein, so they are not
independent observations. Both analyses correct for that, and both must use
the SAME protein assignment, or their numbers would not be comparable.

HOW A GROUP IS ASSIGNED
-----------------------
The assignment is made from the peptide groups themselves, not from a lookup
table. Every decoy in an epitope's group is a window of the protein that
epitope came from, so when the FASTA offers several candidate proteins for one
(epitope, allele) pair, the candidate CONTAINING THE MOST of that group's
peptides is the right one.

That gives exactly one protein per row: no row is dropped for being ambiguous
and no row is duplicated, so the per-epitope counts are unchanged.

Groups holding more than one positive are split into contiguous classes first
(the same split evaluate_on_test_set.py makes, giving `EPITOPE_1`, `EPITOPE_2`,
...). Each class is matched separately, so two classes of one epitope that
genuinely come from different proteins are assigned to different proteins.

INPUTS
------
    input_data/NetMHCIIpan_eval.fasta     epitope -> source protein
    output_data/<HLA>_test_final.csv      the peptide groups

The FASTA holds one record per (epitope, allele) pair:

    >db|ACCESSION|ENTRY_NAME  EPITOPE  HLA
    <full protein sequence>

Only the last two header fields are read. A plain-text FASTA saved as RTF is
unwrapped automatically.
"""
import os
import re

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR = os.path.join(SCRIPT_DIR, 'input_data')
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'output_data')

FASTA_NAME = 'NetMHCIIpan_eval.fasta'
FASTA_PATH = os.path.join(INPUT_DIR, FASTA_NAME)

# The held-out test alleles, as in evaluate_on_test_set.py.
TEST_HLAS = [
    'DRB1_1202', 'DRB1_0301', 'DRB1_0408', 'DRB1_0803', 'DRB1_0818', 'DRB1_1103',
    'DRB1_1404', 'DRB1_1405', 'DRB1_0101', 'DRB1_0102', 'DRB1_0302', 'DRB1_0401',
    'DRB1_0402', 'DRB1_0403', 'DRB1_0701', 'DRB1_1101', 'DRB1_0407', 'DRB1_1001',
    'DRB1_1501', 'DRB1_1601', 'DRB1_1602', 'DRB1_1301', 'DRB1_1503', 'DRB1_1302',
    'DRB1_1303',
    'DRB3_0202', 'DRB3_0301', 'DRB4_0101', 'DRB5_0101',
    'HLA-DPA10103-DPB10201', 'HLA-DPA10201-DPB10501', 'HLA-DPA10301-DPB10402',
    'HLA-DQA10101-DQB10201', 'HLA-DQA10101-DQB10501', 'HLA-DQA10103-DQB10601',
    'HLA-DQA10103-DQB10603', 'HLA-DQA10301-DQB10201', 'HLA-DQA10301-DQB10301',
    'HLA-DQA10301-DQB10302', 'HLA-DQA10401-DQB10402', 'HLA-DQA10501-DQB10201',
    'HLA-DQA10501-DQB10202', 'HLA-DQA10501-DQB10301',
]


# =====================================================================================
#   The FASTA
# =====================================================================================
def load_proteins(path=FASTA_PATH, verbose=True):
    """Read the FASTA.

    Returns
        by_pair : {(epitope, HLA): [protein_seq, ...]}
        prot_id : {protein_seq: integer id}, 0 = most frequent protein
    """
    if not os.path.exists(path):
        raise SystemExit(f'FASTA not found: {path}\n'
                         f'See input_data/required_input_files.txt.')

    with open(path, encoding='latin-1') as fh:
        txt = fh.read().replace('\r\n', '\n').replace('\r', '\n')

    if txt.lstrip().startswith('{\\rtf'):                 # TextEdit RTF wrapper
        txt = txt[txt.find('>'):] if '>' in txt else ''
        txt = txt.replace('\\par', '\n')
        txt = re.sub(r'\\\n', '\n', txt)
        txt = re.sub(r'\\[a-zA-Z]+-?\d* ?', '', txt).replace('{', '').replace('}', '')

    recs, hdr, seq = [], None, []
    for line in txt.split('\n') + ['>']:                  # sentinel flushes the last
        line = line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if hdr is not None:
                f = hdr.split()
                if len(f) >= 3:
                    recs.append((f[-2], f[-1], ''.join(seq).replace(' ', '')))
            hdr, seq = line[1:], []
        else:
            seq.append(line)

    if not recs:
        raise SystemExit(f'no FASTA records parsed from {path}')

    by_pair = {}
    for aa, hla, s in recs:
        by_pair.setdefault((aa, hla), [])
        if s not in by_pair[(aa, hla)]:
            by_pair[(aa, hla)].append(s)

    # 0 = most frequent protein, 1 = next, ... (stable, not random)
    counts = pd.Series([s for _, _, s in recs]).value_counts()
    prot_id = {s: i for i, s in enumerate(counts.index)}

    if verbose:
        n_multi = sum(1 for v in by_pair.values() if len(v) > 1)
        print(f'[fasta] {len(recs)} records, {len(prot_id)} proteins, '
              f'{len(by_pair)} (epitope, allele) pairs ({n_multi} map to >1 protein)')
    return by_pair, prot_id


# =====================================================================================
#   Group splitting -- same rule as evaluate_on_test_set.py
# =====================================================================================
def sequence_reconstructer(df, original):
    """Stitch overlapping kmers back into contiguous sequences, labelled 'class'.

    A copy of the function in evaluate_on_test_set.py, so this module stands on
    its own. Needed when a group holds more than one positive: each contiguous
    stretch becomes its own class and is ranked, and assigned, separately.
    """
    used, groups = set(), []
    df = df.reset_index(drop=True)

    for idx in range(len(df)):
        if idx in used:
            continue
        sequence = df.loc[idx, 'Peptide']
        current_group = [idx]
        used.add(idx)

        last_kmer = sequence                              # extend forward
        while True:
            match = df[~df.index.isin(used) & df['Peptide'].str.startswith(last_kmer[1:])]
            if match.empty:
                break
            next_idx, next_kmer = match.index[0], match.iloc[0]['Peptide']
            sequence += next_kmer[-1]
            current_group.append(next_idx)
            used.add(next_idx)
            last_kmer = next_kmer

        first_kmer = df.loc[current_group[0], 'Peptide']  # extend backward
        while True:
            match = df[~df.index.isin(used) & df['Peptide'].str.endswith(first_kmer[:-1])]
            if match.empty:
                break
            prev_idx, prev_kmer = match.index[0], match.iloc[0]['Peptide']
            sequence = prev_kmer[0] + sequence
            current_group.insert(0, prev_idx)
            used.add(prev_idx)
            first_kmer = prev_kmer

        groups.append(current_group)

    df['class'] = -1
    for class_id, idxs in enumerate(groups):
        df.loc[idxs, 'class'] = class_id + 1
    return df


# =====================================================================================
#   Matching a group to its protein
# =====================================================================================
def resolve_group_proteins(class_peptides, epitope, hla, by_pair, prot_id,
                           unmapped=None):
    """{class_id: [peptides]} -> {class_id: protein_id}.

    The peptides of a group are windows of the protein it came from, so with
    several candidate proteins the one containing the most of them wins. When a
    group has several classes and several proteins, classes are given different
    proteins (greedy, best match first).
    """
    cands = by_pair.get((epitope, hla), [])
    if not cands:
        if unmapped is not None:
            unmapped.add((epitope, hla))
        return {c: np.nan for c in class_peptides}
    if len(cands) == 1:
        return {c: prot_id[cands[0]] for c in class_peptides}

    scores = {(c, s): sum(1 for p in peps if p in s)
              for c, peps in class_peptides.items() for s in cands}
    assigned, used = {}, set()
    for c, s in sorted(scores, key=lambda k: (-scores[k], -len(k[1]), k[1])):
        if c in assigned:
            continue
        # keep a free protein for another class while one is still unused
        if s in used and len(used) < min(len(cands), len(class_peptides)):
            continue
        assigned[c] = prot_id[s]
        used.add(s)

    longest = prot_id[max(cands, key=len)]
    for c in class_peptides:
        assigned.setdefault(c, longest)
    return assigned


# =====================================================================================
#   The table every analysis uses
# =====================================================================================
def build_protein_table(hlas=None, output_dir=OUTPUT_DIR, fasta_path=FASTA_PATH,
                        verbose=True):
    """(Label, Original) -> protein_id for every test epitope.

    Walks the per-allele <HLA>_test_final.csv peptide groups, splits the
    multi-positive ones exactly as evaluate_on_test_set.py does, and matches
    each group to its source protein by peptide containment.

    Returns a DataFrame with columns Label, Original, protein_id, where
    `Original` carries the class suffix (EPITOPE_1, ...) for split groups, so
    it joins straight onto the evaluation output.
    """
    by_pair, prot_id = load_proteins(fasta_path, verbose=verbose)
    hlas = list(TEST_HLAS if hlas is None else hlas)

    rows, unmapped, missing = [], set(), []
    n_split = 0

    for HLA in hlas:
        path = os.path.join(output_dir, f'{HLA}_test_final.csv')
        if not os.path.exists(path):
            missing.append(HLA)
            continue

        a = pd.read_csv(path)
        a['Peptide'] = a['Peptide'].astype(str).str.strip()
        a['Original'] = a['Original'].astype(str).str.strip()

        for original, group in a.groupby('Original'):
            n_pos = int((group['score'] == 1).sum())

            if n_pos > 1:                                  # split into classes
                g = sequence_reconstructer(group, original)
                class_peptides = {c: sub['Peptide'].tolist()
                                  for c, sub in g.groupby('class')}
                assigned = resolve_group_proteins(class_peptides, original, HLA,
                                                  by_pair, prot_id, unmapped)
                if len(set(v for v in assigned.values() if v == v)) > 1:
                    n_split += 1
                for c, pid in assigned.items():
                    rows.append({'Label': HLA, 'Original': f'{original}_{c}',
                                 'protein_id': pid})
                continue

            assigned = resolve_group_proteins({0: group['Peptide'].tolist()},
                                              original, HLA, by_pair, prot_id, unmapped)
            rows.append({'Label': HLA, 'Original': original,
                         'protein_id': assigned[0]})

    table = pd.DataFrame(rows, columns=['Label', 'Original', 'protein_id'])

    if verbose:
        if missing:
            print(f'[prot][warn] no <HLA>_test_final.csv for {len(missing)} alleles: '
                  f'{missing[:5]}{" ..." if len(missing) > 5 else ""}')
        n_ok = int(table['protein_id'].notna().sum())
        print(f'[prot] {n_ok}/{len(table)} (epitope, allele) groups assigned, '
              f'{table["protein_id"].nunique()} distinct proteins')
        if n_split:
            print(f'[prot] {n_split} split epitopes had their classes assigned to '
                  f'different proteins')
        if unmapped:
            print(f'[prot][warn] {len(unmapped)} (epitope, allele) pairs are not in the '
                  f'FASTA and get no protein, e.g. {sorted(unmapped)[:3]}')

    return table


def attach_protein_id(df, protein_table, verbose=True):
    """Left-join build_protein_table() onto a per-epitope table.

    `df` needs Label and Original. The row count never changes: every
    (Label, Original) has at most one protein.
    """
    dup = protein_table.duplicated(subset=['Label', 'Original']).sum()
    if dup:
        raise SystemExit(f'protein table has {dup} duplicate (Label, Original) rows')

    n_before = len(df)
    out = (df.drop(columns=['protein_id'], errors='ignore')
             .merge(protein_table, on=['Label', 'Original'], how='left'))
    assert len(out) == n_before, 'protein join changed the row count'

    if verbose:
        n_missing = int(out['protein_id'].isna().sum())
        print(f'[prot] protein_id on {len(out) - n_missing}/{len(out)} rows, '
              f'{out["protein_id"].nunique()} distinct proteins')
        if n_missing:
            miss = out.loc[out['protein_id'].isna(),
                           ['Original', 'Label']].drop_duplicates()
            print(f'[prot][warn] {len(miss)} (epitope, allele) pairs have no protein '
                  f'and are left out of the protein-level analysis, e.g.:')
            print(miss.head().to_string(index=False))
    return out
