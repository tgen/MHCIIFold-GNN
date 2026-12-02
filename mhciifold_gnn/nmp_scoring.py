"""
MHCIIFold-GNN -- NetMHCIIpan-rebuilt SCORING FROM SAVED WEIGHTS
===============================================================

Scores the test peptides with a rebuilt-NetMHCIIpan checkpoint, replacing the
stored <run>_epoch<NNN>_test_predictions.csv files that learning_curve_summary.py
used to read. One checkpoint ships per run folder under

    input_data/learning_curve/netmhciipan_rebuilt/<run>/<run>_epoch<NNN>.pt

and the epoch in that filename is the one chosen on validation when the sweep
was run, so no validation data is needed to reproduce the curve.

WHAT IT MIRRORS
---------------
The model class and the featurisation are copied from netmhciipan_test.py so
that a checkpoint unpickles into the same class it was saved from, and so the
feature vectors are byte-identical to the ones the stored CSVs came from:

    every 9-mer window of the peptide, BLOSUM62-encoded      9 x 20 = 180
    the window's offsets and the peptide length                        3
    the allele's 34-residue pseudosequence, BLOSUM62-encoded 34 x 20 = 680
                                                            ------------
                                                       input_dim = 863

The model scores each window with a 2-layer MLP, squashes it with a sigmoid
and takes the GEOMETRIC MEAN over a peptide's windows -- so the peptide score
is on the same (0, 1) scale as a single window.

ORIENTATION
-----------
This module reproduces predicted_score exactly as netmhciipan_test.py wrote
it, and does not reinterpret its direction. run_nmp() in
learning_curve_summary.py applies whatever normalisation it applied before.

SELF-CHECK
----------
Run this file directly against a run folder that still holds one of the old
CSVs; it rescores from the checkpoint and reports the largest difference.

    python nmp_scoring.py <run_dir> [--csv <stored_test_predictions.csv>]
"""
import contextlib
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYVX"
AA_TO_INDEX = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}

BLOSUM62 = np.array(
    [
        [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
        [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
        [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
        [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
        [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
        [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
        [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
        [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
        [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
        [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
        [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
        [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
        [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
        [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
        [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
        [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
        [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
        [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
        [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
        [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ],
    dtype=np.float32,
)

PEPTIDE_CORE_LENGTH = 9
HLA_SEQUENCE_LENGTH = 34

PSEUDOSEQ_FILE = 'pseudosequence.2023.dat'
EPOCH_RE = re.compile(r'_epoch0*(\d+)\.pt$')


# =====================================================================================
#   The model, as netmhciipan_code.py saved it
# =====================================================================================
class PeptideWindowDataset(Dataset):
    def __init__(self, x_list, y):
        self.x_list = [
            x if isinstance(x, torch.Tensor) else torch.tensor(x, dtype=torch.float32)
            for x in x_list
        ]
        self.y = y if isinstance(y, torch.Tensor) else torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x_list)

    def __getitem__(self, idx):
        return self.x_list[idx], self.y[idx]


def peptide_collate_fn(batch):
    x_list, y_list = zip(*batch)
    flat_x, segment_ids = [], []
    for peptide_idx_in_batch, x in enumerate(x_list):
        flat_x.append(x)
        segment_ids.append(torch.full((x.shape[0],), peptide_idx_in_batch, dtype=torch.long))
    return torch.cat(flat_x, dim=0), torch.cat(segment_ids, dim=0), torch.stack(y_list, dim=0)


class NetMHCIIPanPeptideModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, score_activation="sigmoid"):
        super().__init__()
        self.row_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.score_activation = score_activation

    def _activate_window_scores(self, raw_scores):
        raw_scores = raw_scores.squeeze(1)
        if self.score_activation == "sigmoid":
            return torch.sigmoid(raw_scores).clamp_min(1e-8)
        if self.score_activation == "softplus":
            return torch.nn.functional.softplus(raw_scores) + 1e-8
        raise ValueError("score_activation must be 'sigmoid' or 'softplus'")

    def _geometric_mean_by_segment(self, window_scores, segment_ids, n_peptides):
        log_scores = torch.log(window_scores.clamp_min(1e-8))
        sums = torch.zeros(n_peptides, device=window_scores.device, dtype=window_scores.dtype)
        sums.index_add_(0, segment_ids, log_scores)
        counts = torch.zeros(n_peptides, device=window_scores.device, dtype=window_scores.dtype)
        counts.index_add_(0, segment_ids, torch.ones_like(window_scores))
        return torch.exp(sums / counts.clamp_min(1.0))

    def forward(self, flat_x, segment_ids, n_peptides=None):
        if n_peptides is None:
            n_peptides = int(segment_ids.max().item()) + 1
        raw_window_scores = self.row_net(flat_x)
        window_scores = self._activate_window_scores(raw_window_scores)
        peptide_scores = self._geometric_mean_by_segment(window_scores, segment_ids, n_peptides)
        return peptide_scores, window_scores


# =====================================================================================
#   Featurisation, identical to netmhciipan_test.py
# =====================================================================================
def is_standard_sequence(seq):
    seq = str(seq).strip().upper()
    return len(seq) > 0 and all(aa in AA_TO_INDEX for aa in seq)


def encode_sequence_with_blosum(sequence, expected_length=None):
    sequence = str(sequence).strip().upper()
    encoded = np.stack([BLOSUM62[AA_TO_INDEX[aa]] for aa in sequence], axis=0)
    return encoded.reshape(-1).astype(np.float32)


def peptide_to_9mer_features(peptide, hla_sequence):
    peptide = str(peptide).strip().upper()
    hla_sequence = str(hla_sequence).strip().upper()
    hla_encoded = encode_sequence_with_blosum(hla_sequence, HLA_SEQUENCE_LENGTH)

    window_features = []
    peptide_length = float(len(peptide))
    for start in range(len(peptide) - PEPTIDE_CORE_LENGTH + 1):
        end = start + PEPTIDE_CORE_LENGTH
        peptide_encoded = encode_sequence_with_blosum(peptide[start:end], PEPTIDE_CORE_LENGTH)
        flank_features = np.array(
            [float(start), float(len(peptide) - end), peptide_length], dtype=np.float32)
        window_features.append(
            np.concatenate([peptide_encoded, flank_features, hla_encoded]).astype(np.float32))
    return np.stack(window_features, axis=0)


def load_pseudosequences(input_dir):
    """HLA name -> its 34-residue pseudosequence."""
    path = os.path.join(input_dir, PSEUDOSEQ_FILE)
    if not os.path.exists(path):
        raise SystemExit(f'not found: {path}\nSee input_data/required_input_files.txt.')
    d = pd.read_csv(path, sep=r'\s+', header=None, names=['HLA', 'Pseudosequence'])
    return dict(zip(d['HLA'].astype(str).str.strip(),
                    d['Pseudosequence'].astype(str).str.strip()))


# =====================================================================================
#   Featurise once, score many checkpoints
# =====================================================================================
class TestFeatures:
    """The test peptides, encoded once and reused for every checkpoint.

    Featurisation is the expensive half and does not depend on the model, so
    the ~150 checkpoints of a learning-curve sweep share one instance.
    """

    def __init__(self, input_dir, tables, peptide_col='AA'):
        pseudo = load_pseudosequences(input_dir)

        rows, x_list, skipped = [], [], {}
        for hla in sorted(tables):
            seq = pseudo.get(hla)
            if seq is None or len(seq) != HLA_SEQUENCE_LENGTH:
                skipped[hla] = 'no usable pseudosequence'
                continue
            t = tables[hla]
            col = peptide_col if peptide_col in t.columns else 'Peptide'
            for pep in dict.fromkeys(t[col].astype(str).str.strip().str.upper()):
                if len(pep) < PEPTIDE_CORE_LENGTH or not is_standard_sequence(pep):
                    continue
                rows.append((pep, hla))
                x_list.append(peptide_to_9mer_features(pep, seq))

        if not rows:
            raise SystemExit('no test peptide could be featurised')
        self.frame = pd.DataFrame(rows, columns=['Peptide', 'real_HLA'])
        self.x_list = x_list
        self.skipped = skipped
        if skipped:
            print(f'   [nmp] no pseudosequence for {len(skipped)} allele(s): '
                  f'{sorted(skipped)[:4]}{" ..." if len(skipped) > 4 else ""}', flush=True)

    def __len__(self):
        return len(self.x_list)


def epoch_of(path):
    m = EPOCH_RE.search(os.path.basename(path))
    return int(m.group(1)) if m else None


def find_checkpoint(run_dir):
    """(path, epoch) of the single shipped checkpoint, or (None, reason)."""
    found = [(f, epoch_of(f)) for f in sorted(glob.glob(os.path.join(run_dir, '*.pt')))
             if epoch_of(f) is not None]
    if len(found) == 1:
        return found[0]
    if not found:
        return None, f'no checkpoint in {run_dir}'
    return None, (f'{len(found)} checkpoints in {run_dir}: '
                  f'epochs {sorted(e for _, e in found)}')


_MISSING = object()


@contextlib.contextmanager
def _classes_in_main():
    """Bind the pickled classes into __main__ for the duration of a load.

    netmhciipan_code.py saved whole models while running as a script, so the
    pickle records their classes as `__main__.NetMHCIIPanPeptideModel`.
    torch.load resolves that against whatever __main__ happens to be -- a
    notebook, or learning_curve_summary.py -- and neither defines it.

    The binding is undone afterwards: a caller may already use one of these
    names for something else, and leaving a class bound over it would corrupt
    whatever that caller does next.
    """
    import sys
    main = sys.modules.get('__main__')
    if main is None:
        yield
        return
    saved = {}
    try:
        for cls in (NetMHCIIPanPeptideModel, PeptideWindowDataset):
            name = cls.__name__
            saved[name] = getattr(main, name, _MISSING)
            setattr(main, name, cls)
        yield
    finally:
        for name, old in saved.items():
            if old is _MISSING:
                delattr(main, name)
            else:
                setattr(main, name, old)


def load_full_model(path, device):
    """Load a whole pickled model saved by netmhciipan_code.py's torch.save(model)."""
    with _classes_in_main():
        try:
            return torch.load(path, map_location=device, weights_only=False)
        except TypeError:
            return torch.load(path, map_location=device)


@torch.no_grad()
def score_checkpoint(ckpt, features, device=None, batch_size=32):
    """Peptide / real_HLA / predicted_score for one checkpoint.

    The three columns nmp_ensemble() expects, in the same order the stored
    CSVs had them.
    """
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_full_model(ckpt, device).to(device)
    model.eval()

    loader = DataLoader(
        PeptideWindowDataset(features.x_list, np.zeros(len(features), dtype=np.float32)),
        batch_size=batch_size, shuffle=False, collate_fn=peptide_collate_fn)

    out = []
    for flat_x, segment_ids, y_batch in loader:
        peptide_scores, _ = model(flat_x=flat_x.to(device),
                                  segment_ids=segment_ids.to(device),
                                  n_peptides=y_batch.shape[0])
        out.append(peptide_scores.cpu())

    del model
    if device == 'cuda':
        torch.cuda.empty_cache()

    res = features.frame.copy()
    res['predicted_score'] = torch.cat(out, dim=0).numpy().astype(float)
    return res


# =====================================================================================
#   Self-check: rescore a run and compare against its stored CSV
# =====================================================================================
def _self_check(run_dir, csv_path=None):
    ckpt, epoch = find_checkpoint(run_dir)
    if ckpt is None:
        raise SystemExit(epoch)
    print(f'checkpoint : {os.path.basename(ckpt)}  (epoch {epoch})')

    if csv_path is None:
        stem = os.path.splitext(os.path.basename(ckpt))[0]
        csv_path = os.path.join(run_dir, f'{stem}_test_predictions.csv')
    if not os.path.exists(csv_path):
        raise SystemExit(f'no stored CSV to compare against: {csv_path}')
    print(f'stored CSV : {os.path.basename(csv_path)}')

    stored = pd.read_csv(csv_path)
    stored['Peptide'] = stored['Peptide'].astype(str).str.strip().str.upper()
    stored = stored.drop_duplicates(subset=['Peptide', 'real_HLA'], keep='first')

    # Featurise exactly the pairs the stored CSV holds, so the comparison is
    # about the model and the encoding, not about which peptides were chosen.
    tables = {h: g[['Peptide']].copy() for h, g in stored.groupby('real_HLA')}
    input_dir = os.environ.get('MHCIIFOLD_INPUT_DIR') or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'input_data')
    feats = TestFeatures(input_dir, tables, peptide_col='Peptide')
    print(f'peptides   : {len(feats)}')

    got = score_checkpoint(ckpt, feats)
    j = got.merge(stored[['Peptide', 'real_HLA', 'predicted_score']],
                  on=['Peptide', 'real_HLA'], how='inner', suffixes=('_new', '_old'))
    if not len(j):
        raise SystemExit('nothing matched between the rescore and the stored CSV')
    d = (j['predicted_score_new'] - j['predicted_score_old']).abs()
    print(f'compared   : {len(j)} peptide(s)')
    print(f'max |diff| : {d.max():.3e}')
    print(f'mean |diff|: {d.mean():.3e}')
    print(f'pearson    : {j["predicted_score_new"].corr(j["predicted_score_old"]):.8f}')
    print('\nMATCH' if d.max() < 1e-5 else '\nMISMATCH -- the encoding or the model differs')


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        raise SystemExit(f'usage: {sys.argv[0]} <run_dir> [--csv <stored.csv>]')
    csv = sys.argv[sys.argv.index('--csv') + 1] if '--csv' in sys.argv else None
    _self_check(sys.argv[1], csv)
