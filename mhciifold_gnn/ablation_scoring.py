"""
MHCIIFold-GNN -- SCORE THE ABLATION VARIANTS FROM THEIR WEIGHTS
===============================================================
Replaces the per-variant score parquets that ablation_summary.py used to read.
Each variant ships two checkpoints,

    input_data/ablation/<version>/train_GNN_model_epoch70_regular22_<version>.pth
    input_data/ablation/<version>/train_GNN_model_epoch300_regular22_<version>.pth

the first peptide-aware (all_aa), the second peptide-agnostic (only_HLA_aa),
the same epoch pair the released models use. No epoch is chosen here, so no
validation data is needed and the test labels influence nothing.

The node and edge features are rebuilt per variant from CFG below, which
mirrors the ABLATIONS table in the training script: a variant that trained
without pLDDT is scored without pLDDT, one that trained without edge
attributes is scored without them, and so on. Scoring a variant with the
wrong feature width would not merely be wrong, it would not load.
"""
import contextlib
import os
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

# Epoch per aa_set, fixed: the peptide-aware model at 70, the peptide-agnostic
# at 300, as in <HLA>_master70_conf300_test_final.csv.
EPOCH = {'all_aa': 70, 'only_HLA_aa': 300}

# Mirrors ABLATIONS in the training script. Kept here by hand because the
# training script is not part of this package; the keys that matter for
# SCORING are the feature switches and graph_th.
CFG = {
    'baseline':      dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=True,  th=5),
    'no_plddt':      dict(plddt=False, geo_prior=False, contact=True,  length=True,  aa=True,  th=5),
    'no_contactprob':dict(plddt=True,  geo_prior=True,  contact=False, length=True,  aa=True,  th=5),
    'no_af3':        dict(plddt=False, geo_prior=False, contact=False, length=False, aa=True,  th=5),
    'no_aa':         dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=False, th=5),
    'gnndims_1.5x':  dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=True,  th=5),
    'gnndims_0.5x':  dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=True,  th=5),
    'arithmean':     dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=True,  th=5),
    'extra_linear_layer_before_fc2':
                     dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=True,  th=5),
    'gnn_th_3':      dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=True,  th=3),
    'gnn_th_8':      dict(plddt=True,  geo_prior=True,  contact=True,  length=True,  aa=True,  th=8),
}

PKL_PREFIX = 'alpha_9mers_'


def pickle_name(hla, th):
    return f'{PKL_PREFIX}{hla}_epitopes_AA_level_GNN_{th}_with_letters.pkl'


# =====================================================================================
#   The model, defined so every variant unpickles and runs
# =====================================================================================
# torch.load rebuilds a whole pickled module using the class found HERE, so the
# forward below has to cope with every variant: edge_dim None (no_af3), the
# extra Linear (extra_linear_layer_before_fc2) and arithmetic ensembling
# (arithmean). Each is read with getattr so a checkpoint pickled before an
# attribute existed still runs.
class GNN(torch.nn.Module):
    def forward(self, data):
        x = data.x.float()
        edge_index = data.edge_index.long()
        edge_feature = data.edge_feature.float()

        k = data.windows.max().item()
        ids = data.batch * k + data.windows - 1
        ids, _ = ids.sort()
        diffs = ids[1:] - ids[:-1]
        adj = torch.cumsum((diffs > 1) * (diffs - 1), dim=0)
        out = ids.clone()
        out[1:] -= adj.to(ids.device)
        ids = out

        edge_dim = getattr(self, 'edge_dim', getattr(self.conv1, 'edge_dim', None))
        x = self.conv1(x, edge_index) if edge_dim is None else \
            self.conv1(x, edge_index, edge_feature)
        x = F.sigmoid(x)
        x = __import__('torch_geometric').nn.global_mean_pool(x, ids)

        if getattr(self, 'use_extra_fc', False):
            x = F.gelu(self.fc_extra(x))
        x = self.fc2(x)
        return F.sigmoid(x.squeeze(-1))


class GCNGraphClassifier(torch.nn.Module):
    def forward(self, data):
        windows, batch = data.windows, data.batch
        geo_means = data.geo_mean.float()

        uniq = torch.unique(batch, sorted=True)
        counts = torch.empty(len(uniq), dtype=torch.int64, device=windows.device)
        for i, b in enumerate(uniq):
            counts[i] = torch.max(windows[batch == b]).to(torch.int64)

        scalar = self.GNN(data)
        arith = getattr(self, 'ensemble', 'geo') == 'arith'

        if torch.all(counts == counts[0]):
            m = scalar.view(data.y.shape[0], counts[0])
            gm = m.mean(dim=1) if arith else torch.exp(torch.log(m + 1e-10).mean(dim=1))
        else:
            gm = torch.zeros(data.y.shape[0], device=scalar.device)
            start = 0
            for i, c in enumerate(counts):
                part = scalar[start:start + c]
                start += c
                gm[i] = part.mean() if arith else torch.exp(torch.log(part + 1e-10).mean())

        if getattr(self, 'use_geo_prior', True):
            cat = torch.cat((gm.view(-1, 1), geo_means.view(-1, 1)), dim=1)
        else:
            cat = gm.view(-1, 1)
        return F.sigmoid(self.fin_lin(cat).squeeze(-1))


@contextlib.contextmanager
def _classes_in_main():
    """Bind the pickled classes into __main__ for the duration of a load.

    daily_use_2.py saved whole models while running as a script, so the
    pickle records their classes as `__main__.GCNGraphClassifier` and
    `__main__.GNN`. torch.load resolves those against whatever __main__
    happens to be -- learning_curve_summary.py, ablation_summary.py or a
    notebook -- and none of them define the classes.

    The binding is temporary because the name can already be taken by
    something else entirely: ablation_summary.py uses `GNN` as a COLUMN
    LABEL (a str). Overwriting it permanently would bind the class over the
    label and corrupt the table that is built after scoring; leaving the str
    in place makes the unpickler fail with "NEWOBJ class argument must be a
    type, not str". So the old values are restored on the way out.
    """
    import sys
    main = sys.modules.get('__main__')
    if main is None:
        yield
        return
    saved = {}
    try:
        for cls in (GNN, GCNGraphClassifier):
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


_MISSING = object()


def load_model(path, device):
    with _classes_in_main():
        m = torch.load(path, map_location=device, weights_only=False)
    return m.to(device).eval()


# =====================================================================================
#   Graph assembly, per variant
# =====================================================================================
def build_graphs(windows_by_pep, cfg, zero_peptide_aa):
    graphs, names = [], []
    for pep, windows in windows_by_pep.items():
        X, EI, EF, ent, means, off = [], [], [], [], [], 0
        for i, w in enumerate(windows, start=1):
            w = w.clone()
            # The node table comes in three widths and is reduced to the same
            # three columns -- [pLDDT, mol_type, amino-acid type] -- whichever
            # it is:
            #   6  the original: x, y, z, pLDDT, mol_type, aa_type
            #   7  the same plus a diagnostic residue index on the end
            #   3  already stripped of the coordinates (the TH=3 / TH=8 files,
            #      which were collapsed from atom-level to residue-level)
            # The coordinates are never used, only dropped.
            f = w.x.clone()
            if f.shape[1] == 7:
                f = f[:, :-1]
            if f.shape[1] >= 6:
                f = f[:, 3:]
            elif f.shape[1] != 3:
                raise ValueError(f'unexpected node table width {f.shape[1]}; '
                                 f'expected 3, 6 or 7 columns')

            f[:, 0] = 1 - f[:, 0] / 100
            means.append(torch.mean(f[-9:, 0]).item())

            main = f[:, :-2]
            mol = f[:, -2].long()
            aa = (f[:, -1] - 1).long()
            one_hot_mol = F.one_hot(mol, num_classes=3).float()[:, :3]
            one_hot_aa = F.one_hot(aa, num_classes=20).float()
            if zero_peptide_aa:
                one_hot_aa[-9:, :] = 0

            blocks = []
            if cfg['plddt']:
                blocks.append(main)
            blocks.append(one_hot_mol)
            if cfg['aa']:
                blocks.append(one_hot_aa)
            X.append(torch.cat(blocks, dim=1))

            ent.extend([i] * w.x.size(0))
            EI.append(w.edge_index + off)

            eb = []
            if cfg['contact']:
                eb.append(torch.as_tensor(w.edge_features))
            if cfg['length']:
                eb.append(torch.as_tensor(w.edge_lengths))
            EF.append(torch.stack(eb, dim=1) if eb
                      else torch.zeros((w.edge_index.size(1), 0)))
            off += w.x.size(0)

        gm = float(np.exp(np.mean(np.log(np.array(means) + 1e-10))))
        graphs.append(Data(x=torch.cat(X, 0), edge_index=torch.cat(EI, 1),
                           edge_feature=torch.cat(EF, 0).float(),
                           y=torch.tensor([1.0]),
                           geo_mean=torch.tensor([gm]),
                           windows=torch.tensor(ent)))
        names.append(pep)
    return graphs, names


def windows_for(pep, short):
    out = []
    for i in range(len(pep) - 8):
        w = short.get(pep[i:i + 9])
        if w is None:
            return None
        out.append(w)
    return out or None


# =====================================================================================
#   The entry point ablation_summary.py calls
# =====================================================================================
# Variants that must NOT be scored, as {version: reason}. Empty now: the TH=3
# and TH=8 pickles were atom-level (one row per atom, with edge_index already
# numbering residues) and have since been collapsed to one row per residue, so
# gnn_th_3 and gnn_th_8 score like any other variant.
SKIP_VERSIONS = {}


def score_version(root, input_dir, version, aa_set, alleles, peptides_of,
                  device=None, batch_size=256):
    """HLA -> Series(AA -> score) for one variant and aa_set, from its weights.

    Returns (scores, None) or (None, reason), matching what the parquet reader
    this replaces returned.
    """
    import pandas as pd

    if version in SKIP_VERSIONS:
        return None, SKIP_VERSIONS[version]
    if version not in CFG:
        return None, f'no feature configuration known for {version!r}'
    cfg = CFG[version]
    epoch = EPOCH[aa_set]

    ckpt = os.path.join(root, version,
                        f'train_GNN_model_epoch{epoch}_regular22_{version}.pth')
    if not os.path.exists(ckpt):
        return None, f'no checkpoint {os.path.basename(ckpt)} under {os.path.join(root, version)}'

    return score_checkpoint(ckpt, input_dir, cfg, aa_set, alleles, peptides_of,
                            device=device, batch_size=batch_size,
                            tag=f'{version}/{aa_set}')


def score_checkpoints(ckpts, input_dir, cfg, aa_set, alleles, peptides_of,
                      device=None, batch_size=256, tag=''):
    """{ckpt: {HLA: Series(AA -> score)}} for MANY checkpoints at once.

    Why this exists: score_checkpoint() reads every allele's graph pickle and
    rebuilds every peptide graph for ONE set of weights. Scoring a sweep with
    it repeats that work per checkpoint -- for the learning curve, 32 times
    over 43 alleles -- even though the graphs depend only on (cfg, aa_set),
    which are the same for every run in the sweep.

    So the loops are inverted: all the models are loaded up front (they are a
    few MB each), and each allele's graphs are built once and pushed through
    every model before moving on. Peak memory is one allele's graphs plus the
    models, not all the alleles at once.
    """
    import pandas as pd

    ckpts = list(dict.fromkeys(ckpts))
    if not ckpts:
        return {}
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    zero_peptide_aa = (aa_set == 'only_HLA_aa')

    models = {}
    for c in ckpts:
        try:
            models[c] = load_model(c, device)
        except Exception as exc:                      # a bad checkpoint skips itself
            print(f'   [{tag}] cannot load {os.path.basename(c)}: {exc}', flush=True)
    if not models:
        return {}
    print(f'   [{tag}] {len(models)} model(s) loaded; scoring {len(alleles)} allele(s)',
          flush=True)

    out = {c: {} for c in models}
    missing = []
    for hla in alleles:
        pkl = os.path.join(input_dir, pickle_name(hla, cfg['th']))
        if not os.path.exists(pkl):
            missing.append(hla)
            continue
        with open(pkl, 'rb') as f:
            short = {k.upper(): v for k, v in pickle.load(f).items()}

        wbp = {}
        for p_ in peptides_of(hla):
            p_ = str(p_).strip()
            if len(p_) < 9 or 'X' in p_.upper() or 'U' in p_.upper() or p_ in wbp:
                continue
            w = windows_for(p_, short)
            if w is not None:
                wbp[p_] = w
        if not wbp:
            continue

        # Built once, reused by every model.
        graphs, names = build_graphs(wbp, cfg, zero_peptide_aa)
        batches = [b.to(device) for b in
                   DataLoader(graphs, batch_size=batch_size, shuffle=False)]

        for c, model in models.items():
            preds = []
            with torch.no_grad():
                for b in batches:
                    preds.append(model(b).cpu())
            sr = pd.Series(torch.cat(preds).reshape(-1).numpy(), index=names)
            out[c][hla] = sr[~sr.index.duplicated(keep='first')]

        del graphs, batches

    for m in models.values():
        del m
    models.clear()
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    if missing:
        print(f'   [{tag}] no th={cfg["th"]} pickle for {len(missing)} allele(s): '
              f'{missing[:4]}{" ..." if len(missing) > 4 else ""}', flush=True)
    return out


def score_checkpoint(ckpt, input_dir, cfg, aa_set, alleles, peptides_of,
                     device=None, batch_size=256, tag=''):
    """HLA -> Series(AA -> score) for ONE checkpoint, whatever its path.

    The run-specific part of score_version(); the learning-curve sweep uses
    this directly, since its checkpoints live one per run folder rather than
    one per ablation variant.

    Returns (scores, None) or (None, reason).
    """
    import pandas as pd

    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(ckpt, device)
    zero_peptide_aa = (aa_set == 'only_HLA_aa')

    out, missing = {}, []
    for hla in alleles:
        pkl = os.path.join(input_dir, pickle_name(hla, cfg['th']))
        if not os.path.exists(pkl):
            missing.append(hla)
            continue
        with open(pkl, 'rb') as f:
            short = {k.upper(): v for k, v in pickle.load(f).items()}

        wbp = {}
        for p in peptides_of(hla):
            p = str(p).strip()
            if len(p) < 9 or 'X' in p.upper() or 'U' in p.upper() or p in wbp:
                continue
            w = windows_for(p, short)
            if w is not None:
                wbp[p] = w
        if not wbp:
            continue

        graphs, names = build_graphs(wbp, cfg, zero_peptide_aa)
        preds = []
        with torch.no_grad():
            for b in DataLoader(graphs, batch_size=batch_size, shuffle=False):
                preds.append(model(b.to(device)).cpu())
        s = pd.Series(torch.cat(preds).reshape(-1).numpy(), index=names)
        out[hla] = s[~s.index.duplicated(keep='first')]

    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    if not out:
        why = (f'no graph pickle at threshold {cfg["th"]} for any test allele'
               if missing else 'no allele could be scored')
        return None, why
    if missing:
        print(f'   [{tag}] no th={cfg["th"]} pickle for '
              f'{len(missing)} allele(s): {missing[:4]}'
              f'{" ..." if len(missing) > 4 else ""}', flush=True)
    return out, None
