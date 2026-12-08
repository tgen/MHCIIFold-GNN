"""
Learning-curve sweep definitions, shared by the summary and the workers.
=========================================================================
learning_curve_summary.py builds the tables; score_unit.py scores one unit of
the sweep in its own SLURM task. Both need to agree exactly on which runs
exist and what their folders are called, so the definitions live here rather
than in either of them.
"""

FIXED_PEPSEQ_HLAS = 14
FULL_DP_DQ_N = 999

# The 17-HLA panel is not here: every one of its five seeds collapsed, so it
# was never reported and its weights are not part of this release.
GNN_PANELS = [15, 20, 24, 34]
GNN_SEEDS = [10, 20, 30, 40, 50]
AA_SETS = ('all_aa', 'only_HLA_aa')

# (panel, seed) runs whose training collapsed: a frozen loss on at least one
# aa_set, Train AUC stuck around 0.20-0.28. The score is the geometric mean of
# the two aa sets, so one bad side spoils the pair and both are dropped.
FAILED_RUNS = {
    (15, 30),
    (24, 30), (24, 40),
    (34, 50),
}

# NetMHCIIpan panels, and which of the 15 model indices genuinely learned.
# 'plain' panels come from the <N>netmhciipan_hlas folders, 'dpdq' ones from
# the 999-tagged folders.
NMP_PANELS = [
    # nmp_n, arm,     trained model indices
    (1,   'plain', list(range(1, 16))),
    (6,   'plain', [4, 6, 7, 8, 9, 11, 12, 13, 14]),            # 1,2,3,5,10,15 collapsed
    (10,  'plain', [1, 2, 3, 4, 6, 9, 10, 11, 12, 13, 14, 15]),  # 5,7,8 collapsed
    (20,  'plain', list(range(1, 16))),
    (999, 'dpdq',  list(range(1, 16))),
    (21,  'dpdq',  list(range(1, 16))),
    (23,  'dpdq',  list(range(1, 16))),
    (25,  'dpdq',  list(range(1, 16))),
    (27,  'dpdq',  list(range(1, 16))),
    (29,  'dpdq',  list(range(1, 16))),
    (31,  'dpdq',  list(range(1, 16))),
]


def nmp_model_config(model_index):
    cfgs = [{'hidden_dim': h, 'seed': s} for h in (20, 40, 60) for s in range(5)]
    if not 1 <= model_index <= len(cfgs):
        raise ValueError(f'model_index must be 1..{len(cfgs)}, got {model_index}')
    return cfgs[model_index - 1]


def nmp_run_name(model_index, n_hlas, arm):
    """The run folder for one model of one panel. The arm picks the tag shape."""
    cfg = nmp_model_config(model_index)
    if arm == 'plain':
        tag = f'{n_hlas}netmhciipan_hlas'
    elif n_hlas == FULL_DP_DQ_N:
        tag = f'{FULL_DP_DQ_N}netmhciipan_hlas'
    else:
        tag = f'{n_hlas}netmhciipan_hlas_{FULL_DP_DQ_N}'
    return (f'netmhciipan_model_{model_index:02d}'
            f'_{FIXED_PEPSEQ_HLAS}_pepseq_hlas_fixed_{tag}'
            f"_hd{cfg['hidden_dim']}_seed{cfg['seed']}_new_split")


def models_for(n_hlas, arm):
    """The trained model indices of one panel, or [] if there is no such panel."""
    for n, a, models in NMP_PANELS:
        if n == n_hlas and a == arm:
            return list(models)
    return []


def gnn_run_name(panel, seed, aa_set):
    return ('netmhciipan_train_included_only_peptide_conf_meansigmoid_new_order'
            f'_new_set{panel}_with_nethmciipan_weights_{aa_set}'
            f'_and_yes_res_con_FCM_14_pepseq_hlas_fixed_seed{seed}')


def gnn_units(keep_failed=False):
    """Every (panel, seed, aa_set) the GNN sweep should score."""
    out = []
    for panel in GNN_PANELS:
        for seed in GNN_SEEDS:
            if (panel, seed) in FAILED_RUNS and not keep_failed:
                continue
            for aa_set in AA_SETS:
                out.append((panel, seed, aa_set))
    return out


def nmp_units():
    """Every (panel, arm) the NetMHCIIpan sweep should score."""
    return [(n, arm) for n, arm, _ in NMP_PANELS]
