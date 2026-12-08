# MHCIIFold-GNN

Code and released weights for MHCIIFold-GNN, a graph neural network that scores
peptide–MHC class II binding from AlphaFold3-predicted structures. The method is
described in the paper; this file only covers what the code does and how to run it.

Scores are **low for binders** throughout.

## Run the whole thing

One command reproduces every number in the manuscript -- the headline table,
Tables S4 to S12:

```bash
sbatch submit_pipeline.sh <run_name> --ensemble --pepseq-only
```

It chains four SLURM jobs and writes a single report,
`pipeline_report_<run_name>.log`. The work directory is cleared at the start, so
no file from an earlier run is ever reused.

Common variations:

```bash
# skip the ablation and the learning curve (hours -> under an hour)
sbatch run_test_set_end_to_end.sh --pepseq-only --skip-s11-s12

# no cluster: the same pipeline in one process
python run_test_set_end_to_end.py --ensemble --pepseq-only
```

Everything below explains the pieces and the options.

## Requirements

Python 3, PyTorch, PyTorch Geometric, pandas, NumPy, SciPy, scikit-learn,
pyarrow. Biopython only for graph creation. GPU used when available, CPU
otherwise. Paths resolve relative to the scripts, so they run from any directory.

## Quick start

```bash
python test_mhciifold_gnn.py all_aa        # score with the peptide-aware model
python test_mhciifold_gnn.py only_HLA_aa   # and the peptide-agnostic one
python evaluate_on_test_set.py             # combine them, print the summary table
```

Step 1 scores every allele with a graph pickle in `input_data/` (a partial set is
fine) and writes one `output_data/<HLA>_epitope_test_released_<aa_set>.parquet`
each. Step 2 reads them and writes
`output_data/test_14_pepseq_hlas_fixed/test_results_nhlas<N>_seed<S>.pkl`.

## Everything in one run

`run_test_set_end_to_end.py` runs scoring, evaluation and every analysis in a
temporary sandbox of symlinks; nothing is written into the repository.

```bash
python run_test_set_end_to_end.py                  # scoring, AUC, S8-S12
python run_test_set_end_to_end.py --skip-analyses  # scoring + AUC only
python run_test_set_end_to_end.py --ensemble       # average several model pairs
```

On SLURM, `run_test_set_end_to_end.sh` wraps it for one GPU node, and
`submit_pipeline.sh` chains the same work as four jobs:

```bash
sbatch submit_pipeline.sh <run_name> [--ensemble] [--pepseq-only]
```

| Stage | Script | What it does |
|---|---|---|
| 1 | `run_test_set_end_to_end.sh --skip-s11-s12` | scoring, evaluation, S8/S9/S10; one GPU |
| 2 | `submit_s11_s12.sh` → `score_units_array.sh` | one array task per ablation variant / learning-curve run; `score_unit.py` caches each |
| 3 | `collect_s11_s12.sh` | builds S11 and S12 from that cache; no GPU |
| 4 | `merge_logs.sh` | joins stage 1 and stage 3 logs |

`run_analysis.sh` runs a single analysis script in the same sandbox layout.
`submit_all_analyses.sh` is superseded by `submit_pipeline.sh`.

## Training arms: PepSeq-only and PepSeq+NetMHCIIpan

Tables S4, S5 and S6 report two training regimes. They are two scoring passes
over the same tables and the same graphs, differing only in which weights are
loaded:

| arm | weights |
|---|---|
| `augmented` (default) | `input_data/` packaged pair + the panel-34 learning-curve seeds |
| `pepseq_only` | `pepseq_only_model_weights/`, trained on the 14 PepSeq alleles alone |

```bash
sbatch run_test_set_end_to_end.sh --pepseq-only --skip-s11-s12
```

**`--pepseq-only` does not restrict the run to that arm.** It means *also* score
the PepSeq-only arm: the augmented arm runs either way, since it drives S8, S9
and S10, and the flag adds a second pass and then prints Tables S4, S5 and S6
with both regimes side by side. Without it you get the augmented arm alone and
no S4/S5/S6.

Every output of the PepSeq-only pass carries a `_pepseq_only` suffix, so it
cannot overwrite the augmented parquets, pickle or CSVs. S8, S9, S11 and S12 are
reported for the augmented arm only, so the PepSeq pass skips the bootstrap and
the permutation test.

NetMHCIIpan and FCM never see a GNN weight, so their cells must come out
identical in both arms; the run checks this and prints a complaint if they do
not.

`ensemble_scoring.py --arm pepseq_only` and
`bootstrap_wilcoxon_from_csv.py --arm pepseq_only` run either arm on their own.

### Training the PepSeq-only weights

```bash
bash submit_all_pepseq_only.sh            # both aa sets x seeds 10 20 30 40 50
bash submit_all_pepseq_only.sh 10 20      # just these seeds
sbatch train_pepseq_only.sh all_aa 10     # one run by hand
```

`train_pepseq_only.py` is `train_mhciifold_gnn.py` with the NetMHCIIpan
augmentation removed: the panel is the 14 fixed PepSeq alleles and nothing
else. The architecture, the loss, the optimiser and the learning-rate schedule
are identical. Each run saves a single checkpoint, at the epoch
`REPORTED_EPOCH` names for that aa set.

It needs the TRAINING graph pickles, which are not in `input_data/`; point
`PEPSEQ_ONLY_GRAPH_DIR` at them (the SLURM wrapper defaults to
`training_data/`). Checkpoints go to `PEPSEQ_ONLY_WEIGHTS_DIR`, default
`pepseq_only_model_weights/`.

## Where the rank-normalisation happens

Once, at the end. The members' **raw** scores are averaged per aa set, and each
average is rank-normalised a single time against the table being evaluated:

```
min_value_GNN = [ rank(mean_m a_m) * rank(mean_m b_m) ]^(1/2)
```

`a_m` is member `m`'s peptide-aware GeoMean, `b_m` its peptide-agnostic one.
Averaging the raw scores lets the members' actual spreads carry through;
ranking each member first would instead put every member on the same 0-1 scale
and give a member with a compressed range an equal vote. This is the only
estimator the pipeline implements -- there is no flag to change it.

The ensemble parquets hold raw scores for exactly this reason: the ranking
depends on which table is being evaluated (`evaluate_on_test_set.py` restricts
DRB1_1503 to two epitopes before it ranks), so `ensemble_scoring.py` only
scores, and `ensemble_scoring.combine()` does the averaging and the one
ranking. Both consumers call that one function.

This is the only estimator in the pipeline. There is no flag to average the
members any other way, to rank them before averaging, or to average AUCs
instead of scores -- `--combine`, `--ensemble-level`, `--rank-at`, `--gnn-level`
and `--s12-level` have all been removed, and a command line still carrying one
is rejected rather than quietly ignored.

Table S12's MHCIIFold-GNN column uses the same rule: the seeds of a panel are
ensembled by the same mean-then-rank formula, which is what the NetMHCIIpan
column beside it has always done (it averages its models' raw scores and ranks
once). S11 is per-variant -- one model pair, nothing to average.

## Layout

```
mhciifold_gnn/
├── test_mhciifold_gnn.py                scores peptides with a released model
├── evaluate_on_test_set.py              evaluation on the held-out test alleles
│
├── run_test_set_end_to_end.py           the whole pipeline in one run       ─┐
├── ensemble_scoring.py                  scores several model pairs to average │ driver
├── manuscript_tables.py                 shared table printer (S8-S12)       ─┘
│
├── bootstrap_wilcoxon_from_csv.py       protein-level bootstrap (S8) + permutation (S9)
├── protein_assignment.py                epitope -> source protein (shared helper)
├── iptm_vs_labels.py                    AlphaFold3 ipTM vs binding label
├── orientation_threshold_analysis.py    effect of peptide orientation (S10)
├── ablation_summary.py                  what each component adds (S11)
├── ablation_scoring.py                  scores an ablation variant's weights
├── learning_curve_summary.py            performance vs training size (S12)
├── nmp_scoring.py                       rebuilt NetMHCIIpan from weights
├── score_unit.py                        one cached scoring task (stage 2)
├── lc_defs.py                           panels, seeds and folder names
│
├── train_pepseq_only.py                 trains the PepSeq-only arm          ─┐
├── train_pepseq_only.sh                 one training run on SLURM            │ PepSeq
├── submit_all_pepseq_only.sh            all seeds x both aa sets            ─┘
│
├── graph_creation_from_AF3_outputs.py   AlphaFold3 output -> graph pickle   ─┐ reference
├── train_mhciifold_gnn.py               training                            ─┘
├── graph_config.json                    settings for graph creation
│
├── input_data/                          model weights and all input data
└── output_data/                         per-allele score tables; all outputs
```

Every data file is documented column by column in
[`input_data/README.md`](input_data/README.md) and
[`output_data/README.md`](output_data/README.md). Per-script input lists are in
[`input_data/required_input_files.txt`](input_data/required_input_files.txt).

## The scripts

### `test_mhciifold_gnn.py`
```
python test_mhciifold_gnn.py <aa_set> [batch_size]
```
`<aa_set>` is `all_aa` or `only_HLA_aa` and selects the released model; a
mismatch is rejected rather than scored. Batch size affects memory only.

### `evaluate_on_test_set.py`
```
python evaluate_on_test_set.py [--ensemble] [--strict]
```
Combines the two models on the held-out test alleles and ranks each true epitope
against the decoys of its own group. Prints the summary table and writes the
results pickle. `bootstrap_wilcoxon_from_csv.py`, `ablation_summary.py` and
`learning_curve_summary.py` use the same comparison set, so all numbers are on
one scale.

### `ensemble_scoring.py`
```
python ensemble_scoring.py --panel 34      # score the test set with every member
python ensemble_scoring.py --self-check    # verify the two feature builders agree
```
A member is a *pair* of checkpoints (peptide-aware + peptide-agnostic); a run
shipping only one side is reported and dropped. Default members:

| Member | Weights |
|---|---|
| `released` | `input_data/peptide_{aware,agnostic}_model_train_weights.pth` |
| `n34_seed10`…`n34_seed40` | `input_data/learning_curve/gnn_results/<run>/*.pth` |

Seed 50 of panel 34 is in `lc_defs.FAILED_RUNS` and excluded; `--keep-failed`
overrides for diagnosis. The members' raw scores are averaged on the allele's
table and rank-normalised once, so ranking, group sizes and the metric are
unchanged. Parquets hold raw scores because that one rank-normalisation must
happen on the table being evaluated.

Run it with the rest of the pipeline:
```bash
sbatch run_test_set_end_to_end.sh --ensemble
```
or by hand after `test_mhciifold_gnn.py` has run for both aa sets:
```bash
python ensemble_scoring.py --panel 34
python evaluate_on_test_set.py --ensemble
python bootstrap_wilcoxon_from_csv.py --ensemble
python orientation_threshold_analysis.py --results \
    output_data/test_14_pepseq_hlas_fixed/test_results_nhlas32_seed3_ens.pkl
```

The ensemble run writes its own pickle (`..._ens.pkl`), so it sits beside the
single-model one. It applies to the headline table, S8, S9, S10 and S12's GNN
column. S11 stays per-variant by design.

> `--ensemble-panel` must name the panel the packaged pair came from. The
> `nhlas32` in the pickle filename is a legacy label, not a record of the
> training panel.

### `bootstrap_wilcoxon_from_csv.py`
```
python bootstrap_wilcoxon_from_csv.py [--ensemble] [--score-dir DIR]
```
Tables S8 and S9: protein-level bootstrap CIs, and a paired Wilcoxon test
alongside a protein-level sign-flip permutation test (100,000 permutations,
two-sided floor `2/(1+1e5)` = 2.00e-5). Also prints the per-model SD of the
per-epitope AUC. Reads `NetMHCIIpan_eval.fasta`, the `<HLA>_test_final.csv`
files and the score parquets; it rebuilds the ratios from the CSVs rather than
reading the results pickle. `--score-dir` defaults to `--csv-dir`.

### `protein_assignment.py`
Shared helper, not run directly. Assigns each epitope to one source protein by
matching its decoy group against the FASTA candidates.

### `iptm_vs_labels.py`
Compares AlphaFold3 ipTM by label and by allele, and against FCM. Reads the ipTM
pickles, the pLDDT pickles (optional) and the three peptide tables.

### `orientation_threshold_analysis.py`
```
python orientation_threshold_analysis.py [--results PATH]
```
Table S10. Keeps only epitopes whose unexpected-orientation fraction is at or
below each threshold and re-scores. Reads
`epitope_unexpected_orientation.csv` and the results pickle.

### `ablation_summary.py`
```
python ablation_summary.py [--scores-dir DIR]
```
Table S11. Scores every ablation variant exactly as the released model is scored,
for DRB1, non-DRB1 and all alleles. Reads two checkpoints per variant from
`input_data/ablation/<version>/` (`..._epoch70_...pth` peptide-aware,
`epoch300` peptide-agnostic), plus the graph pickles,
`known_epitopes_per_allele.csv` and the `<HLA>_test_final.csv` files.
`ablation_scoring.py` holds the per-variant feature configuration.
`--scores-dir` reads a `score_unit.py` cache instead of loading the models.

### `learning_curve_summary.py`
```
python learning_curve_summary.py [--gnn-seeds-per-panel N]
```
Table S12. Scores both sweeps from the checkpoints under
`input_data/learning_curve/`: one `*.pth` per GNN run folder under
`gnn_results/`, one `*.pt` per rebuilt-NetMHCIIpan folder under
`netmhciipan_rebuilt/`. The epoch in each filename is the one its own sweep
selected. Also reads `input_data/pseudosequence.2023.dat`,
`output_data/<HLA>_test_final.csv` and `input_data/known_epitopes_per_allele.csv`.
A panel's surviving seeds are ensembled by the same mean-then-rank formula as
the headline run, which is what the NetMHCIIpan column already did.
`--gnn-seeds-per-panel` forces an equal seed count at every panel; off by
default.
`nmp_scoring.py` rebuilds NetMHCIIpan from weights; `lc_defs.py` holds the panels,
seeds, failed runs and folder names and is shared with `score_unit.py`.

## Reference code

`graph_creation_from_AF3_outputs.py` and `train_mhciifold_gnn.py` produced the
released models and are included so the method can be read. They need the
AlphaFold3 predictions and the training binding data, which are not part of this
release, so they cannot be re-run here. `graph_config.json` holds the distance
threshold and output paths the first one uses; nothing else reads it.
