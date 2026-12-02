# MHCIIFold-GNN

Code and released weights for MHCIIFold-GNN, a graph neural network that scores
peptide–MHC class II binding from AlphaFold3-predicted structures. The method is
described in the paper; this file only covers what the code does and how to run it.

## Data Availability
All the data to run this can be found in this doi and will need to be downloaded and untared to run the code: [Zenodo](https://doi.org/10.5281/zenodo.24698571)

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
sbatch submit_pipeline.sh <run_name> [--ensemble] [--s12-level score]
```

| Stage | Script | What it does |
|---|---|---|
| 1 | `run_test_set_end_to_end.sh --skip-s11-s12` | scoring, evaluation, S8/S9/S10; one GPU |
| 2 | `submit_s11_s12.sh` → `score_units_array.sh` | one array task per ablation variant / learning-curve run; `score_unit.py` caches each |
| 3 | `collect_s11_s12.sh` | builds S11 and S12 from that cache; no GPU |
| 4 | `merge_logs.sh` | joins stage 1 and stage 3 logs |

`run_analysis.sh` runs a single analysis script in the same sandbox layout.
`submit_all_analyses.sh` is superseded by `submit_pipeline.sh`.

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
python evaluate_on_test_set.py [--ensemble] [--ensemble-level score|metric] [--strict]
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
overrides for diagnosis. Each member is reduced to its own score on the allele's
table and the members are averaged, so ranking, group sizes and the metric are
unchanged. Parquets hold raw scores because rank-normalisation must happen on the
table being evaluated.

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

Flags: `--combine arith|geo` (default `arith`); `--ensemble-level score` (default,
average scores then rank) or `metric` (one AUC per member, then average).
Each mode writes its own pickle (`..._ens.pkl`, `..._ensmetric.pkl`), so all three
can sit side by side. The ensemble applies to the headline table, S8, S9 and S10.
S11 and S12 stay per-variant and per-seed by design.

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
python learning_curve_summary.py [--gnn-level metric|score]
```
Table S12. Scores both sweeps from the checkpoints under
`input_data/learning_curve/`: one `*.pth` per GNN run folder under
`gnn_results/`, one `*.pt` per rebuilt-NetMHCIIpan folder under
`netmhciipan_rebuilt/`. The epoch in each filename is the one its own sweep
selected. Also reads `input_data/pseudosequence.2023.dat`,
`output_data/<HLA>_test_final.csv` and `input_data/known_epitopes_per_allele.csv`.
`--gnn-level metric` (default) is one AUC per seed, averaged; `score` averages the
seeds' scores before ranking, matching the NetMHCIIpan column. `--gnn-val-dir`,
`--gnn-results` and `--nmp-root` are retained but unused.
`nmp_scoring.py` rebuilds NetMHCIIpan from weights; `lc_defs.py` holds the panels,
seeds, failed runs and folder names and is shared with `score_unit.py`.

