# DA-STE: a domain-adaptive spatio-temporal ensemble for ENSO forecasting

Training, evaluation and partitioning code for

> Aziz, N. N. and Pandi, T. A Domain-Adaptive Spatio-Temporal Ensemble
> for ENSO: Seasonal-Lead Skill Against Persistence Under Leakage-Free
> Evaluation. *Frontiers in Marine Science*, Ocean Observation.
> Manuscript 1974292.

School of Computer Science Engineering and Information Systems
(SCORE), Vellore Institute of Technology, Vellore, India.

Repository: https://github.com/NILAVUNIZA/daste_enso

Archived at Zenodo: **[DOI 10.5281/zenodo.25161226](https://doi.org/10.5281/zenodo.25161226)**
Trained weights and out-of-fold predictions: **[DOI 10.5281/zenodo.25162142](https://doi.org/10.5281/zenodo.25162142)**

---

## What the model does

DA-STE forecasts the Niño 3.4 index in three stages.

**Stage I** trains 30 members on 2,947 CMIP5 sequences: ten multi-scale
ConvLSTM with attention, ten DA-GSTNN, ten 3D-CNN.

**Stage II** adapts the DA-GSTNN branch alone to GODAS through a
gradient reversal layer at α = 0.05. The target domain is the 353
training months, never the 89 test months.

**Stage III** stacks the 30 member forecasts with RidgeCV over
α ∈ {10⁻³, 10⁻², 10⁻¹, 1, 10} and a bagging regressor of ten gradient
boosting regressors, 200 trees, learning rate 0.05, depth 4,
subsample 0.8.

Evaluation is blocked cross-validation with an embargo of W + h
sequences, K = 5, confirmed at K = 8, against persistence.

---

## Layout

```
01_partitioning/   data preparation and the evaluation partitions
02_training/       the three stages
03_evaluation/     every number in the paper
04_figures/        the figures, and the published PNGs in Published/
```

### 01_partitioning

| File | What it does |
|---|---|
| `1.preprocess_godas_cmip5.py` | reads the three netCDF files, builds the windowed arrays |
| `2.build_blocked_folds.py` | the scattered and blocked partitions, side by side |
| `3.build_partition_listing.py` | writes the month listing below |
| `4.Supplementary_S1_partition_months.csv` | 442 rows: input window, target month, split, fold at K=5 and K=8, embargo flag |

That CSV is **Supplementary Table S4** of the paper, despite the `S1`
in its filename, which is a leftover from an earlier draft. It is the
only data file here; everything else is third-party (see **Data**).

### 02_training

| File | Stage |
|---|---|
| `models_convlstm.py`, `train_stage1_convlstm.py` | I, ConvLSTM branch |
| `models_grl.py`, `models_mmd.py` | II, gradient reversal and the MMD loss |
| `models_dagstnn_v1.py`, `models_dagstnn.py` | the DA-GSTNN architecture |
| `helpers_mmd.py`, `config_dagstnn.py`, `dataloaders.py` | II, support |
| `train_stage2_adaptation.py` | II, `train_dagstnn` and `DAGSTNNEnsemble` |
| `models_cnn3d.py`, `train_cnn3d.py`, `models_ensemble_cnn3d.py`, `train_stage1_cnn3d.py` | I, 3D-CNN branch |
| `train_stage3.py` | III, the stacked meta-learner |

### 03_evaluation

| File | Produces |
|---|---|
| `1.blocked_cv_embargo.py` | the primary leakage-free protocol |
| `2.persistence_baselines.py` | persistence at every lead |
| `3.split_b_bootstrap.py` | intervals on both partitions |
| `4.bootstrap_margins.py` | paired intervals against the baselines |
| `5.multilead_strict.py` | skill against persistence across lead time |
| `6.leakfree_extras.py` | the phase and seasonal breakdowns |
| `7.stage2_ablation_members.py` | the four ablation arms |
| `8.stage3_ablation.py` | those arms through the leakage-free protocol |
| `9.verify_all_tables.py` | **regenerates every table, no GPU needed** |
| `10.check_cmip5_axis.py`, `11.check_cmip5_label.py` | the CMIP5 axis check described below |
| `12.save_graph_arrays_once.py` | rebuilds the graph-node arrays |

---

## Reproducing the results without a GPU

Nothing in the paper's Results section needs retraining. Download the
small arrays from the weights record, then:

```bash
pip install -r requirements.txt
export DASTE_DATA=/path/to/downloaded/arrays
python 03_evaluation/9.verify_all_tables.py
```

This regenerates Tables 3 to 10 from the stored out-of-fold
predictions in seconds. Only the figures and a full retrain need a GPU.

---

## Data

The three source files are third-party and are not redistributed here.

| Dataset | Source |
|---|---|
| CMIP5, 21 models | preprocessed archive released with Ham, Kim and Luo (2019), https://doi.org/10.1038/s41586-019-1559-7 |
| GODAS | NOAA/NCEP Global Ocean Data Assimilation System |
| SODA v2.2.4 | Simple Ocean Data Assimilation |

The 21 CMIP5 models are listed in Supplementary Table S5 of the paper,
reproduced from Extended Data Table 1 of Ham et al. (2019).

---

## Three things a reader should know before reading the code

These are stated in the paper. They are repeated here because the code
shows them directly and a reader should not have to discover them
unaided.

### The CMIP5 time axis is one model-year per step, not one month

The CMIP5 input file holds 2,961 records of 36 maps each. Those 36 are
the three input months of each of twelve target months, which the
companion label file confirms by holding 35,532 = 2,961 × 12 rows with
23 forecast leads each. The record axis advances one model-year at a
time through 21 models in sequence.

`preprocess_godas_cmip5.py` averages all 36 maps to a single field,
which is effectively an annual mean, and then slides a 12-record
window along that axis. A Stage I training sequence is therefore
twelve consecutive model-years rather than twelve months, and 280 of
the 2,947 sequences cross a boundary between two models, 220 within
the input window and 60 through the target alone.

Section 2.1 and the Discussion of the paper set this out. **Nothing in
the paper's Results is computed on CMIP5.** Every reported figure comes
from GODAS, whose axis is genuinely monthly, 456 fields yielding 442
sequences.

### The MMD term did not contribute to the loss

The specified Stage II objective is
`L_task + 0.05·L_CE + 0.005·MMD²`. The objective that was minimised is
`L_task + 0.05·L_CE`.

The operative routine is `per_node_mmd_loss`, defined inside
`train_dagstnn` in `train_stage2_adaptation.py`. It guards on
`if 'compute_mmd' in globals()` and otherwise falls through to
`mmd = 0.0`, and `compute_mmd` is defined nowhere in the pipeline.
Independently of that, both feature tensors reach it already
detached, so a non-zero value would carry no gradient either. The MMD
term is inert for two separate reasons.

Section 2.3 of the paper states this. The code is deposited as it ran.
`helpers_mmd.py` contains a second, unused MMD stub,
`compute_per_node_mmd`, which is called from nowhere.

### `num_blocks` in the config is a dead value

`config_dagstnn.py` contains `'num_blocks': 10`. That entry is never
read. `DAGSTNNEnsemble.__init__` constructs each member without
passing `num_blocks`, so the `DAGSTNN` class default of 4 applies, and
the paper's "four dilated blocks" describes the models that were
trained. The line is left exactly as it ran, with a comment.

---

## Provenance of the code

The scripts here were extracted from the project's Colab notebooks.
Where a later notebook replaced an earlier cell, the later version is
what appears here:

- `dataloaders.py` is the corrected Stage II loader, restricted to the
  353 training months. The original used all 442 and is superseded.
- `train_stage2_adaptation.py` carries the definitions only, with no
  training call.
- `train_stage3.py` is the corrected meta-ensemble, fitted on 353 and
  evaluated once on 89.

### Stage III was refitted, and the scripts carry the refitted values

Stage III was refitted under scikit-learn 1.6.1 after the first
deposit. The refitted DA-STE correlations are the ones in Tables 5 and
6 of the paper; the largest difference from the earlier set is 0.005174
at h = 18. `6.leakfree_extras.py` and `8.stage3_ablation.py` gate on
the refitted values with a tolerance of 0.02, wide enough to absorb the
same drift on another scikit-learn release, and `4.Make_Figure9.py`
plots them. A reader who finds a third-decimal difference against the
paper is seeing this drift, not an error.

---

## Citation

```bibtex
@article{Aziz2026DASTE,
  author  = {Aziz, Nilavu Niza and Pandi, Thanapal},
  title   = {A Domain-Adaptive Spatio-Temporal Ensemble for {ENSO}:
             Seasonal-Lead Skill Against Persistence Under
             Leakage-Free Evaluation},
  journal = {Frontiers in Marine Science},
  year    = {2026}
}
```

Code: MIT (see `LICENSE`). Weights and derived data on Zenodo:
CC-BY-4.0.

Correspondence: Thanapal Pandi, VIT Vellore.
