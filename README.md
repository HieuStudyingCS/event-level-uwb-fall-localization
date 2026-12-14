# Event-Level Fall Localization in Multi-Radar UWB Streams with Boundary-Aware Decoding and Recurrent–Convolutional Fusion

Code for our paper in the [ABC 2027 Challenge, UWB fall track](https://sites.google.com/view/abc2027-uwbfalltrack-challenge) (9th International Conference on Activity and Behavior Computing).

Authors (equal contribution): Vu-Nghi Truong, Anh-Khoa Le Nguyen, Minh-Khoi Le Nguyen, Trong-Hieu Le.

This repository contains the code, the trained members and the result files of the submitted system (ResNet–LSTM + CNN–TCN-16s late fusion with the peak-anchored decoder). The challenge data (`abc2027_uwb_train_v1`, CC BY-NC 4.0) are not included; they are distributed by the organizers.

## Contents

```
.
├── README.md
├── MANIFEST.sha256                  SHA-256 checksum of every file
├── code/
│   └── abc2027_v9_colab.ipynb       preprocessing, models, cross-validation, CNN–TCN-16s training,
│                                    fusion search, nested cross-validation and prediction
├── revision_analysis/               scripts and results of the additional analyses reported in the paper
└── outputs/
    ├── resnet_lstm_v4_cv6/          ResNet–LSTM branch       (12 members, weight 0.5)
    ├── cnn_tcn_v6_cv6/              CNN–TCN-8s candidate     (12 members, weight 0)
    ├── cnn_tcn_v9_cv6/              CNN–TCN-16s branch       (12 members, weight 0.5)
    └── ensemble_v9/                 fusion selection, nested CV and validation results
                                     (member_probs/: validation probabilities of every member)
```

Each branch folder holds one sub-folder per held-out fold (`f1_a4`, `f2_a5`, `f3_a6`, `f5_a9`, `f6_a10`, `f7_a12`; fall subject k and ADL subject m) and per seed (`seed_2027`, `seed_2028`):

| File | Content |
|---|---|
| `member.pt` | averaged weights of the member, its configuration (`cfg`), the training-fold normalisation statistics (`mean`, `scale`), the held-out groups and the checkpoint-selection record |
| `oof_tracks.npz` | frame-wise action/start/end probabilities of the member on its held-out fold (used for the out-of-fold selection) |

Branch-level files: `plan_*.json` (folds, seeds and full training configuration), `decoder_locked_*.json`, `summary_*.json`, `oof_per_fold_*.csv` and `training_curves_*.png`.

Parameter counts read from the checkpoints: ResNet–LSTM 431,139; CNN–TCN-16s 264,331; CNN–TCN-8s 171,595.

## Submitted configuration

| Item | Value |
|---|---|
| Fusion weights (ResNet–LSTM, CNN–TCN-8s, CNN–TCN-16s) | (0.5, 0, 0.5), applied to the action, start and end outputs |
| Decoder | peak-anchored; `low` = 0.10; minimum 0.5 s, maximum 8 s, merge gap 0.5 s |
| Detection threshold `high` | 0.70 selected on OOF; rate-matched on each evaluated split (0.66 on public validation, target 45.31 events/h) |
| Selection rule | plateau-all, chosen by nested cross-validation over the six folds |

The same values are stored in `outputs/ensemble_v9/ensemble_v9_locked.json` and `summary_v9.json`.

## Where the numbers of the paper come from

| Paper | File |
|---|---|
| Nested OOF F1-mean 0.841 (154/16/32), selection rules (Table 4) | `outputs/ensemble_v9/nested_cv_rules_v9.csv`, `nested_cv_picks_v9.csv`, `ensemble_v9_locked.json` |
| Branches, fusions, decoder search and rules (Table 4) | `outputs/ensemble_v9/count_table_v9.npz` (TP/FP/FN per fold, configuration and θ); recomputed by `revision_analysis/06_fusion_and_rule_ablation.py` → `results/fusion.json` |
| In-sample OOF 0.880 (163/11/23) | `outputs/ensemble_v9/oof_grid_v9.csv` (rows `peak`, weights 0.5/0/0.5, `low` = 0.1); `revision_analysis/01_reproduce_headline.py` |
| Public validation 0.906 (60/1/7, 0.49 FA/h) and 0.898 at `high` = 0.70 | `outputs/ensemble_v9/summary_v9.json`, `val_report_v9.csv`, `ensemble_v9_val_submission.csv`, `ensemble_v9_val_locked_high.csv` |
| Pooled and per-subject estimates with bootstrap intervals (Table 2) | `revision_analysis/05_per_subject_estimates.py` → `results/persubject.json` |
| Decoder ablation on identical predictions (Table 3) | `revision_analysis/02_decoder_ablation_fixed_fusion.py` → `results/decoder_ablation.json`; `03_decoder_ablation_full_search.py` → `results/decoder_ablation_full.json`; paired gains: `04_paired_bootstrap_decoders.py` → `results/paired.json` |
| Single-seed nested estimates, single fold models, validation details | `07_single_seed_nested.py` → `results/seeds.json`; `08_single_branches_validation.py`; `09_fold_models_validation.py`; `10_validation_details.py` → `results/validation_details.json` |
| Validation probabilities | fused: `outputs/ensemble_v9/probabilities_val_00.npz` … `_04.npz`; per member (fold × seed, ResNet–LSTM and CNN–TCN-16s): `outputs/ensemble_v9/member_probs/val_{resnet,long}_<fold>_<seed>.npz` |

All scores use the official evaluator of the challenge package with flagged falls as ignore zones.

## Additional analyses (`revision_analysis/`)

These scripts recompute the per-subject estimates, the decoder and fusion ablations, the paired bootstrap gains and the validation details reported in the paper from the saved out-of-fold tracks (`oof_tracks.npz`) and the saved validation probabilities; they do not train or run any network and need only `numpy`, `pandas` and `scipy` (no GPU).

```
export ABC_ROOT=/path/to/abc2027_uwb_train_v1     # official package: streams_events.csv, streams_composition.csv, src/abc2027/evaluate.py
cd revision_analysis
python 01_reproduce_headline.py                   # checks the count table, in-sample 0.880 and validation 0.906
python 02_decoder_ablation_fixed_fusion.py        # then 03 ... 10 in numerical order (04 and 09 read the output of 02, 08 that of 06)
```

`common.py` rebuilds the held-out views exactly as the notebook does (`exclusive_ranges` over `streams_composition.csv`), `base_lite.py` holds the torch-free helpers copied from the notebook, `decoders.py` implements the threshold and boundary-regression baselines, and `units.py` the segment-level (paired) bootstrap. The JSON files in `results/` are the outputs reported in the paper.

## How to run

Requirements: Python 3.10+, `numpy`, `pandas`, `h5py`, `scipy`, `torch`, `matplotlib`; a GPU is recommended (the notebook was run on Google Colab).

1. Extract the official package `abc2027_uwb_train_v1` to `/content/abc2027_uwb_train_v1`, or set the environment variable `ABC_ROOT` to its location.
2. Copy the folder `outputs/` of this repository into that package, so that the branch folders are at `<ABC_ROOT>/outputs/resnet_lstm_v4_cv6`, `<ABC_ROOT>/outputs/cnn_tcn_v6_cv6` and `<ABC_ROOT>/outputs/cnn_tcn_v9_cv6`.
3. Open `code/abc2027_v9_colab.ipynb` and run the cells in order.
   - Sections 1–5 only define functions and models.
   - Section 6 trains CNN–TCN-16s. A member whose `member.pt` and `oof_tracks.npz` already exist is skipped, so with the files of this repository no training is repeated.
   - Section 9 runs the fusion search over 1,290 configurations, the nested cross-validation, rate matching and prediction. It predicts every split found under `<ABC_ROOT>/streams/` except `train`; when the test streams are placed in `<ABC_ROOT>/streams/test/`, it writes `outputs/ensemble_v9/ensemble_v9_test_submission.csv` with the rate-matched threshold.

The ResNet–LSTM and CNN–TCN-8s members were trained beforehand with the same six folds and two seeds; their architectures are defined in the notebook (Section 3 for the ResNet–LSTM, the `CNNTCNV5` class of Section 2 for the CNN–TCN-8s) and their training configurations are recorded in `plan_cv.json` / `plan_v6.json` and in the `cfg` field of every `member.pt`. Comments in the notebook and some labels in the result files are written in Vietnamese.
