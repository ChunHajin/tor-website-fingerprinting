# tor-website-fingerprinting
2026-2 Machine Learning Team BEYOND - Tor Website Fingerprinting

## File Overview

```
tor-website-fingerprinting/
├── README.md
├── .gitignore
├── requirements.txt
├── data_load.py
├── data/
│   └── README.md
├── features/
│   ├── make_dataframes.ipynb
│   ├── data_feature_analysis.ipynb
│   └── feature_extraction.ipynb
├── models/
│   ├── svm/
│   │   ├── closed.ipynb
│   │   └── open.ipynb
│   ├── random_forest/
│   │   ├── closed.ipynb
│   │   └── open.ipynb
│   └── knn/
│       ├── closed.ipynb
│       └── open.ipynb
└── extra_credit/
          ├── data_analysis.ipynb
          ├── feature_extraction.ipynb
          ├── svm.ipynb
          ├── random_forest.ipynb
          ├── knn.ipynb
          └── cnn.ipynb
```

### Common Settings

- **Direction**: incoming = −1, outgoing = +1
- **Labels**: site index for monitored, −1 for unmonitored
- **Data split** (seed 42)
  - Test set: 2 of 10 subpages per site + 20% of unmonitored (Used only for the final evaluation)
  - Training set: subpage-level Group 4-fold (each subpage appears in only one fold). Used for feature analysis and all extra credit models; main model notebooks generate their own Group 5-fold CV on the training set
- **Analysis rule**: all analysis and feature selection use the training folds only
- **Environment**: scikit-learn 1.7.2. From 1.8, `StratifiedGroupKFold` assigns different folds, so the main Group 5-fold CV results (all three models) would not reproduce.

### Data Setup

Data files are not included in this repository.

1. Create the environment and register it as a Jupyter kernel

```bash
conda create -n wf python=3.12 -y
conda activate wf
pip install -r requirements.txt
python -m ipykernel install --user --name wf --display-name "Python (wf)"
```

   Select the `Python (wf)` kernel when running the notebooks. NumPy 2 is required: the data `.pkl` files cannot be read with NumPy 1.x. For `extra_credit/cnn.ipynb`, also install `torch`.

2. Download the data and copy it into `data/` as is

   **Google Drive: [link](https://drive.google.com/drive/folders/1blfhsgBjxAxII0WTYesGSuQGmakLfGDa?usp=sharing)**

   - Original course files: `mon_standard.pkl`, `unmon_standard10.pkl`
   - DataFrames: `open_df.pkl`, `closed_df.pkl`
   - Extra credit: `extra_credit/open_split_df.pkl`

   `features/make_dataframes.ipynb` rebuilds `open_df.pkl` and `closed_df.pkl` from the original course files (optional, the Drive already has both).

3. Generate the features (Run All). Feature files are not on the Drive.
   - `features/feature_extraction.ipynb`: `data/open_df.pkl` → `data/features/`
   - `extra_credit/feature_extraction.ipynb`: `data/extra_credit/open_split_df.pkl` → `data/extra_credit/features/` (extra credit only)
4. Load the data with `data_load.py` (from a notebook inside this repository)

```python
import sys
from pathlib import Path
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data_load.py").exists())
sys.path.insert(0, str(ROOT))

from data_load import load_closed, load_open, load_raw, load_ec

X, y, groups, is_test = load_closed()          # closed-world
X, is_mon, y, groups, is_test = load_open()    # open-world (cut45 features; cut45=False for clean)
X, y = load_ec()                               # extra credit
```

See [data/README.md](data/README.md) for the file list, Colab setup, and more examples.

---

## Main: Tor Website Fingerprinting

The task is to identify which website a user visited using only the direction and timestamps of packets in Tor traffic.
- **closed-world**: classify which of the 95 monitored sites a trace belongs to. Each site has 10 subpages × 20 visits = 19,000 traces.
- **open-world**: add 10,000 unmonitored traces and classify whether a trace is monitored (binary), and if so, which site (multi).

### Data Analysis Summary

- Trace length differs across sites, but it also varies a lot across subpages within the same site <br>→ split by subpage, and use ratio, order, and pattern features in addition to counts
- Cumulative direction curves and direction patterns show that sites differ in their early request–response shape, where outgoing packets cluster, and burst shape <br>→ designed `cumdir`, `prepos`, `conc`, `bhist`, etc.

### Features

**References**
- **CUMUL**: A. Panchenko, F. Lanze, A. Zinnen, M. Henze, J. Pennekamp, K. Wehrle, and T. Engel. "Website Fingerprinting at Internet Scale." *NDSS*, 2016.
- **k-FP**: J. Hayes and G. Danezis. "k-fingerprinting: A Robust Scalable Website Fingerprinting Technique." *USENIX Security Symposium*, 2016.
- **Wang et al. (k-NN)**: T. Wang, X. Cai, R. Nithyanand, R. Johnson, and I. Goldberg. "Effective Attacks and Provable Defenses for Website Fingerprinting." *USENIX Security Symposium*, 2014.
- **Yan et al.**: J. Yan and J. Kaur. "Feature Selection for Website Fingerprinting." *Proceedings on Privacy Enhancing Technologies (PoPETs)*, 2018.
- **Deep Fingerprinting (DF)**: P. Sirinam, M. Imani, M. Juarez, and M. Wright. "Deep Fingerprinting: Undermining Website Fingerprinting Defenses with Deep Learning." *ACM CCS*, 2018.

From these, the features below were removed, leaving **222 features** (`features_clean`):
  - Absolute order features that duplicate trace length (correlation r ≥ 0.99)
  - Cells inside the connection setup segment
  - Vector feature cells with closed-world MI below 0.2

**Usage** (`feature_extraction.ipynb`)
```python
open_df = load_raw("open")                                     # timestamps, directions, labels
FEAT_FINAL = feat_path("feature_columns_clean.txt").read_text().split()

x    = extract_final(t, d)               # one trace → 222 features (dict)
feat = build_table(open_df, cut=0)       # all traces → DataFrame (labels + 222)
cut  = build_table(open_df, cut=45)      # same 222 features on traces with the first 45 packets removed
```
- `extract_raw`: computes all 965 features
- `extract_final`: rebases `cumdir`, then selects the 222 features
- `cut=45`: computes features starting from packet 46
- Output files:
  - `features_clean.pkl` / `.csv`
  - `closed_df_features_clean.pkl`
  - `features_cut45.pkl` / `.csv`
  - `feature_list.txt`
  - `split_seed42.csv` (`trace_id`, `labels`, `subpage`, `is_test`, `fold`)

**Final features (222)** (packets 1–14: connection setup segment)

| Feature | # | Cells used | Definition |
|---|---|---|---|
| `outgoing_count`, `incoming_count` | 2 | – | Number of packets in each direction (whole trace) |
| `outgoing_ratio` | 1 | – | Outgoing count ÷ total packets |
| `order_out_mean_rel`, `order_out_std_rel` | 2 | – | Mean / std of outgoing packet positions ÷ trace length |
| `cumdir_k` | 85 | 16–100 | Sum of directions from packet 15 to packet k (first 100 packets; padded with the last value if shorter) |
| `iat_k` | 5 | 16–20 | Time gap between packet k and packet k+1 (NaN if missing) |
| `outgoing_time_k` | 11 | 1–10, 20 | Outgoing count in the k-th of 20 equal time intervals |
| `conc_std` | 1 | – | Std of outgoing counts per 20-packet chunk |
| `conc_k` | 15 | 1–13, 16, 18 | Outgoing count in packets (20k+1)–(20k+20) (0 if shorter) |
| `altconc_k` | 20 | 0–19 | Chunk list split into 20 parts; outgoing sum of each part |
| `prepos_in_k` | 15 | 11–22, 54, 104–105 | Outgoing packets between the previous incoming packet and the (k+1)-th incoming packet (0 if missing) |
| `prepos_out_k` | 23 | 5–20, 26, 28–31, 37–38 | Incoming packets between the previous outgoing packet and the (k+1)-th outgoing packet (0 if missing) |
| `bhist_in_k` | 32 | 0–18, 22–26, 29–32, 35, 38, 49, 60 | Number of incoming bursts of length k+1 (`_060` = length ≥ 61) |
| `bhist_out_k` | 7 | 0–6 | Number of outgoing bursts of length 1–7 |
| `bdur_out_mean`, `_max`, `_std` | 3 | – | Mean / max / std of outgoing burst durations |

Cells with little information were removed after the MI analysis; only the "cells used" are kept.

### Feature Analysis Summary

- Removed redundant features with correlation \|r\| ≥ 0.95, vector cells with closed MI < 0.2, and connection setup cells: 965 → 222 features
- Final performance (RF, 4-fold)

  | Task | Performance |
  |---|---|
  | closed | acc 0.742 ± 0.021 |
  | open-binary | acc 0.987, FPR 0.015 (`noearly`: 0.953, FPR 0.076) |
  | open-multi | TPR 0.726, FPR 0.0009 |

**Decision**: use `features_clean` (222) as the default dataset. For open-binary only, also compare with `features_clean_noearly` (188).

### Model

#### k-NN

Notebooks: `models/knn/closed.ipynb` (closed-world), `models/knn/open.ipynb` (open-world binary + multi)

**Required files**
- Raw: `data/mon_standard.pkl` (Direction and burst features of monitored traces), `data/open_df.pkl`
- Generated by `features/feature_extraction.ipynb`: `data/features/closed_df_features_clean.csv`, `features_clean.csv`, `features_cut45.csv`, `split_seed42.csv`

**Final models**

| Scenario | Version | Model |
|---|---|---|
| closed | KNN-v19 | 4 feature groups, each standardized on the training data: ANOVA top 75 (from 159 `features_clean` columns, excluding `cumdir_38`–`cumdir_100`), binary PREPOS 38, Direction 25 (packets 16–40), SiteMap 95 (per-site log-likelihood of the first 15 bursts after packet 15; training traces use statistics without their own subpage). Distance = sum of group-wise Manhattan distances × α (1.5, 1.5, 1.0, 1.0). K=3, distance-weighted vote |
| open-binary | OW-B-09 | `features_cut45` 222 (`bhist_out_*` → shares, median imputation) + directions of packets 46–267 (zero-padded) × α=0.25, standardized on the training data. K=21, Manhattan, distance-weighted. Score = P(monitored) |
| open-multi | OW-M-23 | Two stages. Stage 1 = OW-B-09. Stage 2 = KNN-v19 trained on monitored training traces only, applied to **every** evaluation trace. Predicted site = argmax P(site), score = P(monitored) × max P(site) |

**Evaluation**

| Section | Split | Open-world threshold |
|---|---|---|
| 1. Random Split | All traces, `StratifiedShuffleSplit` (seed 42), test 3,800 (closed) / 5,800 (open). The same subpage appears in both train and test, so this is for comparison only | 5-fold `StratifiedKFold` OOF on the random training set |
| 2. Group 5-Fold CV | Training set only, `StratifiedGroupKFold(5, shuffle=True, random_state=42)`. Groups: closed = subpage; open = `M:site:subpage` / `U:trace_id`, stratified by the binary label | OOF itself |
| 3. Final Holdout Test | `split_seed42.csv` (`is_test`), trained on the full training set and evaluated once | Group 5-Fold OOF |

**Metrics** (positive = monitored)
- AP: average precision of the PR curve ordered by score (tied scores = one point). Open-multi: a trace counts as TP only if the site is also correct; the recall denominator is all monitored traces
- P≥0.9 recall: the score threshold that keeps precision ≥ 0.9 with the highest recall is chosen on the **training OOF predictions** and applied unchanged to the evaluation data (not the PR-curve definition used in the RF notebooks)
- CV: mean ± std (ddof=0) over the 5 folds

**Results**

| Scenario | Random Split | Group 5-Fold CV | Final Holdout Test |
|---|---|---|---|
| closed | Accuracy 0.914 | Accuracy 0.770 ± 0.023 | Accuracy 0.740 |
| open-binary | AP 0.931 | AP 0.891 ± 0.003 | AP 0.900 (P≥0.9 recall 0.571) |
| open-multi | AP 0.863 | AP 0.655 ± 0.030 | AP 0.652 (P≥0.9 recall 0.416) |

Macro F1, 1:10 / 1:100 AP, and precision / FPR at the threshold are in the summary cell of each notebook.

#### SVM

Notebooks: `models/svm/closed.ipynb` (closed-world), `models/svm/open.ipynb` (open-world binary + multi)

**Required files**
- Raw: `data/closed_df.pkl` (closed), `data/open_df.pkl` (open). Directions are used for the handshake segment, burst tokens, and the post-45 gate summary. They match the original course files except for the first packet, which no SVM feature uses
- Generated by `features/feature_extraction.ipynb`: `data/features/closed_df_features_clean.pkl`, `features_clean.pkl`, `features_cut45.pkl`, `split_seed42.csv`
- Rows follow the order of `split_seed42.csv` (fold assignment depends on row order)

**Final models**

| Scenario | Version | Model |
|---|---|---|
| closed | SVM-C13 | Sum of two RBF SVM decision functions (C=10, gamma=scale). Main: `features_clean` without `bdur_*` and `cumdir_38`–`cumdir_100` + directions of packets 16–40 (handshake), standardized, ANOVA top 100 (fit on training data), + SiteMap scores (per-site, per-position log-likelihood ratio of the first 15 burst tokens after packet 15; burst length in 8 bins × direction = 16 tokens; fit on training data). Handshake: directions of packets 16–40 + SiteMap scores. Score = main + w × handshake (w = 0.1) |
| open-binary | SVM-OB06 | Two stages. Gate: post-45 summary 129 (length, incoming/outgoing counts, outgoing ratio, 100-point cumulative direction curve, directions of packets 46–70) + `features_cut45` 222 + SiteMap scores of the first 15 bursts after packet 45 (fit on monitored training traces only), median imputation + standardization, RBF SVM (C=10). Site stage: SVM-C13 trained on monitored training traces only and applied to **every** trace. Score = rank sum of gate score, binary reliability of the predicted site, and predicted-site verification rank |
| open-multi | SVM-OM09 | Same two stages. Predicted site = argmax of SVM-C13. Score = rank sum of gate score, site reliability (share of correct predictions for the predicted site), and predicted-site verification rank |

- Predicted-site verification rank: rank of the predicted site in a SiteMap built from the first 15 bursts after packet 45 (independent of the site classifier's input). 1 = the later traffic also points to the predicted site
- Reliability: per predicted site, (hits + 1) / (predictions + 2) on the training OOF predictions
- Rank sum: each signal is converted to its rank within the training OOF distribution, so the training threshold can be applied to the evaluation data unchanged

**Evaluation**

| Section | Split | Open-world score references and threshold |
|---|---|---|
| 1. Random Split | closed: 19,000 monitored traces, `train_test_split` stratified by site (seed 42), test 3,800. open: monitored and unmonitored split separately, test 3,800 + 2,000. The same subpage appears in both train and test, so this is for comparison only. Handshake weight w = 0.05 (chosen by random-split CV) | 5-fold `StratifiedKFold` (by label) OOF on the random training set |
| 2. Group 5-Fold CV | Training set only, `StratifiedGroupKFold(5, shuffle=True, random_state=42)`. closed: groups = subpage; w chosen per fold from the other folds' OOF. open: groups = subpage for monitored, one group per unmonitored trace, stratified by the binary label | OOF itself |
| 3. Final Holdout Test | `split_seed42.csv` (`is_test`), trained on the full training set and evaluated once (w = 0.1) | Group 5-Fold OOF |

**Metrics** (positive = monitored)
- AP: precision summed at every hit, ordered by score. Open-multi: a trace counts as TP only if the site is also correct; the recall denominator is all monitored traces
- P≥0.9 recall: the highest recall that keeps precision ≥ 0.9 on the evaluation data
- 1:10 / 1:100 AP: unmonitored traces are weighted so that there are 10 / 100 unmonitored per monitored trace
- Threshold precision / recall / FPR: threshold chosen on the training OOF scores (precision ≥ 0.9) and applied unchanged

**Results**

| Scenario | Random Split | Group 5-Fold CV | Final Holdout Test |
|---|---|---|---|
| closed | Accuracy 0.940 | Accuracy 0.776 ± 0.028 | Accuracy 0.760 |
| open-binary | AP 0.972 | AP 0.955 ± 0.005 | AP 0.959 (P≥0.9 recall 0.865) |
| open-multi | AP 0.894 | AP 0.681 ± 0.023 | AP 0.667 (P≥0.9 recall 0.406) |

Macro F1, 1:10 / 1:100 AP, site accuracy, and threshold precision / recall / FPR are in the summary cell of each notebook.

#### Random Forest

Notebooks: `models/random_forest/closed.ipynb` (closed-world), `models/random_forest/open.ipynb` (open-world binary + multi)

**Required files**
- Raw: `data/closed_df.pkl` (closed), `data/open_df.pkl` (open). Used to compute the burst features below
- Generated by `features/feature_extraction.ipynb`: `data/features/closed_df_features_clean.pkl`, `features_clean.pkl`, `features_cut45.pkl`, `split_seed42.csv`

**Final models**

| Scenario | Version | Model |
|---|---|---|
| closed | RF-closed-v8 | `features_clean` 222 + burst features 60 (after cell 15). 500 trees, `criterion=entropy`, `max_depth=20`, `max_features=log2` |
| open-binary | RF-open-v6 | `features_cut45` 222 (NaN → −1) + burst features 60 (after cell 45). 500 trees, `criterion=gini`, `max_depth=None`, `max_features=0.15`. Score = P(monitored) |
| open-multi | RF-open-v6 + RF-closed-v8 | Two stages. Stage 1 = RF-open-v6. Stage 2 = RF-closed-v8 trained on monitored training traces only and applied to **every** evaluation trace. Predicted site = argmax P(site), score = P(monitored) × max P(site) |

- Pipeline: a correlation filter fit on the training data only (drops a feature if it has \|r\| ≥ 0.99 with an earlier column), then the RF
- Burst features (60): signed length (outgoing +, incoming −), duration, and gap to the previous burst for each of the first 20 bursts after a given cell (empty slots: length 0, time −1)

**Evaluation**

| Section | Split | Open-world threshold |
|---|---|---|
| 1. Random Split | All traces, `train_test_split` stratified by label (seed 42), test 3,800 (closed) / 5,800 (open). The same subpage appears in both train and test, so this is for comparison only | 5-fold `StratifiedKFold` OOF on the random training set |
| 2. Group 5-Fold CV | Training set only, `StratifiedGroupKFold(5, shuffle=True, random_state=42)`. Groups: closed = subpage; open = subpage for monitored, one group per unmonitored trace | – (no threshold metrics in CV) |
| 3. Final Holdout Test | `split_seed42.csv` (`is_test`), trained on the full training set and evaluated once | Group 5-Fold OOF |

**Metrics** (positive = monitored)
- AP: average precision of the PR curve ordered by score (tied scores = one point). Open-multi: a trace counts as TP only if the site is also correct; the recall denominator is all monitored traces
- P≥0.9 recall: the highest recall that keeps precision ≥ 0.9 on the evaluation data
- 1:10 / 1:100 AP: unmonitored traces are weighted so that there are 10 / 100 unmonitored per monitored trace
- Threshold precision / recall / FPR: threshold chosen on the training OOF scores (precision ≥ 0.9) and applied unchanged
- CV: closed = mean ± std (ddof=0) over the 5 folds; open = AP of the pooled OOF predictions ± std (ddof=0) of per-fold AP

**Results**

| Scenario | Random Split | Group 5-Fold CV | Final Holdout Test |
|---|---|---|---|
| closed | Accuracy 0.943 | Accuracy 0.798 ± 0.023 | Accuracy 0.772 |
| open-binary | AP 0.963 | AP 0.939 ± 0.008 | AP 0.945 (P≥0.9 recall 0.810) |
| open-multi | AP 0.940 | AP 0.757 ± 0.030 | AP 0.750 (P≥0.9 recall 0.697) |

Results are from scikit-learn 1.7.2; other versions change the `StratifiedGroupKFold` fold assignment and the RF results. Site accuracy on monitored traces: 0.786 (CV OOF), 0.772 (holdout). Macro F1 is not reported. 1:10 / 1:100 AP and threshold precision / recall / FPR are in the summary cell of the open-world notebook.

---

## Extra: Website Fingerprinting under the TrafficSliver (BWR) Defense

TrafficSliver is a defense that splits the traffic of one visit across multiple paths (5 splits) with random ratios (BWR). We assume the attacker **observes only one split** and identifies the site from it.
- Monitored: 25 sites
- Split traces: 22,904 monitored + 22,443 unmonitored (22,640 + 22,196 after dropping splits with ≤ 8 cells)

### Data Analysis Summary

- Splits keep the original visit's time axis, but outgoing and incoming cells go to different splits and almost no position-based pattern remains <br>→ designed time-based features (`tpct`, `trange`, `tam`, `iat`) instead of position features
- 22.8% of splits have fewer than 155 cells and carry too little information <br>→ this lowers the upper bound on accuracy
- Each split starts with a fixed setup segment of 8 cells <br>→ removed it and rebased time to 0

### Features

**References**
- **TrafficSliver**: W. De la Cadena, A. Mitseva, J. Hiller, J. Pennekamp, S. Reuter, J. Filter, T. Engel, K. Wehrle, and A. Panchenko. "TrafficSliver: Fighting Website Fingerprinting Attacks with Traffic Splitting." *ACM CCS*, 2020.
- **RF / TAM**: M. Shen, K. Ji, Z. Gao, Q. Li, L. Zhu, and K. Xu. "Subverting Website Fingerprinting Defenses with Robust Traffic Representation." *USENIX Security Symposium*, 2023.
- **Tik-Tok**: M. S. Rahman, P. Sirinam, N. Mathews, K. G. Gangadhara, and M. Wright. "Tik-Tok: The Utility of Packet Timing in Website Fingerprinting Attacks." *Proceedings on Privacy Enhancing Technologies (PoPETs)*, 2020.

**Usage** (`extra_credit/feature_extraction.ipynb`)
```python
t2, d2 = np.asarray(t[8:], float), np.asarray(d[8:])      # remove the 8-cell setup segment
f = extract_all_features(t2 - t2[0], d2)                    # one split → 249 features (dict)
```
- 249 = 222 split features + 27 time-gap group features
- Refinement steps (249 → 92)
  1. Remove features that are nearly constant in monitored splits
  2. Merge 0.5 s TAM bins into 2.5 s bins
  3. Remove CUMUL and concentration
  4. Remove highly correlated pairs (Spearman \|r\| ≥ 0.95, keep the higher-MI feature)
- Output files:
  - `features_merged_final.pkl` / `.csv`
  - `split_seed42_merged.csv`
  - `feature_list_final.csv`

**Final features (92)** (time is measured after the setup cut; first remaining cell = 0 s)

| Feature | # | Cells used | Definition |
|---|---|---|---|
| `cnt_*` | 3 | cells, out, out_ratio | Number of cells, outgoing count, outgoing ratio |
| `trange_end` | 1 | – | Time of the last cell (split duration) |
| `tpct_in_pK` | 4 | 10, 25, 50, 90 | K-th percentile of incoming cell times |
| `tpct_out_pK` | 1 | 90 | K-th percentile of outgoing cell times |
| `tpct_all_pK` | 5 | 10, 25, 50, 75, 90 | K-th percentile of all cell times |
| `iat_all_*` | 4 | mean, std, max, median | Statistics of time gaps between consecutive cells |
| `iat_in_*` | 4 | mean, std, max, median | Statistics of gaps between consecutive incoming cells |
| `iat_out_*` | 2 | max, median | Statistics of gaps between consecutive outgoing cells |
| `tam_in_cK` | 11 | 0–9, over | Incoming count in the K-th 2.5 s bin (cK = 2.5K–2.5(K+1) s, over = after 25 s) ÷ total cells |
| `tam_out_cK` | 11 | 0–9, over | Outgoing count in the same bin ÷ total cells |
| `rate_*` | 3 | cells_per_sec, active_slots, peak_share | Cells per second, number of non-empty 0.5 s slots, share of the busiest slot |
| `bst_count`, `bst_count_norm` | 2 | – | Number of bursts, number of bursts ÷ cells |
| `bst_in_len_*` | 3 | mean, max, median | Statistics of incoming burst lengths |
| `bst_out_len_*` | 1 | mean | Mean outgoing burst length |
| `btime_in_dur_*` | 4 | mean, std, max, median | Statistics of incoming burst durations |
| `btime_out_dur_*` | 3 | std, max, median | Statistics of outgoing burst durations |
| `btime_ibd_*` | 3 | std, max, median | Statistics of gaps between consecutive burst starts |
| `early_first_dir`, `early_out20` | 2 | – | Direction of the first cell, outgoing count in the first 20 cells |
| `early_prepos_out_K` | 1 | 2 | Position of the (K+1)-th outgoing cell (−1 if missing) |
| `tg_100ms_*` | 9 | all 9 | Statistics of cell groups split wherever the gap exceeds 0.1 s (see below) |
| `tg_500ms_*` | 7 | count, boundary_ratio, largest_share, size_median, duration_median, duration_p90, gap_median | Same statistics, 0.5 s threshold |
| `tg_1000ms_*` | 8 | all except `gap_p90` | Same statistics, 1 s threshold |

The 9 `tg_` statistics
- `count`: number of groups
- `boundary_ratio`: number of boundaries ÷ total number of gaps
- `largest_share`: share of cells in the largest group
- `size_{median,p90}`: group size (number of cells)
- `duration_{median,p90}`: group duration
- `gap_{median,p90}`: gap between groups

### Feature Analysis Summary

- Removed highly correlated pairs, removed CUMUL and concentration (low information retention), and merged TAM bins: 249 → 92 features
- Time-based features (time percentiles, inter-arrival times, time range) are the information that survives best in a split

**Final**: 92-feature set, closed 0.190, open-binary 0.617

### Model

#### k-NN

Notebook: `extra_credit/knn.ipynb` (closed, open-binary, open-multi)

**Required files**: generated by `extra_credit/feature_extraction.ipynb` — `data/extra_credit/features/features_merged_final.pkl`, `split_seed42_merged.csv`

**Final models** (92 features, standardized on the training data)

| Scenario | Version | Model |
|---|---|---|
| closed (25 sites) | EC-KNN-CW-02 | K=7, Manhattan, distance-weighted |
| open-binary | EC-KNN-OB-05 | K=51, Manhattan, uniform. Score = share of monitored neighbors |
| open-multi | EC-KNN-OM-05 | Two stages. Stage 1 = EC-KNN-OB-05. Stage 2 = K=7, Manhattan, distance-weighted, trained on monitored training splits only and applied to every evaluation split. Score = P(monitored) × max P(site) |

**Evaluation**

| Section | Split |
|---|---|
| 1. Random Split | All splits (closed: monitored only), `StratifiedShuffleSplit` (seed 42, test 20%). Splits of the same visit and subpage appear in both train and test, so this is for comparison only |
| 2. Group 4-Fold CV | The existing 4 folds in `split_seed42_merged.csv` (`fold` 0–3, not regenerated). Monitored = subpage, unmonitored = visit. Mean ± std (ddof=1) over the 4 folds |
| 3. Final Holdout Test | `split_seed42_merged.csv` (`is_test`), trained on the full training set and evaluated once |

**Metrics**: closed = accuracy; open = AP (positive = monitored). Open-multi counts a split as TP only if the site is also correct; the recall denominator is all monitored splits.

**Results**

| Scenario | Random Split | Group 4-Fold CV | Final Holdout Test |
|---|---|---|---|
| closed | Accuracy 0.178 | Accuracy 0.151 ± 0.015 | Accuracy 0.146 |
| open-binary | AP 0.642 | AP 0.627 ± 0.003 | AP 0.625 |
| open-multi | AP 0.055 | AP 0.043 ± 0.017 | AP 0.035 |

#### SVM

Notebook: `extra_credit/svm.ipynb` (closed, open-binary, open-multi)

**Required files**: generated by `extra_credit/feature_extraction.ipynb` — `data/extra_credit/features/features_merged_final.pkl`, `split_seed42_merged.csv`

**Final models** (92 features, standardized on the training data). Methods carried over from the main task (handshake segment, SiteMap, position-based features) did not improve any setting by more than 0.4%p, because position information does not survive in a split.

| Scenario | Model |
|---|---|
| closed (25 sites) | RBF SVM (C=10), trained on monitored training splits only |
| open-binary | RBF SVM (C=10). Score = gate decision function |
| open-multi | Two stages. Stage 1 = open-binary gate. Stage 2 = closed model applied to every evaluation split. Score = gate decision function |

**Evaluation**

| Section | Split |
|---|---|
| 1. Random Split | Visit-level random split of all splits (`train_test_split`, seed 42, stratified by label, test 20%). Splits of one visit stay together, but the same subpage appears in both train and test, so this is for comparison only |
| 2. Group 4-Fold CV | The existing 4 folds in `split_seed42_merged.csv` (`fold` 0–3, not regenerated). Monitored = subpage, unmonitored = visit. Mean ± std (ddof=0) over the 4 folds |
| 3. Final Holdout Test | `split_seed42_merged.csv` (`is_test`), trained on the full training set and evaluated once |

**Metrics**: closed = accuracy; open = AP and P≥0.9 recall (positive = monitored). Open-multi counts a split as TP only if the site is also correct; the recall denominator is all monitored splits.

**Results**

| Scenario | Random Split | Group 4-Fold CV | Final Holdout Test |
|---|---|---|---|
| closed | Accuracy 0.226 | Accuracy 0.184 ± 0.013 | Accuracy 0.174 |
| open-binary | AP 0.641 | AP 0.630 ± 0.003 | AP 0.631 |
| open-multi | AP 0.044 | AP 0.030 ± 0.006 | AP 0.025 |

#### Random Forest

Notebook: `extra_credit/random_forest.ipynb` (closed, open-binary, open-multi)

**Required files**: generated by `extra_credit/feature_extraction.ipynb` — `data/extra_credit/features/features_merged_final.pkl`, `split_seed42_merged.csv`

**Final models** (92 features, no scaling). These are the best settings from the configuration comparison; no other setting met the adoption criterion.

| Scenario | Version | Model |
|---|---|---|
| closed (25 sites) | EC-RF-C01 | 500 trees, `entropy`, `max_depth=20`, `max_features=log2`, trained on monitored training splits only |
| open-binary | EC-RF-OB01 | 500 trees, `gini`, `max_depth=None`, `max_features=0.15`. Score = P(monitored) |
| open-multi | EC-RF-OM01 | Same settings as open-binary, one stage with 26 classes (25 sites + unmonitored). Predicted site = argmax over the 25 site classes, score = max P(site) |

**Evaluation**

| Section | Split |
|---|---|
| 1. Random Split | Visit-level random split of all splits (`train_test_split`, seed 42, stratified by label, test 20%). Splits of one visit stay together, but the same subpage appears in both train and test, so this is for comparison only |
| 2. Group 4-Fold CV | The existing 4 folds in `split_seed42_merged.csv` (`fold` 0–3, not regenerated). Monitored = subpage, unmonitored = visit. Mean ± std (ddof=0) over the 4 folds |
| 3. Final Holdout Test | `split_seed42_merged.csv` (`is_test`), trained on the full training set and evaluated once |

**Metrics**: closed = accuracy; open = AP and P≥0.9 recall (positive = monitored). Open-multi counts a split as TP only if the site is also correct; the recall denominator is all monitored splits.

**Results**

| Scenario | Random Split | Group 4-Fold CV | Final Holdout Test |
|---|---|---|---|
| closed | Accuracy 0.244 | Accuracy 0.196 ± 0.012 | Accuracy 0.195 |
| open-binary | AP 0.688 | AP 0.668 ± 0.006 | AP 0.661 |
| open-multi | AP 0.103 | AP 0.068 ± 0.017 | AP 0.058 |

Results are from scikit-learn 1.7.2; other versions change the RF results.

#### CNN

Notebook: `extra_credit/cnn.ipynb` (closed, open-binary, open-multi, repeated visits). **Requires a GPU runtime.**

**Required files**
- Raw: `data/extra_credit/open_split_df.pkl` (timestamps and directions of each split)
- Generated by `extra_credit/feature_extraction.ipynb`: `data/extra_credit/features/features_merged_final.pkl` (labels and row order), `split_seed42_merged.csv`

Why a CNN: the split analysis showed that most within-site variation comes from the splitting itself, and only the coarse time structure survives. None of the course models (SVM, RF, k-NN) could use this, so we used the CNN that worked best against this defense in prior work and redesigned its input. A convolutional layer is a fully connected layer restricted to nearby time bins with weights shared across positions, so the same pattern is recognized wherever it appears in a split. Training uses backpropagation, and the network ends with fully connected layers and softmax.

**Final model**
- Input: the first 8 cells (fixed setup segment) removed, time rebased to 0, incoming / outgoing cell counts in 1,600 bins of 50 ms (80 s), `log1p`, 2 channels
- Network: Deep Fingerprinting architecture (4 convolutional blocks + 2 fully connected layers of 512 + softmax), Adamax, up to 60 epochs, early stopping on a group-level 10% hold-out from the training data (patience 12)
- Re-split augmentation: training splits (at or above the per-site median length) are split again into 5 paths with random ratios (Dirichlet α=1), assigning blocks of 50–70 cells to one path. The same number is generated for each site to keep classes balanced
- Ensemble: site classifier = mean of 4 models (augmentation × seed: 2×/42, 6×/42, 2×/142, 2×/242), trained on monitored splits only; gate = mean of 2 models (no augmentation / 1×, seed 42)
- Open-multi: predicted site = argmax of the site classifier, score = P(monitored) × max P(site)

**Evaluation**: same splits as the SVM above, plus **4. Repeated visits** — on the holdout test, sum the log-probabilities of splits from m different visits to the same site (Tor keeps the same entry guard for a while, so an attacker sees the same path repeatedly).
- One model set = 6 trainings; 36 trainings in total. Predictions are cached in `data/extra_credit/cnn_cache/`, so rerunning after a disconnect resumes
- GPU operations are not fully deterministic, so results can differ around the third decimal place

**Results**

| Scenario | Random Split | Group 4-Fold CV | Final Holdout Test |
|---|---|---|---|
| closed | Accuracy 0.435 | Accuracy 0.327 ± 0.010 | Accuracy 0.350 |
| open-binary | AP 0.817 | AP 0.777 ± 0.004 | AP 0.801 |
| open-multi | AP 0.324 | AP 0.209 ± 0.013 | AP 0.228 |

| Same site, m visits (holdout test) | m=1 | m=5 | m=20 |
|---|---|---|---|
| CNN | 0.349 | 0.649 | 0.758 |
| SVM | 0.174 | 0.324 | 0.501 |

Same CNN with the input from prior work: 0.168 (CV). The 50 ms time-bin input alone raised it to 0.245 (CV), and augmentation + ensemble to 0.350 (test).
