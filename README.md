# tor-website-fingerprinting
2026-2 Machine Learning Team BEYOND - Tor Website Fingerprinting

## File Overview

```
tor-website-fingerprinting/
├── README.md
├── .gitignore
├── data_load.py
├── data/
│   └── README.md
├── features/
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
  - Training set: subpage-level Group 4-fold (each subpage appears in only one fold)
- **Analysis rule**: all analysis and feature selection use the training folds only

### Data Setup

Data files are not included in this repository.

1. Put the raw data in `data/`
   - Main: `data/open_df.pkl` (`data/closed_df.pkl` is also needed for the analysis notebook)
   - Extra: `data/extra_credit/open_split_df.pkl`
2. Run the notebooks below to generate the feature and split files
   - Main: `features/feature_extraction.ipynb` → `data/features/`
   - Extra: `extra_credit/feature_extraction.ipynb` → `data/extra_credit/features/`
3. Load the data with `data_load.py` (from a notebook inside this repository)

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
- k-FP, feature selection papers, WeFDE (paper list)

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

~~

---

## Extra: Website Fingerprinting under the TrafficSliver (BWR) Defense

TrafficSliver is a defense that splits the traffic of one visit across multiple paths (5 splits) with random ratios (BWR). We assume the attacker **observes only one split** and identifies the site from it.
- Monitored: 25 sites
- Split traces: 22,904 monitored + 22,443 unmonitored

### Data Analysis Summary

- Splits keep the original visit's time axis, but outgoing and incoming cells go to different splits and almost no position-based pattern remains <br>→ designed time-based features (`tpct`, `trange`, `tam`, `iat`) instead of position features
- 22.8% of splits have fewer than 155 cells and carry too little information <br>→ this lowers the upper bound on accuracy
- Each split starts with a fixed setup segment of 8 cells <br>→ removed it and rebased time to 0

### Features

**References**
- (paper list)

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

~~
