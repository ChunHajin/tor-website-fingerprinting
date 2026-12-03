# data

용량이 커서 데이터 파일은 저장소에 올리지 않습니다. 아래 구조대로 직접 넣거나 노트북을 실행해 만들어 주세요.

- 경로와 로드 함수는 모두 레포 루트의 `data_load.py`에 있습니다. 쓰는 방법은 아래 [데이터 불러오기](#데이터-불러오기)를 참고하세요.
- 데이터가 다른 위치(예: Google Drive)에 있으면 환경 변수 `WF_DATA_DIR`에 그 경로를 지정합니다.

```
data/
├── open_df.pkl
├── closed_df.pkl
├── mon_standard.pkl
├── features/
└── extra_credit/
    ├── open_split_df.pkl
    ├── closed_split_df.pkl
    ├── mon_25.zip
    └── features/
```

## 데이터 불러오기

### 1. 노트북 맨 위에 넣을 셀

레포 안 어느 폴더에서 실행해도 `data_load.py`를 찾습니다. 필요한 함수만 import하면 됩니다.

```python
import sys
from pathlib import Path
ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "data_load.py").exists()), None)
if ROOT is None:
    raise FileNotFoundError("data_load.py를 찾지 못함: 레포 폴더 안에서 실행")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_load import load_closed, load_open, load_raw, load_ec
```

**Colab에서 사용하는 경우 이 셀을 위의 import 셀보다 먼저 실행하기**

```python
import os
from google.colab import drive
drive.mount("/content/drive")
os.chdir("/content/drive/MyDrive/.../tor-website-fingerprinting")   # 레포 폴더
os.environ["WF_DATA_DIR"] = "/content/drive/MyDrive/.../data"       # data/가 레포 밖에 있을 때만
```

### 2. 로드 함수

| 함수 | 반환값 | 내용 |
|---|---|---|
| `load_closed()` | `X, y, groups, is_test` | mon 19,000행, clean 222개 |
| `load_open(cut45=True)` | `X, is_mon, y, groups, is_test` | 29,000행, cut45 222개 (`cut45=False`면 clean) |
| `load_raw(kind="open")` | DataFrame | 원본 트레이스 (`"open"` / `"closed"`) |
| `load_ec()` | `X, y` | extra credit 최종 피처 |

- `X`: DataFrame (index = `trace_id`). 나머지는 같은 행 순서의 numpy 배열
- `y`: 사이트 번호, unmonitored는 −1
- `is_mon`: True = monitored
- `groups`: monitored는 subpage(0~949), unmonitored는 트레이스마다 다른 음수
- `is_test`: True = Test 데이터라는 뜻. 최종 평가에서만 사용
- 결측값은 채우지 않습니다. `iat_*`에 NaN이 있을 수 있으니 SVM, kNN 등은 직접 채워야 합니다.

### 3. 예시

```python
# closed-world
X, y, groups, is_test = load_closed()
X_train, y_train, g_train = X[~is_test], y[~is_test], groups[~is_test]
X_test, y_test = X[is_test], y[is_test]

# open-world binary
X, is_mon, y, groups, is_test = load_open()          # clean 피처는 load_open(cut45=False)
X_train, y_train = X[~is_test], is_mon[~is_test].astype(int)

# 서브페이지 단위 교차검증 (split fold랑 다른 분할임)
from sklearn.model_selection import GroupKFold
for tr, va in GroupKFold(n_splits=4).split(X_train, y_train, groups[~is_test]):
    ...
```

**공통 fold 사용 시 분할표 로드**

```python
import pandas as pd
from data_load import feat_path

fold = pd.read_csv(feat_path("split_seed42.csv"), index_col="trace_id").loc[X.index, "fold"].values   # Test는 -1
for f in range(4):
    tr, va = ~is_test & (fold != f), ~is_test & (fold == f)

# extra credit: 분할은 split_seed42_merged.csv
X, y = load_ec()
sp = pd.read_csv(feat_path("split_seed42_merged.csv", ec=True), index_col="trace_id").loc[X.index]
is_test, fold = sp["is_test"].values, sp["fold"].values
```

### 4. 다른 파일을 읽고 저장할 때

| 함수 | 위치 | `ec=True`일 때 |
|---|---|---|
| `data_path(name)` | `data/` (읽기) | `data/extra_credit/` |
| `feat_path(name)` | `data/features/` (읽기) | `data/extra_credit/features/` |
| `save_path(name)` | `data/features/` (저장, 폴더 자동 생성) | `data/extra_credit/features/` |

읽을 파일이 없으면 `[경로] 파일 없음` 에러가 남 -> `feature_extraction.ipynb` 셀 다시 실행하기

## data 경로에 직접 넣어야 하는 데이터

| 파일 | 내용 |
|---|---|
| `open_df.pkl` | 원본 트레이스 29,000개 (mon 19,000 + unmon 10,000): `timestamps`, `directions`, `binary_labels`, `multi_labels` |
| `closed_df.pkl` | mon 트레이스 19,000개: `timestamps`, `directions`, `labels` |
| `mon_standard.pkl` | 과제 원본 monitored 트레이스 `{서브페이지 0~949: [방문 20개]}`, 값 = 부호 있는 timestamp (양수 = outgoing). k-NN이 사용 |
| `extra_credit/open_split_df.pkl` | TrafficSliver 조각 (mon + unmon) |
| `extra_credit/closed_split_df.pkl` | TrafficSliver 조각 (mon만), `data_analysis`에서만 사용 |
| `extra_credit/mon_25.zip` | 조각내기 전 원본(`_join.cell`), `data_analysis`에서만 사용 |

## `features/`

`features/feature_extraction.ipynb`를 실행하면 모두 해당 경로에 생성됨. <br>`data_feature_analysis.ipynb`는 분석용 코드.

| 파일 | 내용 |
|---|---|
| `features_clean.pkl` / `.csv` | open 전체, clean 222개 |
| `closed_df_features_clean.pkl` / `.csv` | mon만, clean 222개 |
| `features_cut45.pkl` / `.csv` | open 전체, 앞 45패킷 제거 후 222개 |
| `closed_df_features_cut45.pkl` | mon만, 앞 45패킷 제거 후 222개 |
| `split_seed42.csv` | Train/Test, fold (`trace_id`, `labels`, `subpage`, `is_test`, `fold`) |
| `feature_columns_clean.txt`, `feature_list.txt` | 최종 피처 이름 222개 (모델 입력 순서) |
| `features.pkl` | 정리 전 피처 (분석 비교용). 기존 파일이 있으면 덮어쓰지 않음 |
| `features_clean_noearly.pkl` / `.csv` | clean에서 초반 구간을 뺀 188개 |
| `feature_columns_clean_noearly.txt` | noearly 피처 이름 |

## `extra_credit/features/`

`extra_credit/feature_extraction.ipynb`만 실행하면 모두 경로에 생김.<br> `data_analysis.ipynb`는 분석용 코드.

| 파일 | 내용 |
|---|---|
| `features_merged_final.pkl` / `.csv` | 최종 92개 피처 + `labels` (index = `trace_id`) |
| `split_seed42_merged.csv` | 최종 피처와 행이 같은 분할표 (`is_test`, `fold` 등) |
| `feature_list_final.csv` | 최종 피처 이름, 그룹, 담당, 근거 |