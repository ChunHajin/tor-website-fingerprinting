# Website Fingerprinting — Random Forest

Tor 트래픽 trace(셀 방향·시각 순서)만 보고 사용자가 방문한 웹사이트를 맞히는 **Random Forest** 공격 모델입니다. 머신러닝 팀 프로젝트 중 RF 파트를 정리했습니다.

다루는 시나리오는 세 가지입니다.

- **Closed-world**: 사용자가 monitored 사이트 95개 중 하나만 방문한다고 가정하고 사이트를 맞힙니다.
- **Open-world**: monitored 사이트 외에 처음 보는 unmonitored 사이트도 섞여 있습니다.
  - 이진: monitored인지 unmonitored인지만 판정합니다.
  - 다중: monitored이면 사이트까지 맞혀야 정답입니다.
- **Extra Credit**: TrafficSliver 방어로 trace가 여러 경로로 쪼개진 상황에서, 조각 1개만 관찰하는 공격자를 가정합니다. monitored 사이트는 25개입니다.

## 최종 결과

| 시나리오 | 최종 버전 | 교차검증 | Test |
|---|---|---|---|
| Closed-world | RF-closed-v8 | Accuracy 0.800 ± 0.021 | **Accuracy 0.770** |
| Open-world 이진 | RF-open-v6 (binary) | AP 0.938, P≥0.9 recall 0.780 | **AP 0.945, P≥0.9 recall 0.811** |
| Open-world 다중 | RF-open-v6 (multi) | AP 0.528, P≥0.9 recall 0.408 | **AP 0.546, P≥0.9 recall 0.456** |
| Open-world 다중 (두 단계) | v6 게이트 × closed-v8 사이트 | AP 0.756, P≥0.9 recall 0.689 (보수적 값 AP 0.720) | **AP 0.749, P≥0.9 recall 0.700** (보수적 값 AP 0.717) |
| EC Closed | EC-RF-C01 | Accuracy 0.197 ± 0.015 | Accuracy 0.198 |
| EC Open 이진 | EC-RF-OB01 | AP 0.668 | AP 0.661 |
| EC Open 다중 | EC-RF-OM01 | AP 0.068 | AP 0.059 |

- 교차검증은 Train 데이터의 5-fold Group CV입니다(Extra Credit은 4-fold). Test는 최종 설정으로 한 번만 평가했습니다.
- Train/Test와 CV fold는 **서브페이지 단위**로 나눴습니다. 같은 페이지가 학습과 평가에 함께 들어가지 않습니다. 무작위로 나누면 Closed-world 정확도가 0.944, Open-world 다중(두 단계) AP가 0.943까지 오르는데, 페이지를 외워서 맞히는 몫이 섞인 값이라 보고 기준으로 쓰지 않았습니다.
- **AP**: 탐지 점수 순서로 만든 PR 곡선의 average precision입니다. **P≥0.9 recall**: precision 0.9 이상을 지키는 최대 recall입니다. positive는 monitored입니다.

## 모델 요약

**Closed-world (RF-closed-v8)**
- 입력: 기본 피처(고상관 |r|≥0.99 제거)와 15번째 셀 이후 burst 피처 60개(길이·지속시간·간격 각 20개)
- 설정: 트리 500개, `criterion=entropy`, `max_depth=20`, `max_features=log2`

**Open-world (RF-open-v6)**
- 입력: 앞 45셀을 자른 뒤 계산한 피처(`features_cut45`)와 45번째 셀 이후 burst 피처 60개
- 설정: 트리 500개, `criterion=gini`, `max_depth=None`, `max_features=0.15`
- 앞부분을 자른 이유: monitored와 unmonitored는 trace 맨 앞(연결 수립 구간) 모양이 수집 환경 때문에 다릅니다. 첫 10셀 방향만으로도 AUC 1.000이 나옵니다. 사이트가 아니라 환경을 구분하는 신호라서 잘라냈습니다.

**Open-world 다중 두 단계**
- 1단계 게이트(v6 이진)가 monitored 확률을 내고, 2단계(closed-v8)가 사이트를 고릅니다.
- 신뢰도는 `P(mon) × max P(site)`이고, 한 단계 대비 AP가 CV에서 0.228, Test에서 0.203 올랐습니다.

**Extra Credit**
- 조각 1개에서 계산한 92개 피처를 고정하고 RF 설정을 바꿔 봤습니다.
- 바꿔도 정확도 차이가 1.1%p 안이었습니다. 병목은 모델 설정이 아니라 조각 1개에 담긴 정보량이었습니다.

자세한 실험 과정과 해석은 [reports/](reports/)에 있습니다.

## 파일 구성

```
.
├── final/
│   ├── RF_closed_final.ipynb      # Closed-world 최종 모델: OOF 저장 + Test 평가
│   └── RF_open_final.ipynb        # Open-world 최종 모델: OOF 저장 + Test 평가 (지표 정의 코드 포함)
├── RF_closed_v8.ipynb             # Closed-world 최종 버전 실험 (burst 시간 피처, 트리 수)
├── RF_open_v6.ipynb               # Open-world 최종 버전 실험 (cut45 재측정, 재튜닝)
├── RF_open_two_stage.ipynb        # Open-world 다중 두 단계 실험 (교차검증)
├── RF_open_two_stage_test.py      # 두 단계 Test 평가 (서브페이지 단위 + 무작위 분할 -R)
├── EC_RF_single.ipynb             # Extra Credit: TrafficSliver 조각 1개 기준 실험
├── reports/
│   ├── RF_test_report.md          # 최종 구성, Test 결과, SVM과 비교
│   ├── RF_open_two_stage_report.md# 두 단계 결과, 수집 환경 차이 점검
│   └── EC_RF_report.md            # Extra Credit 실험 기록
└── results/                       # 노트북이 저장한 로그, fold별 점수, 최종 설정(JSON), OOF 예측, Test 결과
```

`results/`의 주요 파일:

| 파일 | 내용 |
|---|---|
| `RF_closed_v8_best_params.json`, `RF_open_v6_best_params.json` | 최종 하이퍼파라미터 |
| `RF_closed_v8_test_result.csv`, `RF_open_v6_test_result.csv` | Test 결과 (무작위 분할 비교 포함) |
| `RF_closed_v8_oof_predictions.csv` | Closed-world OOF 예측 (`trace_id`, `fold`, `y_true`, `y_pred`, `p_0`~`p_94`) |
| `RF_open_v6_binary_oof_predictions.csv`, `RF_open_v6_multi_oof_predictions.csv` | Open-world OOF 예측 (unmonitored 레이블은 -1) |
| `RF_open_two_stage_cv.csv` | 두 단계 신뢰도 방식별 비교 |
| `RF_open_two_stage_test_result.csv` | 두 단계 Test 결과 (서브페이지 단위 + 무작위 분할 -R, 한 단계 v6 비교 포함) |
| `EC_RF_single_*.csv` | Extra Credit 로그, Test 결과, 피처 중요도 |

## 데이터 준비

원본 trace와 피처 파일은 용량이 크고(약 4GB) 과제에서 제공받은 데이터라서 저장소에 포함하지 않았습니다. 다시 실행하려면 저장소 루트에 아래 구조로 넣어 주세요.

```
Dataset/
├── raw/
│   ├── mon_standard.pkl             # monitored trace
│   └── unmon_standard10.pkl         # unmonitored trace
└── features/csv/
    ├── closed_df_features_clean.csv # Closed-world 피처
    ├── features_clean.csv           # Open-world 피처 (앞부분 포함, 두 단계 실험에서 사용)
    ├── features_cut45.csv           # Open-world 피처 (앞 45셀 제거)
    └── split_seed42.csv             # 서브페이지 단위 Train/Test 분할
features_merged/                     # Extra Credit용 (TrafficSliver 조각 피처)
├── features_merged_final.csv
├── split_seed42_merged.csv
└── feature_list_final.csv
```

## 실행 방법

환경: Python 3.12, numpy, pandas, scikit-learn, scipy, matplotlib

```bash
pip install numpy pandas scikit-learn scipy matplotlib jupyter
```

노트북은 저장소 루트에서 실행합니다. `final/` 노트북은 `final/` 안에서 실행해도 루트의 `Dataset/`을 찾습니다. 뒤 노트북이 앞 노트북이 저장한 파일을 읽으므로 아래 순서로 실행하세요.

1. `RF_closed_v8.ipynb` → `results/RF_closed_v8_best_params.json` (입력: `RF_closed_v7_best_params.json`)
2. `RF_open_v6.ipynb` → `results/RF_open_v6_best_params.json` (입력: `RF_open_v3_best_params.json`)
3. `final/RF_closed_final.ipynb`, `final/RF_open_final.ipynb` → OOF 예측, Test 결과
4. `RF_open_two_stage.ipynb` → 두 단계 교차검증 결과 (3번의 v6 OOF와 v8 설정을 읽음)
   - 이어서 `python RF_open_two_stage_test.py` → 두 단계 Test 결과 (서브페이지 단위 + -R)
5. `EC_RF_single.ipynb` → Extra Credit (다른 노트북과 독립)

`results/`에 모든 결과가 이미 들어 있으므로, 결과 확인만 할 때는 다시 실행하지 않아도 됩니다.
