# RF 모델 실험 기록

## 최종 구성

| 시나리오 | 최종 버전 | 교차검증 (5-fold) | Test |
|---|---|---|---|
| Closed-world | RF-closed-v8 | Accuracy 0.800 ± 0.021 | **Accuracy 0.770** |
| Open-world 이진 | RF-open-v6 (binary) | AP 0.938 (P≥0.9 recall 0.780) | **AP 0.945 (P≥0.9 recall 0.811)** |
| Open-world 다중 | RF-open-v6 (multi) | AP 0.528 (accuracy 0.578, P≥0.9 recall 0.408) | **AP 0.546 (P≥0.9 recall 0.456)** |

- **Closed-world 입력**: `closed_df_features_clean.csv`(고상관 \|r\|≥0.99 제거, Pipeline 내부) + 15번째 셀 이후 burst 길이 원값 20개 + burst 지속시간 20개 + burst 간격 20개
- **Open-world 입력**: `features_cut45.csv`(앞 45개 셀을 잘라낸 뒤 계산한 Feature, 짧은 trace 402개의 iat_16~20 결측치는 −1로 채움, 고상관 제거) + **45번째 셀 이후** burst 길이 원값 20개 + burst 지속시간 20개 + burst 간격 20개
- 교차검증 AP와 P≥0.9 recall은 5개 Fold의 OOF 예측을 모아서 계산했다. accuracy는 Fold 평균 ± 표준편차다.

## Test 결과

조건: 학습 데이터 전체(monitored 15,200 + unmonitored 8,000, Closed-world는 monitored 15,200)로 최종 설정 그대로 재학습하고, 피처팀 Test 분할(monitored 3,800, 서브페이지 단위 + unmonitored 2,000)로 1회 평가했다. -R은 전체 데이터를 같은 크기로 무작위 재분할(seed 42, 레이블 층화)해 학습·평가했다. 임계값은 학습 데이터 OOF에서 precision 0.9를 지키는 값으로 정해 Test에 그대로 적용했다(-R은 -R 학습 데이터의 5-Fold OOF로 정함).

| 버전 | 이전 버전 | 시나리오 | 입력 | 설정 | 결과 | 메모 |
|---|---|---|---|---|---|---|
| RF-closed-v8-TEST | RF-closed-v8 | closed, Test | v8 입력 | RF(트리 500, entropy, max_depth=20, max_features=log2) | Accuracy 0.770 | 교차검증 0.800 대비 −3.0%p (표준편차 0.021 밖) |
| RF-open-v6-B-TEST | RF-open-v6 | open 이진, Test | v6 입력 (cut45) | RF(트리 500, gini, max_depth=None, max_features=0.15), monitored 확률 | AP 0.945 (P≥0.9 recall 0.811) / 1:10 AP 0.639 / 1:100 AP 0.319 | 임계값 기준 precision 0.901, recall 0.811, FPR 0.170. argmax는 precision 0.812, recall 0.924, FPR 0.407 |
| RF-open-v6-M-TEST | RF-open-v6 | open 다중, Test | v6 입력 (cut45) | 이진과 같은 설정 (96-class), 사이트 확률 최댓값 | AP 0.546 (P≥0.9 recall 0.456) / 1:10 AP 0.455 / 1:100 AP 0.313 | 임계값 기준 precision 0.907, recall 0.449, FPR 0.023. argmax accuracy 0.604 |
| RF-closed-v8-R-TEST | RF-closed-v8 | closed, 무작위 분할 Test | v8 입력 | v8과 같음 | Accuracy 0.944 | 서브페이지 단위 대비 +17.4%p (페이지를 외워서 맞히는 몫). Train/Test 공유 서브페이지 941개 / 950개 |
| RF-open-v6-B-R-TEST | RF-open-v6 | open 이진, 무작위 분할 Test | v6 입력 (cut45) | v6 이진과 같음 | AP 0.962 (P≥0.9 recall 0.895) / 1:10 AP 0.693 / 1:100 AP 0.280 | 임계값 기준 precision 0.912, recall 0.877, FPR 0.162 |
| RF-open-v6-M-R-TEST | RF-open-v6 | open 다중, 무작위 분할 Test | v6 입력 (cut45) | v6 다중과 같음 | AP 0.857 (P≥0.9 recall 0.806) / 1:10 AP 0.732 / 1:100 AP 0.438 | 임계값 기준 precision 0.905, recall 0.804, FPR 0.084. 서브페이지 단위 대비 AP +0.31 |

### 지표 정의 (positive = monitored)
- **AP**: 탐지 점수 순서로 만든 PR 곡선의 average precision. 이진의 점수는 monitored 확률이다. 다중의 점수는 사이트 확률 최댓값이고, 예측한 사이트까지 맞아야 TP로 센다. 이진 AP는 sklearn `average_precision_score`와 같은 값인지 확인했다.
- **P≥0.9 recall**: Test PR 곡선에서 precision 0.9 이상을 지키는 최대 recall
- **1:10 AP, 1:100 AP**: monitored 1개당 unmonitored가 10개, 100개가 되도록 unmonitored에 가중치를 준 AP (실제 환경처럼 unmonitored가 훨씬 많은 상황을 가정)
- **임계값 기준**: 학습 데이터 OOF에서 precision 0.9 이상을 지키면서 recall이 가장 큰 임계값을 정하고, 그 값을 Test에 그대로 적용한 결과

### 해석
- **Closed-world Test는 교차검증보다 3.0%p 낮다.** 교차검증 표준편차(2.1%p)보다 큰 차이다. Train CV로 v3→v8까지 여러 버전을 비교하며 고른 만큼, 선택 과정에서 생긴 낙관 편향이 일부 섞였을 수 있다. 그래도 SVM-C13 Test(0.760)보다는 1.0%p 높다.
- **Open-world는 교차검증과 Test가 비슷하다.** 이진 AP 0.938 → 0.945, 다중 AP 0.528 → 0.546이다.
- **이진은 argmax 판정이 monitored 쪽으로 치우친다**(FPR 0.407). 학습 데이터가 monitored 15,200 : unmonitored 8,000이라 생기는 쏠림이다. precision 0.9 임계값(0.61)을 쓰면 FPR이 0.170으로 내려간다.
- **-R과의 차이는 SVM과 같은 패턴이다.** 무작위 분할에서는 Train과 Test가 같은 서브페이지를 공유한다(monitored 서브페이지 950개 중 941~942개가 양쪽에 모두 들어감). 그래서 Closed-world는 +17.4%p, 다중 AP는 +0.31 오른다. 서브페이지 단위 분할이 처음 보는 페이지에 대한 실제 성능에 더 가깝다.

### Open-world 입력을 cut45로 바꾼 이유
- monitored와 unmonitored는 trace 맨 앞(연결 수립 구간)부터 모양이 다르다.
  - 첫 10셀 방향 패턴: monitored는 19,000개 중 18,996개가 `0-+-+-++--`이고, unmonitored 10,000개 중 이 패턴은 2개 이하다.
  - 첫 10셀 방향만으로 RF 이진 교차검증 AUC 1.000이 나온다. 사이트가 아니라 수집 환경을 구분하는 몫이다.
- `features_clean.csv`로 측정했던 이전 버전(RF-open-v5)은 이 몫이 섞여 이진 Test AP 0.9997, 1:100 AP 0.987이 나왔다. 그래서 팀 기준인 `features_cut45.csv`로 바꾸고, burst 피처도 45번째 셀 이후로 다시 만들어 재측정했다(RF-open-v6). v5 Test 결과는 비교 기록으로만 남긴다.

| 단계 (교차검증) | 다중 accuracy | 다중 AP | 이진 accuracy | 이진 AP | 이진 1:100 AP |
|---|---|---|---|---|---|
| RF-open-v5 (clean, 참고) | 0.852 | 0.763 | 0.993 | 1.000 | 0.989 |
| cut45 기본 (v3 설정) | 0.564 | 0.503 | 0.781 | 0.922 | 0.147 |
| + burst 길이·지속시간·간격 (45번째 셀 이후) | 0.569 | 0.520 | 0.794 | 0.935 | 0.241 |
| + cut45 재튜닝 (max_depth=None, max_samples=None), 트리 500 = **RF-open-v6** | **0.578** | **0.528** | **0.798** | **0.938** | **0.243** |

- burst 피처 효과는 seed 0, 1에서도 같았다: 다중 +0.45~0.49%p (4/5), 이진 +1.05~1.08%p (5/5).
- cut45 재튜닝: v3 설정 대비 7개 설정을 비교했다. 트리 깊이와 샘플 제한을 푸는 설정만 이진(+0.53%p)과 다중(+0.84%p) 모두 5/5 Fold에서 올랐다.

### SVM과 비교 (Test, 서브페이지 단위)

| 시나리오 | 지표 | SVM | RF |
|---|---|---|---|
| Closed-world | Accuracy | 0.760 (SVM-C13) | **0.770** (RF-closed-v8) |
| Open-world 이진 | AP / P≥0.9 recall | **0.959 / 0.865** | 0.945 / 0.811 |
| Open-world 이진 | 1:10 AP / 1:100 AP | **0.698 / 0.369** | 0.639 / 0.319 |
| Open-world 이진 | 임계값 기준 precision / recall / FPR | 0.908 / **0.852** / **0.164** | 0.901 / 0.811 / 0.170 |
| Open-world 다중 | AP / P≥0.9 recall | **0.667** / 0.406 | 0.546 / **0.456** |
| Open-world 다중 | 1:10 AP / 1:100 AP | **0.529 / 0.328** | 0.455 / 0.313 |
| Open-world 다중 | 임계값 기준 precision / recall / FPR | 0.899 / 0.414 / **0.012** | 0.907 / **0.449** / 0.023 |

- Closed-world는 RF가 1.0%p 높고, Open-world는 SVM이 AP 기준으로 높다. 다만 다중에서 precision 0.9를 지키는 recall은 RF가 높다(0.456 vs 0.406).
- 위 지표는 SVM 기록의 이름과 설명에 맞춰 RF 쪽에서 구현한 것이다. 특히 1:10 / 1:100 AP의 가중 방식과 다중 AP의 TP 정의가 SVM 코드와 같은지 확인해야 직접 비교할 수 있다.

## 파일
| 파일 | 내용 |
|---|---|
| `final/RF_closed_final.ipynb` | Closed-world 최종 모델 OOF 저장 + Test 평가 (실행 결과 포함) |
| `final/RF_open_final.ipynb` | Open-world 최종 모델(cut45) OOF 저장 + Test 평가 (지표 정의 코드 포함) |
| `RF_open_v6.ipynb` | cut45 재측정 실험 (기본 → burst 피처 → 트리 수, seed 확인) |
| `results/RF_closed_v8_test_result.csv` | Closed-world Test / -R 결과 |
| `results/RF_open_v6_test_result.csv` | Open-world 교차검증(OOF) / Test / -R 전체 지표 |
| `results/RF_open_v6_tune_results.csv` | cut45 설정 재확인 결과 (7개 설정 × 이진/다중) |
| `results/RF_open_v6_best_params.json` | Open-world 최종 설정 |
| `results/RF_open_v5_test_result.csv` | 이전 clean 기준 Open-world Test 결과 (비교 기록용) |
