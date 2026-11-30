"""RF-open 두 단계 다중: Test 평가 (서브페이지 단위 + -R 무작위 재분할)

- 1단계 게이트: RF-open-v6 binary (features_cut45 + 45번째 셀 이후 burst 60개)
- 2단계 사이트: RF-closed-v8 (features_clean + 15번째 셀 이후 burst 60개), monitored만 학습
- 신뢰도: P(mon) × max P(site)  (RF 최종 제안, CV AP 0.756)
  보조: 순위합(SVM 방식), 보수적 버전 P(mon) × P_cut45(판정한 사이트)
- 지표 정의·임계값 규칙·-R 분할은 RF_open_final.ipynb 2) Test 평가와 같음
  - 서브페이지 단위: Train 전체로 재학습, 임계값은 저장된 CV OOF로 결정
  - -R: 전체 무작위 재분할 (seed 42, 레이블 층화, Test 5,800개), 임계값은 -R 학습 5-Fold OOF로 결정
실행: 프로젝트 루트에서 python RF_open_two_stage_test.py
"""
import json, pickle, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")
ROOT = Path(".")
DATA_DIR, RAW_DIR, RES = ROOT / "Dataset/features/csv", ROOT / "Dataset/raw", ROOT / "results"
UNMON, TARGET_PRECISION = -1, 0.9
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

# ---------------------------------------------------------------- 데이터
split = pd.read_csv(DATA_DIR / "split_seed42.csv")
cut = pd.read_csv(DATA_DIR / "features_cut45.csv").merge(split, on=["trace_id", "labels"], how="left", validate="one_to_one").fillna(-1)
clean = pd.read_csv(DATA_DIR / "features_clean.csv")
CUT_BASE = [c for c in pd.read_csv(DATA_DIR / "features_cut45.csv", nrows=1).columns if c not in ("trace_id", "labels")]
CLEAN_BASE = [c for c in pd.read_csv(DATA_DIR / "closed_df_features_clean.csv", nrows=1).columns if c not in ("trace_id", "labels")]


def burst_feats(sample, start, n=20):
    s = np.asarray(sample, dtype=np.float64)
    d, t = np.where(s > 0, 1, -1)[start:], np.abs(s)[start:]
    seq, dur, gap = np.zeros(n), np.full(n, -1.0), np.full(n, -1.0)
    if len(d):
        change = np.flatnonzero(np.diff(d)) + 1
        starts = np.r_[0, change]
        signed = (np.diff(np.r_[starts, len(d)]) * d[starts])[:n]
        seq[:len(signed)] = signed
        a, b = starts[:n], (np.r_[change, len(d)] - 1)[:n]
        dur[:len(a)] = t[b] - t[a]
        gap[:len(a)] = t[a] - np.r_[t[0], t[b[:-1]]]
    return np.r_[seq, dur, gap]


EXTRA = [f"bseq_{k:02d}" for k in range(20)] + [f"bdur_{k:02d}" for k in range(20)] + [f"bgap_{k:02d}" for k in range(20)]
with open(RAW_DIR / "mon_standard.pkl", "rb") as f:
    mon_raw = pickle.load(f)
raw = [s for u in range(950) for s in mon_raw[u]]
del mon_raw
with open(RAW_DIR / "unmon_standard10.pkl", "rb") as f:
    raw += list(pickle.load(f))
B15 = np.vstack([burst_feats(s, 15) for s in raw])     # trace_id 순서
B45 = np.vstack([burst_feats(s, 45) for s in raw])
out45 = np.array([int((np.asarray(s)[45:] > 0).sum()) for s in raw])
del raw
log("원시 burst 피처:", B15.shape)

clean = clean.set_index("trace_id").sort_index()
assert (clean.index.to_numpy() == np.arange(len(clean))).all()
assert (cut["outgoing_count"].to_numpy() == out45[cut["trace_id"].to_numpy()]).all(), "trace_id 매칭 오류 (cut45)"


def X_gate(tids):
    return pd.concat([cut.set_index("trace_id").loc[tids, CUT_BASE].reset_index(drop=True),
                      pd.DataFrame(B45[tids], columns=EXTRA)], axis=1)


def X_site(tids):
    return pd.concat([clean.loc[tids, CLEAN_BASE].reset_index(drop=True), pd.DataFrame(B15[tids], columns=EXTRA)], axis=1)


def X_site_cut(tids):   # 보수적 신뢰도용: closed-v8 설정, 입력만 cut45
    return X_gate(tids)


# ---------------------------------------------------------------- 모델
class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold=0.99):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        upper = np.triu(X.corr().abs().to_numpy(), k=1)
        self.selected_cols_ = [c for j, c in enumerate(X.columns) if not (upper[:, j] >= self.threshold).any()]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.selected_cols_]


v6 = json.load(open(RES / "RF_open_v6_best_params.json"))
v8 = json.load(open(RES / "RF_closed_v8_best_params.json"))
assert v6["extra_cols"] == EXTRA and v8["extra_cols"] == EXTRA


def pipe(cols, params, thr):
    return Pipeline([("features", ColumnTransformer([("corr_filter", CorrelationFilter(thr), cols)], remainder="drop")),
                     ("rf", RandomForestClassifier(**{**params, "n_jobs": -1}))])


GATE = pipe(CUT_BASE + EXTRA, v6["binary_rf_params"], v6["corr_threshold"])
SITE = pipe(CLEAN_BASE + EXTRA, v8["rf_params"], v8["corr_threshold"])
SITE_CUT = pipe(CUT_BASE + EXTRA, v8["rf_params"], v8["corr_threshold"])


def fit_predict(tr_tids, y_tr, te_tids, with_cut=True):
    """게이트·사이트 학습 후 te에 대한 (P_gate, P_site[95], P_site_cut[95])"""
    g = clone(GATE).fit(X_gate(tr_tids), (y_tr != UNMON).astype(int))
    pg = g.predict_proba(X_gate(te_tids))[:, list(g.named_steps["rf"].classes_).index(1)]
    mon = y_tr != UNMON
    out = [pg]
    for p, X in [(SITE, X_site)] + ([(SITE_CUT, X_site_cut)] if with_cut else []):
        m = clone(p).fit(X(tr_tids[mon]), y_tr[mon])
        P = np.zeros((len(te_tids), 95))
        P[:, m.named_steps["rf"].classes_] = m.predict_proba(X(te_tids))
        out.append(P)
    return out


# ---------------------------------------------------------------- 지표 (RF_open_final과 같은 정의)
def pr_curve(score, hit, true_mon, ratio=None):
    w = np.ones(len(score))
    if ratio is not None:
        w[~true_mon] = ratio * true_mon.sum() / (~true_mon).sum()
    o = np.argsort(-score, kind="mergesort")
    s, h, ww = score[o], hit[o], w[o]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp = np.cumsum(h * ww)[last]
    return tp / np.cumsum(ww)[last], tp / true_mon.sum(), s[last]


ap = lambda p, r: float(np.sum(np.diff(np.r_[0, r]) * p))


def recall_at_p(p, r, t):
    ok = np.flatnonzero(p >= TARGET_PRECISION)
    if not len(ok):
        return 0.0, np.inf
    i = ok[np.argmax(r[ok])]
    return float(r[i]), float(t[i])


def report(score, site, y, thr_from=None):
    true_mon = y != UNMON
    hit = true_mon & (site == y)
    p, r, t = pr_curve(score, hit, true_mon)
    out = {"AP": ap(p, r), "P>=0.9 recall": recall_at_p(p, r, t)[0]}
    for ratio in (10, 100):
        out[f"1:{ratio} AP"] = ap(*pr_curve(score, hit, true_mon, ratio)[:2])
    if thr_from is not None:
        os_, osite, oy = thr_from
        om = oy != UNMON
        thr = recall_at_p(*pr_curve(os_, om & (osite == oy), om))[1]
        pm = score >= thr
        out.update({"임계값": thr, "임계값 precision": hit[pm].sum() / max(pm.sum(), 1),
                    "임계값 recall": (hit & pm).sum() / true_mon.sum(), "임계값 FPR": (pm & ~true_mon).sum() / (~true_mon).sum()})
    out["사이트 정확도 (monitored)"] = float((site[true_mon] == y[true_mon]).mean())
    return out


def scores(pg, ps, psc=None):
    site = ps.argmax(1)
    s = {"두 단계, 확률 곱": pg * ps.max(1), "두 단계, 순위합 (SVM 방식)": rankdata(pg) + rankdata(ps.max(1))}
    if psc is not None:
        s["두 단계, 보수적 (P(mon) × P_cut45(판정 사이트))"] = pg * psc[np.arange(len(site)), site]
    return s, site


rows = []

# ---------------------------------------------------------------- CV 재현 확인 (저장된 OOF)
train = cut.loc[~cut["is_test"]].reset_index(drop=True)
test = cut.loc[cut["is_test"]].reset_index(drop=True)
tr_tids, te_tids = train["trace_id"].to_numpy(), test["trace_id"].to_numpy()
y_tr, y_te = train["labels"].to_numpy(), test["labels"].to_numpy()
gate_oof = pd.read_csv(RES / "RF_open_v6_binary_oof_predictions.csv")
site_oof = pd.read_csv(RES / "RF_open_two_stage_site_oof.csv")
assert (gate_oof.trace_id.to_numpy() == tr_tids).all() and (site_oof.trace_id.to_numpy() == tr_tids).all()
oof_pg, oof_ps = gate_oof["p_monitored"].to_numpy(), site_oof[[f"p_{s}" for s in range(95)]].to_numpy()
oof_score, oof_site = oof_pg * oof_ps.max(1), oof_ps.argmax(1)
cvr = report(oof_score, oof_site, y_tr)
log("CV 재현 (확률 곱):", {k: round(v, 4) for k, v in cvr.items()})
assert abs(cvr["AP"] - 0.7563) < 2e-3, "CV 재현 실패"
rows.append({"방식": "두 단계, 확률 곱", "구분": "교차검증 (OOF)", **cvr})

# ---------------------------------------------------------------- 서브페이지 단위 Test
assert not (set(train.loc[y_tr != UNMON, "subpage"]) & set(test.loc[y_te != UNMON, "subpage"]))
pg, ps, psc = fit_predict(tr_tids, y_tr, te_tids)
log("서브페이지 단위 Test 학습·예측 완료")
sc, site = scores(pg, ps, psc)
for name, s in sc.items():
    rows.append({"방식": name, "구분": "Test (서브페이지 단위)",
                 **report(s, site, y_te, (oof_score, oof_site, y_tr) if name == "두 단계, 확률 곱" else None)})

# ---------------------------------------------------------------- -R 무작위 재분할 (RF_open_final과 같은 분할)
r_tr, r_te = train_test_split(np.arange(len(cut)), test_size=len(test), stratify=cut["labels"], random_state=42)
R_tr_tids, R_te_tids = cut["trace_id"].to_numpy()[r_tr], cut["trace_id"].to_numpy()[r_te]
yR_tr, yR_te = cut["labels"].to_numpy()[r_tr], cut["labels"].to_numpy()[r_te]
shared = set(cut.iloc[r_tr].query("labels != -1")["subpage"]) & set(cut.iloc[r_te].query("labels != -1")["subpage"])
log(f"-R: Train {len(r_tr)} / Test {len(r_te)}, 공유 monitored 서브페이지 {len(shared)}개")

R_oof_pg, R_oof_ps = np.zeros(len(r_tr)), np.zeros((len(r_tr), 95))
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(r_tr)), yR_tr), 1):
    R_oof_pg[b], R_oof_ps[b] = fit_predict(R_tr_tids[a], yR_tr[a], R_tr_tids[b], with_cut=False)
    log(f"-R OOF fold {k} 완료")
R_oof_score, R_oof_site = R_oof_pg * R_oof_ps.max(1), R_oof_ps.argmax(1)
rows.append({"방식": "두 단계, 확률 곱", "구분": "-R 학습 교차검증 (OOF)", **report(R_oof_score, R_oof_site, yR_tr)})

pg, ps, psc = fit_predict(R_tr_tids, yR_tr, R_te_tids)
log("-R Test 학습·예측 완료")
sc, site = scores(pg, ps, psc)
for name, s in sc.items():
    rows.append({"방식": name, "구분": "Test -R (무작위 재분할)",
                 **report(s, site, yR_te, (R_oof_score, R_oof_site, yR_tr) if name == "두 단계, 확률 곱" else None)})

# ---------------------------------------------------------------- 한 단계(v6) 비교값 + 저장
v6r = pd.read_csv(RES / "RF_open_v6_test_result.csv").query("scenario == 'multi'")
for _, r in v6r.iterrows():
    rows.append({"방식": "한 단계 (RF-open-v6 multi)", "구분": r["구분"], "AP": r["AP"], "P>=0.9 recall": r["P>=0.9 recall"],
                 "1:10 AP": r["1:10 AP"], "1:100 AP": r["1:100 AP"], "임계값": r["임계값"], "임계값 precision": r["임계값 precision"],
                 "임계값 recall": r["임계값 recall"], "임계값 FPR": r["임계값 FPR"]})
result = pd.DataFrame(rows)
result.insert(0, "버전", "RF-open-two-stage")
result.to_csv(RES / "RF_open_two_stage_test_result.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(result.round(4).to_string())
log("저장:", RES / "RF_open_two_stage_test_result.csv")
