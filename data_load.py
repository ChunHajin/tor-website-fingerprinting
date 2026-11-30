"""공통 경로와 데이터 로드 함수. 사용법은 data/README.md 참고"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- 경로 ----------
ROOT = Path(__file__).resolve().parent                       # 레포 루트 (이 파일이 있는 폴더)
DATA_DIR = Path(os.environ.get("WF_DATA_DIR", ROOT / "data")).resolve()
FEAT_DIR = DATA_DIR / "features"
EC_DATA_DIR = DATA_DIR / "extra_credit"
EC_FEAT_DIR = EC_DATA_DIR / "features"


def _check(p):
    if not p.exists():
        raise FileNotFoundError(f"[경로] 파일 없음: {p} (data/README.md 참고)")
    return p


def data_path(name, ec=False):
    """원본 데이터 경로 (읽기)"""
    return _check((EC_DATA_DIR if ec else DATA_DIR) / name)


def feat_path(name, ec=False):
    """피처 파일 경로 (읽기)"""
    return _check((EC_FEAT_DIR if ec else FEAT_DIR) / name)


def save_path(name, ec=False):
    """피처 파일 경로 (저장, 폴더가 없으면 만듦)"""
    d = EC_FEAT_DIR if ec else FEAT_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d / name


# ---------- 로드 ----------
def _load_features(name):
    """피처 파일 + split_seed42.csv → X, 라벨, 그룹, Test 여부 (행 순서 동일)"""
    df = pd.read_pickle(feat_path(name))
    sp = pd.read_csv(feat_path("split_seed42.csv"), index_col="trace_id").loc[df.index]
    y = df["labels"].values
    assert (sp["labels"].values == y).all(), f"{name}와 split_seed42.csv의 라벨이 다름"
    # unmonitored는 subpage가 모두 -1이므로 트레이스마다 따로 그룹을 줌
    groups = np.where(y == -1, -(df.index.values + 1), sp["subpage"].values)
    return df.drop(columns="labels"), y, groups, sp["is_test"].values.astype(bool)


def load_closed():
    """closed-world → X(clean 피처), y(사이트), groups(서브페이지), is_test"""
    return _load_features("closed_df_features_clean.pkl")


def load_open(cut45=True):
    """open-world → X(cut45 또는 clean 피처), is_mon, y(사이트, unmon = -1), groups, is_test"""
    X, y, groups, is_test = _load_features("features_cut45.pkl" if cut45 else "features_clean.pkl")
    return X, y != -1, y, groups, is_test


def load_raw(kind="open"):
    """원본 트레이스 DataFrame: "open" = mon + unmon, "closed" = mon만"""
    return pd.read_pickle(data_path({"open": "open_df.pkl", "closed": "closed_df.pkl"}[kind]))


def load_ec():
    """extra credit → X(최종 피처), y(사이트, unmon = -1)"""
    df = pd.read_pickle(feat_path("features_merged_final.pkl", ec=True))
    return df.drop(columns="labels"), df["labels"].values
