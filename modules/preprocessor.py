"""
preprocessor.py
===============
전처리: 결측치 보정 → 스케일링 → (선택)차분 → 학습/평가 분할.

순서가 중요하다 (이전 프로젝트에서 검증된 원칙):
  결측치 보정 → 스케일링 → 차분
거리·분포 기반 Scorer(KMeans/Wasserstein/PyOD)는 스케일에 매우 민감하므로
스케일링은 사실상 필수다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from darts import TimeSeries
from darts.dataprocessing.transformers import Scaler
from darts.utils.missing_values import fill_missing_values
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)


# 강의록(1강)에 나온 스케일러들
SCALERS = {
    "StandardScaler (평균0·분산1, 권장)": StandardScaler,
    "MinMaxScaler ([0,1] 범위)": MinMaxScaler,
    "RobustScaler (중앙값·IQR, 이상치에 강건)": RobustScaler,
    "MaxAbsScaler ([-1,1] 범위)": MaxAbsScaler,
    "스케일링 안 함": None,
}

FILL_METHODS = {
    "선형 보간 (권장)": "linear",
    "이전값 채움 (ffill)": "ffill",
    "이후값 채움 (bfill)": "bfill",
    "2차 보간": "quadratic",
}


def fill_missing(series: TimeSeries, method_label: str) -> TimeSeries:
    method = FILL_METHODS.get(method_label, "linear")
    if method in ("ffill", "bfill"):
        # darts fill_missing_values는 보간(interpolate) 계열만 받으므로
        # ffill/bfill은 pandas로 처리 후 재구성.
        # (pandas 2.x에서 fillna(method=...)는 폐기 → ffill()/bfill() 직접 사용)
        dfp = series.to_dataframe()
        dfp = dfp.ffill() if method == "ffill" else dfp.bfill()
        dfp = dfp.bfill().ffill()  # 양 끝에 남은 결측 보강
        return TimeSeries.from_times_and_values(series.time_index, dfp.values, columns=list(series.components))
    # method ∈ {"linear", "quadratic"} → darts fill_missing_values(fill="auto")는
    # pandas interpolate에 kwargs를 그대로 넘기므로 method를 전달해 실제로 구분한다.
    try:
        return fill_missing_values(series, fill="auto", method=method)
    except Exception:  # noqa: BLE001
        dfp = series.to_dataframe().interpolate(method=method, limit_direction="both")
        return TimeSeries.from_times_and_values(series.time_index, dfp.values, columns=list(series.components))


def scale_series(series: TimeSeries, scaler_label: str):
    """반환: (scaled_series, fitted_scaler 또는 None)."""
    cls = SCALERS.get(scaler_label, StandardScaler)
    if cls is None:
        return series, None
    scaler = Scaler(cls())
    scaled = scaler.fit_transform(series)
    return scaled, scaler


def apply_difference(series: TimeSeries, do_diff: bool) -> TimeSeries:
    """차분(추세 제거). 트리 계열 모델 외삽 약점 보완(3강)."""
    if not do_diff:
        return series
    try:
        return series.diff(n=1, periods=1, dropna=True)
    except Exception:  # noqa: BLE001
        return series


# 학습 구간을 정상만으로 재구성할 때 필요한 최소 정상 표본 수
_MIN_NORMAL_FOR_CLEAN_TRAIN = 20


def split_series(series: TimeSeries, labels: TimeSeries | None, train_ratio: float,
                 train_on_normal: bool = False):
    """
    시간 순서 보장 분할.
    Scorer는 train(가급적 정상 구간)으로 학습하고 test에서 점수를 낸다.

    반지도(semi-supervised) 전제: train은 '정상'이어야 한다. 순수 비율 분할은
    train에 이상이 섞일 수 있어, scorer가 이상을 정상으로 학습하면 탐지가 무너진다.
    train_on_normal=True이고 라벨이 있으면, train 구간 안의 라벨=0(정상) 표본만
    남겨 새 RangeIndex 위에 재구성한다(test는 그대로 두어 이상을 탐지 대상으로 남김).

    반환: (train, test, labels_test, n_train_dropped)
      n_train_dropped: train에서 제외된 이상 표본 수(0이면 미적용/제외 없음).
    """
    train, test = series.split_before(train_ratio)
    labels_test = labels.slice_intersect(test) if labels is not None else None
    n_train_dropped = 0

    if train_on_normal and labels is not None:
        lab_train = labels.slice_intersect(train).values().flatten()
        tvals = train.values()
        m = min(len(lab_train), len(tvals))
        mask = lab_train[:m] == 0
        n_normal = int(mask.sum())
        # 정상 표본이 충분할 때만 적용(너무 적으면 학습 자체가 불안정).
        if n_normal >= _MIN_NORMAL_FOR_CLEAN_TRAIN and n_normal < m:
            clean_vals = tvals[:m][mask]
            train = TimeSeries.from_times_and_values(
                pd.RangeIndex(len(clean_vals)), clean_vals, columns=list(series.components))
            n_train_dropped = m - n_normal

    return train, test, labels_test, n_train_dropped


@st.cache_data(show_spinner=False)
def run_preprocessing(_series: TimeSeries, fill_label: str, scaler_label: str,
                      do_diff: bool, train_ratio: float, _labels: TimeSeries | None,
                      cache_key: str, train_on_normal: bool = False) -> dict:
    """
    전처리 일괄 실행. cache_key는 캐시 무효화용(파일/설정 변경 감지).
    (_series/_labels 앞의 밑줄: st.cache_data가 TimeSeries를 해싱하지 않도록.)
    """
    filled = fill_missing(_series, fill_label)
    scaled, scaler = scale_series(filled, scaler_label)
    transformed = apply_difference(scaled, do_diff)
    train, test, labels_test, n_train_dropped = split_series(
        transformed, _labels, train_ratio, train_on_normal=train_on_normal)

    n_missing_before = int(np.isnan(_series.values()).sum())
    n_missing_after = int(np.isnan(filled.values()).sum())

    return {
        "processed": transformed,
        "train": train,
        "test": test,
        "labels_test": labels_test,
        "scaler": scaler,
        "n_missing_before": n_missing_before,
        "n_missing_after": n_missing_after,
        "diff_applied": do_diff,
        "n_train": len(train),
        "n_test": len(test),
        "n_train_dropped": n_train_dropped,
        "train_on_normal": train_on_normal,
    }
