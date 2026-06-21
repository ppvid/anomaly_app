"""
detector.py
===========
이상탐지 엔진. 강의록 14강의 Scorer → Detector → Aggregator 구조를 그대로 구현.

전략(점수를 만드는 방식)
------------------------
A. 예측오차 기반   : 예측모형(2·3강)이 '정상이라면 이 값' 을 예측 → 잔차를 Scorer가 점수화
                     (ForecastingAnomalyModel)
B. 거리·분포 기반  : 예측 없이 윈도우 조각을 직접 점수화 (KMeansScorer / WassersteinScorer)
C. 기계학습 탐지기 : Isolation Forest / One-Class SVM (PyODScorer)  ← 14강 '기계학습 방법'
D. 필터링 기반     : 신호를 매끄럽게 다듬은 기대선과의 차이 (FilteringAnomalyModel)
E. 통계(STL 잔차)  : STL 분해 후 잔차 크기로 점수                     ← 14강 '통계적 방법'

공통 후단: Detector(점수→0/1) → (다변량) Aggregator(여러 채널 0/1 → 단일 플래그)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from darts import TimeSeries
from darts.ad import (
    AndAggregator,
    FilteringAnomalyModel,
    ForecastingAnomalyModel,
    KMeansScorer,
    NormScorer,
    OrAggregator,
    PyODScorer,
    QuantileDetector,
    ThresholdDetector,
    WassersteinScorer,
)
from darts.models import (
    GaussianProcessFilter,
    KalmanFilter,
    LinearRegressionModel,
    MovingAverageFilter,
    RandomForest,
)

# 선택 의존성(없어도 앱은 동작)
try:
    from darts.models import LightGBMModel
    _HAS_LGBM = True
except Exception:  # noqa: BLE001
    _HAS_LGBM = False

try:
    from darts.models import AutoARIMA
    _HAS_ARIMA = True
except Exception:  # noqa: BLE001
    _HAS_ARIMA = False

try:
    from pyod.models.iforest import IForest
    from pyod.models.ocsvm import OCSVM
    _HAS_PYOD = True
except Exception:  # noqa: BLE001
    _HAS_PYOD = False


STRATEGIES = ["A. 예측오차 기반", "B. 거리·분포 기반", "C. 기계학습 탐지기",
              "D. 필터링 기반", "E. 통계 (STL 잔차)"]

# 전략 A 예측 엔진 (GFM=다변량 네이티브, UNI=단변량→컴포넌트별 적용)
FORECASTERS_GFM = ["선형회귀 (LinearRegression)", "랜덤포레스트 (RandomForest)"]
if _HAS_LGBM:
    FORECASTERS_GFM.append("LightGBM")
FORECASTERS_UNI = ["AutoARIMA (통계, 느림)"] if _HAS_ARIMA else []

SCORERS_RESIDUAL = ["L2 노름 (Norm)", "KMeans", "Wasserstein"]
SCORERS_DIRECT = ["KMeans", "Wasserstein"]
PYOD_MODELS = (["Isolation Forest", "One-Class SVM"] if _HAS_PYOD else [])
FILTERS = ["이동평균 필터 (MovingAverage)", "Kalman Filter", "Gaussian Process"]

DETECTORS = ["Quantile (분위수, 라벨 불필요)", "Threshold (절대 임계)"]
AGGREGATORS = ["OR (하나라도 이상이면 이상)", "AND (모두 이상이어야 이상)"]


# ── 빌더들 ────────────────────────────────────────────────────
def _build_forecaster(name: str, lags: int):
    if name.startswith("선형회귀"):
        return LinearRegressionModel(lags=lags), "GFM"
    if name.startswith("랜덤포레스트"):
        return RandomForest(lags=lags), "GFM"
    if name == "LightGBM":
        return LightGBMModel(lags=lags, verbose=-1), "GFM"
    if name.startswith("AutoARIMA"):
        return AutoARIMA(), "UNI"
    raise ValueError(f"알 수 없는 예측 엔진: {name}")


def _build_scorer(name: str, window: int, component_wise: bool = False):
    if name.startswith("L2"):
        return NormScorer(ord=2, component_wise=component_wise)
    if name == "KMeans":
        return KMeansScorer(window=window, k=4, component_wise=component_wise)
    if name == "Wasserstein":
        return WassersteinScorer(window=max(2, window), component_wise=component_wise)
    raise ValueError(f"알 수 없는 Scorer: {name}")


def _build_pyod(name: str, window: int, component_wise: bool = False):
    model = IForest() if name.startswith("Isolation") else OCSVM()
    return PyODScorer(model=model, window=window, component_wise=component_wise)


def _build_filter(name: str, window: int, n_components: int):
    """반환: (filter, needs_training)."""
    if name.startswith("이동평균"):
        return MovingAverageFilter(window=window), False
    if name.startswith("Kalman"):
        return KalmanFilter(dim_x=max(1, n_components)), True
    return GaussianProcessFilter(), True


# ── 컴포넌트별(단변량 LFM, 예: AutoARIMA) 예측 잔차 점수 ──────
def _lfm_componentwise_score(train, test, fc_name, lags):
    """
    단변량 지역모형(AutoARIMA 등)은 GFM이 아니라 ForecastingAnomalyModel에
    넣을 수 없으므로, 각 채널에 historical_forecasts(백테스팅)를 돌려
    |실제값 - 예측값| 잔차를 직접 이상 점수로 사용한다. 채널 평균으로 단일화.
    """
    comp_scores = []
    times_ref = None
    for comp in train.components:
        model, _ = _build_forecaster(fc_name, lags)
        tr_c = train[comp]
        full_c = tr_c.append(test[comp])
        model.fit(tr_c)
        hf = model.historical_forecasts(
            full_c, start=len(tr_c), retrain=False,
            forecast_horizon=1, stride=1, verbose=False,
        )
        actual = test[comp].slice_intersect(hf)
        pred = hf.slice_intersect(actual)
        resid = np.abs(actual.values().flatten() - pred.values().flatten())
        comp_scores.append(resid)
        times_ref = actual.time_index
    n = min(len(s) for s in comp_scores)
    arr = np.mean([s[-n:] for s in comp_scores], axis=0).reshape(-1, 1)
    return TimeSeries.from_times_and_values(times_ref[-n:], arr, columns=["score"])


# ── STL 잔차 점수 ─────────────────────────────────────────────
def _stl_residual_score(train, test, period: int):
    """각 채널 STL 분해 → 잔차 크기를 train 기준으로 표준화 → 채널 평균."""
    from statsmodels.tsa.seasonal import STL

    full = train.append(test)
    df = full.to_dataframe()
    n_train = len(train)
    comp_scores = []
    for col in df.columns:
        x = df[col].interpolate(limit_direction="both").values
        try:
            res = STL(x, period=max(2, period), robust=True).fit().resid
        except Exception:  # noqa: BLE001
            # STL 실패 시 이동평균 잔차로 대체
            s = pd.Series(x)
            res = (s - s.rolling(max(2, period), min_periods=1, center=True).mean()).values
        sigma = np.std(res[:n_train]) or 1.0
        comp_scores.append(np.abs(res) / sigma)
    score_full = np.mean(comp_scores, axis=0)
    score_test = score_full[n_train:].reshape(-1, 1)
    return TimeSeries.from_times_and_values(test.time_index, score_test, columns=["score"])


# ── 점수 → 이진 → 종합 ────────────────────────────────────────
def _build_detector(name: str, q_high: float, thr: float):
    if name.startswith("Quantile"):
        return QuantileDetector(high_quantile=q_high)
    return ThresholdDetector(high_threshold=thr)


def apply_detector(score: TimeSeries, detector_name: str, q_high: float, thr: float,
                   aggregator_name: str) -> TimeSeries:
    """점수 시계열 → 0/1 이진 시계열. 다변량 점수면 Aggregator로 단일화."""
    det = _build_detector(detector_name, q_high, thr)
    if detector_name.startswith("Quantile"):
        det.fit(score)
    binary = det.detect(score)
    if binary.n_components > 1:
        agg = OrAggregator() if aggregator_name.startswith("OR") else AndAggregator()
        binary = agg.predict(binary)
    return binary


def collapse_score(score: TimeSeries, method: str = "mean") -> TimeSeries:
    """채널별(다변량) 점수를 표시·AUC용 단변량 점수로 축약.

    method="mean": 채널 평균. 전역(여러 채널 동시) 이상에 자연스럽다.
    method="max" : 채널 최댓값. 한 채널에만 국한된 점·국소 이상이 평균으로
                   희석되지 않아 점/국소 이상 탐지에 유리하다.
    """
    if score.n_components == 1:
        return score
    vals = score.values()
    arr = (np.nanmax(vals, axis=1) if method == "max"
           else np.nanmean(vals, axis=1)).reshape(-1, 1)
    return TimeSeries.from_times_and_values(score.time_index, arr, columns=["score"])


# ── 통합 실행 ────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def run_detection(_train: TimeSeries, _test: TimeSeries, strategy: str,
                  forecaster: str, scorer_name: str, pyod_name: str,
                  filter_name: str, lags: int, window: int, stl_period: int,
                  cache_key: str, component_wise: bool = False) -> dict:
    """
    선택 전략으로 이상 점수를 계산. cache_key로 캐시 무효화.
    반환: anomaly_score(TimeSeries, 단변량), strategy_desc, error
    """
    try:
        if strategy.startswith("A"):
            model, kind = _build_forecaster(forecaster, lags)
            if kind == "UNI":
                # AutoARIMA 등 단변량 지역모형 → 백테스팅 잔차 방식
                score = _lfm_componentwise_score(_train, _test, forecaster, lags)
                desc = f"예측오차(통계): {forecaster} 잔차"
            else:
                scorer = _build_scorer(scorer_name, window)
                am = ForecastingAnomalyModel(model=model, scorer=scorer)
                am.fit(_train, allow_model_training=True)
                score = am.score(_test)
                desc = f"예측오차: {forecaster} + {scorer_name}"

        elif strategy.startswith("B"):
            scorer = _build_scorer(scorer_name if scorer_name in SCORERS_DIRECT else "KMeans",
                                   window, component_wise=component_wise)
            scorer.fit(_train)
            score = scorer.score(_test)
            cw = " · 채널별" if component_wise else ""
            desc = f"거리·분포: {scorer_name} (window={window}){cw}"

        elif strategy.startswith("C"):
            scorer = _build_pyod(pyod_name, window, component_wise=component_wise)
            scorer.fit(_train)
            score = scorer.score(_test)
            cw = " · 채널별" if component_wise else ""
            desc = f"기계학습: {pyod_name} (window={window}){cw}"

        elif strategy.startswith("D"):
            filt, needs_training = _build_filter(filter_name, window, _train.n_components)
            am = FilteringAnomalyModel(model=filt, scorer=NormScorer(ord=2))
            am.fit(_train, allow_model_training=needs_training)
            score = am.score(_test)
            desc = f"필터링: {filter_name} + Norm"

        else:  # E. STL
            score = _stl_residual_score(_train, _test, stl_period)
            desc = f"통계(STL 잔차, period={stl_period})"

        return {"score": score, "desc": desc, "error": None}

    except Exception as e:  # noqa: BLE001
        return {"score": None, "desc": strategy, "error": str(e)}
