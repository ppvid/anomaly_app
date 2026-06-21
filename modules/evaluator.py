"""
evaluator.py
============
탐지 결과 평가. 라벨 유무에 따라 자동 분기한다.

라벨 있음 : AUC-ROC, AUC-PR, Precision/Recall/F1/Accuracy, 혼동행렬
라벨 없음 : 점수 분포·임계값 스윕 등 비지도 진단
백테스팅  : 시간 구간을 굴려가며 구간별 AUC를 추적(탐지 안정성),
            전략 A는 예측엔진 자체의 historical_forecasts 정확도(MAE/MAPE)도 평가
"""

from __future__ import annotations

import numpy as np
from darts import TimeSeries
from darts.ad.utils import (
    eval_metric_from_binary_prediction,
    eval_metric_from_scores,
)


def _align(a: TimeSeries, b: TimeSeries) -> tuple[TimeSeries, TimeSeries]:
    aa = a.slice_intersect(b)
    bb = b.slice_intersect(aa)
    return aa, bb


def _both_classes(labels: TimeSeries) -> bool:
    v = labels.values().flatten()
    return len(np.unique(v)) >= 2


# ── 라벨 기반 평가 ────────────────────────────────────────────
def eval_with_labels(score: TimeSeries, binary: TimeSeries, labels: TimeSeries) -> dict:
    out: dict = {}
    lab_s, sc = _align(labels, score)
    if not _both_classes(lab_s):
        out["warning"] = "평가 구간에 정상/이상 중 한 종류만 있어 AUC를 계산할 수 없습니다."
    else:
        try:
            out["AUC_ROC"] = round(float(np.mean(
                eval_metric_from_scores(anomalies=lab_s, pred_scores=sc, metric="AUC_ROC"))), 4)
            out["AUC_PR"] = round(float(np.mean(
                eval_metric_from_scores(anomalies=lab_s, pred_scores=sc, metric="AUC_PR"))), 4)
        except Exception as e:  # noqa: BLE001
            out["warning"] = f"AUC 계산 실패: {e}"

    lab_b, bin_b = _align(labels, binary)
    for metric in ("f1", "precision", "recall", "accuracy"):
        try:
            out[metric] = round(float(np.mean(
                eval_metric_from_binary_prediction(anomalies=lab_b,
                                                   pred_anomalies=bin_b, metric=metric))), 4)
        except Exception:  # noqa: BLE001
            out[metric] = None

    # 혼동행렬
    yt = lab_b.values().flatten().astype(int)
    yp = bin_b.values().flatten().astype(int)
    out["confusion"] = {
        "TP": int(np.sum((yt == 1) & (yp == 1))),
        "FP": int(np.sum((yt == 0) & (yp == 1))),
        "FN": int(np.sum((yt == 1) & (yp == 0))),
        "TN": int(np.sum((yt == 0) & (yp == 0))),
    }
    return out


def roc_curve_points(score: TimeSeries, labels: TimeSeries):
    """ROC 곡선용 (fpr, tpr) 좌표."""
    from sklearn.metrics import roc_curve

    lab, sc = _align(labels, score)
    if not _both_classes(lab):
        return None
    s = sc.values().flatten()
    y = lab.values().flatten().astype(int)
    fpr, tpr, _ = roc_curve(y, s)
    return fpr, tpr


def pr_curve_points(score: TimeSeries, labels: TimeSeries):
    from sklearn.metrics import precision_recall_curve

    lab, sc = _align(labels, score)
    if not _both_classes(lab):
        return None
    s = sc.values().flatten()
    y = lab.values().flatten().astype(int)
    prec, rec, _ = precision_recall_curve(y, s)
    return rec, prec


# ── 비지도 진단 ───────────────────────────────────────────────
def eval_unsupervised(score: TimeSeries, thresholds: int = 20) -> dict:
    s = score.values().flatten()
    s = s[~np.isnan(s)]
    qs = np.linspace(0.80, 0.99, thresholds)
    sweep = [(float(q), int(np.sum(s >= np.quantile(s, q)))) for q in qs]
    return {
        "scores": s,
        "mean": round(float(np.mean(s)), 4),
        "std": round(float(np.std(s)), 4),
        "max": round(float(np.max(s)), 4),
        "sweep": sweep,
    }


# ── 백테스팅: 구간별 롤링 AUC (탐지 안정성) ───────────────────
def rolling_auc(score: TimeSeries, labels: TimeSeries, n_windows: int = 6):
    """test 구간을 n등분해 구간별 AUC를 계산 → 시점에 따른 탐지 일관성 확인."""
    lab, sc = _align(labels, score)
    s = sc.values().flatten()
    y = lab.values().flatten().astype(int)
    n = len(s)
    if n < n_windows * 5:
        n_windows = max(2, n // 5)
    from sklearn.metrics import roc_auc_score

    edges = np.linspace(0, n, n_windows + 1).astype(int)
    centers, aucs = [], []
    for i in range(n_windows):
        a, b = edges[i], edges[i + 1]
        ys, ss = y[a:b], s[a:b]
        centers.append((a + b) // 2)
        if len(np.unique(ys)) >= 2:
            aucs.append(float(roc_auc_score(ys, ss)))
        else:
            aucs.append(np.nan)
    return centers, aucs


# ── 백테스팅: 예측엔진 정확도 (전략 A 전용) ───────────────────
def backtest_forecaster(train: TimeSeries, test: TimeSeries, forecaster_name: str, lags: int) -> dict:
    """historical_forecasts로 예측엔진의 1-step 정확도(MAE/RMSE) 측정.
    (스케일링된 데이터는 0 부근 값 때문에 MAPE가 불안정하므로 MAE/RMSE 사용.)"""
    from darts.metrics import mae, rmse

    from modules.detector import _build_forecaster  # 지역 임포트(순환 방지)

    try:
        model, kind = _build_forecaster(forecaster_name, lags)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}

    full = train.append(test)
    try:
        if kind == "GFM":
            model.fit(train)
            hf = model.historical_forecasts(full, start=len(train), retrain=False,
                                            forecast_horizon=1, stride=1, verbose=False)
            actual = test.slice_intersect(hf)
            pred = hf.slice_intersect(actual)
            return {
                "MAE": round(float(np.mean(mae(actual, pred))), 4),
                "RMSE": round(float(np.mean(rmse(actual, pred))), 4),
                "error": None,
            }
        c0 = train.components[0]
        model.fit(train[c0])
        hf = model.historical_forecasts(full[c0], start=len(train), retrain=False,
                                        forecast_horizon=1, stride=1, verbose=False)
        actual = test[c0].slice_intersect(hf)
        pred = hf.slice_intersect(actual)
        return {
            "MAE": round(float(mae(actual, pred)), 4),
            "RMSE": round(float(rmse(actual, pred)), 4),
            "note": f"단변량 모형 → 첫 채널({c0}) 기준",
            "error": None,
        }
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
