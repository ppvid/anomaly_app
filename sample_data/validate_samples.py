"""
validate_samples.py
====================
예제 데이터 설계의 강건성 검증(시연 신뢰성 확보용). 단일 분할·단일 시드가 아니라:
  (1) 여러 시드로 같은 구조의 데이터를 재생성 → 전략별 지표 평균±표준편차
  (2) 이벤트 단위 평가(point-adjusted F1·이벤트 검출률) — 포인트 F1만이 아니라
  (3) 분할 비율(train 0.4/0.5/0.6) 민감도

실행:  python sample_data/validate_samples.py
"""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import generate_samples as gs  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score  # noqa: E402

from modules import detector as det  # noqa: E402
from modules import preprocessor as pp  # noqa: E402
from modules import data_loader as dl  # noqa: E402

SEG = {
    "pump": [(1110, 35, "bearing"), (1420, 30, "leak"), (1700, 25, "overheat")],
    "hvac": [(1080, 30, "overheat"), (1380, 32, "leak"), (1650, 28, "bearing")],
}
STRATS = [
    ("A·선형회귀+L2", "A. 예측오차 기반", dict(forecaster="선형회귀 (LinearRegression)", scorer_name="L2 노름 (Norm)")),
    ("B·Wasserstein", "B. 거리·분포 기반", dict(scorer_name="Wasserstein")),
    ("C·IForest", "C. 기계학습 탐지기", dict(pyod_name="Isolation Forest")),
    ("D·Kalman", "D. 필터링 기반", dict(filter_name="Kalman Filter")),
    ("E·STL", "E. 통계 (STL 잔차)", dict()),
]


def point_adjusted(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """TS 이상탐지 표준 point-adjust: 실제 이상 '구간' 안에서 1포인트라도 잡으면
    그 구간 전체를 맞춘 것으로 간주."""
    pa = y_pred.copy().astype(int)
    i, n = 0, len(y_true)
    while i < n:
        if y_true[i] == 1:
            j = i
            while j < n and y_true[j] == 1:
                j += 1
            if pa[i:j].any():
                pa[i:j] = 1
            i = j
        else:
            i += 1
    return pa


def event_detection_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """이상 '이벤트(연속 구간)' 중 1포인트라도 탐지된 비율."""
    pos = np.where(y_true > 0)[0]
    if len(pos) == 0:
        return float("nan")
    groups = np.split(pos, np.where(np.diff(pos) != 1)[0] + 1)
    hit = sum(1 for g in groups if y_pred[g].any())
    return hit / len(groups)


def run_once(df, strat_full, kw, train_ratio=0.5, q=0.90):
    feats = [c for c in df.columns if c not in ("datetime", "anomaly")]
    series = dl.build_series(df, feats)
    labels = dl.build_label_series(df, "anomaly")
    prep = pp.run_preprocessing(series, "선형 보간 (권장)", "StandardScaler (평균0·분산1, 권장)",
                                False, train_ratio, labels, cache_key=f"{id(df)}{train_ratio}")
    train, test, lt = prep["train"], prep["test"], prep["labels_test"]
    base = dict(forecaster="선형회귀 (LinearRegression)", scorer_name="L2 노름 (Norm)",
                pyod_name="Isolation Forest", filter_name="Kalman Filter",
                lags=20, window=12, stl_period=60, component_wise=False)
    base.update(kw)
    r = det.run_detection(train, test, strat_full, cache_key=f"{id(df)}{strat_full}{train_ratio}", **base)
    if r["error"]:
        return None
    su = det.collapse_score(r["score"])
    binr = det.apply_detector(su, "Quantile (분위수, 라벨 불필요)", q, 1.0, "OR (하나라도 이상이면 이상)")
    # 정렬
    lab = lt.slice_intersect(su)
    sc = su.slice_intersect(lab)
    bn = binr.slice_intersect(lab)
    y = lab.values().flatten().astype(int)
    s = sc.values().flatten()
    p = bn.values().flatten().astype(int)
    if len(np.unique(y)) < 2:
        return None
    pa = point_adjusted(y, p)
    return {
        "AUC_ROC": roc_auc_score(y, s),
        "AUC_PR": average_precision_score(y, s),
        "F1": f1_score(y, p, zero_division=0),
        "F1_PA": f1_score(y, pa, zero_division=0),
        "EventRecall": event_detection_rate(y, p),
    }


def agg(vals):
    a = np.array([v for v in vals if v is not None and np.isfinite(v)])
    return (np.mean(a), np.std(a)) if len(a) else (float("nan"), float("nan"))


def main():
    seeds = list(range(10))
    shipped = {"pump": 7, "hvac": 21}
    METRICS = ["AUC_ROC", "AUC_PR", "F1", "F1_PA", "EventRecall"]

    print("=" * 96)
    print(f"강건성 검증 — 시드 {len(seeds)}개 × 데이터 2종 × 전략 5개, train=0.5, q=0.90")
    print("=" * 96)
    for ds, seg in SEG.items():
        print(f"\n■ {ds}  (출하 시드={shipped[ds]})")
        print(f"  {'전략':16s} {'AUC-ROC':>14s} {'AUC-PR':>14s} {'F1':>14s} {'F1(PA)':>14s} {'이벤트검출':>12s}")
        # 시드별 데이터 미리 생성(전략 간 동일 데이터 공유)
        dfs = []
        for sd in seeds:
            old = sys.stdout
            sys.stdout = open(os.devnull, "w")
            df = gs.make_dataset(ds, sd, seg)
            sys.stdout.close(); sys.stdout = old
            dfs.append(df)
        for label, strat_full, kw in STRATS:
            acc = {m: [] for m in METRICS}
            for df in dfs:
                res = run_once(df, strat_full, kw)
                if res:
                    for m in METRICS:
                        acc[m].append(res[m])
            cells = []
            for m in METRICS:
                mu, sd = agg(acc[m])
                cells.append(f"{mu:.3f}±{sd:.3f}")
            print(f"  {label:16s} " + " ".join(f"{c:>14s}" for c in cells[:4]) + f" {cells[4]:>12s}")

    # 분할 비율 민감도 (출하 시드, 대표 전략 A·E)
    print("\n" + "=" * 96)
    print("분할 비율 민감도 — 출하 시드, q=0.90")
    print("=" * 96)
    for ds, seg in SEG.items():
        df = gs.make_dataset(ds, shipped[ds], seg)
        for label, strat_full, kw in [STRATS[0], STRATS[4]]:
            row = []
            for tr in (0.4, 0.5, 0.6):
                res = run_once(df, strat_full, kw, train_ratio=tr)
                row.append(f"tr={tr}: AUC={res['AUC_ROC']:.3f} F1={res['F1']:.3f}" if res else f"tr={tr}: -")
            print(f"  {ds:5s} {label:16s} | " + "  ".join(row))


if __name__ == "__main__":
    main()
