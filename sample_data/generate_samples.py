"""
generate_samples.py
===================
데모용 **합성(synthetic) 다변량 시계열** 생성기. 실제 SKAB 데이터의 한계
(이상 비율 35~70%·뒷부분 편중→기본 분위수 임계와 불일치)를 피하고,
기본 설정(분위수 임계 q=0.95)에서 AUC·F1이 또렷하게 잘 나오도록 설계했다.

설계 원칙
---------
- 학습 구간(앞 50%)은 **완전 정상** → 준지도 Scorer가 정상 패턴을 깨끗이 학습.
- 이상은 평가(뒤 50%) 구간에만, **전체의 ~2.5%(=평가구간의 ~5%)** 만 주입
  → 'test 상위 5%'를 잡는 기본 분위수 임계와 자연스럽게 맞음.
- 이상은 점 스파이크가 아니라 **다변량 상관 붕괴/레벨변화/진동 폭증** 등
  여러 채널에 동시에 나타나는 또렷한 패턴 → 거리·예측·기계학습 Scorer 모두 잘 잡음.

주의: 합성 데이터입니다. 실제 센서 기록이 아니라 교육·데모용입니다.
재생성:  python sample_data/generate_samples.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _normal_base(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """정상 가동 상태의 5채널 산업 센서 신호(상관구조 포함)."""
    t = np.arange(n)
    # 느린 운전 사이클(주기 ~240) + 미세 노이즈
    cycle = np.sin(2 * np.pi * t / 240.0)
    cycle2 = np.sin(2 * np.pi * t / 60.0)

    temperature = 70 + 4.0 * cycle + 0.6 * rng.standard_normal(n)          # ℃
    pressure = 4.0 + 0.25 * cycle + 0.05 * cycle2 + 0.04 * rng.standard_normal(n)  # bar
    vibration = 0.30 + 0.03 * np.abs(cycle2) + 0.02 * rng.standard_normal(n)       # accel RMS
    flow = 30 + 3.0 * cycle + 0.8 * rng.standard_normal(n)                 # m³/h
    # current 는 flow·temperature 와 상관 (정상이면 함께 움직임)
    current = 12 + 0.18 * (flow - 30) + 0.05 * (temperature - 70) + 0.15 * rng.standard_normal(n)  # A

    return pd.DataFrame({
        "Temperature": temperature,
        "Pressure": pressure,
        "Vibration": vibration,
        "FlowRate": flow,
        "Current": current,
    })


def _inject_anomalies(df: pd.DataFrame, segments: list[tuple], rng: np.random.Generator) -> np.ndarray:
    """segments: (start, length, kind) 목록. kind 별로 다변량 이상을 주입.
    반환: anomaly 라벨(0/1)."""
    n = len(df)
    label = np.zeros(n, dtype=int)
    for start, length, kind in segments:
        s, e = start, min(start + length, n)
        idx = np.arange(s, e)          # 위치 배열(라벨=위치) → .loc 길이 정확히 일치
        label[idx] = 1
        m = e - s
        # 핵심: 지속 구간 안에 '강한 변동'을 함께 넣는다. 매끈한 레벨변화만 주면
        # 필터(Kalman)·예측 모형이 새 레벨을 추종해 잔차가 사라지지만, 변동이 크면
        # 필터·예측·거리·분포·STL 어떤 전략이든 잔차/거리가 계속 커 잘 탐지된다.
        if kind == "bearing":         # 베어링 고장: 진동 폭증(요동) + 전류 상승(요동)
            df.loc[idx, "Vibration"] += 0.40 + 0.18 * rng.standard_normal(m)
            df.loc[idx, "Current"] += 2.5 + 0.6 * rng.standard_normal(m)
        elif kind == "leak":          # 누설: 압력 급강하 + 유량 강하 + 전류 상관 붕괴(+요동)
            df.loc[idx, "Pressure"] += -1.4 + 0.25 * rng.standard_normal(m)
            df.loc[idx, "FlowRate"] += -9.0 + 1.8 * rng.standard_normal(m)
            df.loc[idx, "Current"] += 1.8 + 0.5 * rng.standard_normal(m)  # flow↓인데 current↑ → 상관 붕괴
        elif kind == "overheat":      # 과열: 온도 급등(요동) + 진동 동반 상승(요동)
            ramp = np.linspace(3, 9, m)
            df.loc[idx, "Temperature"] += ramp + 0.9 * rng.standard_normal(m)
            df.loc[idx, "Vibration"] += 0.15 + 0.08 * rng.standard_normal(m)
    return label


def make_dataset(name: str, seed: int, segments: list[tuple], n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _normal_base(n, rng)
    label = _inject_anomalies(df, segments, rng)
    df = df.round(3)
    df.insert(0, "datetime", pd.date_range("2024-01-01", periods=n, freq="min"))
    df["anomaly"] = label
    rate = label.mean()
    test_rate = label[n // 2:].mean()
    print(f"[{name}] n={n}  전체이상={rate:.1%}  평가구간이상={test_rate:.1%}  "
          f"학습구간이상={label[:n // 2].mean():.1%}")
    return df


def main():
    here = __file__.rsplit("/", 1)[0]

    # 모든 이상은 평가(뒤 절반, idx>=1000) 구간에만. 그래프에서 또렷이 보이도록
    # 충분히 긴 연속 블록(25~35포인트)으로 구성. 단일 포인트 스파이크는 폭이 0이라
    # 음영이 안 보이므로 사용하지 않는다. (합쳐서 평가구간의 ~9%)
    pump = make_dataset(
        "demo_pump_bearing", seed=7,
        segments=[
            (1110, 35, "bearing"),
            (1420, 30, "leak"),
            (1700, 25, "overheat"),
        ],
    )
    pump.to_csv(f"{here}/demo_pump_bearing.csv", index=False)

    hvac = make_dataset(
        "demo_hvac_chiller", seed=21,
        segments=[
            (1080, 30, "overheat"),
            (1380, 32, "leak"),
            (1650, 28, "bearing"),
        ],
    )
    hvac.to_csv(f"{here}/demo_hvac_chiller.csv", index=False)


if __name__ == "__main__":
    main()
