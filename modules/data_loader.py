"""
data_loader.py
==============
임의의 다변량 시계열 CSV를 받아 Darts TimeSeries로 변환한다.

설계 원칙
---------
- 모델링용 시계열은 **정수 RangeIndex** 위에 만든다.
  센서 데이터처럼 표본 간격이 불규칙하면 datetime freq 추론이 실패하는데,
  이상탐지는 달력 정보가 아니라 '순서'만 필요하므로 RangeIndex가 가장 견고하다.
- 화면 표시용 x축(display_index)은 원본 datetime을 그대로 보존한다.
  → 모델은 freq 문제에서 자유롭고, 그래프엔 실제 시각이 찍힌다.
- 라벨(정상 0 / 이상 1) 컬럼을 자동 감지해 지도/비지도 평가를 분기한다.
"""

from __future__ import annotations

from io import BytesIO

import chardet
import numpy as np
import pandas as pd
import streamlit as st
from darts import TimeSeries


# 라벨 컬럼으로 의심할 이름 키워드
_LABEL_NAME_HINTS = ("anomaly", "label", "target", "class", "changepoint", "is_anomaly", "y", "fault")


# ── 인코딩 · 구분자 감지 ──────────────────────────────────────
def detect_encoding(file_bytes: bytes) -> str:
    result = chardet.detect(file_bytes)
    enc = (result.get("encoding") or "utf-8")
    if enc.lower() in ("ascii", "unknown"):
        enc = "utf-8"
    return enc


def try_read_csv(file_bytes: bytes) -> tuple[pd.DataFrame, str, str]:
    """인코딩과 구분자를 자동 추정하여 DataFrame을 읽는다."""
    enc_guess = detect_encoding(file_bytes)
    last_err = None
    for enc in list(dict.fromkeys([enc_guess, "utf-8", "cp949", "euc-kr", "latin1"])):
        try:
            # sep=None + engine="python" → 구분자(',' ';' '\t' 등) 자동 추정
            df = pd.read_csv(BytesIO(file_bytes), encoding=enc, sep=None, engine="python")
            if df.shape[1] >= 1:
                # 추정된 구분자 표기 (csv.Sniffer 결과)
                sep = _sniff_sep(file_bytes, enc)
                return df, enc, sep
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
    raise ValueError(f"CSV를 읽을 수 없습니다. 인코딩/구분자를 확인하세요. ({last_err})")


def _sniff_sep(file_bytes: bytes, enc: str) -> str:
    import csv

    try:
        sample = file_bytes[:4096].decode(enc, errors="ignore")
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(dialect.delimiter, dialect.delimiter)
    except Exception:  # noqa: BLE001
        return "comma"


# ── 컬럼 역할 자동 감지 ───────────────────────────────────────
def detect_datetime_column(df: pd.DataFrame) -> str | None:
    """문자열/object 컬럼 중 날짜로 파싱되는 비율이 가장 높은 컬럼."""
    best_col, best_rate = None, 0.0
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            continue
        try:
            converted = pd.to_datetime(df[col], errors="coerce")
            rate = converted.notna().mean()
            if rate > 0.8 and rate > best_rate:
                best_rate, best_col = rate, col
        except Exception:  # noqa: BLE001
            continue
    return best_col


def _is_binary_series(s: pd.Series) -> bool:
    vals = pd.to_numeric(s, errors="coerce").dropna().unique()
    if len(vals) == 0:
        return False
    return set(np.unique(vals)).issubset({0, 1, 0.0, 1.0})


def detect_label_columns(df: pd.DataFrame, datetime_col: str | None) -> list[str]:
    """
    라벨(정답) 후보 컬럼 감지.
    - 이름에 anomaly/label/target/changepoint 등이 포함되거나
    - 0/1 만으로 이루어진 이진 컬럼
    """
    labels: list[str] = []
    for col in df.columns:
        if col == datetime_col:
            continue
        name_hit = any(h in str(col).lower() for h in _LABEL_NAME_HINTS)
        binary_hit = pd.api.types.is_numeric_dtype(df[col]) and _is_binary_series(df[col])
        if name_hit or binary_hit:
            labels.append(col)
    return labels


def get_feature_columns(df: pd.DataFrame, datetime_col: str | None, label_cols: list[str]) -> list[str]:
    """수치형이면서 datetime/라벨이 아닌 컬럼 = 분석 대상 피처."""
    feats = []
    for col in df.columns:
        if col == datetime_col or col in label_cols:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feats.append(col)
        else:
            # 숫자로 강제 변환 가능하면 피처로 인정
            if pd.to_numeric(df[col], errors="coerce").notna().mean() > 0.8:
                feats.append(col)
    return feats


# ── TimeSeries 빌드 ───────────────────────────────────────────
def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    return out


def build_series(df: pd.DataFrame, feature_cols: list[str]) -> TimeSeries:
    """피처들을 정수 RangeIndex 기반 다변량 TimeSeries로 변환."""
    values = _coerce_numeric(df, feature_cols).values.astype(float)
    return TimeSeries.from_times_and_values(
        times=pd.RangeIndex(len(values)),
        values=values,
        columns=feature_cols,
    )


def build_label_series(df: pd.DataFrame, label_col: str) -> TimeSeries:
    """라벨 컬럼을 0/1 단변량 TimeSeries로 변환 (RangeIndex 정렬)."""
    vals = pd.to_numeric(df[label_col], errors="coerce").fillna(0).values.astype(float)
    vals = (vals > 0).astype(float).reshape(-1, 1)
    return TimeSeries.from_times_and_values(
        times=pd.RangeIndex(len(vals)),
        values=vals,
        columns=[label_col],
    )


def build_display_index(df: pd.DataFrame, datetime_col: str | None) -> np.ndarray:
    """그래프 x축용 인덱스. datetime이 있으면 그것을, 없으면 정수."""
    if datetime_col is not None:
        dt = pd.to_datetime(df[datetime_col], errors="coerce")
        if dt.notna().mean() > 0.5:
            return dt.values
    return np.arange(len(df))


@st.cache_data(show_spinner=False)
def load_and_parse(file_bytes: bytes, datetime_col: str | None,
                   feature_cols: list[str], label_col: str | None) -> dict:
    """
    업로드 파일을 파싱해 모델링용/표시용 데이터를 모두 반환.
    @st.cache_data: file_bytes가 바뀌면(=새 파일 업로드) 자동 재계산된다.
    """
    df, enc, sep = try_read_csv(file_bytes)

    series = build_series(df, feature_cols)
    labels = build_label_series(df, label_col) if label_col else None
    display_index = build_display_index(df, datetime_col)

    feat_df = _coerce_numeric(df, feature_cols)
    n_total = len(df)
    n_missing = int(feat_df.isna().sum().sum())
    cells = n_total * max(1, len(feature_cols))

    return {
        "series": series,
        "labels": labels,
        "display_index": display_index,
        "feature_cols": feature_cols,
        "label_col": label_col,
        "has_labels": label_col is not None,
        "encoding": enc,
        "separator": sep,
        "n_total": n_total,
        "n_features": len(feature_cols),
        "n_missing": n_missing,
        "missing_rate": (n_missing / cells) if cells else 0.0,
        "anomaly_rate": (float(labels.values().mean()) if labels is not None else None),
    }


def display_slice(display_index: np.ndarray, ts: TimeSeries) -> np.ndarray:
    """TimeSeries의 정수 시점들을 표시용 인덱스로 매핑."""
    pos = np.asarray(ts.time_index).astype(int)
    pos = pos[(pos >= 0) & (pos < len(display_index))]
    return display_index[pos]
