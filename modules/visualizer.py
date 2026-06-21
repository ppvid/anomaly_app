"""
visualizer.py
=============
Plotly 시각화 모음. 강의록의 show_anomalies_from_scores(3단 패널) 스타일을 재현하고
평가 대시보드용 차트(ROC/PR/혼동행렬/롤링AUC/비교 히트맵)를 제공한다.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

C = {
    "sig": "#378ADD", "score": "#EF9F27", "det": "#E24B4A",
    "truth": "#1D9E75", "muted": "#888780", "purple": "#7F77DD",
}
PALETTE = ["#378ADD", "#1D9E75", "#E24B4A", "#EF9F27", "#7F77DD",
           "#D4537E", "#3FB6B2", "#B4B2A9"]

# 밝은 테마: 차트 배경을 흰색으로 두어 이상 구간(빨강 음영)이 잘 보이게 한다.
_BG = dict(plot_bgcolor="white", paper_bgcolor="white")
_GRID = "rgba(0,0,0,0.08)"  # 옅은 격자선

# 이상 구간 음영(흰 배경에서 또렷하게 보이도록).
# layer="above"로 그린다: Streamlit plotly 테마가 plot_bgcolor를 덮어쓰면 layer="below"
# 음영이 가려지는 문제가 있어, 트레이스 위에 반투명으로 얹어 항상 보이게 한다.
_SPAN_TRUTH = "rgba(226,75,74,0.20)"   # 실제 이상(라벨)
_SPAN_LAYER = "above"


def _x(display_index, ts):
    pos = np.asarray(ts.time_index).astype(int)
    pos = pos[(pos >= 0) & (pos < len(display_index))]
    return display_index[pos]


def _label_spans(labels, display_index):
    """라벨 시계열에서 연속된 이상 구간 [(start,end), ...] 추출 (배경 음영용)."""
    if labels is None:
        return []
    y = labels.values().flatten()
    pos = np.asarray(labels.time_index).astype(int)
    spans, s = [], None
    for i, v in enumerate(y):
        if v > 0 and s is None:
            s = pos[i]
        elif v <= 0 and s is not None:
            spans.append((s, pos[i - 1])); s = None
    if s is not None:
        spans.append((s, pos[-1]))
    out = []
    for a, b in spans:
        a = min(a, len(display_index) - 1); b = min(b, len(display_index) - 1)
        out.append((display_index[a], display_index[b]))
    return out


# ── 탭1: 다변량 원본 ──────────────────────────────────────────
def plot_multivariate(series, display_index, channels, labels=None, normalize=True):
    fig = go.Figure()
    df = series.to_dataframe()
    x = _x(display_index, series)
    for i, ch in enumerate(channels):
        v = df[ch].values.astype(float)
        if normalize:
            sd = np.nanstd(v) or 1.0
            v = (v - np.nanmean(v)) / sd
        fig.add_trace(go.Scatter(x=x, y=v, mode="lines", name=ch,
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=1.3)))
    for (a, b) in _label_spans(labels, display_index):
        fig.add_vrect(x0=a, x1=b, fillcolor=_SPAN_TRUTH, line_width=0, layer=_SPAN_LAYER)
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=0), **_BG,
                      yaxis_title=("표준화 값" if normalize else "값"))
    fig.update_xaxes(gridcolor=_GRID); fig.update_yaxes(gridcolor=_GRID)
    return fig


# ── 탭1: 채널별 나눠 보기(각 채널이 자기 행) ──────────────────
def plot_channels_stacked(series, display_index, channels, labels=None):
    """채널마다 별도 행(서브플롯)으로 그려 겹침 없이 한눈에 비교한다.
    각 행에 실제 이상 구간(라벨) 음영을 동일하게 표시한다."""
    n = max(1, len(channels))
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True,
                        vertical_spacing=min(0.06, 0.6 / n), subplot_titles=channels)
    df = series.to_dataframe()
    x = _x(display_index, series)
    spans = _label_spans(labels, display_index)
    for i, ch in enumerate(channels):
        v = df[ch].values.astype(float)
        fig.add_trace(go.Scatter(x=x, y=v, mode="lines", name=ch, showlegend=False,
                                 line=dict(color=PALETTE[i % len(PALETTE)], width=1.2)),
                      row=i + 1, col=1)
        for (a, b) in spans:
            fig.add_vrect(x0=a, x1=b, fillcolor=_SPAN_TRUTH, line_width=0,
                          layer=_SPAN_LAYER, row=i + 1, col=1)
    fig.update_layout(height=max(240, 135 * n), margin=dict(l=0, r=0, t=26, b=0),
                      hovermode="x unified", **_BG)
    fig.update_xaxes(gridcolor=_GRID); fig.update_yaxes(gridcolor=_GRID)
    fig.update_annotations(font_size=12)  # 서브플롯 제목(=채널명) 크기
    return fig


# ── 탭3: 신호 / 점수 / (실제 vs 탐지) 3단 패널 ────────────────
_C_TRUTH = "rgba(226,75,74,0.70)"   # 실제 이상 = 빨강 블록
_C_DET = "rgba(55,138,221,0.70)"    # 탐지됨 = 파랑 블록


def _lane_trace(spans, y0, y1, color, name, showlegend=True):
    """구간 목록을 한 레인(y0~y1)에 채워진 블록(채워진 다각형)으로 그리는 트레이스.
    shape가 아니라 실제 트레이스라 x축 자동범위에 반영된다(빈 패널 버그 방지)."""
    xs, ys = [], []
    for (a, b) in spans:
        xs += [a, a, b, b, None]
        ys += [y0, y1, y1, y0, None]
    return go.Scatter(x=xs, y=ys, fill="toself", mode="lines", line=dict(width=0),
                      fillcolor=color, name=name, showlegend=showlegend, hoverinfo="skip")


def plot_anomaly_result(signal, score, binary, display_index, labels=None):
    """3단 패널.
    1) 대표 신호 + 실제 이상 구간(빨강 음영)
    2) 이상 점수 + 실제 이상 구간(빨강 음영)
    3) '실제 이상'(위 레인)과 '탐지됨'(아래 레인)을 블록으로 분리 표시.
       같은 시각에 위·아래가 겹치면 정탐, 빨강만이면 놓침(미탐), 파랑만이면 오탐.
    """
    has_truth = labels is not None
    titles = ("대표 신호 + 실제 이상 구간(빨강 음영)", "이상 점수",
              "실제 이상(위) vs 탐지됨(아래)" if has_truth else "탐지된 이상 구간")
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.09,
                        row_heights=[0.40, 0.33, 0.27], subplot_titles=titles)

    truth_spans = _label_spans(labels, display_index) if has_truth else []
    det_spans = _label_spans(binary, display_index)

    # 1) 신호
    xs = _x(display_index, signal)
    fig.add_trace(go.Scatter(x=xs, y=signal.values().flatten(), mode="lines",
                             line=dict(color=C["sig"], width=1), name="신호",
                             showlegend=False), row=1, col=1)
    for (a, b) in truth_spans:
        fig.add_vrect(x0=a, x1=b, fillcolor=_SPAN_TRUTH, line_width=0, row=1, col=1)

    # 2) 점수 (실제 이상 음영을 같이 깔아 점수가 그 구간에서 솟는지 확인)
    xsc = _x(display_index, score)
    fig.add_trace(go.Scatter(x=xsc, y=score.values().flatten(), mode="lines",
                             line=dict(color=C["score"], width=1.2), name="이상 점수",
                             showlegend=False), row=2, col=1)
    for (a, b) in truth_spans:
        fig.add_vrect(x0=a, x1=b, fillcolor=_SPAN_TRUTH, line_width=0, row=2, col=1)

    # 3) 실제 vs 탐지 — 두 레인 블록 (shape 대신 채워진 트레이스 → x축 자동범위 반영)
    if has_truth:
        fig.add_trace(_lane_trace(truth_spans, 0.55, 0.95, _C_TRUTH, "실제 이상"), row=3, col=1)
        fig.add_trace(_lane_trace(det_spans, 0.05, 0.45, _C_DET, "탐지됨"), row=3, col=1)
        fig.update_yaxes(range=[0, 1], tickvals=[0.25, 0.75],
                         ticktext=["탐지됨", "실제 이상"], row=3, col=1)
    else:
        fig.add_trace(_lane_trace(det_spans, 0.2, 0.8, _C_DET, "탐지됨"), row=3, col=1)
        fig.update_yaxes(range=[0, 1], tickvals=[0.5], ticktext=["탐지됨"], row=3, col=1)

    fig.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0), hovermode="x unified",
                      legend=dict(orientation="h", y=1.05, x=0), **_BG)
    # 세 패널의 x축을 강제로 같은 범위로 묶는다(레인 패널이 따로 노는 문제 방지).
    fig.update_xaxes(gridcolor=_GRID, matches="x")
    fig.update_yaxes(gridcolor=_GRID, row=1, col=1)
    fig.update_yaxes(gridcolor=_GRID, row=2, col=1)
    return fig


# ── 평가: ROC / PR ────────────────────────────────────────────
def plot_roc(fpr, tpr, auc):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", line=dict(color=C["det"], width=2),
                             name=f"ROC (AUC={auc})", fill="tozeroy",
                             fillcolor="rgba(226,75,74,0.1)"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(color="rgba(0,0,0,0.3)", dash="dash"), showlegend=False))
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), **_BG,
                      xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
                      legend=dict(x=0.4, y=0.1))
    return fig


def plot_pr(rec, prec, ap):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rec, y=prec, mode="lines", line=dict(color=C["sig"], width=2),
                             name=f"PR (AP={ap})", fill="tozeroy", fillcolor="rgba(55,138,221,0.1)"))
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), **_BG,
                      xaxis_title="Recall", yaxis_title="Precision", legend=dict(x=0.05, y=0.1))
    return fig


def plot_confusion(conf):
    z = [[conf["TN"], conf["FP"]], [conf["FN"], conf["TP"]]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["예측: 정상", "예측: 이상"], y=["실제: 정상", "실제: 이상"],
        text=[[f"TN<br>{conf['TN']}", f"FP<br>{conf['FP']}"],
              [f"FN<br>{conf['FN']}", f"TP<br>{conf['TP']}"]],
        texttemplate="%{text}", colorscale="Blues", showscale=False))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), **_BG)
    return fig


def plot_score_hist(scores):
    fig = go.Figure(go.Histogram(x=scores, nbinsx=40, marker_color=C["score"], opacity=0.85))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), **_BG,
                      xaxis_title="이상 점수", yaxis_title="빈도")
    return fig


def plot_rolling_auc(centers, aucs, display_index):
    x = [display_index[min(c, len(display_index) - 1)] for c in centers]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=aucs, mode="lines+markers",
                             line=dict(color=C["purple"], width=2),
                             marker=dict(size=8)))
    fig.add_hline(y=0.5, line_dash="dash", line_color="rgba(226,75,74,0.6)")
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), **_BG,
                      yaxis_title="구간별 AUC", yaxis_range=[0, 1])
    return fig


# ── 탭5: 전략 비교 히트맵 ─────────────────────────────────────
def plot_comparison_heatmap(df: pd.DataFrame, metric_cols):
    z, labels = [], []
    for col in metric_cols:
        vals = pd.to_numeric(df[col], errors="coerce").values
        finite = vals[np.isfinite(vals)]
        if len(finite) >= 2 and finite.max() != finite.min():
            norm = (vals - np.nanmin(finite)) / (np.nanmax(finite) - np.nanmin(finite))
        else:
            norm = np.zeros_like(vals)
        z.append(norm); labels.append([f"{v:.3f}" if np.isfinite(v) else "—" for v in vals])
    fig = go.Figure(go.Heatmap(
        z=z, x=list(df.index), y=metric_cols, text=labels, texttemplate="%{text}",
        colorscale="RdYlGn_r", showscale=True, colorbar=dict(title="상대값")))
    fig.update_layout(height=80 + 45 * len(metric_cols), margin=dict(l=0, r=0, t=10, b=0), **_BG)
    return fig
