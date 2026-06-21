"""
다변량 시계열 이상탐지 대시보드
================================
임의의 다변량 시계열 CSV를 업로드 → 자동 분석 → 이상탐지 → 평가까지 한 화면에서.
강의록(시계열 분석: 예측·분해·이상탐지·평가)을 그대로 동작하는 웹앱으로 옮긴 결과물.

UI 원칙
-------
- 사이드바: 파일 업로드 + 컬럼 선택만(데이터 입력 전용).
- 전처리/탐지 설정은 각각 ② 전처리 · ③ 이상탐지 탭 안에 둔다(설정과 결과를 한 곳에).
- 학습 구간은 고정(0.5 + 라벨이 있으면 정상 구간 학습)이라 사용자가 신경 쓸 필요 없다.

실행:  streamlit run app.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from modules import data_loader as dl
from modules import detector as det
from modules import evaluator as ev
from modules import preprocessor as pp
from modules import visualizer as vz

st.set_page_config(page_title="다변량 시계열 이상탐지", layout="wide", page_icon="📈")

SAMPLE_DIR = Path(__file__).parent / "sample_data"

# 학습 구간은 고정값으로 둔다(앞 50%를 정상 학습 구간으로 사용. 예제 데이터도 이 전제로 설계됨).
TRAIN_RATIO = 0.5


# ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def inspect_columns(file_bytes: bytes) -> dict:
    df, enc, sep = dl.try_read_csv(file_bytes)
    dtc = dl.detect_datetime_column(df)
    labels = dl.detect_label_columns(df, dtc)
    feats = dl.get_feature_columns(df, dtc, labels)
    return {"columns": list(df.columns), "datetime": dtc, "labels": labels,
            "features": feats, "encoding": enc, "separator": sep, "n_rows": len(df)}


def file_sig(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()[:10]


def page_intro(step: int, title: str, body: str) -> None:
    """각 탭 상단 안내. '이상탐지 과정의 몇 단계인지 + 무슨 처리를 하는지'를 보여준다."""
    st.info(f"**이상탐지 과정 {step}/6단계 · {title}**  \n{body}")


# 채널별 점수(component-wise) 옵션 공통 설명
CW_HELP = ("켜면 각 채널(센서)을 따로 점수화·판정한 뒤 아래 Aggregator로 합칩니다. "
           "끄면 모든 채널을 한꺼번에 보고 하나의 점수를 냅니다. "
           "특정 채널에만 나타나는 이상을 잡고 싶을 때 켜세요.")
# Aggregator(다변량 종합) 설명
AGG_HELP = ("여러 채널의 이상 판정을 하나로 합치는 방식입니다. "
            "OR = 한 채널이라도 이상이면 이상(민감 · 놓침 적음). "
            "AND = 모든 채널이 이상일 때만 이상(보수적 · 오탐 적음). "
            "채널별 점수를 켰을 때만 효과가 있습니다.")

# 전략 비교용 짧은 표기
_SHORT = {
    "선형회귀 (LinearRegression)": "선형회귀", "랜덤포레스트 (RandomForest)": "랜덤포레스트",
    "LightGBM": "LightGBM", "이동평균 필터 (MovingAverage)": "이동평균",
    "Kalman Filter": "Kalman", "Gaussian Process": "GP",
    "Isolation Forest": "IForest", "One-Class SVM": "OCSVM",
}


def _short(name: str) -> str:
    return _SHORT.get(name, name.split(" (")[0])


def build_compare_presets(include_slow: bool = True) -> list[tuple[str, dict]]:
    """⑤ 전략 비교에서 한꺼번에 돌릴 모델 조합 목록(미세 파라미터는 기본값).
    설치된 의존성(LightGBM·AutoARIMA·PyOD)에 따라 자동으로 가짓수를 조절한다."""
    presets: list[tuple[str, dict]] = []
    rep_fc = "LightGBM" if "LightGBM" in det.FORECASTERS_GFM else "선형회귀 (LinearRegression)"

    # A. 예측오차 기반 — 예측엔진별(+ L2 잔차)
    for fc in det.FORECASTERS_GFM:
        presets.append((f"A·{_short(fc)}+L2",
                        dict(strategy="A. 예측오차 기반", forecaster=fc, scorer_name="L2 노름 (Norm)")))
    # A. 대표 예측엔진에 KMeans / Wasserstein 잔차 점수도
    presets.append((f"A·{_short(rep_fc)}+KMeans",
                    dict(strategy="A. 예측오차 기반", forecaster=rep_fc, scorer_name="KMeans")))
    presets.append((f"A·{_short(rep_fc)}+Wass",
                    dict(strategy="A. 예측오차 기반", forecaster=rep_fc, scorer_name="Wasserstein")))
    if include_slow and det.FORECASTERS_UNI:  # AutoARIMA (느림)
        presets.append(("A·AutoARIMA+L2",
                        dict(strategy="A. 예측오차 기반", forecaster=det.FORECASTERS_UNI[0],
                             scorer_name="L2 노름 (Norm)")))
    # B. 거리·분포 기반 — Scorer별
    for sc in det.SCORERS_DIRECT:
        presets.append((f"B·{sc}", dict(strategy="B. 거리·분포 기반", scorer_name=sc)))
    # C. 기계학습 탐지기 — 모델별
    for md in (det.PYOD_MODELS or []):
        presets.append((f"C·{_short(md)}", dict(strategy="C. 기계학습 탐지기", pyod_name=md)))
    # D. 필터링 기반 — 필터별 (Gaussian Process는 느려서 옵션)
    for fl in det.FILTERS:
        if not include_slow and fl == "Gaussian Process":
            continue
        presets.append((f"D·{_short(fl)}", dict(strategy="D. 필터링 기반", filter_name=fl)))
    # E. 통계(STL)
    presets.append(("E·STL", dict(strategy="E. 통계 (STL 잔차)")))
    return presets


# ── 헤더 ──────────────────────────────────────────────────────
st.title("📈 다변량 시계열 이상탐지 대시보드")
st.caption("CSV를 업로드하면 자동으로 분석한 뒤, 5가지 전략으로 이상 구간을 탐지하고 성능을 평가합니다. "
           "Darts 기반이며 딥러닝 없이 동작합니다.")

with st.expander("사용 방법 (3단계)", expanded=False):
    g = st.columns(3)
    g[0].markdown("**1. 데이터 입력**\n\n왼쪽 사이드바에서 CSV를 업로드하거나 예제 데이터를 선택합니다.")
    g[1].markdown("**2. 옵션 설정**\n\n② 전처리·③ 이상탐지 탭 안에서 옵션을 조정합니다. "
                  "기본값 그대로 두어도 동작합니다.")
    g[2].markdown("**3. 실행**\n\n③ 이상탐지 탭의 '이상탐지 실행'을 누른 뒤 "
                  "④ 평가 대시보드에서 결과를 확인합니다.")
    st.caption("정답 라벨(0/1) 열이 있으면 AUC·F1 등 지도 평가가, 없으면 비지도 진단이 자동으로 적용됩니다.")

# ── 사이드바: 데이터 입력 + 컬럼 선택만 ───────────────────────
with st.sidebar:
    st.header("1 · 데이터")
    up = st.file_uploader("CSV 업로드", type=["csv"],
                          help="여러 개의 수치형 열을 가진 시계열 CSV.")
    st.caption("예제 데이터(합성 산업 센서)로 바로 시작할 수 있습니다.")
    cols = st.columns(2)
    sample_choice = None
    if cols[0].button("펌프 베어링 고장", use_container_width=True):
        sample_choice = "demo_pump_bearing.csv"
    if cols[1].button("냉동기(HVAC) 이상", use_container_width=True):
        sample_choice = "demo_hvac_chiller.csv"

    file_bytes, file_name = None, None
    if up is not None:
        file_bytes, file_name = up.getvalue(), up.name
    elif sample_choice:
        st.session_state["sample_file"] = sample_choice
    if file_bytes is None and "sample_file" in st.session_state:
        p = SAMPLE_DIR / st.session_state["sample_file"]
        if p.exists():
            file_bytes, file_name = p.read_bytes(), st.session_state["sample_file"]

if file_bytes is None:
    st.info("왼쪽 사이드바에서 CSV를 업로드하거나 예제 데이터를 선택하면 분석이 시작됩니다.")
    w = st.columns(3)
    w[0].markdown("**입력 데이터**\n\n시간 순서로 기록된 여러 수치형 열(센서 측정값, 지표 등)이 필요합니다.")
    w[1].markdown("**라벨이 있는 경우**\n\n정답 열(이상=1, 정상=0)이 있으면 AUC·F1 등 정량 지표로 "
                  "성능을 평가합니다.")
    w[2].markdown("**라벨이 없는 경우**\n\n점수 분포와 임계값 기반의 비지도 진단이 자동으로 적용됩니다.")
    st.caption("데이터가 없으면 사이드바의 예제 데이터(합성 산업 센서)로 먼저 살펴볼 수 있습니다.")
    st.stop()

sig = file_sig(file_bytes)
info = inspect_columns(file_bytes)

with st.sidebar:
    st.success(f"**{file_name}** · {info['n_rows']:,}행 불러옴")
    st.header("2 · 컬럼 설정")
    st.caption("아래 값은 자동 추정 결과입니다. 다르면 직접 변경하세요. "
               f"(인코딩 `{info['encoding']}` · 구분자 `{info['separator']}`)")
    dt_opts = ["(없음 · 정수 인덱스)"] + info["columns"]
    dt_default = dt_opts.index(info["datetime"]) if info["datetime"] in info["columns"] else 0
    datetime_col = st.selectbox("시간 열", dt_opts, index=dt_default)
    datetime_col = None if datetime_col.startswith("(") else datetime_col

    label_opts = ["(없음 · 비지도)"] + info["columns"]
    lab_guess = info["labels"][0] if info["labels"] else None
    lab_default = label_opts.index(lab_guess) if lab_guess in info["columns"] else 0
    label_col = st.selectbox("정답 라벨 열 (0/1)", label_opts, index=lab_default)
    label_col = None if label_col.startswith("(") else label_col

    exclude = {datetime_col, label_col} | set(info["labels"])
    feat_candidates = [c for c in info["columns"] if c not in exclude]
    default_feats = [c for c in info["features"] if c in feat_candidates] or feat_candidates
    feature_cols = st.multiselect("분석 피처(수치형 다변량)", feat_candidates, default=default_feats)

    st.divider()
    st.caption("Darts · Streamlit · 딥러닝 없이 배포 안전 구성")

if not feature_cols:
    st.warning("분석할 피처를 1개 이상 선택하세요.")
    st.stop()

parsed = dl.load_and_parse(file_bytes, datetime_col, feature_cols, label_col)
series = parsed["series"]
labels = parsed["labels"]
display_index = parsed["display_index"]

# ── 탭 ────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["① 데이터 탐색", "② 전처리", "③ 이상탐지", "④ 평가 대시보드", "⑤ 전략 비교", "⑥ 강건성 검증"])

# ─── 탭1: 데이터 탐색 ─────────────────────────────────────────
with tab1:
    page_intro(1, "데이터 탐색",
               "원본 데이터를 먼저 파악하는 단계입니다. 행·채널 수, 결측 비율, 라벨 유무를 확인하고 "
               "채널별 시계열을 살펴봅니다. (이 단계에서는 아직 이상을 탐지하지 않습니다.)")
    c = st.columns(4)
    c[0].metric("행(시점)", f"{parsed['n_total']:,}")
    c[1].metric("피처(채널)", parsed["n_features"])
    c[2].metric("결측 비율", f"{parsed['missing_rate']*100:.2f}%")
    c[3].metric("라벨", "있음" if parsed["has_labels"] else "없음",
                f"이상 {parsed['anomaly_rate']*100:.1f}%" if parsed["has_labels"] else "비지도")

    st.subheader("다변량 시계열")
    sel = st.multiselect("표시할 채널", feature_cols, default=feature_cols[: min(6, len(feature_cols))])
    view = st.radio("보기 방식", ["채널별로 나눠 보기 (권장)", "한 그래프에 겹쳐 보기"],
                    horizontal=True,
                    help="채널이 많으면 겹쳐 보기는 알아보기 어렵습니다. 기본은 채널별로 나눠 봅니다.")
    if sel:
        if view.startswith("채널별"):
            st.plotly_chart(vz.plot_channels_stacked(series, display_index, sel, labels),
                            use_container_width=True)
        else:
            st.plotly_chart(vz.plot_multivariate(series, display_index, sel, labels, normalize=True),
                            use_container_width=True)
        if parsed["has_labels"]:
            st.caption("🟥 음영 = 실제 이상 구간(라벨)")

    with st.expander("채널별 요약 통계 / 상관관계 — 무엇을 보는 건가요?"):
        st.markdown("**채널별 요약 통계** — 각 채널(센서)의 값이 어떤 범위에 어떻게 퍼져 있는지 보여줍니다.")
        st.caption("mean=평균, std=표준편차(값이 흩어진 정도·클수록 변동이 큼), "
                   "min/max=최솟값·최댓값. 채널마다 값의 크기나 변동폭이 크게 다르면, "
                   "거리·분포 기반 탐지가 한쪽 채널에 휘둘리지 않도록 ② 전처리에서 스케일링(표준화)이 필요합니다.")
        df_feat = series.to_dataframe()
        st.dataframe(df_feat.describe().T[["mean", "std", "min", "max"]].round(3),
                     use_container_width=True)
        if len(feature_cols) > 1:
            st.markdown("**채널 간 상관계수** — 두 채널이 함께 움직이는 정도(-1 ~ 1)입니다.")
            st.caption("1에 가까우면 같은 방향으로 함께 변하고, -1이면 반대로 움직이며, 0이면 거의 무관합니다. "
                       "상관이 높은 채널이 많을수록 하나의 이상이 여러 채널에 동시에 나타나는 경향이 있습니다.")
            st.dataframe(df_feat.corr().round(2), use_container_width=True)

# ─── 탭2: 전처리 (설정 + 결과) ────────────────────────────────
with tab2:
    page_intro(2, "전처리",
               "데이터를 모델이 다룰 수 있게 정리하는 단계입니다. 결측치 보정 → 스케일링 → (선택)차분을 "
               "거친 뒤, 앞부분을 정상 학습 구간, 뒷부분을 평가 구간으로 나눕니다.")
    with st.container(border=True):
        st.markdown("**전처리 설정**")
        sc = st.columns(3)
        fill_label = sc[0].selectbox("결측치 처리", list(pp.FILL_METHODS.keys()))
        scaler_label = sc[1].selectbox("스케일링", list(pp.SCALERS.keys()), index=0,
                                       help="거리·분포 기반 Scorer는 스케일에 민감 → 표준화 권장")
        do_diff = sc[2].checkbox("차분(추세 제거)", value=False)
    # 학습 구간은 고정: 0.5 비율 + 라벨이 있으면 정상(라벨=0) 구간만으로 학습.
    train_on_normal = label_col is not None

    prep_key = (f"{sig}|{fill_label}|{scaler_label}|{do_diff}|{TRAIN_RATIO}|{label_col}"
                f"|{train_on_normal}|{','.join(feature_cols)}")
    prep = pp.run_preprocessing(series, fill_label, scaler_label, do_diff, TRAIN_RATIO,
                                labels, cache_key=prep_key, train_on_normal=train_on_normal)
    train, test, labels_test = prep["train"], prep["test"], prep["labels_test"]

    c = st.columns(4)
    c[0].metric("결측치(전→후)", f"{prep['n_missing_before']} → {prep['n_missing_after']}")
    c[1].metric("스케일링", scaler_label.split(" ")[0])
    c[2].metric("차분", "적용" if prep["diff_applied"] else "없음")
    c[3].metric("학습/평가", f"{prep['n_train']} / {prep['n_test']}")
    if train_on_normal:
        nd = prep.get("n_train_dropped", 0)
        if nd > 0:
            st.success(f"학습 구간에서 이상 라벨 {nd}개 표본을 제외하고 정상만으로 Scorer를 학습합니다.")
        else:
            st.caption("학습 구간이 이미 모두 정상(라벨=0)이라 제외된 표본이 없습니다.")
    else:
        st.caption("라벨이 없어 앞쪽 50%를 학습 구간으로 사용합니다(가급적 정상 구간이 좋습니다).")

    st.subheader("전처리 후 시계열 (학습/평가 분할)")
    proc = prep["processed"]
    sel2 = st.multiselect("채널", feature_cols, default=feature_cols[: min(4, len(feature_cols))],
                          key="prep_sel")
    if sel2:
        fig = vz.plot_multivariate(proc, dl.display_slice(display_index, proc), sel2, None, normalize=False)
        split_x = display_index[min(prep["n_train"], len(display_index) - 1)]
        fig.add_vline(x=split_x, line_dash="dash", line_color="rgba(0,0,0,0.45)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("⬜ 점선 = 학습/평가 경계. 거리·분포 기반 전략은 스케일에 민감하므로 표준화가 사실상 필수입니다.")

# ─── 탭3: 이상탐지 (설정 + 실행 + 결과) ───────────────────────
with tab3:
    page_intro(3, "이상탐지",
               "핵심 탐지 단계입니다. 선택한 전략으로 각 시점의 이상 점수를 계산(Scorer)하고, "
               "임계값으로 이상·정상을 판정(Detector)하며, 채널이 여러 개면 하나로 종합(Aggregator)합니다.")

    with st.container(border=True):
        st.markdown("**탐지 설정**")
        strategy = st.selectbox("전략", det.STRATEGIES,
                                help="잘 모르겠으면 'B. 거리·분포 기반'을 권장합니다(빠르고 무난).")
        forecaster = scorer_name = pyod_name = filter_name = None
        window, lags, stl_period = 10, 20, 30
        component_wise = False

        if strategy.startswith("A"):
            forecaster = st.selectbox("예측 엔진", det.FORECASTERS_GFM + det.FORECASTERS_UNI)
            if not forecaster.startswith("AutoARIMA"):
                scorer_name = st.selectbox("Scorer(잔차 점수화)", det.SCORERS_RESIDUAL)
            else:
                scorer_name = "L2 노름 (Norm)"
                st.caption("AutoARIMA는 채널별 백테스팅 잔차로 점수화(다소 느림).")
            lags = st.slider("예측 lag 길이", 5, 60, 20, 5)
            if scorer_name and scorer_name != "L2 노름 (Norm)":
                window = st.slider("윈도우(1=점이상, ↑=패턴이상)", 1, 40, 10)
        elif strategy.startswith("B"):
            scorer_name = st.selectbox("Scorer", det.SCORERS_DIRECT)
            window = st.slider("윈도우(1=점이상, ↑=패턴이상)", 1, 40, 12)
            component_wise = st.checkbox("채널별 점수 + Aggregator 사용", value=False,
                                         help=CW_HELP)
        elif strategy.startswith("C"):
            pyod_name = st.selectbox("탐지기", det.PYOD_MODELS or ["(PyOD 미설치)"])
            window = st.slider("윈도우", 1, 40, 12)
            component_wise = st.checkbox("채널별 점수 + Aggregator 사용", value=False,
                                         help=CW_HELP)
        if component_wise:
            st.caption("ℹ️ **채널별 점수**: 각 채널을 따로 점수화·판정한 뒤, 아래 **Aggregator**로 하나의 "
                       "최종 판정으로 합칩니다. 특정 채널에서만 생기는 이상을 잡고 싶을 때 유용합니다. "
                       "(끄면 모든 채널을 한꺼번에 보고 단일 점수를 냅니다.)")
        elif strategy.startswith("D"):
            filter_name = st.selectbox("필터", det.FILTERS)
            window = st.slider("필터 윈도우", 2, 40, 10)
        else:  # E
            stl_period = st.slider("STL 계절 주기", 2, 200, 30, help="데이터의 반복 주기 추정값")

        st.markdown("**임계 / 종합**")
        tcol = st.columns(2)
        detector_name = tcol[0].selectbox("Detector", det.DETECTORS)
        q_high, thr = 0.95, 1.0
        if detector_name.startswith("Quantile"):
            q_high = tcol[1].slider("이상 분위수 임계", 0.80, 0.999, 0.95, 0.005)
        else:
            thr = tcol[1].number_input("절대 임계값", value=1.0, step=0.1)
        acol = st.columns(2)
        aggregator_name = acol[0].selectbox("Aggregator(다변량 종합)", det.AGGREGATORS, help=AGG_HELP)
        collapse_label = acol[1].selectbox(
            "채널 점수 축약(다변량→단일)", ["평균 (mean)", "최댓값 (max)"],
            help="표시·AUC용 단일 점수로 합치는 방식. 한 채널에만 나타나는 점·국소 이상은 "
                 "최댓값(max)이 평균보다 잘 잡습니다.")
        collapse_method = "max" if collapse_label.startswith("최댓값") else "mean"

        run_btn = st.button("🚀 이상탐지 실행", type="primary", use_container_width=True)
        st.caption("임계값·종합·축약 방식은 재실행 없이 즉시 반영됩니다. 전략·윈도우를 바꾼 경우에만 다시 실행하세요.")

    det_key = (f"{prep_key}|{strategy}|{forecaster}|{scorer_name}|{pyod_name}|{filter_name}"
               f"|{lags}|{window}|{stl_period}|{component_wise}")

    if run_btn:
        with st.spinner("이상탐지 계산 중… (AutoARIMA 선택 시 다소 걸릴 수 있어요)"):
            res = det.run_detection(train, test, strategy,
                                    forecaster or "선형회귀 (LinearRegression)",
                                    scorer_name or "L2 노름 (Norm)",
                                    pyod_name or "Isolation Forest",
                                    filter_name or "이동평균 필터 (MovingAverage)",
                                    lags, window, stl_period, cache_key=det_key,
                                    component_wise=component_wise)
        st.session_state["detection"] = res
        st.session_state["det_meta"] = dict(strategy=strategy, forecaster=forecaster, lags=lags)
        if res.get("error"):
            st.toast("탐지 중 오류가 발생했습니다. 아래 내용을 확인하세요.", icon="⚠️")
        else:
            st.toast("이상탐지 완료 — 아래 결과와 ④ 평가 대시보드를 확인하세요.", icon="✅")

    st.divider()
    res = st.session_state.get("detection")
    if res is None:
        st.info("위에서 전략을 선택하고 '이상탐지 실행'을 누르면 결과가 표시됩니다.")
    elif res["error"]:
        st.error(f"탐지 중 오류: {res['error']}")
    else:
        # 점수(캐시)는 그대로 두고, 임계/종합/축약만 현재 설정으로 즉시 재적용한다.
        score = res["score"]
        score_uni = det.collapse_score(score, collapse_method)
        binary = det.apply_detector(score, detector_name, q_high, thr, aggregator_name)
        st.session_state["score_uni"] = score_uni
        st.session_state["binary"] = binary

        n_flag = int(binary.values().sum())
        c = st.columns(3)
        c[0].metric("적용 전략", res["desc"])
        c[1].metric("이상으로 탐지된 시점", f"{n_flag} / {len(binary)}",
                    help="평가 구간에서 이상으로 판정된 시점 수 / 전체 시점 수.")
        c[2].metric("탐지 비율", f"{n_flag/len(binary)*100:.1f}%",
                    help="이상으로 판정된 비율. 라벨이 있다면 ① 데이터 탐색의 실제 이상 비율과 비슷한지 "
                         "비교해 보세요. 너무 높으면 오탐, 너무 낮으면 놓침이 많을 수 있습니다.")

        df_proc = test.to_dataframe()
        from darts import TimeSeries as _TS
        sig_ts = _TS.from_times_and_values(test.time_index,
                                           df_proc.mean(axis=1).values.reshape(-1, 1), columns=["평균신호"])
        st.plotly_chart(vz.plot_anomaly_result(sig_ts, score_uni, binary, display_index, labels_test),
                        use_container_width=True)
        if labels_test is not None:
            st.caption("위→아래: ① 대표 신호(채널 평균) ② 이상 점수 ③ 실제 이상(빨강)과 탐지됨(파랑) 비교. "
                       "빨강 음영은 실제 이상 구간입니다. 맨 아래 패널에서 같은 시각에 **위(실제)·아래(탐지) "
                       "블록이 겹치면 정탐**, **빨강만 있으면 놓침(미탐)**, **파랑만 있으면 오탐(거짓 경보)**입니다.")
        else:
            st.caption("위→아래: ① 대표 신호(채널 평균) ② 이상 점수 ③ 탐지된 이상 구간(파랑). "
                       "라벨이 없어 실제 정답과의 비교는 표시되지 않습니다.")

# ─── 탭4: 평가 대시보드 ───────────────────────────────────────
with tab4:
    page_intro(4, "평가",
               "탐지가 실제와 얼마나 맞는지 확인하는 단계입니다. 정답 라벨이 있으면 AUC·F1·정밀도·재현율 "
               "등으로 평가하고, 없으면 점수 분포 기반의 비지도 진단을 보여줍니다.")
    res = st.session_state.get("detection")
    if res is None or res.get("error"):
        st.info("먼저 ③ 이상탐지에서 실행하면 평가 결과가 표시됩니다.")
    else:
        score_uni = st.session_state["score_uni"]
        binary = st.session_state["binary"]
        meta = st.session_state["det_meta"]

        if labels_test is not None:
            st.subheader("지도 평가 (라벨 기반)")
            m = ev.eval_with_labels(score_uni, binary, labels_test)
            if "warning" in m:
                st.warning(m["warning"])
            auc_roc = m.get("AUC_ROC")
            if isinstance(auc_roc, (int, float)) and auc_roc < 0.5:
                st.error(
                    f"⚠️ AUC-ROC={auc_roc} < 0.5 — Scorer가 역(逆)예측 중입니다 "
                    "(이상을 정상보다 낮게 점수화). 임계값 조정으로는 해결되지 않습니다. "
                    "③ 이상탐지에서 윈도우/전략을 바꾸거나 ⑤ 전략 비교에서 이 데이터에 맞는 전략을 찾으세요.")
            st.caption("아래 지표는 **모두 1에 가까울수록 좋습니다(0~1, 높을수록 좋음)**. "
                       "각 지표 옆 ⓘ에 마우스를 올리면 자세한 설명이 나옵니다.")
            c = st.columns(4)
            c[0].metric("AUC-ROC ▲", m.get("AUC_ROC", "—"),
                        help="정상/이상을 점수로 얼마나 잘 구분하는지. 0.5=무작위, 1.0=완벽. "
                             "높을수록 좋음. 보통 0.8↑ 양호, 0.9↑ 우수.")
            c[1].metric("AUC-PR ▲", m.get("AUC_PR", "—"),
                        help="이상이 드문(불균형) 데이터에서 특히 유용한 지표. 높을수록 좋음(0~1).")
            c[2].metric("F1 ▲", m.get("f1", "—"),
                        help="정밀도와 재현율의 조화평균. 둘의 균형을 한 수로 본 값. 높을수록 좋음(0~1).")
            c[3].metric("정확도 ▲", m.get("accuracy", "—"),
                        help="전체 시점 중 맞게 판정한 비율. 높을수록 좋지만, 이상이 드물면 "
                             "다 '정상'이라 해도 높게 나올 수 있어 단독 해석은 주의.")
            c2 = st.columns(2)
            c2[0].metric("정밀도(Precision) ▲", m.get("precision", "—"),
                         help="이상이라고 판정한 것 중 실제 이상의 비율. 높을수록 거짓 경보(오탐)가 적음.")
            c2[1].metric("재현율(Recall) ▲", m.get("recall", "—"),
                         help="실제 이상 중 실제로 찾아낸 비율. 높을수록 놓친 이상(미탐)이 적음.")
            st.caption("정밀도와 재현율은 보통 서로 상충합니다(한쪽을 높이면 다른 쪽이 내려감). "
                       "둘의 균형이 중요하면 F1을, 임계값과 무관한 전반적 성능은 AUC를 보세요.")

            g = st.columns(2)
            roc = ev.roc_curve_points(score_uni, labels_test)
            if roc:
                g[0].markdown("**ROC 곡선**")
                g[0].plotly_chart(vz.plot_roc(roc[0], roc[1], m.get("AUC_ROC")), use_container_width=True)
            pr = ev.pr_curve_points(score_uni, labels_test)
            if pr:
                g[1].markdown("**Precision-Recall 곡선**")
                g[1].plotly_chart(vz.plot_pr(pr[0], pr[1], m.get("AUC_PR")), use_container_width=True)

            g2 = st.columns(2)
            g2[0].markdown("**혼동행렬**")
            g2[0].plotly_chart(vz.plot_confusion(m["confusion"]), use_container_width=True)
            g2[0].caption("실제(행) × 예측(열). 대각선의 TP(이상→이상)·TN(정상→정상)은 맞힌 것이라 "
                          "많을수록 좋고, FP(정상→이상, 오탐)·FN(이상→놓침, 미탐)은 적을수록 좋습니다.")
            g2[1].markdown("**구간별 롤링 AUC (탐지 안정성)**")
            cen, auc = ev.rolling_auc(score_uni, labels_test, 6)
            g2[1].plotly_chart(vz.plot_rolling_auc(cen, auc, display_index), use_container_width=True)
            g2[1].caption("시간 구간별 AUC입니다. 0.5 점선보다 위에서 고르게 유지될수록, 시점과 무관하게 "
                          "안정적으로 이상을 탐지한다는 뜻입니다.")
        else:
            st.subheader("비지도 진단 (라벨 없음)")
            st.caption("정답 라벨이 없어 정확도는 잴 수 없습니다. 아래 값들은 좋고 나쁨이 아니라 "
                       "**점수의 분포를 설명하는 수치**입니다. 평소보다 유난히 큰 점수가 이상 후보입니다.")
            us = ev.eval_unsupervised(score_uni)
            c = st.columns(3)
            c[0].metric("점수 평균", us["mean"], help="이상 점수의 평균값(분포의 중심). 기준선 역할.")
            c[1].metric("점수 표준편차", us["std"], help="점수가 흩어진 정도. 클수록 들쭉날쭉합니다.")
            c[2].metric("점수 최대", us["max"], help="가장 높은 이상 점수. 평균보다 크게 튀면 강한 이상 후보.")
            st.markdown("**이상 점수 분포**")
            st.caption("대부분의 점수는 낮게 모여 있고, 오른쪽 끝에 길게 뻗은(꼬리) 높은 점수들이 이상 후보입니다.")
            st.plotly_chart(vz.plot_score_hist(us["scores"]), use_container_width=True)
            st.markdown("**임계값(분위수)별 탐지 개수**")
            sweep_df = pd.DataFrame(us["sweep"], columns=["분위수", "탐지 개수"]).set_index("분위수")
            st.bar_chart(sweep_df)

        # 백테스팅: 전략 A 예측엔진 정확도
        if meta["strategy"].startswith("A"):
            st.divider()
            st.subheader("백테스팅 · 예측엔진 1-step 정확도")
            bt = ev.backtest_forecaster(train, test, meta["forecaster"], meta["lags"])
            if bt.get("error"):
                st.caption(f"백테스팅 생략: {bt['error']}")
            else:
                cc = st.columns(2)
                cc[0].metric("MAE ▼", bt["MAE"],
                             help="평균 절대 오차. 예측이 실제와 평균적으로 얼마나 벗어났는지. 낮을수록 좋음.")
                cc[1].metric("RMSE ▼", bt["RMSE"],
                             help="제곱평균제곱근 오차. 큰 오차에 더 민감한 지표. 낮을수록 좋음.")
                if bt.get("note"):
                    st.caption(bt["note"])
                st.caption("⚠️ 이 둘만 **낮을수록 좋습니다(▼)**. 예측이 정확할수록(오차가 작을수록) "
                           "예측오차 기반 탐지의 신뢰도가 높아집니다. 표준화 데이터라 MAPE 대신 MAE/RMSE를 씁니다.")

# ─── 탭5: 전략 비교 ───────────────────────────────────────────
with tab5:
    page_intro(5, "전략 비교",
               "어떤 전략이 이 데이터에 가장 잘 맞는지 찾는 단계입니다. 5가지 전략을 같은 데이터에 "
               "한꺼번에 적용해 지표를 비교하고, 가장 성능이 좋은 전략을 자동으로 추천합니다.")
    st.subheader("여러 전략 동시 비교")
    st.caption("5가지 전략의 다양한 모델 조합(예측엔진·Scorer·필터 등)을 한꺼번에 돌려 지표를 비교합니다. "
               "**미세 파라미터는 기본값(window=12 · lags=20 · STL period=30)**을 쓰며, 임계·종합·축약은 "
               "③ 이상탐지의 현재 설정을 그대로 사용합니다.")
    include_slow = st.checkbox("느린 모델도 포함 (AutoARIMA · Gaussian Process)", value=True,
                               help="정확하지만 계산이 오래 걸리는 모델까지 포함합니다. 빠르게 보고 싶으면 끄세요.")
    presets_preview = build_compare_presets(include_slow)
    st.caption(f"이번 비교 대상: **{len(presets_preview)}개 조합** — "
               + ", ".join(n for n, _ in presets_preview))
    compare_btn = st.button(f"📊 {len(presets_preview)}개 전략 비교 실행", use_container_width=True)
    if compare_btn:
        presets = build_compare_presets(include_slow)
        rows = {}
        prog = st.progress(0.0, text="비교 준비 중…")
        for i, (name, cfg) in enumerate(presets):
            prog.progress(i / len(presets), text=f"실행 중 ({i + 1}/{len(presets)}): {name}")
            kw = dict(forecaster="선형회귀 (LinearRegression)", scorer_name="L2 노름 (Norm)",
                      pyod_name="Isolation Forest", filter_name="이동평균 필터 (MovingAverage)",
                      lags=20, window=12, stl_period=30, component_wise=False)
            kw.update(cfg)
            r = det.run_detection(train, test, cache_key=f"cmp|{prep_key}|{name}", **kw)
            if r["error"]:
                rows[name] = {"오류": r["error"][:40]}
                continue
            su = det.collapse_score(r["score"], collapse_method)
            binr = det.apply_detector(su, detector_name, q_high, thr, aggregator_name)
            if labels_test is not None:
                m = ev.eval_with_labels(su, binr, labels_test)
                rows[name] = {"AUC-ROC": m.get("AUC_ROC"), "AUC-PR": m.get("AUC_PR"),
                              "F1": m.get("f1"), "Precision": m.get("precision"),
                              "Recall": m.get("recall")}
            else:
                us = ev.eval_unsupervised(su)
                rows[name] = {"점수평균": us["mean"], "점수std": us["std"], "점수max": us["max"]}
        prog.progress(1.0, text="완료")
        comp_df = pd.DataFrame(rows).T
        st.session_state["comp_df"] = comp_df

    comp_df = st.session_state.get("comp_df")
    if comp_df is not None:
        st.dataframe(comp_df, use_container_width=True)
        metric_cols = [c for c in comp_df.columns if c not in ("오류",)]
        if labels_test is not None and "AUC-ROC" in comp_df.columns:
            valid = comp_df["AUC-ROC"].dropna().astype(float)
            if len(valid):
                best = valid.idxmax()
                best_auc = float(valid.max())
                # 자동 선택 강화: 최고 전략의 품질에 따라 신뢰 수준을 다르게 안내.
                if best_auc < 0.5:
                    st.error(
                        f"⚠️ 모든 전략의 AUC-ROC가 0.5 미만입니다 (최고: {best} {best_auc}). "
                        "현재 설정(윈도우·스케일링·축약 방식)이 이 데이터에 맞지 않습니다. "
                        "③ 이상탐지에서 윈도우/스케일러/축약(mean↔max)을 바꿔 다시 비교해 보세요.")
                elif best_auc < 0.6:
                    st.warning(
                        f"🏆 AUC-ROC 기준 최고 전략: {best} ({best_auc}) — 다만 0.6 미만으로 "
                        "변별력이 약합니다. 윈도우/축약 방식을 조정하면 개선될 수 있습니다.")
                else:
                    st.success(f"🏆 AUC-ROC 기준 최고 전략: {best} ({best_auc})")
                # 역예측(AUC<0.5) 전략 경고: 임계 조정으로 풀리지 않음을 명시.
                reversed_ = valid[valid < 0.5]
                if len(reversed_) and best_auc >= 0.5:
                    names = ", ".join(f"{k}({v})" for k, v in reversed_.items())
                    st.caption(f"🔻 AUC<0.5(역예측) 전략 — {names}: 이 데이터엔 부적합합니다.")
        if metric_cols:
            st.markdown("**지표 히트맵** (열별 상대 우열)")
            st.plotly_chart(vz.plot_comparison_heatmap(comp_df, metric_cols),
                            use_container_width=True)

# ─── 탭6: 강건성 검증 ─────────────────────────────────────────
with tab6:
    page_intro(6, "강건성 검증",
               "지금 결과가 '한 번의 분할에서 운 좋게' 나온 게 아닌지 확인하는 단계입니다. "
               "학습/평가 경계를 여러 지점으로 옮겨가며(시계열 forward-chaining 교차검증) "
               "같은 전략을 반복 평가하고, 지표의 평균과 흔들림(표준편차)을 함께 봅니다.")
    if labels_test is None:
        st.info("강건성 검증(AUC·F1)은 정답 라벨이 있어야 합니다. "
                "(라벨이 없으면 ④ 평가 대시보드의 점수 분포로 진단하세요.)")
    else:
        st.caption(f"현재 전략 **{strategy}** 을 학습 비율 30%~50%의 5개 분할 지점에서 반복 검증합니다. "
                   "임계·종합·축약은 ③ 이상탐지의 현재 설정을 그대로 사용합니다.")
        cv_btn = st.button("🔁 교차검증 실행 (5-fold · forward-chaining)",
                           type="primary", use_container_width=True)
        if cv_btn:
            ratios = [0.30, 0.35, 0.40, 0.45, 0.50]
            rows = {}
            prog = st.progress(0.0, text="교차검증 준비 중…")
            for i, ratio in enumerate(ratios):
                prog.progress(i / len(ratios),
                              text=f"폴드 {i + 1}/{len(ratios)} — 학습 {int(ratio * 100)}% 지점 검증 중…")
                cvk = f"cv|{sig}|{fill_label}|{scaler_label}|{do_diff}|{ratio}|{label_col}|{','.join(feature_cols)}"
                prep_f = pp.run_preprocessing(series, fill_label, scaler_label, do_diff, ratio,
                                              labels, cache_key=cvk)
                tr, te, lt = prep_f["train"], prep_f["test"], prep_f["labels_test"]
                r = det.run_detection(tr, te, strategy,
                                      forecaster or "선형회귀 (LinearRegression)",
                                      scorer_name or "L2 노름 (Norm)",
                                      pyod_name or "Isolation Forest",
                                      filter_name or "이동평균 필터 (MovingAverage)",
                                      lags, window, stl_period,
                                      cache_key=f"cv|{det_key}|{ratio}", component_wise=component_wise)
                key = f"학습{int(ratio * 100)}%"
                if r["error"] or lt is None:
                    rows[key] = {"AUC-ROC": None, "F1": None}
                    continue
                su = det.collapse_score(r["score"], collapse_method)
                binr = det.apply_detector(su, detector_name, q_high, thr, aggregator_name)
                m = ev.eval_with_labels(su, binr, lt)
                rows[key] = {"AUC-ROC": m.get("AUC_ROC"), "F1": m.get("f1")}
            prog.progress(1.0, text="완료")
            st.session_state["cv_df"] = pd.DataFrame(rows).T

        cv_df = st.session_state.get("cv_df")
        if cv_df is not None:
            auc = cv_df["AUC-ROC"].dropna().astype(float)
            f1 = cv_df["F1"].dropna().astype(float)
            c = st.columns(2)
            c[0].metric("AUC-ROC (평균)", f"{auc.mean():.3f}" if len(auc) else "—",
                        f"± {auc.std():.3f} · {len(auc)}개 폴드" if len(auc) else None,
                        delta_color="off")
            c[1].metric("F1 (평균)", f"{f1.mean():.3f}" if len(f1) else "—",
                        f"± {f1.std():.3f}" if len(f1) else None, delta_color="off")
            if len(auc):
                sd = float(auc.std())
                if sd < 0.03:
                    st.success(f"✅ 5개 분할에서 AUC 표준편차 {sd:.3f} — 매우 안정적입니다. "
                               "특정 분할의 운이 아니라 일관된 성능입니다.")
                elif sd < 0.07:
                    st.info(f"분할 간 AUC 표준편차 {sd:.3f} — 대체로 안정적입니다.")
                else:
                    st.warning(f"분할 간 AUC 표준편차 {sd:.3f} — 흔들림이 큽니다. "
                               "③ 이상탐지에서 윈도우/스케일러/축약 방식을 조정해 보세요.")
            st.markdown("**폴드별 지표** — 학습 비율을 30%→50%로 넓혀가며 매번 새로 학습·평가")
            st.bar_chart(cv_df.astype(float))
            st.dataframe(cv_df, use_container_width=True)
            st.caption("forward-chaining 교차검증: 시간 순서를 지키며 학습 구간을 점차 넓혀 매 분할마다 "
                       "독립적으로 학습·평가합니다. 평균이 높고 표준편차가 작을수록, 한 번의 분할에 "
                       "의존하지 않는 신뢰할 수 있는 결과입니다.")
