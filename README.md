# 다변량 시계열 이상탐지 대시보드

임의의 **다변량 시계열 CSV**를 업로드하면 자동으로 분석하고, 5가지 전략으로 이상을 탐지한 뒤,
탐지 품질을 다양한 지표로 평가하는 Streamlit 웹앱입니다. 강의(시계열 예측·분해·이상탐지·평가)를
그대로 동작하는 앱으로 옮긴 결과물이며, **딥러닝 없이** 구성해 배포가 가볍고 안전합니다.

## 핵심 흐름
업로드 → 자동 감지(다변량/라벨/구분자) → 전처리 → 전략 선택·탐지 → 평가 대시보드 → 전략 비교.
파일을 새로 올리면 전 과정이 자동으로 다시 계산됩니다.

## 6개 탭
1. **데이터 탐색** — 다변량 시각화, 라벨 구간 음영, 요약 통계·채널 상관
2. **전처리** — 결측 보정 → 스케일링 → (선택)차분 → 학습/평가 분할
3. **이상탐지** — 전략 선택 후 점수·탐지결과 3단 패널(`show_anomalies` 스타일)
4. **평가 대시보드** — 라벨 있으면 AUC-ROC/PR·F1·혼동행렬·ROC/PR·롤링AUC, 없으면 비지도 진단. 전략 A는 예측엔진 백테스팅(MAE/RMSE)
5. **전략 비교** — 여러 전략 동시 실행 → 지표표 + 히트맵 + 최적 전략 추천
6. **강건성 검증** — 학습/평가 경계를 옮겨가며(forward-chaining 교차검증) 같은 전략을 반복 평가 → AUC·F1 평균±표준편차로 '운이 아닌 일관된 성능'인지 확인

## 탐지 전략(강의 카테고리 대응)
| 전략 | 방식 | 강의 분류 |
|---|---|---|
| A | 예측오차(선형회귀·랜덤포레스트·LightGBM·AutoARIMA) + Scorer | 회귀모형 / 통계(ARIMA) |
| B | 거리·분포 Scorer(KMeans·Wasserstein) | 거리·분포 기반 |
| C | 기계학습 탐지기(IsolationForest·OneClassSVM) | 기계학습 방법 |
| D | 필터링(이동평균·Kalman·GaussianProcess) | 필터링 기반 |
| E | STL 분해 잔차 | 통계적 방법 |

공통 후단: **Scorer → Detector(분위수/임계) → Aggregator(OR/AND)** (14강 구조).
딥러닝(LSTM/AutoEncoder)은 배포 안정성·속도를 위해 의도적으로 제외했습니다.

## 로컬 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```
Python 3.11–3.12 권장.

## Streamlit Cloud 배포
1. 이 폴더(app.py, modules/, sample_data/, requirements.txt, .streamlit/)를 GitHub 저장소에 push
2. share.streamlit.io → New app → 저장소 선택 → main file `app.py`
3. (선택) Advanced settings에서 Python 3.12 지정 → Deploy

## 예제 데이터
`sample_data/` 의 **합성(synthetic) 산업 센서 데이터** 2종(교육·데모용, 실제 기록 아님):
- `demo_pump_bearing.csv` — 펌프 베어링 고장(진동 폭증·누설·과열)
- `demo_hvac_chiller.csv` — 냉동기 이상

각 2,000 시점 · 5채널(Temperature·Pressure·Vibration·FlowRate·Current) + `anomaly`(0/1) 라벨.
**학습 구간(앞 50%)은 완전 정상**, 이상은 평가 구간에만 약 5% 주입 → 기본 분위수 임계(q=0.95)와
자연스럽게 맞아 AUC·F1이 또렷하게 나옵니다. 앱 사이드바 버튼으로 바로 불러올 수 있고,
`python sample_data/generate_samples.py` 로 재생성됩니다.

## 구조
```
app.py                  # UI · 5탭 · 사이드바
modules/
  data_loader.py        # CSV 파싱 · 컬럼 자동감지 · TimeSeries 빌드
  preprocessor.py       # 결측·스케일·차분·분할
  detector.py           # 5전략 + Scorer/Detector/Aggregator 엔진
  evaluator.py          # AUC/F1/혼동행렬 · 비지도진단 · 백테스팅
  visualizer.py         # Plotly 차트
sample_data/            # 합성 예제 CSV + generate_samples.py
requirements.txt
.streamlit/config.toml
```
