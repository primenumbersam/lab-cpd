# Financial Regime Decomposition

## 1. 프로젝트 개요

금융 자산 지수(`SPY`, `QQQ` 등)의 시계열 데이터를 입력받아 국면 전환점(change point) 및 교대 이진 레짐(alternating binary regime)을 탐지·비교하고, 식별된 변곡점 전후의 주요 시장 이벤트를 Gemini로 조회하는 실험용 대시보드.

- 핵심 질문: 동일한 대상 기간과 타임 인터벌(time interval)에 대해, 서로 다른 모형과 파라미터가 식별하는 Peak 및 Trough 날짜가 어떻게 달라지는가.
- 레짐 정의:
  - Long (`1`): Trough에서 Peak까지의 상승 구간
  - Short (`-1` 또는 `0`): Peak에서 Trough까지의 하락 구간

---

## 2. 기술 스택 및 패키지 구조

과도한 추상화와 깊은 디렉터리 중첩을 피하고 플랫(flat)한 구조를 유지한다.

- Python 가상환경: `.venv`
- 데이터 저장: `Parquet` (`pyarrow` / `pandas`)
- 시계열 수집: `yfinance`
- 모형 라이브러리: `statsmodels` (HP filter), `ruptures`, `numpy`/`pandas` (Pagan-Sossounov, ZigZag)
- LLM 이벤트 조회: `google-genai` (Google Search Grounding + Structured Output), `python-dotenv`
- 시각화: `Altair`
- UI 프레임워크: `Streamlit`

```text
lab-cpd/
├── .venv/
├── data/
│   ├── prices.parquet          # 일간 OHLCV 원천 데이터 캐시
│   └── events.parquet          # Gemini 변곡점 이벤트 조회 결과 캐시
├── pyproject.toml
├── requirements.txt
├── README.md
├── data_loader.py              # 데이터 수집, parquet 캐싱, 리샘플링 및 변환
├── models.py                   # HP filter, Pagan-Sossounov, ZigZag, ruptures 공통 래퍼
├── events.py                   # BYOK Gemini 이벤트 조회, CSV 직렬화, parquet 캐싱
├── charts.py                   # Altair 기반 가격/레짐 및 변곡점 비교 차트
├── app.py                      # Streamlit 대시보드 엔트리포인트
└── test_pipeline.py            # 파이프라인 및 UI 스모크 테스트
```

---

## 3. 데이터 파이프라인 및 기본값

### 3.1 원천 데이터 및 캐싱
- 기본 타깃 티커(target): `SPY`, `QQQ` (사이드바에서 임의 티커 추가 입력 가능)
- 원천 해상도: Daily OHLCV (최대 가용 기간 전체 수집 후 `data/prices.parquet`에 저장)
- 갱신 정책: 로컬 `prices.parquet` 존재 시 캐시 우선 로드, UI 내 `Refresh Parquet Data` 버튼으로 최신 일자 재수집

### 3.2 리샘플링 및 기본 분석 설정
- 기본 분석 인터벌(interval): Monthly (`1mo`, `ME` 월말 종가 기준 리샘플링)
- 선택 가능 인터벌: `1d`, `1w` (`W-FRI`), `1mo` (`ME`)
- 기본 분석 기간(period): 최근 30년 (티커 상장일이 30년 미만인 경우 상장일 이후 전체)
- 기본 입력 변환(transform): `log_close` (추세 및 기울기 기반 모형용), `log_return` (평균 수익률 기반 모형용)

---

## 4. 모형 명세

모든 모형은 공통 출력 형식인 변곡점 목록(`date`, `idx`, `type`: `peak` | `trough`, `price`)과 구간 레짐 테이블(`start_date`, `end_date`, `regime`: `long` | `short`, `periods`, `return_pct`, `mdd_pct`)을 반환한다.

### 4.1 Benchmark 1: Hodrick-Prescott (HP) Filter
- 적용 대상: `log_close`
- 기본 파라미터: Monthly 데이터 표준값 `lambda = 129600` (Ravn-Uhlig 규칙: $1600 \times (12/4)^4$), UI 슬라이더로 로그 스케일 조정 가능
- Peak / Trough 추출 규칙:
  - 추세선(`trend`)의 1차 차분 부호가 `+`에서 `-`로 전환되는 시점을 Peak, `-`에서 `+`로 전환되는 시점을 Trough로 식별
  - 옵션: 탐지된 추세 변곡점 전후 윈도우(기본 `±2` 기간) 내 실제 종가 최고점/최저점으로 스냅(snap)

### 4.2 Benchmark 2: Pagan-Sossounov 규칙 (및 ZigZag)
- Pagan-Sossounov (2003) 기본 규칙 (Monthly 기준):
  - 국소 극값 윈도우: 전후 `k = 8`개월 (슬라이더 조정 가능) 내 최고가(Peak) / 최저가(Trough) 후보 추출
  - 교대 강제(Alternation): 연속된 Peak 중 더 높은 값, 연속된 Trough 중 더 낮은 값만 유지하여 Peak-Trough 교대 보장
  - 최소 국면 기간(Minimum phase): 기본 `4`개월 미만 국면 제거
  - 최소 전체 사이클(Minimum cycle): 기본 `16`개월 미만 사이클 제거
  - 급락/급등 예외: 단일 국면 변동폭이 `20%` 이상이면 최소 기간 조건을 무시하고 유효 전환으로 인정
- ZigZag (보조 옵션):
  - 직전 극값 대비 역전 임계치(기본 `15%`) 돌파 시 Peak/Trough 확정

### 4.3 Core Model: `ruptures` 추천 구성
- 추천 기본 모형 (Known $K$): `Dynp(model="linear")` (또는 `Binseg`)
  - 입력 신호 구성: `log_close`와 시간 회귀항 `[1, t]`를 결합한 행렬
- 추천 기본 모형 (Unknown $K$): `Pelt(model="linear")`
  - 페널티(`pen`) 슬라이더로 변곡점 민감도 탐색
- 보조 비교 모형: `l2` on `log_return`, `rbf` on `log_return`
- 교대 이진 레짐 후처리: 동일 방향 세그먼트를 병합해 엄격한 Peak-Trough 교대 구조로 정규화 후, 전후 윈도우 내 실제 종가 극값으로 날짜 스냅

---

## 5. UI, 수동 실행 및 Gemini 이벤트 조회 (`app.py`, `events.py`, `charts.py`)

### 5.1 수동 실행(`Run`) 및 진행 상태 표시
- 사이드바 파라미터 변경 시 즉시 재계산하지 않고, `Run` 버튼 클릭 시에만 모형을 실행한다. (최초 진입 시 1회 자동 실행)
- `st.status`로 시계열 준비 및 활성 모형별 계산 진행 단계를 표시하고, 완료 결과는 `st.session_state`에 유지한다.
- 마지막 `Run` 이후 사이드바 설정이 변경되면 상단에 재실행 안내 배너를 표시한다.

### 5.2 메인 화면 Altair 차트 및 레짐 테이블
1. 가격 및 레짐 차트 (상단): 종가 라인(로그/선형 전환), Primary Model의 Long/Short 배경(`mark_rect`), HP 추세선 점선, Peak/Trough 마커
2. 모형별 변곡점 날짜 비교 트랙 (중단): 활성 모형별 변곡점 날짜(`mark_tick`) 병렬 비교
3. 모형별 상세 레짐 테이블 (하단): 구간 시작/종료일, 이벤트, 가격, 지속 기간, 구간 수익률(`%`), 최대 낙폭(`MDD`)

### 5.3 Gemini 이벤트 조회: BYOK 방식 (`Get Events`)
- 인증(BYOK): 사이드바에 `GEMINI_API_KEY` 입력란(비밀번호 마스킹)을 제공하며, 미입력 시 로컬 `.env` 또는 환경 변수의 `GEMINI_API_KEY`를 사용한다.
- 선택 가능 모형: `gemini-flash-lite-latest` (기본값), `gemini-flash-latest`, `gemini-4-hydrogen`
- 입력 데이터: Primary Model의 변곡점과 후속 레짐 통계(`date,type,price,next_regime,next_periods,next_return_pct,next_mdd_pct`)를 CSV로 직렬화한다. 변곡점이 20개를 초과하면 안내 경고와 함께 최근 20개만 전송한다.
- 조회 및 캐싱: `Get Events` 클릭 시 Google Search Grounding과 Structured Output으로 각 날짜별 실제 이벤트일 및 한국어 1~2문장 요약을 받아 `data/events.parquet`에 영구 캐싱한다.

---

## 6. 로컬 실행 및 테스트

```bash
# 대시보드 실행
.venv/bin/python -m streamlit run app.py

# 테스트 실행
.venv/bin/python -m pytest -v
```
