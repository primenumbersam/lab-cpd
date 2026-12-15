# Financial Regime Decomposition Specification

## 1. 프로젝트 개요

금융 자산 지수(`SPY`, `QQQ` 등)의 시계열 데이터를 입력받아 국면 전환점(change point) 및 교대 이진 레짐(alternating binary regime)을 탐지하고 비교하는 실험용 대시보드.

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
- 시각화: `Altair`
- UI 프레임워크: `Streamlit`

```text
models-decomposition/
├── .venv/
├── data/
│   ├── prices.parquet          # 일간 OHLCV 원천 데이터 캐시
│   └── experiments.parquet     # (선택) 파라미터별 탐지 결과 저장소
├── pyproject.toml
├── spec.md
├── data_loader.py              # 데이터 수집, parquet 캐싱, 리샘플링 및 변환
├── models.py                   # HP filter, Pagan-Sossounov, ZigZag, ruptures 공통 래퍼
├── charts.py                   # Altair 기반 가격/레짐 및 변곡점 비교 차트
└── app.py                      # Streamlit 대시보드 엔트리포인트
```

---

## 3. 데이터 파이프라인 및 기본값

### 3.1 원천 데이터 및 캐싱
- 기본 타깃 티커(target): `SPY`, `QQQ`
- 원천 해상도: Daily OHLCV (최대 가용 기간 전체 수집 후 `data/prices.parquet`에 저장)
- 갱신 정책: 로컬 `prices.parquet` 존재 시 캐시 우선 로드, UI 내 수동 업데이트 버튼으로 최신 일자 증분/재수집

### 3.2 리샘플링 및 기본 분석 설정
- 기본 분석 인터벌(interval): Monthly (`1mo`, 월말 종가 기준 리샘플링)
- 선택 가능 인터벌: `1d`, `1w`, `1mo`
- 기본 분석 기간(period): 최근 30년 (티커 상장일이 30년 미만인 경우 상장일 이후 전체, 예: `SPY` 1993~, `QQQ` 1999~)
- 기본 입력 변환(transform): `log(Close)` (추세 및 기울기 기반 모형용), `log_return` (평균 수익률 기반 모형용)

---

## 4. 모형 명세

모든 모형은 공통 출력 형식인 변곡점 목록(`date`, `type`: `peak` | `trough`)과 구간 레짐 테이블(`start_date`, `end_date`, `regime`: `long` | `short`, `return`)을 반환한다.

### 4.1 Benchmark 1: Hodrick-Prescott (HP) Filter
- 적용 대상: `log(Close)`
- 기본 파라미터: Monthly 데이터 표준값 `lambda = 129600` (Ravn-Uhlig 규칙: $1600 \times (12/4)^4$), UI 슬라이더로 로그 스케일 조정 가능
- Peak / Trough 추출 규칙:
  - 추세선(`trend`)의 1차 차분 부호가 `+`에서 `-`로 전환되는 시점을 Peak, `-`에서 `+`로 전환되는 시점을 Trough로 식별
  - 옵션: 탐지된 추세 변곡점 전후 윈도우(기본 `±2` 기간) 내 실제 종가 최고점/최저점으로 스냅(snap)

### 4.2 Benchmark 2: Pagan-Sossounov 규칙 (및 ZigZag)
월간 주식 시장의 강세장/약세장 사이클 판별을 위한 고전적 규칙 모형.
- Pagan-Sossounov (2003) 기본 규칙 (Monthly 기준):
  - 국소 극값 윈도우: 전후 `k = 8`개월 (슬라이더 조정 가능) 내 최고가(Peak) / 최저가(Trough) 후보 추출
  - 교대 강제(Alternation): 연속된 Peak 중 더 높은 값, 연속된 Trough 중 더 낮은 값만 유지하여 Peak-Trough 교대 보장
  - 최소 국면 기간(Minimum phase): 기본 `4`개월 미만 국면 제거
  - 최소 전체 사이클(Minimum cycle, Peak-to-Peak 또는 Trough-to-Trough): 기본 `16`개월 미만 사이클 제거
  - 급락/급등 예외: 단일 국면 변동폭이 `20%` 이상이면 최소 기간 조건을 무시하고 유효 전환으로 인정
- ZigZag (보조 옵션):
  - 직전 극값 대비 역전 임계치(기본 `15%` 또는 `20%`) 돌파 시 Peak/Trough 확정

### 4.3 Core Model: `ruptures` 추천 구성
주가 지수의 `log(Close)`에서 상승 추세(Long)와 하락 추세(Short)의 전환점을 찾는 것이 목적이므로, 단순 평균 이동(`l2` on price)보다 추세 기울기 변화를 직접 모델링하는 `linear` 비용 함수를 기본 추천 모형으로 채택한다.

- 추천 기본 모형 (Known $K$): `Dynp(model="linear")`
  - 입력 신호 구성: 타깃 `log(Close)`와 시간 회귀항 `[1, t]`를 결합한 행렬
  - 이유: 각 세그먼트를 선형 추세로 적합하므로, 변곡점이 곧 추세 기울기가 꺾이는 지점(Peak/Trough 후보)에 해당하며 동적 계획법으로 전역 최적해를 보장한다.
- 추천 기본 모형 (Unknown $K$): `Pelt(model="linear")` (또는 `Binseg(model="linear")`)
  - 페널티(`pen`) 슬라이더를 통해 변곡점 개수가 자동 결정되는 민감도를 탐색한다.
- 보조 비교 모형: `l2` on `log_return` (수익률 평균 레짐 변화 탐지), `rbf` on `log_return` (분포/변동성 변화 탐지)
- 교대 이진 레짐 후처리 (Alternating Enforcement):
  - `ruptures`가 반환한 $K$개 변곡점으로 나뉜 $K+1$개 세그먼트의 추세 기울기(또는 평균 수익률) 부호로 `long`(`+`) / `short`(`-`) 판별
  - 동일한 방향(`long`-`long` 또는 `short`-`short`)이 연속될 경우 인접 세그먼트를 병합하여 엄격한 Peak-Trough 교대 구조로 정규화
  - 옵션: 변곡점 전후 윈도우 내 실제 종가 극값으로 날짜 스냅

---

## 5. UI 및 Altair 시각화 명세 (`app.py`, `charts.py`)

### 5.1 사이드바 컨트롤
- 타깃 티커 선택 (`SPY`, `QQQ` 등), 데이터 갱신 버튼
- 분석 기간(시작일~종료일) 및 타임 인터벌(`1mo` 기본, `1w`, `1d`)
- 활성화할 모형 체크박스 및 모형별 파라미터:
  - HP Filter: `lambda`
  - Pagan-Sossounov / ZigZag: `window(k)`, `min_phase`, `threshold(%)`
  - ruptures: 탐색 방식(`Dynp` / `Pelt` / `Binseg`), 비용 함수(`linear` 기본 / `l2` / `rbf`), `K` 또는 `penalty`, 실제 가격 스냅 여부

### 5.2 메인 화면 Altair 차트
1. 가격 및 레짐 차트 (상단):
   - 로그 스케일(또는 선형) 종가 라인 차트
   - 선택된 주 모형의 Long/Short 구간을 반투명 배경(`mark_rect`, 예: Long 연한 녹색, Short 연한 적색)으로 표시
   - HP Filter 추세선 점선 오버레이 옵션
   - Peak(역삼각형/상단 마커) 및 Trough(삼각형/하단 마커) 포인트 표시
2. 모형별 변곡점 날짜 비교 트랙 (중단):
   - Y축: 모형명 (`HP Filter`, `Pagan-Sossounov`, `ruptures (linear)` 등)
   - X축: 시간 (상단 차트와 X축 스케일 공유)
   - 각 모형이 식별한 Peak/Trough 날짜를 색상 구분된 틱(`mark_tick`) 또는 포인트로 나란히 배치하여 날짜 일치도와 선행/후행 차이를 직관적으로 비교
3. 인터랙티브 브러시 및 상세 테이블 (하단):
   - 차트 내 특정 구간 드래그 선택 또는 모형별 탭을 통해 식별된 Peak/Trough 날짜, 국면 기간(개월 수), 구간 수익률(`%`), 최대 낙폭(`MDD`) 요약 테이블 출력
