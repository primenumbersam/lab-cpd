"""Gemini-powered macro and market event lookup for detected turning points."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from google import genai
from google.genai import types
import pandas as pd
from pydantic import BaseModel, Field

from models import ModelResult

DATA_DIR = Path(__file__).resolve().parent / "data"
EVENTS_PATH = DATA_DIR / "events.parquet"
MAX_EVENT_CHANGEPOINTS = 20

GEMINI_MODELS = [
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-4-hydrogen",
]

_INTERVAL_WINDOW = {
    "1mo": "해당 월 전체 및 전후 ±1개월 (월말 라벨은 해당 월 전체 버킷을 대표함)",
    "1w": "해당 주간 및 전후 ±2주",
    "1d": "해당 거래일 전후 ±5거래일",
}


class TurningPointEvent(BaseModel):
    """Single turning-point event record returned by Gemini."""

    date: str = Field(description="입력 CSV의 변곡점 날짜 (YYYY-MM-DD)")
    type: str = Field(description="peak 또는 trough")
    event_date: str = Field(description="실제 주요 이벤트 발생일 또는 기간 (예: 2022-03-16, 2020-03)")
    event_summary: str = Field(
        description="한국어 간결체 1~2문장 요약. 핵심 이벤트명과 시장 반응만 기재"
    )


class TurningPointEventsResponse(BaseModel):
    """Structured list of turning-point event explanations."""

    events: list[TurningPointEvent]


def resolve_api_key(user_input: str = "") -> str:
    """Return user-provided API key or fall back to GEMINI_API_KEY env var."""
    cleaned = user_input.strip()
    if cleaned:
        return cleaned
    return os.environ.get("GEMINI_API_KEY", "").strip()


def make_events_cache_key(
    ticker: str,
    interval: str,
    model_name: str,
    gemini_model: str,
    csv_payload: str,
) -> str:
    """Create a deterministic cache key for a turning-point event lookup."""
    raw = f"{ticker}|{interval}|{model_name}|{gemini_model}|{csv_payload}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_cached_events(cache_key: str, path: Path = EVENTS_PATH) -> pd.DataFrame | None:
    """Load cached Gemini events from Parquet if cache_key exists."""
    if not path.exists():
        return None
    cached = pd.read_parquet(path)
    if cached.empty or "cache_key" not in cached.columns:
        return None
    sub = cached[cached["cache_key"] == cache_key]
    if sub.empty:
        return None
    return sub[["date", "type", "event_date", "event_summary"]].reset_index(drop=True)


def save_cached_events(
    cache_key: str,
    ticker: str,
    interval: str,
    model_name: str,
    gemini_model: str,
    events_df: pd.DataFrame,
    path: Path = EVENTS_PATH,
) -> None:
    """Persist Gemini events for cache_key into Parquet cache."""
    if events_df.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    to_save = events_df[["date", "type", "event_date", "event_summary"]].copy()
    to_save["cache_key"] = cache_key
    to_save["ticker"] = ticker
    to_save["interval"] = interval
    to_save["model_name"] = model_name
    to_save["gemini_model"] = gemini_model

    if path.exists():
        existing = pd.read_parquet(path)
        existing = existing[existing["cache_key"] != cache_key]
        combined = pd.concat([existing, to_save], ignore_index=True)
    else:
        combined = to_save
    combined.to_parquet(path, index=False)


def format_changepoints_csv(result: ModelResult, max_points: int | None = None) -> str:
    """Serialize Primary Model turning points and following regime stats to compact CSV."""
    cp = result.changepoints.copy()
    if cp.empty:
        return ""
    if max_points is not None and len(cp) > max_points:
        cp = cp.tail(max_points).copy()

    cp["date_str"] = pd.to_datetime(cp["date"]).dt.strftime("%Y-%m-%d")
    cp["price"] = cp["price"].round(2)

    reg = result.regimes.copy()
    if not reg.empty:
        reg["start_str"] = pd.to_datetime(reg["start_date"]).dt.strftime("%Y-%m-%d")
        reg_sub = reg[["start_str", "regime", "periods", "return_pct", "mdd_pct"]].copy()
        reg_sub["return_pct"] = reg_sub["return_pct"].round(2)
        reg_sub["mdd_pct"] = reg_sub["mdd_pct"].round(2)
        merged = cp.merge(reg_sub, left_on="date_str", right_on="start_str", how="left")
    else:
        merged = cp.copy()
        merged["regime"] = ""
        merged["periods"] = ""
        merged["return_pct"] = ""
        merged["mdd_pct"] = ""

    out = merged[["date_str", "type", "price", "regime", "periods", "return_pct", "mdd_pct"]].rename(
        columns={
            "date_str": "date",
            "regime": "next_regime",
            "periods": "next_periods",
            "return_pct": "next_return_pct",
            "mdd_pct": "next_mdd_pct",
        }
    )
    return out.to_csv(index=False).strip()


def build_system_prompt(ticker: str, interval: str) -> str:
    """Build concise per-record system prompt tailored to ticker and interval."""
    window_desc = _INTERVAL_WINDOW.get(interval, _INTERVAL_WINDOW["1mo"])
    return (
        "너는 금융 시계열 국면 전환점(turning point) 이벤트 분석가다.\n"
        f"- 대상 티커: {ticker}, 데이터 인터벌: {interval}\n"
        f"- 탐색 윈도우: {window_desc}\n"
        "- 입력된 CSV의 모든 변곡점 레코드(date, type)에 대해 1:1로 대응하는 이벤트를 조사하라.\n"
        "- 지수 ETF(SPY, QQQ 등)는 연준(FOMC) 통화정책, 물가·고용 지표, 시스템 리스크, 섹터 모멘텀을 우선 탐색하고, "
        "개별 종목은 실적 발표, 가이던스, 기업 고유 이슈를 우선 탐색하라.\n"
        "- Google 검색으로 실제 날짜와 사건을 확인한 뒤 답하라. 탐색 윈도우 내에 뚜렷한 단일 외부 이벤트가 확인되지 않으면 "
        "억지로 뉴스를 끼워 맞추지 말고 '특정 단일 이벤트 미확인(기술적 조정 또는 추세 피로 가능성)'으로 기재하라.\n"
        "- 각 레코드의 event_summary는 한국어 간결체(해라체) 1~2문장으로 제한하여 핵심 사건과 시장 반응만 간결하게 작성하라."
    )


def fetch_turning_point_events(
    api_key: str,
    model: str,
    ticker: str,
    interval: str,
    csv_payload: str,
) -> pd.DataFrame:
    """Call Gemini with Google Search grounding and return structured events DataFrame."""
    if not api_key:
        raise ValueError("GEMINI_API_KEY가 비어 있다.")
    if not csv_payload.strip():
        return pd.DataFrame(columns=["date", "type", "event_date", "event_summary"])

    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version="v1beta"),
    )
    system_prompt = build_system_prompt(ticker=ticker, interval=interval)
    user_prompt = (
        f"다음은 {ticker} ({interval}) Primary Model의 변곡점 목록 CSV다.\n"
        "각 날짜 레코드별로 주요 전환 이벤트를 조사해 JSON 스키마에 맞춰 반환하라.\n\n"
        f"```csv\n{csv_payload}\n```"
    )

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        tools=[types.Tool(google_search=types.GoogleSearch())],
        response_mime_type="application/json",
        response_schema=TurningPointEventsResponse,
        temperature=0.2,
    )

    response = client.models.generate_content(
        model=model,
        contents=user_prompt,
        config=config,
    )

    parsed = getattr(response, "parsed", None)
    if parsed is None:
        parsed = TurningPointEventsResponse.model_validate_json(response.text)

    rows = [item.model_dump() for item in parsed.events]
    return pd.DataFrame(rows, columns=["date", "type", "event_date", "event_summary"])
