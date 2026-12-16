"""Verification tests for data_loader, models, charts, and Streamlit app."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
from streamlit.testing.v1 import AppTest

from charts import build_combined_dashboard_chart, build_comparison_track, build_regime_price_chart
from data_loader import DEFAULT_TICKERS, PRICES_PATH, load_or_fetch_prices, prepare_series
from events import (
    GEMINI_MODELS,
    MAX_EVENT_CHANGEPOINTS,
    build_system_prompt,
    format_changepoints_csv,
    load_cached_events,
    make_events_cache_key,
    resolve_api_key,
    save_cached_events,
)
from models import (
    ModelResult,
    run_hp_filter,
    run_pagan_sossounov,
    run_ruptures,
    run_zigzag,
)


def _assert_valid_result(res: ModelResult, df: pd.DataFrame) -> None:
    assert not res.regimes.empty
    # Regimes must cover from start to end of df
    assert res.regimes.iloc[0]["start_date"] == df.iloc[0]["date"]
    assert res.regimes.iloc[-1]["end_date"] == df.iloc[-1]["date"]

    # Turning points must strictly alternate peak/trough
    types = res.changepoints["type"].tolist()
    for i in range(len(types) - 1):
        assert types[i] != types[i + 1], f"{res.name} did not alternate: {types}"

    # Regimes must strictly alternate long/short
    regimes = res.regimes["regime"].tolist()
    for i in range(len(regimes) - 1):
        assert regimes[i] != regimes[i + 1], f"{res.name} regimes did not alternate: {regimes}"


def test_parquet_cache_and_prepare() -> None:
    prices = load_or_fetch_prices(DEFAULT_TICKERS)
    assert PRICES_PATH.exists()
    assert set(DEFAULT_TICKERS).issubset(set(prices["ticker"].unique()))

    # Second load should hit Parquet cache cleanly
    cached = load_or_fetch_prices(DEFAULT_TICKERS)
    assert len(cached) == len(prices)

    for ticker in DEFAULT_TICKERS:
        for interval in ["1mo", "1w", "1d"]:
            df = prepare_series(cached, ticker=ticker, interval=interval)
            assert not df.empty
            assert {"date", "close", "log_close", "log_return"}.issubset(df.columns)


def test_all_models_and_charts() -> None:
    prices = load_or_fetch_prices(DEFAULT_TICKERS)
    for ticker in DEFAULT_TICKERS:
        df = prepare_series(prices, ticker=ticker, interval="1mo")
        hp = run_hp_filter(df, lamb=129600.0, snap_window=2)
        ps = run_pagan_sossounov(df, window=8, min_phase=4, min_cycle=16, override_pct=20.0)
        zz = run_zigzag(df, threshold_pct=15.0)
        rpt_dynp = run_ruptures(df, search_method="Dynp", cost_model="linear", n_bkps=8, snap_window=2)
        rpt_pelt = run_ruptures(df, search_method="Pelt", cost_model="linear", penalty=1.5, snap_window=2)
        rpt_l2 = run_ruptures(df, search_method="Binseg", cost_model="l2", n_bkps=6, snap_window=2)

        for res in [hp, ps, zz, rpt_dynp, rpt_pelt, rpt_l2]:
            _assert_valid_result(res, df)

        price_chart = build_regime_price_chart(df, primary_result=rpt_dynp, hp_trend=hp.trend, log_scale=True)
        comp_chart = build_comparison_track([hp, ps, rpt_dynp], x_domain=(df["date"].min(), df["date"].max()))
        combined_chart = build_combined_dashboard_chart(
            df,
            primary_result=rpt_dynp,
            results=[hp, ps, rpt_dynp],
            hp_trend=hp.trend,
            log_scale=True,
        )
        assert "layer" in price_chart.to_dict()
        assert "layer" in comp_chart.to_dict()
        assert "vconcat" in combined_chart.to_dict()
        assert {"start_event", "start_price", "end_event", "end_price"}.issubset(rpt_dynp.regimes.columns)


def test_events_helpers(tmp_path: Path) -> None:
    assert GEMINI_MODELS[0] == "gemini-flash-lite-latest"
    assert MAX_EVENT_CHANGEPOINTS == 20
    assert resolve_api_key("  test-key  ") == "test-key"

    prompt_1mo = build_system_prompt("SPY", "1mo")
    assert "SPY" in prompt_1mo
    assert "±1개월" in prompt_1mo

    prices = load_or_fetch_prices(["SPY"])
    df = prepare_series(prices, ticker="SPY", interval="1d")
    res = run_zigzag(df, threshold_pct=5.0)
    assert len(res.changepoints) > MAX_EVENT_CHANGEPOINTS

    csv_full = format_changepoints_csv(res)
    assert len(csv_full.splitlines()) == len(res.changepoints) + 1

    csv_capped = format_changepoints_csv(res, max_points=MAX_EVENT_CHANGEPOINTS)
    assert len(csv_capped.splitlines()) == MAX_EVENT_CHANGEPOINTS + 1

    cache_file = tmp_path / "events.parquet"
    key = make_events_cache_key("SPY", "1d", "ZigZag", "gemini-flash-lite-latest", csv_capped)
    assert load_cached_events(key, path=cache_file) is None

    sample_events = pd.DataFrame(
        [
            {
                "date": "2020-03-23",
                "type": "trough",
                "event_date": "2020-03-23",
                "event_summary": "연준 무제한 QE 발표로 반등했다.",
            }
        ]
    )
    save_cached_events(key, "SPY", "1d", "ZigZag", "gemini-flash-lite-latest", sample_events, path=cache_file)
    loaded = load_cached_events(key, path=cache_file)
    assert loaded is not None
    assert len(loaded) == 1
    assert loaded.iloc[0]["event_date"] == "2020-03-23"


def test_streamlit_app_smoke() -> None:
    at = AppTest.from_file("app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.title) == 1
