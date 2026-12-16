"""Streamlit dashboard for financial time series regime decomposition."""

from __future__ import annotations

from dotenv import load_dotenv
import altair as alt
import pandas as pd
import streamlit as st

from charts import build_combined_dashboard_chart
from data_loader import DEFAULT_TICKERS, load_or_fetch_prices, prepare_series
from events import (
    GEMINI_MODELS,
    MAX_EVENT_CHANGEPOINTS,
    fetch_turning_point_events,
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

load_dotenv()

st.set_page_config(page_title="Financial Regime Decomposition", layout="wide")
st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        max-width: 1280px;
        margin: 0 auto;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("롱숏 국면 분리")


@st.cache_data(show_spinner="Loading Parquet price cache...")
def get_prices(tickers: tuple[str, ...], refresh_nonce: int) -> pd.DataFrame:
    return load_or_fetch_prices(list(tickers), force_refresh=(refresh_nonce > 0))


if "refresh_nonce" not in st.session_state:
    st.session_state["refresh_nonce"] = 0
if "events_cache" not in st.session_state:
    st.session_state["events_cache"] = {}

with st.sidebar:
    st.header("Data & Interval")
    ticker_choice = st.selectbox("Target Ticker", options=DEFAULT_TICKERS, index=0)
    custom_ticker = st.text_input("Or Custom Ticker (optional)", value="").strip().upper()
    active_ticker = custom_ticker if custom_ticker else ticker_choice

    interval = st.selectbox("Time Interval", options=["1mo", "1w", "1d"], index=0)
    log_scale = st.checkbox("Log Price Scale", value=True)

    if st.button("Refresh Parquet Data"):
        st.session_state["refresh_nonce"] += 1
        st.cache_data.clear()

    tickers_to_load = tuple(sorted(set(DEFAULT_TICKERS + [active_ticker])))
    raw_prices = get_prices(tickers_to_load, st.session_state["refresh_nonce"])
    ticker_dates = raw_prices.loc[raw_prices["ticker"] == active_ticker, "date"]
    min_avail = pd.to_datetime(ticker_dates.min()).date()
    max_avail = pd.to_datetime(ticker_dates.max()).date()
    default_start = max(min_avail, (pd.Timestamp(max_avail) - pd.DateOffset(years=30)).date())

    date_range = st.date_input(
        "Date Range",
        value=(default_start, max_avail),
        min_value=min_avail,
        max_value=max_avail,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = default_start, max_avail

    st.divider()
    st.header("Models")

    use_hp = st.checkbox("HP Filter", value=True)
    if use_hp:
        hp_exp = st.slider("HP log10(lambda)", min_value=1.0, max_value=7.0, value=5.11, step=0.1)
        hp_lambda = float(10.0 ** hp_exp)
        hp_snap = st.slider("HP Snap Window", min_value=0, max_value=6, value=2)

    use_ps = st.checkbox("Pagan-Sossounov", value=True)
    if use_ps:
        ps_window = st.slider("PS Window (k)", min_value=2, max_value=16, value=8)
        ps_min_phase = st.slider("PS Min Phase", min_value=2, max_value=12, value=4)
        ps_min_cycle = st.slider("PS Min Cycle", min_value=6, max_value=36, value=16)
        ps_override = st.slider("PS Override (%)", min_value=5.0, max_value=40.0, value=20.0, step=1.0)

    use_zz = st.checkbox("ZigZag", value=False)
    if use_zz:
        zz_thresh = st.slider("ZigZag Threshold (%)", min_value=5.0, max_value=35.0, value=15.0, step=1.0)

    use_rpt = st.checkbox("ruptures", value=True)
    if use_rpt:
        rpt_search = st.selectbox("Search Method", options=["Dynp", "Pelt", "Binseg"], index=0)
        rpt_cost = st.selectbox("Cost Model", options=["linear", "l2", "rbf"], index=0)
        if rpt_search == "Pelt":
            rpt_pen = st.slider("Penalty", min_value=0.05, max_value=20.0, value=1.5, step=0.05)
            rpt_k = 6
        else:
            rpt_k = st.slider("Number of Breakpoints (K)", min_value=1, max_value=25, value=8)
            rpt_pen = 1.5
        rpt_snap = st.slider("ruptures Snap Window", min_value=0, max_value=6, value=2)

    run_clicked = st.button("Run", type="primary", use_container_width=True)

    st.divider()
    st.header("Gemini Events (BYOK)")
    user_api_key = st.text_input("GEMINI_API_KEY", type="password", value="")
    active_api_key = resolve_api_key(user_api_key)
    if not user_api_key and active_api_key:
        st.caption("Using configured GEMINI_API_KEY from environment.")
    gemini_model = st.selectbox("Gemini Model", options=GEMINI_MODELS, index=0)

current_params = {
    "ticker": active_ticker,
    "interval": interval,
    "start_date": str(start_date),
    "end_date": str(end_date),
    "use_hp": use_hp,
    "hp_lambda": hp_lambda if use_hp else None,
    "hp_snap": hp_snap if use_hp else None,
    "use_ps": use_ps,
    "ps_window": ps_window if use_ps else None,
    "ps_min_phase": ps_min_phase if use_ps else None,
    "ps_min_cycle": ps_min_cycle if use_ps else None,
    "ps_override": ps_override if use_ps else None,
    "use_zz": use_zz,
    "zz_thresh": zz_thresh if use_zz else None,
    "use_rpt": use_rpt,
    "rpt_search": rpt_search if use_rpt else None,
    "rpt_cost": rpt_cost if use_rpt else None,
    "rpt_k": rpt_k if use_rpt else None,
    "rpt_pen": rpt_pen if use_rpt else None,
    "rpt_snap": rpt_snap if use_rpt else None,
}

if not (use_hp or use_ps or use_zz or use_rpt):
    st.warning("Select at least one model from the sidebar.")
    st.stop()

should_run = run_clicked or ("last_run_params" not in st.session_state)
if should_run:
    with st.status("모형 계산 중...", expanded=True) as status:
        st.write(f"시계열 준비 중 ({active_ticker}, {interval})...")
        df = prepare_series(
            raw_prices,
            ticker=active_ticker,
            interval=interval,
            start_date=str(start_date),
            end_date=str(end_date),
        )
        results: list[ModelResult] = []
        hp_trend = None

        if use_hp:
            st.write("HP Filter 계산 중...")
            hp_res = run_hp_filter(df, lamb=hp_lambda, snap_window=hp_snap)
            results.append(hp_res)
            hp_trend = hp_res.trend

        if use_ps:
            st.write("Pagan-Sossounov 계산 중...")
            results.append(
                run_pagan_sossounov(
                    df,
                    window=ps_window,
                    min_phase=ps_min_phase,
                    min_cycle=ps_min_cycle,
                    override_pct=ps_override,
                )
            )

        if use_zz:
            st.write("ZigZag 계산 중...")
            results.append(run_zigzag(df, threshold_pct=zz_thresh))

        if use_rpt:
            st.write(f"ruptures ({rpt_search}, {rpt_cost}) 계산 중...")
            results.append(
                run_ruptures(
                    df,
                    search_method=rpt_search,
                    cost_model=rpt_cost,
                    n_bkps=rpt_k,
                    penalty=rpt_pen,
                    snap_window=rpt_snap,
                )
            )

        st.session_state["calc_df"] = df
        st.session_state["calc_results"] = results
        st.session_state["calc_hp_trend"] = hp_trend
        st.session_state["last_run_params"] = current_params
        status.update(label="모형 계산 완료", state="complete", expanded=False)
elif current_params != st.session_state["last_run_params"]:
    st.info("설정이 변경되었다. 사이드바의 Run 버튼을 눌러 재계산하라.")

df = st.session_state["calc_df"]
results = st.session_state["calc_results"]
hp_trend = st.session_state["calc_hp_trend"]

primary_names = [r.name for r in results]
default_primary_idx = max(0, len(primary_names) - 1)
primary_name = st.selectbox("Primary Regime Overlay Model", options=primary_names, index=default_primary_idx)
primary_result = next(r for r in results if r.name == primary_name)

show_hp_overlay = st.checkbox("Overlay HP Trend Line", value=(hp_trend is not None)) if hp_trend is not None else False

brush = alt.selection_interval(encodings=["x"], name="time_brush")
combined_chart = build_combined_dashboard_chart(
    df,
    primary_result=primary_result,
    results=results,
    hp_trend=hp_trend if show_hp_overlay else None,
    log_scale=log_scale,
    brush=brush,
)
st.altair_chart(combined_chart, width="stretch")

st.subheader("Detected Turning Points & Regimes")
tabs = st.tabs([r.name for r in results])
for tab, res in zip(tabs, results):
    with tab:
        reg_disp = res.regimes.copy()
        if not reg_disp.empty:
            reg_disp["start_date"] = reg_disp["start_date"].dt.strftime("%Y-%m-%d")
            reg_disp["end_date"] = reg_disp["end_date"].dt.strftime("%Y-%m-%d")
            reg_disp["start_price"] = reg_disp["start_price"].round(2)
            reg_disp["end_price"] = reg_disp["end_price"].round(2)
            reg_disp["return_pct"] = reg_disp["return_pct"].round(2)
            reg_disp["mdd_pct"] = reg_disp["mdd_pct"].round(2)
        cols = [
            "start_date",
            "start_event",
            "start_price",
            "end_date",
            "end_event",
            "end_price",
            "regime",
            "periods",
            "return_pct",
            "mdd_pct",
        ]
        st.dataframe(
            reg_disp[cols] if not reg_disp.empty else reg_disp,
            hide_index=True,
            width="stretch",
        )

st.divider()
st.subheader(f"Turning Point Events ({primary_name})")
total_cps = len(primary_result.changepoints)
csv_payload = format_changepoints_csv(primary_result, max_points=MAX_EVENT_CHANGEPOINTS)
if not csv_payload:
    st.info("Primary Model에서 식별된 변곡점이 없다.")
else:
    if total_cps > MAX_EVENT_CHANGEPOINTS:
        st.warning(
            f"식별된 변곡점이 {total_cps}개로 최대 제한({MAX_EVENT_CHANGEPOINTS}개)을 초과하여 최근 {MAX_EVENT_CHANGEPOINTS}개만 전송한다."
        )

    with st.expander("전송할 변곡점 CSV 미리보기", expanded=False):
        st.code(csv_payload, language="csv")

    run_ticker = st.session_state["last_run_params"]["ticker"]
    run_interval = st.session_state["last_run_params"]["interval"]
    cache_key = make_events_cache_key(
        ticker=run_ticker,
        interval=run_interval,
        model_name=primary_name,
        gemini_model=gemini_model,
        csv_payload=csv_payload,
    )

    if st.button("Get Events", type="primary", disabled=not bool(active_api_key)):
        with st.spinner(f"{gemini_model}로 {run_ticker} 주요 이벤트 조회 중..."):
            try:
                events_df = fetch_turning_point_events(
                    api_key=active_api_key,
                    model=gemini_model,
                    ticker=run_ticker,
                    interval=run_interval,
                    csv_payload=csv_payload,
                )
                st.session_state["events_cache"][cache_key] = events_df
                save_cached_events(
                    cache_key=cache_key,
                    ticker=run_ticker,
                    interval=run_interval,
                    model_name=primary_name,
                    gemini_model=gemini_model,
                    events_df=events_df,
                )
            except Exception as exc:
                st.error(f"Gemini 이벤트 조회 실패: {exc}")

    if not active_api_key:
        st.caption("사이드바에 GEMINI_API_KEY를 입력하거나 .env에 설정하면 Get Events를 사용할 수 있다.")

    cached_events = st.session_state["events_cache"].get(cache_key)
    if cached_events is None:
        cached_events = load_cached_events(cache_key)
        if cached_events is not None:
            st.session_state["events_cache"][cache_key] = cached_events
    if cached_events is not None:
        st.dataframe(cached_events, hide_index=True, width="stretch")
