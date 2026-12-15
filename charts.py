"""Altair chart builders for regime visualization and change point comparison."""

from __future__ import annotations

import altair as alt
import pandas as pd

from models import ModelResult


def build_regime_price_chart(
    df: pd.DataFrame,
    primary_result: ModelResult,
    hp_trend: pd.Series | None = None,
    log_scale: bool = True,
    brush: alt.SelectionParameter | None = None,
) -> alt.LayerChart:
    """Build price chart with alternating Long/Short regime bands and Peak/Trough markers."""
    y_scale = alt.Scale(type="log", zero=False) if log_scale else alt.Scale(zero=False)
    x_domain = [df["date"].min(), df["date"].max()]

    plot_df = df[["date", "close"]].copy()
    if hp_trend is not None:
        plot_df["hp_trend"] = hp_trend.values

    layers: list[alt.Chart] = []

    if not primary_result.regimes.empty:
        reg_df = primary_result.regimes.copy()
        reg_chart = (
            alt.Chart(reg_df)
            .mark_rect(opacity=0.14)
            .encode(
                x=alt.X("start_date:T", scale=alt.Scale(domain=x_domain)),
                x2="end_date:T",
                color=alt.Color(
                    "regime:N",
                    scale=alt.Scale(domain=["long", "short"], range=["#2ecc71", "#e74c3c"]),
                    legend=alt.Legend(title="Regime", orient="top", direction="horizontal"),
                ),
                tooltip=[
                    alt.Tooltip("regime:N", title="Regime"),
                    alt.Tooltip("start_date:T", title="Start", format="%Y-%m-%d"),
                    alt.Tooltip("end_date:T", title="End", format="%Y-%m-%d"),
                    alt.Tooltip("periods:Q", title="Periods"),
                    alt.Tooltip("return_pct:Q", title="Return (%)", format=".2f"),
                    alt.Tooltip("mdd_pct:Q", title="MDD (%)", format=".2f"),
                ],
            )
        )
        layers.append(reg_chart)

    price_line = (
        alt.Chart(plot_df)
        .mark_line(color="#1f77b4", strokeWidth=1.8)
        .encode(
            x=alt.X("date:T", title="", scale=alt.Scale(domain=x_domain)),
            y=alt.Y("close:Q", title="Close Price", scale=y_scale),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                alt.Tooltip("close:Q", title="Close", format=",.2f"),
            ],
        )
    )
    if brush is not None:
        price_line = price_line.add_params(brush)
    layers.append(price_line)

    if hp_trend is not None:
        trend_line = (
            alt.Chart(plot_df)
            .mark_line(color="#f39c12", strokeDash=[5, 3], strokeWidth=1.6)
            .encode(
                x="date:T",
                y=alt.Y("hp_trend:Q", scale=y_scale),
                tooltip=[
                    alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                    alt.Tooltip("hp_trend:Q", title="HP Trend", format=",.2f"),
                ],
            )
        )
        layers.append(trend_line)

    if not primary_result.changepoints.empty:
        cp_df = primary_result.changepoints.copy()
        cp_rules = (
            alt.Chart(cp_df)
            .mark_rule(strokeDash=[2, 2], opacity=0.45)
            .encode(
                x="date:T",
                color=alt.Color(
                    "type:N",
                    scale=alt.Scale(domain=["peak", "trough"], range=["#c0392b", "#27ae60"]),
                    legend=None,
                ),
            )
        )
        cp_points = (
            alt.Chart(cp_df)
            .mark_point(filled=True, size=130, opacity=0.95)
            .encode(
                x="date:T",
                y=alt.Y("price:Q", scale=y_scale),
                shape=alt.Shape(
                    "type:N",
                    scale=alt.Scale(domain=["peak", "trough"], range=["triangle-down", "triangle-up"]),
                    legend=alt.Legend(title="Turning Point", orient="top", direction="horizontal"),
                ),
                color=alt.Color(
                    "type:N",
                    scale=alt.Scale(domain=["peak", "trough"], range=["#c0392b", "#27ae60"]),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                    alt.Tooltip("type:N", title="Type"),
                    alt.Tooltip("price:Q", title="Price", format=",.2f"),
                ],
            )
        )
        layers.extend([cp_rules, cp_points])

    return alt.layer(*layers).properties(
        height=380,
        title=f"Price & Alternating Regime ({primary_result.name})",
    )


def build_comparison_track(
    results: list[ModelResult],
    x_domain: tuple[pd.Timestamp, pd.Timestamp],
) -> alt.LayerChart | alt.Chart:
    """Build multi-model Peak/Trough date comparison timeline with clear per-model swimlanes."""
    if not results:
        empty_df = pd.DataFrame({"date": [], "model": [], "type": [], "price": []})
        return alt.Chart(empty_df).mark_point().properties(height=160, title="Change Point Date Comparison Across Models")

    model_order = [r.name for r in results]
    track_df = pd.DataFrame(
        [
            {
                "model": r.name,
                "x_start": x_domain[0],
                "x_end": x_domain[1],
                "is_even": i % 2 == 0,
            }
            for i, r in enumerate(results)
        ]
    )

    y_enc = alt.Y(
        "model:N",
        title="",
        sort=model_order,
        scale=alt.Scale(paddingInner=0.15, paddingOuter=0.25),
        axis=alt.Axis(labelLimit=240, labelFontSize=12, labelPadding=10, tickSize=0, domain=False),
    )

    bands = (
        alt.Chart(track_df[track_df["is_even"]])
        .mark_rect(color="#888888", opacity=0.09)
        .encode(
            x=alt.X("x_start:T", scale=alt.Scale(domain=list(x_domain))),
            x2="x_end:T",
            y=y_enc,
        )
    )

    baselines = (
        alt.Chart(track_df)
        .mark_rule(color="#94a3b8", opacity=0.5, strokeWidth=1.5)
        .encode(
            x=alt.X("x_start:T", scale=alt.Scale(domain=list(x_domain))),
            x2="x_end:T",
            y=y_enc,
        )
    )

    frames: list[pd.DataFrame] = []
    for res in results:
        if res.changepoints.empty:
            continue
        sub = res.changepoints.copy()
        sub["model"] = res.name
        frames.append(sub)

    layers: list[alt.Chart] = [bands, baselines]
    if frames:
        all_cp = pd.concat(frames, ignore_index=True)
        points = (
            alt.Chart(all_cp)
            .mark_point(filled=True, size=150, opacity=0.95, stroke="white", strokeWidth=0.8)
            .encode(
                x=alt.X("date:T", title="Date", scale=alt.Scale(domain=list(x_domain))),
                y=y_enc,
                color=alt.Color(
                    "type:N",
                    scale=alt.Scale(domain=["peak", "trough"], range=["#c0392b", "#27ae60"]),
                    legend=alt.Legend(title="Turning Point", orient="top", direction="horizontal"),
                ),
                shape=alt.Shape(
                    "type:N",
                    scale=alt.Scale(domain=["peak", "trough"], range=["triangle-down", "triangle-up"]),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("model:N", title="Model"),
                    alt.Tooltip("date:T", title="Date", format="%Y-%m-%d"),
                    alt.Tooltip("type:N", title="Type"),
                    alt.Tooltip("price:Q", title="Price", format=",.2f"),
                ],
            )
        )
        layers.append(points)

    return alt.layer(*layers).properties(
        height=max(180, 56 * len(results)),
        title="Change Point Date Comparison Across Models",
    )


def build_combined_dashboard_chart(
    df: pd.DataFrame,
    primary_result: ModelResult,
    results: list[ModelResult],
    hp_trend: pd.Series | None = None,
    log_scale: bool = True,
    brush: alt.SelectionParameter | None = None,
) -> alt.VConcatChart:
    """Vertically concatenate price and model comparison charts with shared X-axis alignment."""
    x_domain = (df["date"].min(), df["date"].max())
    top = build_regime_price_chart(
        df=df,
        primary_result=primary_result,
        hp_trend=hp_trend,
        log_scale=log_scale,
        brush=brush,
    ).properties(width=800)
    bottom = build_comparison_track(
        results=results,
        x_domain=x_domain,
    ).properties(width=800)

    return alt.vconcat(top, bottom, spacing=12).resolve_scale(x="shared")
