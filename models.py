"""Regime decomposition and Peak/Trough change point detection models."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
import ruptures as rpt
import statsmodels.api as sm


@dataclass
class ModelResult:
    """Unified output for all regime decomposition models."""

    name: str
    changepoints: pd.DataFrame  # columns: date, idx, type ('peak'|'trough'), price
    regimes: pd.DataFrame       # columns: start_date, end_date, start_idx, end_idx, regime, periods, return_pct, mdd_pct
    trend: pd.Series | None = None


def _snap_to_extrema(df: pd.DataFrame, idx: int, cp_type: str, window: int) -> int:
    """Snap a candidate breakpoint index to local max/min close price within window."""
    if window <= 0:
        return idx
    lo = max(0, idx - window)
    hi = min(len(df), idx + window + 1)
    sub = df.iloc[lo:hi]
    if cp_type == "peak":
        return int(sub["close"].idxmax())
    return int(sub["close"].idxmin())


def _enforce_alternating_extrema(
    df: pd.DataFrame,
    candidates: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Ensure turning points strictly alternate between peak and trough."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: x[0])
    result: list[tuple[int, str]] = []
    for idx, cp_type in ordered:
        if not result:
            result.append((idx, cp_type))
            continue
        prev_idx, prev_type = result[-1]
        if idx == prev_idx:
            continue
        if cp_type == prev_type:
            prev_price = float(df.loc[prev_idx, "close"])
            curr_price = float(df.loc[idx, "close"])
            if (cp_type == "peak" and curr_price > prev_price) or (
                cp_type == "trough" and curr_price < prev_price
            ):
                result[-1] = (idx, cp_type)
        else:
            result.append((idx, cp_type))
    return result


def _build_outputs(
    df: pd.DataFrame,
    name: str,
    extrema: list[tuple[int, str]],
    trend: pd.Series | None = None,
) -> ModelResult:
    """Construct standardized changepoints and alternating regime summary DataFrames."""
    cp_rows = [
        {
            "date": df.loc[idx, "date"],
            "idx": int(idx),
            "type": cp_type,
            "price": float(df.loc[idx, "close"]),
        }
        for idx, cp_type in extrema
    ]
    cp_df = pd.DataFrame(cp_rows, columns=["date", "idx", "type", "price"])

    n = len(df)
    segments: list[tuple[int, int, str]] = []
    if not extrema:
        direction = "long" if df.loc[n - 1, "close"] >= df.loc[0, "close"] else "short"
        segments.append((0, n - 1, direction))
    else:
        first_idx, first_type = extrema[0]
        if first_idx > 0:
            init_regime = "long" if first_type == "peak" else "short"
            segments.append((0, first_idx, init_regime))

        for i in range(len(extrema) - 1):
            s_idx, s_type = extrema[i]
            e_idx, _ = extrema[i + 1]
            regime = "long" if s_type == "trough" else "short"
            segments.append((s_idx, e_idx, regime))

        last_idx, last_type = extrema[-1]
        if last_idx < n - 1:
            tail_regime = "short" if last_type == "peak" else "long"
            segments.append((last_idx, n - 1, tail_regime))

    extrema_map = {int(idx): cp_type for idx, cp_type in extrema}
    reg_rows = []
    for s_idx, e_idx, regime in segments:
        s_price = float(df.loc[s_idx, "close"])
        e_price = float(df.loc[e_idx, "close"])
        sub_close = df.loc[s_idx:e_idx, "close"].astype(float)
        mdd_pct = float(((sub_close / sub_close.cummax()) - 1.0).min() * 100.0)
        reg_rows.append(
            {
                "start_date": df.loc[s_idx, "date"],
                "start_event": extrema_map.get(int(s_idx), "start"),
                "start_price": s_price,
                "end_date": df.loc[e_idx, "date"],
                "end_event": extrema_map.get(int(e_idx), "end"),
                "end_price": e_price,
                "start_idx": int(s_idx),
                "end_idx": int(e_idx),
                "regime": regime,
                "periods": int(e_idx - s_idx),
                "return_pct": (e_price / s_price - 1.0) * 100.0,
                "mdd_pct": mdd_pct,
            }
        )

    reg_df = pd.DataFrame(
        reg_rows,
        columns=[
            "start_date",
            "start_event",
            "start_price",
            "end_date",
            "end_event",
            "end_price",
            "start_idx",
            "end_idx",
            "regime",
            "periods",
            "return_pct",
            "mdd_pct",
        ],
    )
    return ModelResult(name=name, changepoints=cp_df, regimes=reg_df, trend=trend)


def run_hp_filter(
    df: pd.DataFrame,
    lamb: float = 129600.0,
    snap_window: int = 2,
) -> ModelResult:
    """Apply HP filter to log(Close) and extract alternating Peak/Trough points."""
    log_p = df["log_close"].to_numpy(dtype=float)
    _, trend_log = sm.tsa.filters.hpfilter(log_p, lamb=lamb)
    diff = np.diff(trend_log)

    candidates: list[tuple[int, str]] = []
    for i in range(1, len(diff)):
        if diff[i - 1] > 0 and diff[i] <= 0:
            candidates.append((i, "peak"))
        elif diff[i - 1] < 0 and diff[i] >= 0:
            candidates.append((i, "trough"))

    snapped = [
        (_snap_to_extrema(df, idx, cp_type, snap_window), cp_type)
        for idx, cp_type in candidates
    ]
    extrema = _enforce_alternating_extrema(df, snapped)
    trend_price = pd.Series(np.exp(trend_log), index=df.index, name="hp_trend")
    return _build_outputs(df, "HP Filter", extrema, trend=trend_price)


def run_pagan_sossounov(
    df: pd.DataFrame,
    window: int = 8,
    min_phase: int = 4,
    min_cycle: int = 16,
    override_pct: float = 20.0,
) -> ModelResult:
    """Detect Peak/Trough cycles using Pagan-Sossounov (2003) rules."""
    close = df["close"].to_numpy(dtype=float)
    n = len(close)
    if n < 2 * window + 1:
        return _build_outputs(df, "Pagan-Sossounov", [])

    candidates: list[tuple[int, str]] = []
    for i in range(window, n - window):
        seg = close[i - window : i + window + 1]
        if close[i] == np.max(seg):
            candidates.append((i, "peak"))
        elif close[i] == np.min(seg):
            candidates.append((i, "trough"))

    extrema = _enforce_alternating_extrema(df, candidates)

    # Prune phases shorter than min_phase unless price move exceeds override_pct
    changed = True
    while changed and len(extrema) >= 2:
        changed = False
        for i in range(len(extrema) - 1):
            idx1, _ = extrema[i]
            idx2, _ = extrema[i + 1]
            pct_move = abs(close[idx2] / close[idx1] - 1.0) * 100.0
            if (idx2 - idx1) < min_phase and pct_move < override_pct:
                del extrema[i + 1]
                extrema = _enforce_alternating_extrema(df, extrema)
                changed = True
                break

    # Prune full cycles (peak-to-peak or trough-to-trough) shorter than min_cycle
    changed = True
    while changed and len(extrema) >= 3:
        changed = False
        for i in range(len(extrema) - 2):
            idx1, type1 = extrema[i]
            idx2, _ = extrema[i + 1]
            idx3, _ = extrema[i + 2]
            move1 = abs(close[idx2] / close[idx1] - 1.0) * 100.0
            move2 = abs(close[idx3] / close[idx2] - 1.0) * 100.0
            if (idx3 - idx1) < min_cycle and max(move1, move2) < override_pct:
                # Keep the more extreme outer point
                if (type1 == "peak" and close[idx3] > close[idx1]) or (
                    type1 == "trough" and close[idx3] < close[idx1]
                ):
                    del extrema[i]
                else:
                    del extrema[i + 2]
                extrema = _enforce_alternating_extrema(df, extrema)
                changed = True
                break

    return _build_outputs(df, "Pagan-Sossounov", extrema)


def run_zigzag(df: pd.DataFrame, threshold_pct: float = 15.0) -> ModelResult:
    """Detect alternating Peak/Trough points using percentage reversal threshold."""
    close = df["close"].to_numpy(dtype=float)
    n = len(close)
    if n < 3:
        return _build_outputs(df, "ZigZag", [])

    thresh = threshold_pct / 100.0
    extrema: list[tuple[int, str]] = []

    # Initialize direction from first significant move from index 0
    low_idx = 0
    high_idx = 0
    mode: str | None = None  # 'up' looking for peak, 'down' looking for trough

    for i in range(1, n):
        if mode is None:
            if close[i] >= close[low_idx] * (1.0 + thresh):
                mode = "up"
                high_idx = i
            elif close[i] <= close[high_idx] * (1.0 - thresh):
                mode = "down"
                low_idx = i
            else:
                if close[i] < close[low_idx]:
                    low_idx = i
                if close[i] > close[high_idx]:
                    high_idx = i
        elif mode == "up":
            if close[i] > close[high_idx]:
                high_idx = i
            elif close[i] <= close[high_idx] * (1.0 - thresh):
                extrema.append((high_idx, "peak"))
                mode = "down"
                low_idx = i
        elif mode == "down":
            if close[i] < close[low_idx]:
                low_idx = i
            elif close[i] >= close[low_idx] * (1.0 + thresh):
                extrema.append((low_idx, "trough"))
                mode = "up"
                high_idx = i

    extrema = _enforce_alternating_extrema(df, extrema)
    return _build_outputs(df, f"ZigZag ({threshold_pct:.0f}%)", extrema)


def run_ruptures(
    df: pd.DataFrame,
    search_method: str = "Dynp",
    cost_model: str = "linear",
    n_bkps: int = 6,
    penalty: float = 1.0,
    snap_window: int = 2,
) -> ModelResult:
    """Run ruptures change point detection and map to alternating Peak/Trough regimes."""
    n = len(df)
    if n < 6:
        return _build_outputs(df, f"ruptures ({search_method}-{cost_model})", [])

    if cost_model == "linear":
        y = df["log_close"].to_numpy(dtype=float)
        t = np.linspace(0.0, 1.0, n)
        signal = np.column_stack([y, np.ones(n), t])
    else:
        signal = df["log_return"].to_numpy(dtype=float).reshape(-1, 1)

    min_size = max(2, min(4, n // 12))

    if search_method == "Dynp":
        algo = rpt.Dynp(model=cost_model, min_size=min_size, jump=1).fit(signal)
        max_k = max(1, (n // min_size) - 1)
        bkps = algo.predict(n_bkps=min(n_bkps, max_k))
    elif search_method == "Binseg":
        algo = rpt.Binseg(model=cost_model, min_size=min_size, jump=1).fit(signal)
        max_k = max(1, (n // min_size) - 1)
        bkps = algo.predict(n_bkps=min(n_bkps, max_k))
    elif search_method == "Pelt":
        algo = rpt.Pelt(model=cost_model, min_size=min_size, jump=1).fit(signal)
        bkps = algo.predict(pen=penalty)
    else:
        raise ValueError(f"Unsupported search_method '{search_method}'.")

    # Convert segment boundaries into alternating direction segments
    bounds = [0] + [int(b) for b in bkps if 0 < int(b) < n] + [n - 1]
    bounds = sorted(set(bounds))

    seg_dirs: list[tuple[int, int, str]] = []
    for i in range(len(bounds) - 1):
        s, e = bounds[i], bounds[i + 1]
        direction = "long" if df.loc[e, "close"] >= df.loc[s, "close"] else "short"
        if seg_dirs and seg_dirs[-1][2] == direction:
            prev_s, _, _ = seg_dirs[-1]
            seg_dirs[-1] = (prev_s, e, direction)
        else:
            seg_dirs.append((s, e, direction))

    candidates: list[tuple[int, str]] = []
    for i in range(len(seg_dirs) - 1):
        _, boundary_idx, curr_dir = seg_dirs[i]
        cp_type = "peak" if curr_dir == "long" else "trough"
        snapped_idx = _snap_to_extrema(df, boundary_idx, cp_type, snap_window)
        candidates.append((snapped_idx, cp_type))

    extrema = _enforce_alternating_extrema(df, candidates)
    label = f"ruptures ({search_method}-{cost_model})"
    return _build_outputs(df, label, extrema)
