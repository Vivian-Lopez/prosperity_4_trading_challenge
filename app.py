"""
IMC Prosperity Round 3 — Streamlit Analysis Dashboard
======================================================
Run with:  streamlit run app.py
"""

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
    import plotly.graph_objects as go

    PLOTLY = True
except ImportError:
    import matplotlib.pyplot as plt

    PLOTLY = False

# ── Constants ─────────────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "round_3"
PARSED_DIR = BASE_DIR / "parsed_results"

UNDERLYING = "VELVETFRUIT_EXTRACT"
OPTIONS = [
    "VEV_4000", "VEV_4500", "VEV_5000", "VEV_5100", "VEV_5200",
    "VEV_5300", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500",
]
# Position limits per Prosperity rules
POSITION_LIMITS: dict[str, int] = {UNDERLYING: 200, **{o: 300 for o in OPTIONS}}


# ── Data loading helpers ───────────────────────────────────────────────────────

@st.experimental_memo
def load_csv(path: str) -> pd.DataFrame:
    """
    Load a CSV file, auto-detecting semicolon or comma separator.
    All columns are read as strings first, then coerced to numeric where possible.
    Returns an empty DataFrame on failure.
    """
    for sep in (";", ","):
        try:
            df = pd.read_csv(path, sep=sep, dtype=str)
            if df.shape[1] > 1:
                # Coerce numeric columns safely
                for col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="ignore")
                return df
        except Exception:
            continue
    return pd.DataFrame()


@st.experimental_memo
def load_historical_prices(days: tuple) -> pd.DataFrame:
    """
    Concatenate price CSVs for the requested days (0, 1, 2).
    Adds a 'global_ts' column = day * 1_000_000 + timestamp so that
    multi-day charts have a continuous, non-overlapping x-axis.
    """
    frames = []
    for d in days:
        path = DATA_DIR / f"prices_round_3_day_{d}.csv"
        if path.exists():
            frames.append(load_csv(str(path)))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = _add_global_ts(df)
    return df


def _add_global_ts(df: pd.DataFrame) -> pd.DataFrame:
    """
    If a 'day' column exists, create global_ts = day * 1_000_000 + timestamp.
    Otherwise, global_ts = timestamp.  Sorts by global_ts ascending.
    """
    if "day" in df.columns and "timestamp" in df.columns:
        df = df.sort_values(["day", "timestamp"])
        df["global_ts"] = (df["day"] * 1_000_000 + df["timestamp"]).astype(int)
    elif "timestamp" in df.columns:
        df = df.sort_values("timestamp")
        df["global_ts"] = df["timestamp"]
    return df


# ── Black-Scholes helpers ──────────────────────────────────────────────────────

def normal_cdf(x: float) -> float:
    """
    Standard normal CDF implemented via math.erfc — no scipy dependency.
    Formula: Phi(x) = erfc(-x / sqrt(2)) / 2
    """
    try:
        return math.erfc(-float(x) / math.sqrt(2)) / 2
    except (ValueError, OverflowError):
        return float("nan")


def bs_call_price(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """
    Black-Scholes European call price.
    Returns intrinsic value max(S-K, 0) when T <= 0 or parameters are degenerate.
    Returns NaN when S or K are missing.
    """
    try:
        S, K = float(S), float(K)
        if math.isnan(S) or math.isnan(K):
            return float("nan")
        if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
            return max(0.0, S - K)
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        return S * normal_cdf(d1) - K * math.exp(-r * T) * normal_cdf(d2)
    except (ValueError, OverflowError):
        return float("nan")


def bs_call_delta(S: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """
    Black-Scholes call delta = N(d1).
    Delta is in [0, 1]: 0 for deep OTM, 1 for deep ITM.
    """
    try:
        S, K = float(S), float(K)
        if math.isnan(S) or math.isnan(K):
            return float("nan")
        if T <= 0 or sigma <= 0 or S <= 0 or K <= 0:
            return 1.0 if S > K else 0.0
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        return normal_cdf(d1)
    except (ValueError, OverflowError):
        return float("nan")


# ── Options dataframe builder ──────────────────────────────────────────────────

@st.experimental_memo
def prepare_options_dataframe(
    prices_df: pd.DataFrame, sigma: float, tte_days: float
) -> pd.DataFrame:
    """
    For each option row in prices_df:
      1. Join the underlying (VELVETFRUIT_EXTRACT) mid price at the same timestamp.
      2. Extract strike from product name (e.g. VEV_5400 → 5400).
      3. Compute BS fair value and delta with r=0, T = tte_days / 365.
      4. Derive:
           buy_edge  = fair_value - ask_price_1   (positive → option is cheap vs BS)
           sell_edge = bid_price_1 - fair_value   (positive → option is expensive vs BS)
           moneyness = underlying_mid / strike
    """
    # Build underlying lookup (respect day dimension for multi-day data)
    day_col = ["day"] if "day" in prices_df.columns else []
    underlying = (
        prices_df[prices_df["product"] == UNDERLYING][
            day_col + ["timestamp", "mid_price", "global_ts"]
        ]
        .rename(columns={"mid_price": "underlying_mid"})
    )

    opt_df = prices_df[prices_df["product"].isin(OPTIONS)].copy()
    if opt_df.empty:
        return pd.DataFrame()

    # Merge on day + timestamp for correctness across multiple days
    merge_keys = day_col + ["timestamp"]
    opt_df = opt_df.merge(
        underlying[merge_keys + ["underlying_mid"]], on=merge_keys, how="left"
    )

    # Extract strike from product name
    opt_df["strike"] = (
        opt_df["product"].str.extract(r"_(\d+)$").astype(float)
    )

    T = tte_days / 365.0

    # Vectorise BS calls (math.erfc is not natively vectorised, so use np.vectorize)
    _price_v = np.vectorize(bs_call_price)
    _delta_v = np.vectorize(bs_call_delta)

    S = opt_df["underlying_mid"].values.astype(float)
    K = opt_df["strike"].values.astype(float)

    opt_df["fair_value"] = _price_v(S, K, T, sigma)
    opt_df["delta"] = _delta_v(S, K, T, sigma)
    opt_df["buy_edge"] = opt_df["fair_value"] - opt_df["ask_price_1"]
    opt_df["sell_edge"] = opt_df["bid_price_1"] - opt_df["fair_value"]
    opt_df["option_mid"] = opt_df["mid_price"]
    opt_df["moneyness"] = opt_df["underlying_mid"] / opt_df["strike"]

    return opt_df


# ── Market overview ────────────────────────────────────────────────────────────

def plot_market_overview(df: pd.DataFrame, products: list, x_col: str = "global_ts"):
    """
    Render four standard market charts for the selected products:
      - Mid price over time
      - Bid / ask price 1 over time
      - Spread (ask1 - bid1) over time
      - Volume at best bid/ask over time
    Followed by a summary statistics table.
    Uses Plotly when available, falls back to matplotlib.
    """
    sub = df[df["product"].isin(products)].copy()
    if sub.empty:
        st.warning("No data for selected products.")
        return

    sub["spread"] = sub["ask_price_1"] - sub["bid_price_1"]

    if PLOTLY:
        # ── Mid price ──
        st.plotly_chart(
            px.line(sub, x=x_col, y="mid_price", color="product",
                    title="Mid Price over Time",
                    labels={x_col: "Timestamp", "mid_price": "Mid Price"}),
            use_container_width=True,
        )

        # ── Bid / Ask ──
        fig_ba = go.Figure()
        for prod in products:
            p = sub[sub["product"] == prod]
            fig_ba.add_trace(go.Scatter(
                x=p[x_col], y=p["bid_price_1"], name=f"{prod} bid",
            ))
            fig_ba.add_trace(go.Scatter(
                x=p[x_col], y=p["ask_price_1"], name=f"{prod} ask",
                line=dict(dash="dash"),
            ))
        fig_ba.update_layout(title="Bid / Ask Price 1",
                             xaxis_title="Timestamp", yaxis_title="Price")
        st.plotly_chart(fig_ba, use_container_width=True)

        # ── Spread ──
        st.plotly_chart(
            px.line(sub, x=x_col, y="spread", color="product",
                    title="Spread (ask₁ − bid₁)",
                    labels={x_col: "Timestamp", "spread": "Spread"}),
            use_container_width=True,
        )

        # ── Volume at best ──
        fig_vol = go.Figure()
        for prod in products:
            p = sub[sub["product"] == prod]
            fig_vol.add_trace(go.Scatter(
                x=p[x_col], y=p["bid_volume_1"], name=f"{prod} bid_vol",
            ))
            fig_vol.add_trace(go.Scatter(
                x=p[x_col], y=p["ask_volume_1"], name=f"{prod} ask_vol",
                line=dict(dash="dash"),
            ))
        fig_vol.update_layout(title="Volume at Best Bid / Ask",
                              xaxis_title="Timestamp", yaxis_title="Volume")
        st.plotly_chart(fig_vol, use_container_width=True)

    else:
        # ── Matplotlib fallback ──
        fig, axes = plt.subplots(4, 1, figsize=(12, 16))
        for prod in products:
            p = sub[sub["product"] == prod]
            axes[0].plot(p[x_col], p["mid_price"], label=prod)
            axes[1].plot(p[x_col], p["bid_price_1"], label=f"{prod} bid")
            axes[1].plot(p[x_col], p["ask_price_1"], linestyle="--", label=f"{prod} ask")
            axes[2].plot(p[x_col], p["spread"], label=prod)
            axes[3].plot(p[x_col], p["bid_volume_1"], label=f"{prod} bid_vol")
            axes[3].plot(p[x_col], p["ask_volume_1"], linestyle="--", label=f"{prod} ask_vol")
        for ax, title in zip(
            axes, ["Mid Price", "Bid / Ask Price 1", "Spread", "Volume at Best"]
        ):
            ax.set_title(title)
            ax.set_xlabel("Timestamp")
            ax.legend(fontsize=7)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Summary statistics table ──
    st.subheader("Summary Statistics")
    stats = (
        sub.groupby("product")
        .agg(
            mean_mid=("mid_price", "mean"),
            std_mid=("mid_price", "std"),
            mean_spread=("spread", "mean"),
            max_spread=("spread", "max"),
            avg_bid_vol=("bid_volume_1", "mean"),
            avg_ask_vol=("ask_volume_1", "mean"),
            n_timestamps=("timestamp", "count"),
        )
        .reset_index()
    )
    st.dataframe(stats.style.format(precision=2))


# ── Toy strategy backtester ────────────────────────────────────────────────────

def run_toy_backtest(
    prices_df: pd.DataFrame,
    options_df: pd.DataFrame,
    selected_options: list,
    min_buy_edge: float,
    min_sell_edge: float,
    max_position: int,
    trade_size: int,
    enable_delta_hedge: bool,
    hedge_threshold: float,
    hedge_trade_size: int,
    starting_cash: float = 0.0,
) -> dict:
    """
    Simplified event-driven toy backtest.

    At each timestamp, for each selected option:
      • BUY  trade_size at ask_price_1  if buy_edge > min_buy_edge and pos < max_position
      • SELL trade_size at bid_price_1  if sell_edge > min_sell_edge and pos > -max_position

    If enable_delta_hedge:
      • Compute net_option_delta = Σ position[opt] * delta[opt]
      • Target underlying position = -round(net_option_delta)
      • If |gap| > hedge_threshold, trade VELVETFRUIT_EXTRACT toward target,
        capped at hedge_trade_size per step and the position limit of 200.

    Mark-to-market at every timestamp using mid prices.

    ⚠️ Limitations:
      • Assumes immediate fill at top-of-book prices — no queue model.
      • Only uses the visible top-of-book level (no depth).
      • No partial fills or volume constraints.
      • Does not replicate Prosperity's matching engine or fee structure.
    """
    timestamps = sorted(prices_df["global_ts"].unique())

    cash = float(starting_cash)
    positions: dict[str, int] = {opt: 0 for opt in selected_options}
    underlying_pos = 0

    trades_log: list[dict] = []
    pnl_log: list[dict] = []

    # Pre-index for O(1) lookups per timestamp
    opt_idx = {
        opt: options_df[options_df["product"] == opt].set_index("global_ts")
        for opt in selected_options
    }
    ul_idx = prices_df[prices_df["product"] == UNDERLYING].set_index("global_ts")

    for ts in timestamps:
        # ── Option trading ────────────────────────────────────────────────────
        for opt in selected_options:
            if ts not in opt_idx[opt].index:
                continue

            row = opt_idx[opt].loc[ts]
            # Handle rare duplicate timestamps by taking the first row
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]

            buy_edge = float(row.get("buy_edge", float("nan")))
            sell_edge = float(row.get("sell_edge", float("nan")))
            ask = float(row.get("ask_price_1", float("nan")))
            bid = float(row.get("bid_price_1", float("nan")))

            pos = positions[opt]
            limit = min(max_position, POSITION_LIMITS.get(opt, max_position))

            # Buy signal: option appears cheap relative to BS fair value
            if not math.isnan(buy_edge) and buy_edge > min_buy_edge:
                if pos < limit and not math.isnan(ask):
                    qty = min(trade_size, limit - pos)
                    cash -= qty * ask
                    positions[opt] += qty
                    trades_log.append({
                        "timestamp": ts, "product": opt, "side": "BUY",
                        "qty": qty, "price": ask, "edge": buy_edge,
                    })

            # Sell signal: option appears expensive relative to BS fair value
            if not math.isnan(sell_edge) and sell_edge > min_sell_edge:
                if pos > -limit and not math.isnan(bid):
                    qty = min(trade_size, limit + pos)
                    cash += qty * bid
                    positions[opt] -= qty
                    trades_log.append({
                        "timestamp": ts, "product": opt, "side": "SELL",
                        "qty": qty, "price": bid, "edge": sell_edge,
                    })

        # ── Net option delta ──────────────────────────────────────────────────
        net_delta = 0.0
        for opt in selected_options:
            if ts in opt_idx[opt].index:
                row = opt_idx[opt].loc[ts]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                d = float(row.get("delta", 0.0))
                if not math.isnan(d):
                    net_delta += positions[opt] * d

        # ── Delta hedge ───────────────────────────────────────────────────────
        if enable_delta_hedge and ts in ul_idx.index:
            ul_row = ul_idx.loc[ts]
            if isinstance(ul_row, pd.DataFrame):
                ul_row = ul_row.iloc[0]

            target_hedge = -round(net_delta)
            gap = target_hedge - underlying_pos
            ul_limit = POSITION_LIMITS[UNDERLYING]

            if abs(gap) > hedge_threshold:
                if gap > 0:
                    # Need to buy more underlying to hedge short delta exposure
                    qty = min(int(gap), hedge_trade_size, ul_limit - underlying_pos)
                    price = float(ul_row.get("ask_price_1", ul_row.get("mid_price", float("nan"))))
                    if qty > 0 and not math.isnan(price):
                        cash -= qty * price
                        underlying_pos += qty
                        trades_log.append({
                            "timestamp": ts, "product": UNDERLYING,
                            "side": "BUY", "qty": qty, "price": price, "edge": None,
                        })
                else:
                    # Need to sell underlying to hedge long delta exposure
                    qty = min(int(-gap), hedge_trade_size, ul_limit + underlying_pos)
                    price = float(ul_row.get("bid_price_1", ul_row.get("mid_price", float("nan"))))
                    if qty > 0 and not math.isnan(price):
                        cash += qty * price
                        underlying_pos -= qty
                        trades_log.append({
                            "timestamp": ts, "product": UNDERLYING,
                            "side": "SELL", "qty": qty, "price": price, "edge": None,
                        })

        # ── Mark-to-market ────────────────────────────────────────────────────
        mtm = 0.0
        for opt in selected_options:
            if ts in opt_idx[opt].index:
                row = opt_idx[opt].loc[ts]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[0]
                mid = float(row.get("mid_price", float("nan")))
                if not math.isnan(mid):
                    mtm += positions[opt] * mid

        if ts in ul_idx.index:
            ul_row = ul_idx.loc[ts]
            if isinstance(ul_row, pd.DataFrame):
                ul_row = ul_row.iloc[0]
            ul_mid = float(ul_row.get("mid_price", float("nan")))
            if not math.isnan(ul_mid):
                mtm += underlying_pos * ul_mid

        pnl_log.append({
            "timestamp": ts,
            "cash": cash,
            "mtm": mtm,
            "total_pnl": cash + mtm,
            "underlying_pos": underlying_pos,
            "net_delta": net_delta,
            **{f"pos_{opt}": positions[opt] for opt in selected_options},
        })

    return {
        "pnl": pd.DataFrame(pnl_log),
        "trades": pd.DataFrame(trades_log) if trades_log else pd.DataFrame(),
    }


# ── Main app ───────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Prosperity R3 Dashboard",
        page_icon="📈",
        layout="wide",
    )
    st.title("IMC Prosperity Round 3 — Analysis Dashboard")

    # ────────────────────────────────────────────────────────────────────────────
    # Sidebar: all controls
    # ────────────────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("📂 Data Source")
        data_source = st.radio(
            "Source",
            ["Historical Prices", "Submission Activities"],
            index=0,
        )

        days: list[int] = []
        if data_source == "Historical Prices":
            days = st.multiselect("Days", options=[0, 1, 2], default=[0, 1, 2])

        st.markdown("---")
        st.header("⚙️ Options Params")
        sigma = st.number_input(
            "σ annual (volatility)", value=0.6841, step=0.01, format="%.4f",
            help="Annualised implied volatility used for Black-Scholes pricing.",
        )
        tte_days = st.number_input(
            "TTE (days to expiry)", value=3.0, step=0.5, min_value=0.01,
            help="Time to expiry in calendar days.",
        )

        st.markdown("---")
        st.header("🎯 Strike Filter (Options tab)")
        strike_choices = [int(o.split("_")[1]) for o in OPTIONS]
        selected_strikes = st.multiselect(
            "Strikes to show",
            options=strike_choices,
            default=[5000, 5200, 5400, 5500],
        )
        selected_option_products = [f"VEV_{k}" for k in selected_strikes]

        st.markdown("---")
        st.header("🔄 Backtest Params")
        bt_options = st.multiselect(
            "Option(s) to trade", OPTIONS, default=["VEV_5400"],
        )
        bt_sigma = st.number_input(
            "σ (backtest)", value=sigma, step=0.01, format="%.4f",
        )
        bt_tte = st.number_input(
            "TTE (backtest, days)", value=tte_days, step=0.5, min_value=0.01,
        )
        min_buy_edge = st.number_input("Min buy edge", value=2.0, step=0.5)
        min_sell_edge = st.number_input("Min sell edge", value=2.0, step=0.5)
        max_pos = st.number_input(
            "Max position / option", value=50, step=10, min_value=1, max_value=300,
        )
        trade_size = st.number_input("Trade size", value=5, step=1, min_value=1)

        st.markdown("**Delta Hedge**")
        enable_hedge = st.checkbox("Enable delta hedge", value=False)
        hedge_threshold = st.number_input("Hedge threshold (Δ units)", value=5.0, step=1.0)
        hedge_trade_size = st.number_input(
            "Hedge trade size", value=10, step=5, min_value=1,
        )
        starting_cash = st.number_input("Starting cash", value=0.0, step=1000.0)

    # ────────────────────────────────────────────────────────────────────────────
    # Load data
    # ────────────────────────────────────────────────────────────────────────────
    if data_source == "Historical Prices":
        if not days:
            st.warning("Select at least one day from the sidebar.")
            return
        with st.spinner("Loading historical prices…"):
            prices_df = load_historical_prices(tuple(days))
    else:
        act_path = PARSED_DIR / "activities.csv"
        if not act_path.exists():
            st.error(f"File not found: {act_path}")
            return
        with st.spinner("Loading submission activities…"):
            prices_df = load_csv(str(act_path))
            prices_df = _add_global_ts(prices_df)

    if prices_df.empty:
        st.error("No data loaded. Check the file paths and day selection.")
        return

    all_products = sorted(prices_df["product"].dropna().unique().tolist())
    x_col = "global_ts"  # consistent x-axis across all tabs

    # ────────────────────────────────────────────────────────────────────────────
    # Tabs
    # ────────────────────────────────────────────────────────────────────────────
    tab_raw, tab_mkt, tab_opts, tab_bt, tab_sub = st.tabs([
        "📋 Raw Data",
        "📊 Market Overview",
        "🧮 Options Analysis",
        "🤖 Backtest",
        "📁 Submission Results",
    ])

    # ── Tab: Raw Data ─────────────────────────────────────────────────────────
    with tab_raw:
        st.subheader("Raw Data Preview")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", f"{prices_df.shape[0]:,}")
        col2.metric("Columns", prices_df.shape[1])
        col3.metric("Products", len(all_products))

        st.markdown("**Columns:** " + ", ".join(f"`{c}`" for c in prices_df.columns))
        st.markdown("**Products:** " + ", ".join(all_products))
        st.dataframe(prices_df.head(300))

    # ── Tab: Market Overview ──────────────────────────────────────────────────
    with tab_mkt:
        st.subheader("Market Overview")
        default_prods = [p for p in [UNDERLYING] + OPTIONS[:3] if p in all_products]
        selected_products = st.multiselect(
            "Select products", all_products,
            default=default_prods[:3],
            key="mkt_products",
        )
        if selected_products:
            plot_market_overview(prices_df, selected_products, x_col=x_col)
        else:
            st.info("Select at least one product from the dropdown above.")

    # ── Tab: Options Analysis ─────────────────────────────────────────────────
    with tab_opts:
        st.subheader("Options Analysis")

        if UNDERLYING not in prices_df["product"].values:
            st.warning(
                f"**{UNDERLYING}** not found in the loaded data. "
                "Options analysis requires underlying prices."
            )
        else:
            with st.spinner("Computing Black-Scholes values…"):
                opt_df = prepare_options_dataframe(prices_df, sigma, tte_days)

            if opt_df.empty:
                st.warning("No option rows found in the data.")
            else:
                display_opts = [o for o in selected_option_products if o in opt_df["product"].unique()]
                if not display_opts:
                    st.warning("No options match the selected strikes. Adjust the sidebar filter.")
                else:
                    opt_sub = opt_df[opt_df["product"].isin(display_opts)]
                    ul_sub = prices_df[prices_df["product"] == UNDERLYING]

                    st.markdown(
                        f"**σ = {sigma:.4f}  |  TTE = {tte_days} days  "
                        f"|  T = {tte_days/365:.4f} yrs  |  r = 0**"
                    )

                    if PLOTLY:
                        # Underlying mid price
                        st.plotly_chart(
                            px.line(ul_sub, x=x_col, y="mid_price",
                                    title=f"Underlying ({UNDERLYING}) Mid Price",
                                    labels={x_col: "Timestamp", "mid_price": "Mid Price"}),
                            use_container_width=True,
                        )

                        # Option mid prices
                        st.plotly_chart(
                            px.line(opt_sub, x=x_col, y="option_mid", color="product",
                                    title="Option Mid Prices",
                                    labels={x_col: "Timestamp", "option_mid": "Mid Price"}),
                            use_container_width=True,
                        )

                        # Fair value vs market mid — one chart per option
                        for opt in display_opts:
                            o = opt_sub[opt_sub["product"] == opt]
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=o[x_col], y=o["fair_value"],
                                name="BS Fair Value", line=dict(color="steelblue"),
                            ))
                            fig.add_trace(go.Scatter(
                                x=o[x_col], y=o["option_mid"],
                                name="Market Mid", line=dict(color="darkorange"),
                            ))
                            fig.update_layout(
                                title=f"{opt} — Fair Value vs Market Mid",
                                xaxis_title="Timestamp", yaxis_title="Price",
                            )
                            st.plotly_chart(fig, use_container_width=True)

                        # Buy edge over time
                        st.plotly_chart(
                            px.line(opt_sub, x=x_col, y="buy_edge", color="product",
                                    title="Buy Edge (fair_value − ask₁) over Time",
                                    labels={x_col: "Timestamp", "buy_edge": "Buy Edge"}),
                            use_container_width=True,
                        )

                        # Sell edge over time
                        st.plotly_chart(
                            px.line(opt_sub, x=x_col, y="sell_edge", color="product",
                                    title="Sell Edge (bid₁ − fair_value) over Time",
                                    labels={x_col: "Timestamp", "sell_edge": "Sell Edge"}),
                            use_container_width=True,
                        )

                        # Edge heatmap: timestamp × product → buy_edge
                        if len(display_opts) > 1:
                            hm = opt_sub.pivot_table(
                                index="product", columns=x_col,
                                values="buy_edge", aggfunc="mean",
                            )
                            if not hm.empty:
                                fig_hm = px.imshow(
                                    hm, aspect="auto",
                                    color_continuous_scale="RdYlGn",
                                    color_continuous_midpoint=0,
                                    title="Buy Edge Heatmap (product × timestamp)",
                                    labels={"x": "Timestamp", "y": "Product",
                                            "color": "Buy Edge"},
                                )
                                st.plotly_chart(fig_hm, use_container_width=True)

                        # Average buy edge per option
                        avg_edge = (
                            opt_sub.groupby("product")[["buy_edge", "sell_edge"]]
                            .mean()
                            .reset_index()
                        )
                        col_l, col_r = st.columns(2)
                        with col_l:
                            st.plotly_chart(
                                px.bar(avg_edge, x="product", y="buy_edge",
                                       title="Average Buy Edge by Option",
                                       labels={"buy_edge": "Avg Buy Edge"}),
                                use_container_width=True,
                            )
                        with col_r:
                            st.plotly_chart(
                                px.bar(avg_edge, x="product", y="sell_edge",
                                       title="Average Sell Edge by Option",
                                       labels={"sell_edge": "Avg Sell Edge"}),
                                use_container_width=True,
                            )

                        # Average spread per option
                        opt_sub2 = opt_sub.copy()
                        opt_sub2["spread"] = opt_sub2["ask_price_1"] - opt_sub2["bid_price_1"]
                        avg_spread = (
                            opt_sub2.groupby("product")["spread"].mean().reset_index()
                        )
                        st.plotly_chart(
                            px.bar(avg_spread, x="product", y="spread",
                                   title="Average Spread by Option",
                                   labels={"spread": "Avg Spread"}),
                            use_container_width=True,
                        )

                        # Delta over time
                        st.plotly_chart(
                            px.line(opt_sub, x=x_col, y="delta", color="product",
                                    title="Delta over Time by Option",
                                    labels={x_col: "Timestamp", "delta": "Delta"}),
                            use_container_width=True,
                        )

                    else:
                        # Matplotlib fallback for options charts
                        fig, axes = plt.subplots(3, 1, figsize=(12, 14))
                        for opt in display_opts:
                            o = opt_sub[opt_sub["product"] == opt]
                            axes[0].plot(o[x_col], o["option_mid"], label=opt)
                            axes[1].plot(o[x_col], o["buy_edge"], label=f"{opt} buy_edge")
                            axes[2].plot(o[x_col], o["delta"], label=opt)
                        for ax, title in zip(
                            axes, ["Option Mid Prices", "Buy Edge", "Delta"]
                        ):
                            ax.set_title(title)
                            ax.legend(fontsize=7)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)

                    # Options data table
                    st.subheader("Options Data (sample)")
                    display_cols = [
                        c for c in [
                            x_col, "timestamp", "day", "product", "strike",
                            "underlying_mid", "option_mid", "fair_value",
                            "buy_edge", "sell_edge", "moneyness", "delta",
                        ] if c in opt_sub.columns
                    ]
                    st.dataframe(
                        opt_sub[display_cols].head(500)
                    )

    # ── Tab: Backtest ─────────────────────────────────────────────────────────
    with tab_bt:
        st.subheader("🤖 Toy Strategy Backtest")

        st.error(
            "**Simulator limitations** — this is a rough sketch, not a Prosperity replica:\n"
            "- Assumes immediate fill at top-of-book prices (no queue model).\n"
            "- Uses only the visible best bid/ask level.\n"
            "- No partial fills or volume constraints modelled.\n"
            "- Does not replicate Prosperity's matching engine or fee structure.\n"
            "- Ignores cross-product interactions and cooldown periods."
        )

        if UNDERLYING not in prices_df["product"].values:
            st.warning("Underlying not found in data — backtest unavailable.")
        elif not bt_options:
            st.info("Select option(s) to trade in the sidebar (Backtest Params section).")
        else:
            if st.button("▶ Run Backtest"):
                with st.spinner("Running backtest…"):
                    bt_opt_df = prepare_options_dataframe(prices_df, bt_sigma, bt_tte)
                    valid_opts = [o for o in bt_options if o in bt_opt_df["product"].unique()]

                    if not valid_opts:
                        st.warning("None of the selected options appear in the data.")
                    else:
                        result = run_toy_backtest(
                            prices_df=prices_df,
                            options_df=bt_opt_df,
                            selected_options=valid_opts,
                            min_buy_edge=float(min_buy_edge),
                            min_sell_edge=float(min_sell_edge),
                            max_position=int(max_pos),
                            trade_size=int(trade_size),
                            enable_delta_hedge=bool(enable_hedge),
                            hedge_threshold=float(hedge_threshold),
                            hedge_trade_size=int(hedge_trade_size),
                            starting_cash=float(starting_cash),
                        )

                        pnl_df = result["pnl"]
                        trades_df = result["trades"]

                        if pnl_df.empty:
                            st.warning("No PnL data generated.")
                        else:
                            # Summary metrics
                            final = pnl_df.iloc[-1]
                            m1, m2, m3, m4 = st.columns(4)
                            m1.metric("Total PnL", f"{final['total_pnl']:,.2f}")
                            m2.metric("Cash PnL", f"{final['cash']:,.2f}")
                            m3.metric("MTM", f"{final['mtm']:,.2f}")
                            m4.metric(
                                "Trades",
                                len(trades_df) if not trades_df.empty else 0,
                            )

                            if PLOTLY:
                                # PnL decomposition
                                fig_pnl = go.Figure()
                                fig_pnl.add_trace(go.Scatter(
                                    x=pnl_df["timestamp"], y=pnl_df["total_pnl"],
                                    name="Total PnL", line=dict(color="green", width=2),
                                ))
                                fig_pnl.add_trace(go.Scatter(
                                    x=pnl_df["timestamp"], y=pnl_df["cash"],
                                    name="Cash PnL", line=dict(dash="dot", color="steelblue"),
                                ))
                                fig_pnl.add_trace(go.Scatter(
                                    x=pnl_df["timestamp"], y=pnl_df["mtm"],
                                    name="MTM", line=dict(dash="dash", color="darkorange"),
                                ))
                                fig_pnl.update_layout(
                                    title="PnL over Time",
                                    xaxis_title="Timestamp", yaxis_title="PnL",
                                )
                                st.plotly_chart(fig_pnl, use_container_width=True)

                                # Option positions over time
                                pos_cols = [c for c in pnl_df.columns if c.startswith("pos_")]
                                if pos_cols:
                                    pos_melt = pnl_df[["timestamp"] + pos_cols].melt(
                                        id_vars="timestamp",
                                        var_name="option",
                                        value_name="position",
                                    )
                                    pos_melt["option"] = pos_melt["option"].str.replace(
                                        "pos_", "", regex=False
                                    )
                                    st.plotly_chart(
                                        px.line(
                                            pos_melt, x="timestamp", y="position",
                                            color="option",
                                            title="Option Positions over Time",
                                        ),
                                        use_container_width=True,
                                    )

                                # Underlying hedge position
                                st.plotly_chart(
                                    px.line(pnl_df, x="timestamp", y="underlying_pos",
                                            title="Underlying Hedge Position over Time",
                                            labels={"underlying_pos": "Position"}),
                                    use_container_width=True,
                                )

                                # Net delta
                                st.plotly_chart(
                                    px.line(pnl_df, x="timestamp", y="net_delta",
                                            title="Net Option Delta over Time",
                                            labels={"net_delta": "Net Delta"}),
                                    use_container_width=True,
                                )

                            else:
                                # Matplotlib fallback
                                fig, axes = plt.subplots(3, 1, figsize=(12, 12))
                                axes[0].plot(pnl_df["timestamp"], pnl_df["total_pnl"],
                                             label="Total PnL")
                                axes[0].plot(pnl_df["timestamp"], pnl_df["cash"],
                                             linestyle="--", label="Cash")
                                axes[0].plot(pnl_df["timestamp"], pnl_df["mtm"],
                                             linestyle=":", label="MTM")
                                axes[1].plot(pnl_df["timestamp"], pnl_df["underlying_pos"],
                                             label="Underlying hedge")
                                axes[2].plot(pnl_df["timestamp"], pnl_df["net_delta"],
                                             label="Net delta")
                                for ax, title in zip(
                                    axes, ["PnL", "Hedge Position", "Net Delta"]
                                ):
                                    ax.set_title(title)
                                    ax.legend(fontsize=8)
                                plt.tight_layout()
                                st.pyplot(fig)
                                plt.close(fig)

                            # Trades table
                            if not trades_df.empty:
                                st.subheader(f"Trade Log ({len(trades_df):,} trades)")
                                st.dataframe(trades_df)
                            else:
                                st.info(
                                    "No trades executed. Try lowering min_buy_edge "
                                    "or min_sell_edge."
                                )

    # ── Tab: Submission Results ───────────────────────────────────────────────
    with tab_sub:
        st.subheader("Submission Results")

        # graph.csv — cumulative value/profit
        graph_path = PARSED_DIR / "graph.csv"
        if graph_path.exists():
            st.markdown("#### graph.csv — Value / Profit over Time")
            graph_df = load_csv(str(graph_path))
            if not graph_df.empty and "timestamp" in graph_df.columns:
                if PLOTLY:
                    y_col = "value" if "value" in graph_df.columns else graph_df.columns[-1]
                    st.plotly_chart(
                        px.line(graph_df, x="timestamp", y=y_col,
                                title="Submission Value over Time",
                                labels={"timestamp": "Timestamp", y_col: "Value"}),
                        use_container_width=True,
                    )
                st.dataframe(graph_df)
        else:
            st.info(f"graph.csv not found at `{graph_path}`.")

        st.markdown("---")

        # activities.csv — market overview of submission run
        act_path = PARSED_DIR / "activities.csv"
        if act_path.exists():
            st.markdown("#### activities.csv — Market Overview")
            act_df = load_csv(str(act_path))
            act_df = _add_global_ts(act_df)

            if act_df.empty:
                st.warning("activities.csv loaded but appears empty.")
            else:
                act_products = sorted(act_df["product"].dropna().unique().tolist())
                sel_act = st.multiselect(
                    "Products (submission)", act_products,
                    default=act_products[:4],
                    key="sub_products",
                )
                if sel_act:
                    plot_market_overview(act_df, sel_act, x_col="global_ts")

                # Profit & loss by product (if column exists)
                if "profit_and_loss" in act_df.columns:
                    st.subheader("Profit & Loss by Product")
                    pnl_by = (
                        act_df.groupby("product")["profit_and_loss"]
                        .agg(min="min", max="max", final="last")
                        .reset_index()
                    )
                    if PLOTLY:
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.plotly_chart(
                                px.bar(pnl_by, x="product", y="final",
                                       title="Final PnL by Product",
                                       labels={"final": "Final PnL"}),
                                use_container_width=True,
                            )
                        with col_b:
                            # PnL over time for each product
                            pnl_ts = act_df[act_df["product"].isin(sel_act)][
                                ["global_ts", "product", "profit_and_loss"]
                            ]
                            st.plotly_chart(
                                px.line(pnl_ts, x="global_ts", y="profit_and_loss",
                                        color="product",
                                        title="PnL over Time by Product",
                                        labels={"global_ts": "Timestamp",
                                                "profit_and_loss": "PnL"}),
                                use_container_width=True,
                            )
                    st.dataframe(pnl_by)
        else:
            st.info(f"activities.csv not found at `{act_path}`.")


if __name__ == "__main__":
    main()
