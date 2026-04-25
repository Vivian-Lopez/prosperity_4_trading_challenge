"""
Round 3 Trading Engine: "Gloves Off" - Options Trading Challenge

Calibration findings (Phase 1):
- sigma_daily (realized) = 0.043094  -> annualized = 0.043094 * sqrt(252) = 0.6841
- Market IV_annual ~ 0.30 (fitted from option prices with T = tte_days / 365)
- Market UNDERPRICES options vs realized vol by ~2.3x
- PRIMARY EDGE: LONG underpriced calls (especially VEV_5000 through VEV_5500)
- Delta hedge the long option exposure via SHORT VELVETFRUIT_EXTRACT

BS engine conventions (consistent with market convention):
- T = tte_days / 365.0   (time in years)
- sigma = annualized volatility (sigma_daily * sqrt(252) = 0.6841)
"""

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


def _ncdf(x: float) -> float:
    """Standard normal CDF via math.erfc (no scipy)."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs_call_price(spot: float, strike: float, tte_days: float, sigma_annual: float, r: float = 0.0) -> float:
    if tte_days <= 0 or sigma_annual <= 0:
        return max(spot - strike, 0.0)
    T = tte_days / 365.0
    try:
        sqrt_T = math.sqrt(T)
        d1 = (math.log(spot / strike) + (r + 0.5 * sigma_annual ** 2) * T) / (sigma_annual * sqrt_T)
        d2 = d1 - sigma_annual * sqrt_T
        return max(spot * _ncdf(d1) - strike * math.exp(-r * T) * _ncdf(d2), 0.0)
    except (ValueError, ZeroDivisionError):
        return max(spot - strike, 0.0)


def bs_call_delta(spot: float, strike: float, tte_days: float, sigma_annual: float, r: float = 0.0) -> float:
    if tte_days <= 0 or sigma_annual <= 0:
        return 1.0 if spot > strike else 0.0
    T = tte_days / 365.0
    try:
        sqrt_T = math.sqrt(T)
        d1 = (math.log(spot / strike) + (r + 0.5 * sigma_annual ** 2) * T) / (sigma_annual * sqrt_T)
        return max(0.0, min(1.0, _ncdf(d1)))
    except (ValueError, ZeroDivisionError):
        return 1.0 if spot > strike else 0.0


# ---------------------------------------------------------------------------
# Product constants
# ---------------------------------------------------------------------------

HYDROGEL = "HYDROGEL_PACK"
VELVETFRUIT = "VELVETFRUIT_EXTRACT"
OPTIONS = [
    "VEV_4000", "VEV_4500", "VEV_5000", "VEV_5100", "VEV_5200",
    "VEV_5300", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500",
]
OPTION_STRIKE: Dict[str, float] = {opt: float(opt.split("_")[1]) for opt in OPTIONS}

# Realized daily vol from Phase 1 calibration; annualized for BS engine
SIGMA_DAILY = 0.043094
SIGMA_FAIR = SIGMA_DAILY * math.sqrt(252)   # ~0.6841 annualized

# TTE tracking
INITIAL_TTE = 5.0
MIN_TTE = 0.05

# Delta risk controls
MAX_NET_DELTA = 150.0          # max total long option delta before blocking new buys
DELTA_REBALANCE_THRESHOLD = 5.0
VEV_HEDGE_MARGIN = 30          # capacity reserved for delta hedging


# ---------------------------------------------------------------------------
# Product configs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ProductConfig:
    position_limit: int
    passive_size: int
    passive_buy_edge: float
    passive_sell_edge: float
    take_buy_edge: float
    take_sell_edge: float
    inventory_skew: float
    z_fair_mult: float
    min_std: float


_CONFIGS: Dict[str, ProductConfig] = {
    HYDROGEL: ProductConfig(
        position_limit=200, passive_size=20,
        passive_buy_edge=2.0, passive_sell_edge=2.0,
        take_buy_edge=1.0, take_sell_edge=1.0,
        inventory_skew=0.05, z_fair_mult=0.5, min_std=5.0,
    ),
    VELVETFRUIT: ProductConfig(
        position_limit=200, passive_size=15,
        passive_buy_edge=1.5, passive_sell_edge=1.5,
        take_buy_edge=0.8, take_sell_edge=0.8,
        inventory_skew=0.04, z_fair_mult=0.5, min_std=3.0,
    ),
    # Options: primary trade is LONG (market underprices vs realized vol).
    # take_buy_edge: buy aggressively if ask <= fair - edge
    # take_sell_edge: sell aggressively if bid >= fair + edge (rare/safety valve)
    # passive_sell_edge: large -> won't accidentally build short positions from passive fills
    **{opt: ProductConfig(
        position_limit=300, passive_size=3,
        passive_buy_edge=20.0, passive_sell_edge=60.0,
        take_buy_edge=15.0, take_sell_edge=40.0,
        inventory_skew=0.0, z_fair_mult=0.0, min_std=1.0,
    ) for opt in OPTIONS},
}


# ---------------------------------------------------------------------------
# Trader
# ---------------------------------------------------------------------------

class Trader:
    """Round 3: buy underpriced calls (realized vol >> market IV), hedge delta short VEV."""

    CONFIGS = _CONFIGS

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        model_state = self._load_state(state.traderData)

        tte = self._update_tte(state, model_state)
        self._update_local_stats(state, model_state)

        vev_od = state.order_depths.get(VELVETFRUIT)
        vev_mid = self._get_mid(vev_od)

        net_delta = self._compute_net_delta(state, vev_mid, tte)

        vev_limit = self.CONFIGS[VELVETFRUIT].position_limit
        hedge_target = max(-vev_limit, min(vev_limit, -round(net_delta)))

        orders: Dict[str, List[Order]] = {}

        # Phase 3: HYDROGEL market making
        hg_od = state.order_depths.get(HYDROGEL)
        orders[HYDROGEL] = self._trade_delta_one(
            HYDROGEL, hg_od, state.position.get(HYDROGEL, 0), model_state,
        ) if hg_od else []

        # Phases 4+6: VELVETFRUIT MM + delta hedge
        orders[VELVETFRUIT] = self._trade_velvetfruit(
            vev_od, state.position.get(VELVETFRUIT, 0), model_state, vev_mid, hedge_target,
        ) if (vev_od and vev_mid is not None) else []

        # Phase 5: Options
        vev_pos = state.position.get(VELVETFRUIT, 0)
        # How many more VEV shorts we can place = limit - abs current position - abs hedge already committed
        available_short_vev = vev_limit + vev_pos  # room to go more negative (short)
        for option in OPTIONS:
            opt_od = state.order_depths.get(option)
            if opt_od is None or vev_mid is None:
                orders[option] = []
                continue
            orders[option] = self._trade_option(
                option, opt_od, state.position.get(option, 0),
                vev_mid, tte, net_delta, available_short_vev,
            )

        # --- Logging ---
        print(f"\n=== ts={state.timestamp} tte={tte:.2f} vev_mid={vev_mid} ===")
        print(f"  HG pos={state.position.get(HYDROGEL, 0)}  VEV pos={state.position.get(VELVETFRUIT, 0)}")
        print(f"  net_delta={net_delta:.2f}  hedge_target={hedge_target}")
        for opt in OPTIONS:
            pos = state.position.get(opt, 0)
            od = state.order_depths.get(opt)
            bb = max(od.buy_orders) if (od and od.buy_orders) else None
            ba = min(od.sell_orders) if (od and od.sell_orders) else None
            fv = round(bs_call_price(vev_mid, OPTION_STRIKE[opt], tte, SIGMA_FAIR), 2) if vev_mid else None
            sent = [(o.price, o.quantity) for o in orders.get(opt, [])]
            print(f"  {opt}: pos={pos} bb={bb} ba={ba} fv={fv} orders={sent}")
        for prod in (HYDROGEL, VELVETFRUIT):
            sent = [(o.price, o.quantity) for o in orders.get(prod, [])]
            if sent:
                print(f"  {prod}: orders={sent}")

        # Diagnostics
        diag = self._build_diagnostics(state, vev_mid, tte, net_delta, hedge_target, orders)
        model_state["diag"] = diag

        td = json.dumps(model_state, separators=(",", ":"))
        if len(td) > 48000:
            model_state.pop("diag", None)
            td = json.dumps(model_state, separators=(",", ":"))

        return orders, 0, td

    # ------------------------------------------------------------------

    def _update_tte(self, state: TradingState, ms: Dict) -> float:
        prev_ts = float(ms.get("prev_ts", -1.0))
        curr_ts = float(state.timestamp)
        tte = float(ms.get("tte", INITIAL_TTE))
        if prev_ts >= 0 and curr_ts < prev_ts:
            tte = max(tte - 1.0, MIN_TTE)
        ms["tte"] = tte
        ms["prev_ts"] = curr_ts
        return tte

    def _compute_net_delta(self, state: TradingState, vev_mid: Optional[float], tte: float) -> float:
        if vev_mid is None:
            return 0.0
        net = 0.0
        for option in OPTIONS:
            pos = state.position.get(option, 0)
            if pos != 0:
                delta = bs_call_delta(vev_mid, OPTION_STRIKE[option], tte, SIGMA_FAIR)
                net += pos * delta
        return net

    def _update_local_stats(self, state: TradingState, ms: Dict) -> None:
        alpha = 0.05
        for product in (HYDROGEL, VELVETFRUIT):
            od = state.order_depths.get(product)
            if od is None:
                continue
            mid = self._get_mid(od)
            if mid is None:
                continue
            prev_mean = float(ms.get(f"{product}|mean", mid))
            prev_var = float(ms.get(f"{product}|var", 25.0))
            new_mean = (1.0 - alpha) * prev_mean + alpha * mid
            dev = mid - new_mean
            ms[f"{product}|mean"] = new_mean
            ms[f"{product}|var"] = max((1.0 - alpha) * prev_var + alpha * dev * dev, 1.0)

    # ------------------------------------------------------------------
    # Phase 3: HYDROGEL
    # ------------------------------------------------------------------

    def _trade_delta_one(
        self, product: str, od: OrderDepth, pos: int, ms: Dict, target: int = 0
    ) -> List[Order]:
        cfg = self.CONFIGS[product]
        mid = self._get_mid(od)
        if mid is None:
            return []
        fair = self._ema_fair(product, mid, ms, cfg)
        resv = fair - cfg.inventory_skew * (pos - target)
        cap_buy = max(0, cfg.position_limit - pos)
        cap_sell = max(0, cfg.position_limit + pos)
        orders: List[Order] = []

        for ask in sorted(od.sell_orders):
            if cap_buy <= 0 or ask > fair - cfg.take_buy_edge:
                break
            vol = min(cap_buy, -od.sell_orders[ask])
            if vol > 0:
                orders.append(Order(product, int(ask), int(vol)))
                cap_buy -= vol

        for bid in sorted(od.buy_orders, reverse=True):
            if cap_sell <= 0 or bid < fair + cfg.take_sell_edge:
                break
            vol = min(cap_sell, od.buy_orders[bid])
            if vol > 0:
                orders.append(Order(product, int(bid), -int(vol)))
                cap_sell -= vol

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None
        bq = math.floor(resv - cfg.passive_buy_edge)
        aq = math.ceil(resv + cfg.passive_sell_edge)
        bq, aq = self._tighten(bq, aq, bb, ba, resv)

        if cap_buy > 0:
            orders.append(Order(product, int(bq), int(min(cfg.passive_size, cap_buy))))
        if cap_sell > 0:
            orders.append(Order(product, int(aq), -int(min(cfg.passive_size, cap_sell))))
        return orders

    # ------------------------------------------------------------------
    # Phases 4+6: VELVETFRUIT
    # ------------------------------------------------------------------

    def _trade_velvetfruit(
        self, od: OrderDepth, pos: int, ms: Dict, vev_mid: float, hedge_target: int
    ) -> List[Order]:
        cfg = self.CONFIGS[VELVETFRUIT]
        fair = self._ema_fair(VELVETFRUIT, vev_mid, ms, cfg)
        hedge_gap = hedge_target - pos
        cap_buy = max(0, cfg.position_limit - pos)
        cap_sell = max(0, cfg.position_limit + pos)
        orders: List[Order] = []

        # Phase 6: aggressive delta hedge
        if abs(hedge_gap) > DELTA_REBALANCE_THRESHOLD:
            if hedge_gap > 0:
                qty = abs(hedge_gap)
                for ask in sorted(od.sell_orders):
                    if cap_buy <= 0 or qty <= 0:
                        break
                    vol = min(cap_buy, min(qty, -od.sell_orders[ask]))
                    if vol > 0:
                        orders.append(Order(VELVETFRUIT, int(ask), int(vol)))
                        cap_buy -= vol
                        qty -= vol
            else:
                qty = abs(hedge_gap)
                for bid in sorted(od.buy_orders, reverse=True):
                    if cap_sell <= 0 or qty <= 0:
                        break
                    vol = min(cap_sell, min(qty, od.buy_orders[bid]))
                    if vol > 0:
                        orders.append(Order(VELVETFRUIT, int(bid), -int(vol)))
                        cap_sell -= vol
                        qty -= vol

        # Phase 4: MM
        resv = fair - cfg.inventory_skew * (pos - hedge_target)
        mm_buy = max(0, cap_buy - VEV_HEDGE_MARGIN)
        mm_sell = max(0, cap_sell - VEV_HEDGE_MARGIN)

        for ask in sorted(od.sell_orders):
            if mm_buy <= 0 or ask > fair - cfg.take_buy_edge:
                break
            vol = min(mm_buy, -od.sell_orders[ask])
            if vol > 0:
                orders.append(Order(VELVETFRUIT, int(ask), int(vol)))
                mm_buy -= vol

        for bid in sorted(od.buy_orders, reverse=True):
            if mm_sell <= 0 or bid < fair + cfg.take_sell_edge:
                break
            vol = min(mm_sell, od.buy_orders[bid])
            if vol > 0:
                orders.append(Order(VELVETFRUIT, int(bid), -int(vol)))
                mm_sell -= vol

        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None
        bq = math.floor(resv - cfg.passive_buy_edge)
        aq = math.ceil(resv + cfg.passive_sell_edge)
        bq, aq = self._tighten(bq, aq, bb, ba, resv)

        if mm_buy > 0:
            orders.append(Order(VELVETFRUIT, int(bq), int(min(cfg.passive_size, mm_buy))))
        if mm_sell > 0:
            orders.append(Order(VELVETFRUIT, int(aq), -int(min(cfg.passive_size, mm_sell))))
        return orders

    # ------------------------------------------------------------------
    # Phase 5: Options
    # ------------------------------------------------------------------

    def _trade_option(
        self, option: str, od: OrderDepth, pos: int,
        vev_mid: float, tte: float, net_delta: float, available_short_vev: float,
    ) -> List[Order]:
        cfg = self.CONFIGS[option]
        strike = OPTION_STRIKE[option]
        fair = bs_call_price(vev_mid, strike, tte, SIGMA_FAIR)
        opt_delta = bs_call_delta(vev_mid, strike, tte, SIGMA_FAIR)

        cap_buy = max(0, cfg.position_limit - pos)
        cap_sell = max(0, cfg.position_limit + pos)

        # Hedge capacity check: each long option unit requires opt_delta units of short VEV
        # Don't buy more options than we can hedge
        if opt_delta > 0.01:
            hedge_needed_per_unit = opt_delta
            max_buy_by_hedge = int(available_short_vev / hedge_needed_per_unit)
            max_buy_by_delta = int((MAX_NET_DELTA - max(net_delta, 0.0)) / opt_delta)
            cap_buy = min(cap_buy, max(0, max_buy_by_hedge), max(0, max_buy_by_delta))
        else:
            cap_buy = 0  # deep OTM with near-zero delta: skip

        orders: List[Order] = []

        # BUY: take asks that are sufficiently below BS fair value
        if fair >= 1.0 and cap_buy > 0:
            for ask in sorted(od.sell_orders):
                if cap_buy <= 0:
                    break
                if ask > fair - cfg.take_buy_edge:
                    break  # ask is not cheap enough
                vol = min(cap_buy, -od.sell_orders[ask])
                if vol > 0:
                    orders.append(Order(option, int(ask), int(vol)))
                    cap_buy -= vol

        # SELL: take bids sufficiently above BS fair value
        if cap_sell > 0:
            for bid in sorted(od.buy_orders, reverse=True):
                if cap_sell <= 0:
                    break
                if bid < fair + cfg.take_sell_edge:
                    break  # bid is not rich enough
                vol = min(cap_sell, od.buy_orders[bid])
                if vol > 0:
                    orders.append(Order(option, int(bid), -int(vol)))
                    cap_sell -= vol

        # Passive buy: bid well below fair to catch cheap prints
        if fair >= 5.0 and cap_buy > 0:
            passive_bid = max(1, math.floor(fair - cfg.passive_buy_edge))
            if od.sell_orders:
                passive_bid = min(passive_bid, min(od.sell_orders) - 1)
            if passive_bid >= 1:
                orders.append(Order(option, int(passive_bid), int(min(cfg.passive_size, cap_buy))))

        # Passive sell: only quote ask if we hold a long position, and make it expensive
        if pos > 0 and cap_sell > 0 and fair >= 1.0:
            passive_ask = math.ceil(fair + cfg.passive_sell_edge)
            if od.buy_orders:
                passive_ask = max(passive_ask, max(od.buy_orders) + 1)
            orders.append(Order(option, int(passive_ask), -int(min(cfg.passive_size, cap_sell))))

        return orders

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ema_fair(self, product: str, mid: float, ms: Dict, cfg: ProductConfig) -> float:
        mean = float(ms.get(f"{product}|mean", mid))
        var = float(ms.get(f"{product}|var", cfg.min_std ** 2))
        std = max(math.sqrt(var), cfg.min_std)
        z = max(-3.0, min(3.0, (mid - mean) / std))
        return mean - cfg.z_fair_mult * z

    @staticmethod
    def _tighten(bq: int, aq: int, bb: Optional[int], ba: Optional[int], resv: float) -> Tuple[int, int]:
        if bb is not None:
            bq = min(bq, bb + 1)
        if ba is not None:
            aq = max(aq, ba - 1)
        if ba is not None:
            bq = min(bq, ba - 1)
        if bb is not None:
            aq = max(aq, bb + 1)
        if bq >= aq:
            bq = math.floor(resv) - 1
            aq = math.ceil(resv) + 1
        return bq, aq

    @staticmethod
    def _get_mid(od: Optional[OrderDepth]) -> Optional[float]:
        if od is None:
            return None
        bb = max(od.buy_orders) if od.buy_orders else None
        ba = min(od.sell_orders) if od.sell_orders else None
        if bb is not None and ba is not None:
            return (bb + ba) / 2.0
        return float(bb) if bb is not None else (float(ba) if ba is not None else None)

    def _build_diagnostics(
        self, state: TradingState, vev_mid: Optional[float],
        tte: float, net_delta: float, hedge_target: int,
        orders: Dict[str, List[Order]],
    ) -> Dict:
        diag: Dict = {
            "ts": state.timestamp,
            "tte": round(tte, 3),
            "vev_mid": round(vev_mid, 2) if vev_mid else None,
            "net_delta": round(net_delta, 2),
            "hedge_tgt": hedge_target,
            "vev_pos": state.position.get(VELVETFRUIT, 0),
            "hg_pos": state.position.get(HYDROGEL, 0),
            "opts": {},
            "sent": {},
        }
        for opt in OPTIONS:
            pos = state.position.get(opt, 0)
            od = state.order_depths.get(opt)
            bb = max(od.buy_orders) if (od and od.buy_orders) else None
            ba = min(od.sell_orders) if (od and od.sell_orders) else None
            fv = round(bs_call_price(vev_mid, OPTION_STRIKE[opt], tte, SIGMA_FAIR), 2) if vev_mid else None
            diag["opts"][opt] = {"pos": pos, "bb": bb, "ba": ba, "fv": fv}
        for prod, ords in orders.items():
            if ords:
                diag["sent"][prod] = [(o.price, o.quantity) for o in ords]
        return diag

    @staticmethod
    def _load_state(trader_data: str) -> Dict:
        if not trader_data:
            return {}
        try:
            d = json.loads(trader_data)
            return d if isinstance(d, dict) else {}
        except Exception:
            return {}
