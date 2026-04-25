import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


# ============================================================
# Products
# ============================================================

HYDROGEL = "HYDROGEL_PACK"
VELVETFRUIT = "VELVETFRUIT_EXTRACT"

OPTIONS = [
    "VEV_4000", "VEV_4500", "VEV_5000", "VEV_5100", "VEV_5200",
    "VEV_5300", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500",
]

OPTION_STRIKE: Dict[str, float] = {
    option: float(option.split("_")[1]) for option in OPTIONS
}

# We skip the far-wing options (VEV_4000, VEV_4500) — their spreads are
# 16-22 ticks wide and the BS edge vs that spread is unfavourable.
TRADEABLE_OPTIONS = [
    "VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300",
    "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500",
]

ALL_PRODUCTS = [HYDROGEL, VELVETFRUIT] + OPTIONS


# ============================================================
# Position limits
# ============================================================

@dataclass(frozen=True)
class ProductConfig:
    position_limit: int


CONFIGS: Dict[str, ProductConfig] = {
    HYDROGEL:    ProductConfig(position_limit=200),
    VELVETFRUIT: ProductConfig(position_limit=200),
    **{option: ProductConfig(position_limit=300) for option in OPTIONS},
}


# ============================================================
# Vol smile — calibrated from historical Round-3 implied vols
#
# Calibration method:
#   For each (option, day, timestamp) triple we solved BS-call IV at the
#   observed market mid price.  We then fit a linear term structure per
#   strike:  sigma(TTE) = base_sigma + slope * (TTE - 4)
#   where base_sigma is the median IV observed on day-1 (TTE ≈ 4 days)
#   and slope is (IV_day0 - IV_day2) / 2  (IV rises as TTE falls).
# ============================================================

# Median IV at TTE = 4 days (simulation day 1)
SIGMA_BASE: Dict[str, float] = {
    "VEV_4000": 0.9777,
    "VEV_4500": 0.5779,
    "VEV_5000": 0.3055,
    "VEV_5100": 0.3002,
    "VEV_5200": 0.3125,
    "VEV_5300": 0.3158,
    "VEV_5400": 0.2941,
    "VEV_5500": 0.3172,
    "VEV_6000": 0.5008,
    "VEV_6500": 0.7582,
}

# dσ/d(TTE): negative ⟹ vol rises as TTE decreases (short-end vol premium)
SIGMA_SLOPE: Dict[str, float] = {
    "VEV_4000": -0.1307,
    "VEV_4500": -0.0781,
    "VEV_5000": -0.0172,
    "VEV_5100": -0.0087,
    "VEV_5200": -0.0159,
    "VEV_5300": -0.0203,
    "VEV_5400": -0.0184,
    "VEV_5500": -0.0207,
    "VEV_6000": -0.0607,
    "VEV_6500": -0.0944,
}


# ============================================================
# Strategy parameters
# ============================================================

# TTE / time
TTE_START_DAYS: float = 5.0          # TTE on the very first timestamp of day 0
TS_PER_SIM_DAY: float = 1_000_000.0  # timestamp units in one simulation day

# Options — edge thresholds
MIN_OPTION_EDGE: float = 0.4   # min fair-vs-price edge to send an aggressive taker order
OPTION_TAKER_SIZE: int = 10    # units per aggressive taker order
OPTION_MAKER_SIZE: int = 20    # units per passive maker order placed inside the spread
MAX_OPTION_POS: int = 200      # per-option soft position cap (hard limit = 300)

# HYDROGEL — market making
HYDROGEL_TAKE_EDGE: float = 7.0   # take aggressively when mid deviates by this many ticks
HYDROGEL_MAKER_SIZE: int = 25     # per passive order
MAX_HYDROGEL_POS: int = 175       # soft cap (hard limit = 200)
HYDROGEL_INV_SKEW_STEP: int = 20  # skew 1 tick per this many units of inventory

# VELVETFRUIT — delta hedge
HEDGE_THRESHOLD: float = 3.0   # only hedge when |gap| >= this many delta units
HEDGE_SIZE: int = 30            # max VEV units traded per hedge step
MAX_VEV_POS: int = 195          # soft cap (hard limit = 200)


# ============================================================
# Black-Scholes (no scipy — uses math.erfc)
# ============================================================

def normal_cdf(x: float) -> float:
    """Standard normal CDF: Φ(x) = erfc(-x/√2) / 2."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs_call_price(
    spot: float,
    strike: float,
    tte_days: float,
    sigma_annual: float,
    r: float = 0.0,
) -> float:
    """
    Black-Scholes European call price.
    Falls back to intrinsic value when T ≤ 0 or params are degenerate.
    """
    T = tte_days / 365.0
    if T <= 0 or sigma_annual <= 0 or spot <= 0 or strike <= 0:
        return max(0.0, float(spot) - float(strike))
    try:
        d1 = (math.log(spot / strike) + (r + 0.5 * sigma_annual ** 2) * T) / (
            sigma_annual * math.sqrt(T)
        )
        d2 = d1 - sigma_annual * math.sqrt(T)
        return spot * normal_cdf(d1) - strike * math.exp(-r * T) * normal_cdf(d2)
    except (ValueError, ZeroDivisionError):
        return max(0.0, spot - strike)


def bs_call_delta(
    spot: float,
    strike: float,
    tte_days: float,
    sigma_annual: float,
    r: float = 0.0,
) -> float:
    """
    Black-Scholes call delta = N(d1).
    Clamps to boundary values when T ≤ 0.
    """
    T = tte_days / 365.0
    if T <= 0 or sigma_annual <= 0 or spot <= 0 or strike <= 0:
        return 1.0 if spot > strike else 0.0
    try:
        d1 = (math.log(spot / strike) + (r + 0.5 * sigma_annual ** 2) * T) / (
            sigma_annual * math.sqrt(T)
        )
        return normal_cdf(d1)
    except (ValueError, ZeroDivisionError):
        return 1.0 if spot > strike else 0.0


# ============================================================
# Trader
# ============================================================

class Trader:
    """
    Round 3 trading engine.

    Strategies
    ----------
    HYDROGEL_PACK
        Inventory-skewed market making: penny the bot's wide (~16-tick)
        spread and aggressively take when price is far from EMA fair value.

    Options (VEV_5000 … VEV_6500)
        Delta-neutral market making + edge taking.
        Fair value = BS call with a per-strike, TTE-adjusted implied vol
        smile calibrated from the historical Round-3 data.
        • Aggressive take: buy at ask when ask < fair − MIN_OPTION_EDGE
                           sell at bid when bid > fair + MIN_OPTION_EDGE
        • Passive maker:   post bid at floor(fair) if inside the spread
                           post ask at ceil(fair) if inside the spread

    VELVETFRUIT_EXTRACT
        Delta hedge: keep net option delta near zero.
        Trade toward −round(net_delta) in steps of HEDGE_SIZE when the
        gap exceeds HEDGE_THRESHOLD.
    """

    def run(
        self, state: TradingState
    ) -> Tuple[Dict[str, List[Order]], int, str]:

        memory = self.load_state(state.traderData)
        self.update_memory_before_trading(state, memory)

        tte_days = self.get_tte_days(state, memory)
        vev_mid = self.get_mid(state.order_depths.get(VELVETFRUIT))

        orders = self.create_empty_order_book(state)

        orders[HYDROGEL] = self.build_hydrogel_orders(state, memory)

        option_orders = self.build_option_orders(state, memory, vev_mid, tte_days)
        orders.update(option_orders)

        orders[VELVETFRUIT] = self.build_velvetfruit_hedge_orders(
            state, memory, vev_mid, tte_days
        )

        orders = self.clip_orders_to_position_limits(state, orders)

        self.update_memory_after_trading(state, memory, tte_days, vev_mid, orders)

        return orders, 0, self.dump_state(memory)

    # ─────────────────────────────────────────────────────────────────────────
    # Run-method helpers (thin delegation wrappers)
    # ─────────────────────────────────────────────────────────────────────────

    def update_memory_before_trading(
        self, state: TradingState, memory: Dict
    ) -> None:
        self.update_market_cache(state, memory)

    def create_empty_order_book(
        self, state: TradingState
    ) -> Dict[str, List[Order]]:
        return {product: [] for product in state.order_depths}

    def build_hydrogel_orders(
        self, state: TradingState, memory: Dict
    ) -> List[Order]:
        return self.trade_hydrogel(state, memory)

    def build_option_orders(
        self,
        state: TradingState,
        memory: Dict,
        vev_mid: Optional[float],
        tte_days: float,
    ) -> Dict[str, List[Order]]:
        return self.trade_options(state, memory, vev_mid, tte_days)

    def build_velvetfruit_hedge_orders(
        self,
        state: TradingState,
        memory: Dict,
        vev_mid: Optional[float],
        tte_days: float,
    ) -> List[Order]:
        return self.trade_vev_hedge(state, memory, vev_mid, tte_days)

    def update_memory_after_trading(
        self,
        state: TradingState,
        memory: Dict,
        tte_days: float,
        vev_mid: Optional[float],
        orders: Dict[str, List[Order]],
    ) -> None:
        memory["prev_timestamp"] = state.timestamp
        memory["last_summary"] = {
            "ts": state.timestamp,
            "tte": tte_days,
            "vev_mid": vev_mid,
            "pos": dict(state.position),
        }

    def clip_orders_to_position_limits(
        self, state: TradingState, orders: Dict[str, List[Order]]
    ) -> Dict[str, List[Order]]:
        return self.enforce_position_limits(state, orders)

    # ─────────────────────────────────────────────────────────────────────────
    # Strategy modules
    # ─────────────────────────────────────────────────────────────────────────

    def trade_hydrogel(
        self, state: TradingState, memory: Dict
    ) -> List[Order]:
        """
        HYDROGEL_PACK market making.

        The market bot quotes a ~16-tick spread centred near a slowly drifting
        fair value (~9990).  We:
          1. Maintain a slow EMA of the mid price as our own fair estimate.
          2. Post passive bids / asks 1 tick inside the bot's best quotes,
             skewed by our current inventory so the book naturally rebalances
             toward flat (inventory skew = 1 tick per HYDROGEL_INV_SKEW_STEP
             units of position).
          3. Aggressively take when a price is HYDROGEL_TAKE_EDGE+ ticks from
             our fair value — rare, but captures big dislocations.
        """
        od = state.order_depths.get(HYDROGEL)
        if od is None:
            return []

        best_bid, best_ask = self.best_bid_ask(od)
        if best_bid is None or best_ask is None:
            return []

        mid = (best_bid + best_ask) / 2.0

        # Slow EMA (α=0.02 ≈ 50-step memory) tracks fair value drift
        alpha = 0.02
        fair_ema: float = memory.get("hydrogel_ema", mid)
        fair_ema = alpha * mid + (1.0 - alpha) * fair_ema
        memory["hydrogel_ema"] = fair_ema
        fair = round(fair_ema)

        pos = state.position.get(HYDROGEL, 0)
        limit = CONFIGS[HYDROGEL].position_limit
        buy_cap = min(limit - pos, MAX_HYDROGEL_POS - pos)
        sell_cap = min(limit + pos, MAX_HYDROGEL_POS + pos)

        orders: List[Order] = []

        # ── Aggressive take: price is way off fair ────────────────────────────
        if best_ask <= fair - HYDROGEL_TAKE_EDGE and buy_cap > 0:
            qty = min(HYDROGEL_MAKER_SIZE, buy_cap)
            orders += self.buy_from_book(HYDROGEL, od, best_ask, qty)
            buy_cap -= qty

        if best_bid >= fair + HYDROGEL_TAKE_EDGE and sell_cap > 0:
            qty = min(HYDROGEL_MAKER_SIZE, sell_cap)
            orders += self.sell_to_book(HYDROGEL, od, best_bid, qty)
            sell_cap -= qty

        # ── Passive maker: penny the bot's quotes, skewed by inventory ────────
        # Positive inventory → skew quotes down (encourage selling / slow buying)
        inv_skew = pos // HYDROGEL_INV_SKEW_STEP
        passive_bid = best_bid + 1 - inv_skew
        passive_ask = best_ask - 1 - inv_skew

        # Only post if we create a real inside market (spread ≥ 2 at the bot level)
        if passive_bid < passive_ask:
            if buy_cap > 0 and passive_bid < best_ask:
                orders.append(
                    Order(HYDROGEL, passive_bid, min(HYDROGEL_MAKER_SIZE * 2, buy_cap))
                )
            if sell_cap > 0 and passive_ask > best_bid:
                orders.append(
                    Order(HYDROGEL, passive_ask, -min(HYDROGEL_MAKER_SIZE * 2, sell_cap))
                )

        return orders

    def trade_options(
        self,
        state: TradingState,
        memory: Dict,
        vev_mid: Optional[float],
        tte_days: float,
    ) -> Dict[str, List[Order]]:
        """
        Options market making and edge taking.

        For each tradeable option:
          • Compute BS fair value using the TTE-adjusted per-strike vol smile.
          • Aggressive take: buy at ask if ask < fair − MIN_OPTION_EDGE.
                             sell at bid if bid > fair + MIN_OPTION_EDGE.
          • Passive maker:   post bid at floor(fair) if floor(fair) > best_bid
                             (we are genuinely inside the spread).
                             post ask at ceil(fair) if ceil(fair) < best_ask.
          • Diagnostics stored in memory for every option (including non-traded).
        """
        option_orders: Dict[str, List[Order]] = {}

        if vev_mid is None:
            return {opt: [] for opt in OPTIONS}

        for option in OPTIONS:
            od = state.order_depths.get(option)
            if od is None:
                option_orders[option] = []
                continue

            strike = OPTION_STRIKE[option]
            sigma = self.get_fair_vol(option, state, memory)

            fair = bs_call_price(
                spot=vev_mid,
                strike=strike,
                tte_days=tte_days,
                sigma_annual=sigma,
            )
            delta = bs_call_delta(
                spot=vev_mid,
                strike=strike,
                tte_days=tte_days,
                sigma_annual=sigma,
            )

            best_bid, best_ask = self.best_bid_ask(od)

            # Store for delta-hedge calculation and diagnostics
            memory[f"{option}|fair_price"] = fair
            memory[f"{option}|delta"] = delta
            memory[f"{option}|best_bid"] = best_bid
            memory[f"{option}|best_ask"] = best_ask

            if option not in TRADEABLE_OPTIONS:
                option_orders[option] = []
                continue

            pos = state.position.get(option, 0)
            limit = CONFIGS[option].position_limit
            buy_cap = min(limit - pos, MAX_OPTION_POS - pos)
            sell_cap = min(limit + pos, MAX_OPTION_POS + pos)

            orders: List[Order] = []

            # ── Aggressive take ───────────────────────────────────────────────
            # Buy when the ask is below our fair value by the minimum edge
            if best_ask is not None and best_ask < fair - MIN_OPTION_EDGE and buy_cap > 0:
                qty = min(OPTION_TAKER_SIZE, buy_cap)
                orders += self.buy_from_book(option, od, best_ask, qty)
                buy_cap -= qty

            # Sell when the bid is above our fair value by the minimum edge
            if best_bid is not None and best_bid > fair + MIN_OPTION_EDGE and sell_cap > 0:
                qty = min(OPTION_TAKER_SIZE, sell_cap)
                orders += self.sell_to_book(option, od, best_bid, qty)
                sell_cap -= qty

            # ── Passive maker: post at fair rounded to integers ───────────────
            # floor(fair) as bid, ceil(fair) as ask — a 0-or-1 tick spread
            # that sits inside the bot's wider quote whenever the market
            # spread is ≥ 2.
            passive_bid = int(math.floor(fair))
            passive_ask = int(math.ceil(fair))

            # Skip when fair is an integer (passive_bid == passive_ask would cross)
            if passive_bid < passive_ask:
                if (
                    best_bid is not None
                    and best_ask is not None
                    and best_bid < passive_bid < best_ask   # strictly inside spread
                    and buy_cap > 0
                ):
                    orders.append(
                        Order(option, passive_bid, min(OPTION_MAKER_SIZE, buy_cap))
                    )
                if (
                    best_bid is not None
                    and best_ask is not None
                    and best_bid < passive_ask < best_ask   # strictly inside spread
                    and sell_cap > 0
                ):
                    orders.append(
                        Order(option, passive_ask, -min(OPTION_MAKER_SIZE, sell_cap))
                    )

            option_orders[option] = orders

        return option_orders

    def trade_vev_hedge(
        self,
        state: TradingState,
        memory: Dict,
        vev_mid: Optional[float],
        tte_days: float,
    ) -> List[Order]:
        """
        Delta hedge for VELVETFRUIT_EXTRACT.

        At each step:
          net_option_delta  = Σ_i  position_i × delta_i
          target_vev_pos    = −round(net_option_delta)

        If |target − current| ≥ HEDGE_THRESHOLD, trade toward target in steps
        of at most HEDGE_SIZE, capped at MAX_VEV_POS.

        We use a 5-tick buffer on the price to ensure fill — in a liquid
        underlying market this is a minor cost vs the gamma/vega edge earned
        on the option book.
        """
        if vev_mid is None:
            return []

        net_option_delta = self.compute_net_option_delta(
            state, vev_mid, tte_days, memory
        )
        target_pos = -round(net_option_delta)
        target_pos = max(-MAX_VEV_POS, min(MAX_VEV_POS, target_pos))

        current_pos = state.position.get(VELVETFRUIT, 0)
        gap = target_pos - current_pos

        memory["net_option_delta"] = net_option_delta
        memory["desired_velvetfruit_position"] = target_pos

        if abs(gap) < HEDGE_THRESHOLD:
            return []

        od = state.order_depths.get(VELVETFRUIT)
        if od is None:
            return []

        orders: List[Order] = []

        if gap > 0:
            # Buy underlying to offset negative (short) net option delta
            qty = min(int(gap), HEDGE_SIZE, MAX_VEV_POS - current_pos)
            if qty > 0:
                orders += self.buy_from_book(
                    VELVETFRUIT, od, int(vev_mid) + 5, qty
                )
        else:
            # Sell underlying to offset positive (long) net option delta
            qty = min(int(-gap), HEDGE_SIZE, MAX_VEV_POS + current_pos)
            if qty > 0:
                orders += self.sell_to_book(
                    VELVETFRUIT, od, int(vev_mid) - 5, qty
                )

        return orders

    # ─────────────────────────────────────────────────────────────────────────
    # Vol / TTE helpers
    # ─────────────────────────────────────────────────────────────────────────

    def get_tte_days(self, state: TradingState, memory: Dict) -> float:
        """
        Compute time to expiry in calendar days.

        • On the very first call (prev_timestamp == -1) initialise TTE to
          TTE_START_DAYS and day_count to 0.
        • Detect a day rollover by checking whether the current timestamp
          is less than the previous timestamp (Prosperity resets the
          timestamp counter at the start of each simulation day).
        • TTE = TTE_START_DAYS − day_count − (timestamp / TS_PER_SIM_DAY)
          so it decreases by exactly 1 per simulation day.
        """
        prev_ts: int = memory.get("prev_timestamp", -1)
        curr_ts: int = state.timestamp

        if prev_ts < 0:
            memory["day_count"] = 0
        elif curr_ts < prev_ts:
            memory["day_count"] = memory.get("day_count", 0) + 1

        day_count: int = memory.get("day_count", 0)
        tte = TTE_START_DAYS - day_count - curr_ts / TS_PER_SIM_DAY
        tte = max(0.0001, tte)

        memory["tte_days"] = tte
        memory["tte_days_cache"] = tte   # read by get_fair_vol
        return tte

    def get_fair_vol(
        self,
        option: str,
        state: TradingState,
        memory: Dict,
    ) -> float:
        """
        TTE-adjusted per-strike implied volatility.

        Linear term structure calibrated from historical Round-3 data:
          sigma(TTE) = SIGMA_BASE[strike] + SIGMA_SLOPE[strike] × (TTE − 4)

        SIGMA_SLOPE is negative (vol rises as TTE shrinks) reflecting the
        short-end volatility premium observed in the data.
        """
        tte = memory.get("tte_days_cache", 4.0)
        base = SIGMA_BASE.get(option, 0.31)
        slope = SIGMA_SLOPE.get(option, -0.018)
        return max(0.05, base + slope * (tte - 4.0))

    def compute_net_option_delta(
        self,
        state: TradingState,
        vev_mid: Optional[float],
        tte_days: float,
        memory: Dict,
    ) -> float:
        """
        Net portfolio delta across all option positions.
        Re-uses the delta cached by trade_options where available.
        """
        if vev_mid is None:
            return 0.0

        net_delta = 0.0
        for option in OPTIONS:
            pos = state.position.get(option, 0)
            if pos == 0:
                continue
            delta = memory.get(
                f"{option}|delta",
                bs_call_delta(
                    spot=vev_mid,
                    strike=OPTION_STRIKE[option],
                    tte_days=tte_days,
                    sigma_annual=self.get_fair_vol(option, state, memory),
                ),
            )
            net_delta += pos * delta

        return net_delta

    # ─────────────────────────────────────────────────────────────────────────
    # Order helpers
    # ─────────────────────────────────────────────────────────────────────────

    def buy_from_book(
        self,
        product: str,
        order_depth: OrderDepth,
        max_price: int,
        max_quantity: int,
    ) -> List[Order]:
        """
        Sweep sell orders (asks) priced at or below max_price.
        sell_orders quantities are stored as negative integers in Prosperity.
        """
        orders: List[Order] = []
        remaining = max_quantity

        for price in sorted(order_depth.sell_orders.keys()):
            if price > max_price or remaining <= 0:
                break
            available = -order_depth.sell_orders[price]
            qty = min(available, remaining)
            orders.append(Order(product, price, qty))
            remaining -= qty

        return orders

    def sell_to_book(
        self,
        product: str,
        order_depth: OrderDepth,
        min_price: int,
        max_quantity: int,
    ) -> List[Order]:
        """
        Sweep buy orders (bids) priced at or above min_price.
        Returns sell Orders with negative quantity.
        """
        orders: List[Order] = []
        remaining = max_quantity

        for price in sorted(order_depth.buy_orders.keys(), reverse=True):
            if price < min_price or remaining <= 0:
                break
            available = order_depth.buy_orders[price]
            qty = min(available, remaining)
            orders.append(Order(product, price, -qty))
            remaining -= qty

        return orders

    def enforce_position_limits(
        self,
        state: TradingState,
        orders: Dict[str, List[Order]],
    ) -> Dict[str, List[Order]]:
        """
        Final safety net: clip any order that would breach the hard position
        limit.  Tracks remaining capacity across all orders for the same
        product so cumulative buys / sells cannot exceed the limit.
        """
        safe_orders: Dict[str, List[Order]] = {}

        for product, product_orders in orders.items():
            config = CONFIGS.get(product)
            if config is None:
                safe_orders[product] = product_orders
                continue

            current_pos = state.position.get(product, 0)
            buy_cap = config.position_limit - current_pos
            sell_cap = config.position_limit + current_pos

            clipped: List[Order] = []
            for order in product_orders:
                if order.quantity > 0:
                    safe_qty = min(order.quantity, buy_cap)
                    if safe_qty > 0:
                        clipped.append(Order(product, order.price, safe_qty))
                        buy_cap -= safe_qty
                elif order.quantity < 0:
                    safe_qty = min(-order.quantity, sell_cap)
                    if safe_qty > 0:
                        clipped.append(Order(product, order.price, -safe_qty))
                        sell_cap -= safe_qty

            safe_orders[product] = clipped

        return safe_orders

    # ─────────────────────────────────────────────────────────────────────────
    # Market data helpers
    # ─────────────────────────────────────────────────────────────────────────

    def update_market_cache(
        self, state: TradingState, memory: Dict
    ) -> None:
        for product, od in state.order_depths.items():
            mid = self.get_mid(od)
            if mid is None:
                continue
            memory[f"{product}|previous_mid_price"] = memory.get(
                f"{product}|mid_price", mid
            )
            memory[f"{product}|mid_price"] = mid

    @staticmethod
    def get_mid(order_depth: Optional[OrderDepth]) -> Optional[float]:
        if order_depth is None:
            return None
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        if best_bid is not None and best_ask is not None:
            return (best_bid + best_ask) / 2.0
        if best_bid is not None:
            return float(best_bid)
        if best_ask is not None:
            return float(best_ask)
        return None

    @staticmethod
    def best_bid_ask(
        order_depth: Optional[OrderDepth],
    ) -> Tuple[Optional[int], Optional[int]]:
        if order_depth is None:
            return None, None
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        return best_bid, best_ask

    @staticmethod
    def summarise_orders(orders: List[Order]) -> List[Tuple[int, int]]:
        return [(o.price, o.quantity) for o in orders]

    # ─────────────────────────────────────────────────────────────────────────
    # State helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def load_state(trader_data: str) -> Dict:
        if not trader_data:
            return {}
        try:
            decoded = json.loads(trader_data)
            return decoded if isinstance(decoded, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def dump_state(memory: Dict) -> str:
        try:
            encoded = json.dumps(memory, separators=(",", ":"))
            if len(encoded) > 48_000:
                # Keep only the critical fields to stay within the payload limit
                slim = {
                    "prev_timestamp": memory.get("prev_timestamp"),
                    "day_count":      memory.get("day_count", 0),
                    "tte_days":       memory.get("tte_days", TTE_START_DAYS),
                    "tte_days_cache": memory.get("tte_days_cache", 4.0),
                    "hydrogel_ema":   memory.get("hydrogel_ema"),
                }
                encoded = json.dumps(slim, separators=(",", ":"))
            return encoded
        except Exception:
            return "{}"


            return "{}"