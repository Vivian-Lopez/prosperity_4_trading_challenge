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

ALL_PRODUCTS = [HYDROGEL, VELVETFRUIT] + OPTIONS


# ============================================================
# Config
# ============================================================

@dataclass(frozen=True)
class ProductConfig:
    position_limit: int


CONFIGS: Dict[str, ProductConfig] = {
    HYDROGEL: ProductConfig(position_limit=200),
    VELVETFRUIT: ProductConfig(position_limit=200),
    **{option: ProductConfig(position_limit=300) for option in OPTIONS},
}


# ============================================================
# Black-Scholes placeholders
# ============================================================

def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs_call_price(
    spot: float,
    strike: float,
    tte_days: float,
    sigma_annual: float,
    r: float = 0.0,
) -> float:
    """
    TODO:
    Implement Black-Scholes call price.

    Convention:
    - T = tte_days / 365.0
    - sigma_annual is annualized volatility
    """
    return 0.0


def bs_call_delta(
    spot: float,
    strike: float,
    tte_days: float,
    sigma_annual: float,
    r: float = 0.0,
) -> float:
    """
    TODO:
    Implement Black-Scholes call delta.
    """
    return 0.0


# ============================================================
# Trader
# ============================================================

class Trader:
    """
    Round 3 skeleton.

    The run method is intentionally simple:
    1. Load memory
    2. Update market data
    3. Build orders by strategy module
    4. Clip orders to position limits
    5. Save memory
    """

    def run(self, state: TradingState) -> Tuple[Dict[str, List[Order]], int, str]:
        memory = self.load_state(state.traderData)

        self.update_memory_before_trading(state, memory)

        tte_days = self.get_tte_days(state, memory)
        velvetfruit_mid_price = self.get_mid(state.order_depths.get(VELVETFRUIT))

        orders = self.create_empty_order_book(state)

        orders[HYDROGEL] = self.build_hydrogel_orders(state, memory)

        option_orders = self.build_option_orders(
            state=state,
            memory=memory,
            velvetfruit_mid_price=velvetfruit_mid_price,
            tte_days=tte_days,
        )
        orders.update(option_orders)

        orders[VELVETFRUIT] = self.build_velvetfruit_hedge_orders(
            state=state,
            memory=memory,
            velvetfruit_mid_price=velvetfruit_mid_price,
            tte_days=tte_days,
        )

        orders = self.clip_orders_to_position_limits(state, orders)

        self.update_memory_after_trading(
            state=state,
            memory=memory,
            tte_days=tte_days,
            velvetfruit_mid_price=velvetfruit_mid_price,
            orders=orders,
        )

        conversions = 0
        trader_data = self.dump_state(memory)

        return orders, conversions, trader_data

    # ========================================================
    # Simple run-method helpers
    # ========================================================

    def update_memory_before_trading(self, state: TradingState, memory: Dict) -> None:
        self.update_market_cache(state, memory)

    def create_empty_order_book(self, state: TradingState) -> Dict[str, List[Order]]:
        return {product: [] for product in state.order_depths}

    def build_hydrogel_orders(
        self,
        state: TradingState,
        memory: Dict,
    ) -> List[Order]:
        return self.trade_hydrogel(state, memory)

    def build_option_orders(
        self,
        state: TradingState,
        memory: Dict,
        velvetfruit_mid_price: Optional[float],
        tte_days: float,
    ) -> Dict[str, List[Order]]:
        return self.trade_options(
            state=state,
            memory=memory,
            vev_mid=velvetfruit_mid_price,
            tte_days=tte_days,
        )

    def build_velvetfruit_hedge_orders(
        self,
        state: TradingState,
        memory: Dict,
        velvetfruit_mid_price: Optional[float],
        tte_days: float,
    ) -> List[Order]:
        return self.trade_vev_hedge(
            state=state,
            memory=memory,
            vev_mid=velvetfruit_mid_price,
            tte_days=tte_days,
        )

    def update_memory_after_trading(
        self,
        state: TradingState,
        memory: Dict,
        tte_days: float,
        velvetfruit_mid_price: Optional[float],
        orders: Dict[str, List[Order]],
    ) -> None:
        memory["prev_timestamp"] = state.timestamp
        memory["last_summary"] = {
            "timestamp": state.timestamp,
            "tte_days": tte_days,
            "velvetfruit_mid_price": velvetfruit_mid_price,
            "positions": dict(state.position),
            "orders": {
                product: self.summarise_orders(product_orders)
                for product, product_orders in orders.items()
                if product_orders
            },
        }

    def clip_orders_to_position_limits(
        self,
        state: TradingState,
        orders: Dict[str, List[Order]],
    ) -> Dict[str, List[Order]]:
        return self.enforce_position_limits(state, orders)

    # ========================================================
    # Strategy modules
    # ========================================================

    def trade_hydrogel(
        self,
        state: TradingState,
        memory: Dict,
    ) -> List[Order]:
        """
        TODO:
        Implement HYDROGEL strategy.
        """
        return []

    def trade_options(
        self,
        state: TradingState,
        memory: Dict,
        vev_mid: Optional[float],
        tte_days: float,
    ) -> Dict[str, List[Order]]:
        """
        TODO:
        Implement option strategy.

        First useful version:
        - compute fair price
        - compute delta
        - store diagnostics
        - do not trade yet
        """
        option_orders: Dict[str, List[Order]] = {}

        if vev_mid is None:
            return {option: [] for option in OPTIONS}

        for option in OPTIONS:
            option_order_depth = state.order_depths.get(option)

            if option_order_depth is None:
                option_orders[option] = []
                continue

            strike = OPTION_STRIKE[option]
            sigma_annual = self.get_fair_vol(option, state, memory)

            fair_price = bs_call_price(
                spot=vev_mid,
                strike=strike,
                tte_days=tte_days,
                sigma_annual=sigma_annual,
            )

            delta = bs_call_delta(
                spot=vev_mid,
                strike=strike,
                tte_days=tte_days,
                sigma_annual=sigma_annual,
            )

            best_bid, best_ask = self.best_bid_ask(option_order_depth)

            memory[f"{option}|fair_price"] = fair_price
            memory[f"{option}|delta"] = delta
            memory[f"{option}|best_bid"] = best_bid
            memory[f"{option}|best_ask"] = best_ask

            option_orders[option] = []

        return option_orders

    def trade_vev_hedge(
        self,
        state: TradingState,
        memory: Dict,
        vev_mid: Optional[float],
        tte_days: float,
    ) -> List[Order]:
        """
        TODO:
        Implement delta hedge.

        First useful version:
        - compute net option delta
        - store desired hedge
        - do not trade yet
        """
        net_option_delta = self.compute_net_option_delta(
            state=state,
            vev_mid=vev_mid,
            tte_days=tte_days,
            memory=memory,
        )

        desired_velvetfruit_position = -round(net_option_delta)

        memory["net_option_delta"] = net_option_delta
        memory["desired_velvetfruit_position"] = desired_velvetfruit_position

        return []

    # ========================================================
    # Vol / TTE / Fair value helpers
    # ========================================================

    def get_tte_days(self, state: TradingState, memory: Dict) -> float:
        """
        TODO:
        Replace with robust TTE handling.

        Round 3 final starts at TTE = 5 days.
        """
        return float(memory.get("tte_days", 5.0))

    def get_fair_vol(
        self,
        option: str,
        state: TradingState,
        memory: Dict,
    ) -> float:
        """
        TODO:
        Choose fair volatility.

        Examples:
        - constant realized vol
        - market implied vol plus edge
        - strike-specific vol smile
        """
        return 0.30

    def compute_net_option_delta(
        self,
        state: TradingState,
        vev_mid: Optional[float],
        tte_days: float,
        memory: Dict,
    ) -> float:
        if vev_mid is None:
            return 0.0

        net_delta = 0.0

        for option in OPTIONS:
            option_position = state.position.get(option, 0)

            if option_position == 0:
                continue

            strike = OPTION_STRIKE[option]
            sigma_annual = self.get_fair_vol(option, state, memory)

            option_delta = bs_call_delta(
                spot=vev_mid,
                strike=strike,
                tte_days=tte_days,
                sigma_annual=sigma_annual,
            )

            net_delta += option_position * option_delta

        return net_delta

    # ========================================================
    # Order helpers
    # ========================================================

    def buy_from_book(
        self,
        product: str,
        order_depth: OrderDepth,
        max_price: int,
        max_quantity: int,
    ) -> List[Order]:
        """
        TODO:
        Buy from asks priced <= max_price.
        """
        return []

    def sell_to_book(
        self,
        product: str,
        order_depth: OrderDepth,
        min_price: int,
        max_quantity: int,
    ) -> List[Order]:
        """
        TODO:
        Sell to bids priced >= min_price.
        """
        return []

    def enforce_position_limits(
        self,
        state: TradingState,
        orders: Dict[str, List[Order]],
    ) -> Dict[str, List[Order]]:
        safe_orders: Dict[str, List[Order]] = {}

        for product, product_orders in orders.items():
            config = CONFIGS.get(product)

            if config is None:
                safe_orders[product] = product_orders
                continue

            current_position = state.position.get(product, 0)

            remaining_buy_capacity = config.position_limit - current_position
            remaining_sell_capacity = config.position_limit + current_position

            clipped_orders: List[Order] = []

            for order in product_orders:
                if order.quantity > 0:
                    safe_quantity = min(order.quantity, remaining_buy_capacity)

                    if safe_quantity > 0:
                        clipped_orders.append(
                            Order(product, order.price, safe_quantity)
                        )
                        remaining_buy_capacity -= safe_quantity

                elif order.quantity < 0:
                    safe_quantity = min(-order.quantity, remaining_sell_capacity)

                    if safe_quantity > 0:
                        clipped_orders.append(
                            Order(product, order.price, -safe_quantity)
                        )
                        remaining_sell_capacity -= safe_quantity

            safe_orders[product] = clipped_orders

        return safe_orders

    # ========================================================
    # Market data helpers
    # ========================================================

    def update_market_cache(
        self,
        state: TradingState,
        memory: Dict,
    ) -> None:
        for product, order_depth in state.order_depths.items():
            mid_price = self.get_mid(order_depth)

            if mid_price is None:
                continue

            memory[f"{product}|previous_mid_price"] = memory.get(
                f"{product}|mid_price",
                mid_price,
            )
            memory[f"{product}|mid_price"] = mid_price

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
        return [(order.price, order.quantity) for order in orders]

    # ========================================================
    # State helpers
    # ========================================================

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

            if len(encoded) > 48000:
                small_memory = {
                    "prev_timestamp": memory.get("prev_timestamp"),
                    "tte_days": memory.get("tte_days", 5.0),
                    "last_summary": memory.get("last_summary", {}),
                }

                encoded = json.dumps(small_memory, separators=(",", ":"))

            return encoded

        except Exception:
            return "{}"