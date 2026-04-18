import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from datamodel import Order, OrderDepth, TradingState


ASH = "ASH_COATED_OSMIUM"
PEPPER = "INTARIAN_PEPPER_ROOT"


@dataclass(frozen=True)
class ProductConfig:
    position_limit: int
    take_buy_edge: float
    take_sell_edge: float
    passive_buy_edge: float
    passive_sell_edge: float
    passive_size: int
    inventory_skew: float
    target_position: int


class Trader:
    CONFIGS: Dict[str, ProductConfig] = {
        ASH: ProductConfig(
            position_limit=20,
            take_buy_edge=1.5,
            take_sell_edge=1.5,
            passive_buy_edge=2.0,
            passive_sell_edge=2.0,
            passive_size=8,
            inventory_skew=0.30,
            target_position=0,
        ),
        PEPPER: ProductConfig(
            position_limit=20,
            take_buy_edge=1.0,
            take_sell_edge=2.0,
            passive_buy_edge=1.0,
            passive_sell_edge=2.0,
            passive_size=10,
            inventory_skew=0.22,
            target_position=6,
        ),
    }

    ASH_CENTER_ALPHA = 0.06
    ASH_FAIR_WEIGHT = 0.35
    ASH_REVERSION_COEF = 0.50

    PEPPER_DRIFT_PER_TIMESTAMP = 0.001
    PEPPER_RESIDUAL_ALPHA = 0.18
    PEPPER_REVERSION_COEF = 0.50

    def bid(self):
        return 0

    def run(self, state: TradingState):
        model_state = self.load_model_state(state.traderData)
        self.update_models(state, model_state)

        orders_by_product: Dict[str, List[Order]] = {}
        for product, order_depth in state.order_depths.items():
            current_position = state.position.get(product, 0)
            fair_value = self.estimate_fair_value(product, order_depth, state.timestamp, model_state)
            if fair_value is None:
                orders_by_product[product] = []
                continue

            orders_by_product[product] = self.build_orders(
                product=product,
                order_depth=order_depth,
                fair_value=fair_value,
                current_position=current_position,
            )

        trader_data = json.dumps(model_state, separators=(",", ":"))
        conversions = 0
        return orders_by_product, conversions, trader_data

    def update_models(self, state: TradingState, model_state: Dict[str, float]) -> None:
        for product, order_depth in state.order_depths.items():
            mid_price = self.get_mid_price(order_depth)
            if mid_price is None:
                continue

            previous_mid = self.get_previous_mid(product, model_state)
            debounced_mid = self.debounce_mid(mid_price, previous_mid, self.get_reversion_coef(product))

            if product == ASH:
                self.update_ash_model(debounced_mid, model_state)
            elif product == PEPPER:
                self.update_pepper_model(debounced_mid, state.timestamp, model_state)

            model_state[self.state_key(product, "prev_mid")] = mid_price

    def update_ash_model(self, debounced_mid: float, model_state: Dict[str, float]) -> None:
        key = self.state_key(ASH, "center")
        previous_center = float(model_state.get(key, debounced_mid))
        updated_center = (1.0 - self.ASH_CENTER_ALPHA) * previous_center + self.ASH_CENTER_ALPHA * debounced_mid
        model_state[key] = updated_center

    def update_pepper_model(self, debounced_mid: float, timestamp: int, model_state: Dict[str, float]) -> None:
        anchor_price_key = self.state_key(PEPPER, "anchor_price")
        anchor_timestamp_key = self.state_key(PEPPER, "anchor_timestamp")
        residual_key = self.state_key(PEPPER, "residual_ema")

        if anchor_price_key not in model_state:
            model_state[anchor_price_key] = debounced_mid
            model_state[anchor_timestamp_key] = timestamp
            model_state[residual_key] = 0.0

        trend_value = self.estimate_pepper_trend(timestamp, model_state)
        residual = debounced_mid - trend_value
        previous_residual = float(model_state.get(residual_key, 0.0))
        updated_residual = (1.0 - self.PEPPER_RESIDUAL_ALPHA) * previous_residual + self.PEPPER_RESIDUAL_ALPHA * residual
        model_state[residual_key] = updated_residual

    def estimate_fair_value(
        self,
        product: str,
        order_depth: OrderDepth,
        timestamp: int,
        model_state: Dict[str, float],
    ) -> Optional[float]:
        mid_price = self.get_mid_price(order_depth)
        previous_mid = self.get_previous_mid(product, model_state)

        if product == ASH:
            center = float(model_state.get(self.state_key(ASH, "center"), 10000.0))
            if mid_price is None:
                return center
            debounced_mid = self.debounce_mid(mid_price, previous_mid, self.ASH_REVERSION_COEF)
            return (1.0 - self.ASH_FAIR_WEIGHT) * center + self.ASH_FAIR_WEIGHT * debounced_mid

        if product == PEPPER:
            if self.state_key(PEPPER, "anchor_price") not in model_state:
                return mid_price
            trend_value = self.estimate_pepper_trend(timestamp, model_state)
            residual_ema = float(model_state.get(self.state_key(PEPPER, "residual_ema"), 0.0))
            if mid_price is None:
                return trend_value + residual_ema
            debounced_mid = self.debounce_mid(mid_price, previous_mid, self.PEPPER_REVERSION_COEF)
            spot_residual = debounced_mid - trend_value
            return trend_value + 0.7 * residual_ema + 0.3 * spot_residual

        return mid_price

    def build_orders(
        self,
        product: str,
        order_depth: OrderDepth,
        fair_value: float,
        current_position: int,
    ) -> List[Order]:
        config = self.CONFIGS.get(product)
        if config is None:
            return []

        orders: List[Order] = []
        remaining_buy = max(0, config.position_limit - current_position)
        remaining_sell = max(0, config.position_limit + current_position)

        remaining_buy = self.take_favorable_asks(
            product=product,
            order_depth=order_depth,
            fair_value=fair_value,
            edge=config.take_buy_edge,
            remaining_buy=remaining_buy,
            orders=orders,
        )
        remaining_sell = self.take_favorable_bids(
            product=product,
            order_depth=order_depth,
            fair_value=fair_value,
            edge=config.take_sell_edge,
            remaining_sell=remaining_sell,
            orders=orders,
        )

        self.place_passive_quotes(
            product=product,
            order_depth=order_depth,
            fair_value=fair_value,
            current_position=current_position,
            remaining_buy=remaining_buy,
            remaining_sell=remaining_sell,
            config=config,
            orders=orders,
        )
        return orders

    def take_favorable_asks(
        self,
        product: str,
        order_depth: OrderDepth,
        fair_value: float,
        edge: float,
        remaining_buy: int,
        orders: List[Order],
    ) -> int:
        max_acceptable_ask = math.floor(fair_value - edge)
        for ask_price, ask_volume in self.get_sell_levels(order_depth):
            available_to_buy = max(0, -ask_volume)
            if available_to_buy == 0 or ask_price > max_acceptable_ask or remaining_buy <= 0:
                break

            trade_size = min(remaining_buy, available_to_buy)
            orders.append(Order(product, int(ask_price), int(trade_size)))
            remaining_buy -= trade_size
        return remaining_buy

    def take_favorable_bids(
        self,
        product: str,
        order_depth: OrderDepth,
        fair_value: float,
        edge: float,
        remaining_sell: int,
        orders: List[Order],
    ) -> int:
        min_acceptable_bid = math.ceil(fair_value + edge)
        for bid_price, bid_volume in self.get_buy_levels(order_depth):
            available_to_sell = max(0, bid_volume)
            if available_to_sell == 0 or bid_price < min_acceptable_bid or remaining_sell <= 0:
                break

            trade_size = min(remaining_sell, available_to_sell)
            orders.append(Order(product, int(bid_price), int(-trade_size)))
            remaining_sell -= trade_size
        return remaining_sell

    def place_passive_quotes(
        self,
        product: str,
        order_depth: OrderDepth,
        fair_value: float,
        current_position: int,
        remaining_buy: int,
        remaining_sell: int,
        config: ProductConfig,
        orders: List[Order],
    ) -> None:
        reservation_price = self.inventory_adjusted_reservation_price(
            fair_value=fair_value,
            current_position=current_position,
            target_position=config.target_position,
            inventory_skew=config.inventory_skew,
        )
        best_bid, best_ask = self.get_best_bid_and_ask(order_depth)

        bid_quote = math.floor(reservation_price - config.passive_buy_edge)
        ask_quote = math.ceil(reservation_price + config.passive_sell_edge)

        if best_bid is not None:
            bid_quote = min(bid_quote, best_bid + 1)
        if best_ask is not None:
            ask_quote = max(ask_quote, best_ask - 1)

        if best_ask is not None:
            bid_quote = min(bid_quote, best_ask - 1)
        if best_bid is not None:
            ask_quote = max(ask_quote, best_bid + 1)

        if bid_quote >= ask_quote:
            midpoint = math.floor(reservation_price)
            bid_quote = min(bid_quote, midpoint - 1)
            ask_quote = max(ask_quote, midpoint + 1)
            if bid_quote >= ask_quote:
                bid_quote = ask_quote - 1

        if remaining_buy > 0:
            bid_size = min(config.passive_size, remaining_buy)
            orders.append(Order(product, int(bid_quote), int(bid_size)))

        if remaining_sell > 0:
            ask_size = min(config.passive_size, remaining_sell)
            orders.append(Order(product, int(ask_quote), int(-ask_size)))

    def inventory_adjusted_reservation_price(
        self,
        fair_value: float,
        current_position: int,
        target_position: int,
        inventory_skew: float,
    ) -> float:
        return fair_value - inventory_skew * (current_position - target_position)

    def estimate_pepper_trend(self, timestamp: int, model_state: Dict[str, float]) -> float:
        anchor_price = float(model_state[self.state_key(PEPPER, "anchor_price")])
        anchor_timestamp = int(model_state[self.state_key(PEPPER, "anchor_timestamp")])
        elapsed_time = timestamp - anchor_timestamp
        return anchor_price + self.PEPPER_DRIFT_PER_TIMESTAMP * elapsed_time

    def debounce_mid(self, mid_price: float, previous_mid: Optional[float], reversion_coef: float) -> float:
        if previous_mid is None:
            return mid_price
        return mid_price - reversion_coef * (mid_price - previous_mid)

    def get_reversion_coef(self, product: str) -> float:
        if product == ASH:
            return self.ASH_REVERSION_COEF
        if product == PEPPER:
            return self.PEPPER_REVERSION_COEF
        return 0.0

    def get_previous_mid(self, product: str, model_state: Dict[str, float]) -> Optional[float]:
        key = self.state_key(product, "prev_mid")
        if key not in model_state:
            return None
        return float(model_state[key])

    def get_best_bid_and_ask(self, order_depth: OrderDepth) -> Tuple[Optional[int], Optional[int]]:
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        return best_bid, best_ask

    def get_mid_price(self, order_depth: OrderDepth) -> Optional[float]:
        best_bid, best_ask = self.get_best_bid_and_ask(order_depth)
        if best_bid is not None and best_ask is not None:
            return (best_bid + best_ask) / 2.0
        if best_bid is not None:
            return float(best_bid)
        if best_ask is not None:
            return float(best_ask)
        return None

    def get_sell_levels(self, order_depth: OrderDepth) -> List[Tuple[int, int]]:
        return sorted(order_depth.sell_orders.items())

    def get_buy_levels(self, order_depth: OrderDepth) -> List[Tuple[int, int]]:
        return sorted(order_depth.buy_orders.items(), reverse=True)

    def load_model_state(self, trader_data: str) -> Dict[str, float]:
        if not trader_data:
            return {}
        try:
            decoded = json.loads(trader_data)
            return decoded if isinstance(decoded, dict) else {}
        except Exception:
            return {}

    def state_key(self, product: str, field: str) -> str:
        return f"{product}|{field}"