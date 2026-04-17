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

            fair_value = self.estimate_fair_value(
                product,
                order_depth,
                state.timestamp,
                model_state,
            )

            if fair_value is None:
                orders_by_product[product] = []
                continue

            orders_by_product[product] = self.build_orders(
                product,
                order_depth,
                fair_value,
                current_position,
            )

        trader_data = json.dumps(model_state, separators=(",", ":"))
        conversions = 0
        return orders_by_product, conversions, trader_data

    # =======================
    # MODEL UPDATES
    # =======================

    def update_models(self, state: TradingState, model_state: Dict[str, float]) -> None:
        for product, order_depth in state.order_depths.items():
            mid = self.get_mid_price(order_depth)
            if mid is None:
                continue

            prev_mid = self.get_previous_mid(product, model_state)
            smoothed_mid = self.debounce_mid(mid, prev_mid, self.get_reversion_coef(product))

            if product == ASH:
                self.update_ash_model(smoothed_mid, model_state)
            elif product == PEPPER:
                self.update_pepper_model(smoothed_mid, state.timestamp, model_state)

            model_state[self.state_key(product, "prev_mid")] = mid

    def update_ash_model(self, smoothed_mid: float, model_state: Dict[str, float]) -> None:
        key = self.state_key(ASH, "center")
        prev = model_state.get(key, smoothed_mid)
        model_state[key] = (1 - self.ASH_CENTER_ALPHA) * prev + self.ASH_CENTER_ALPHA * smoothed_mid

    def update_pepper_model(self, smoothed_mid: float, timestamp: int, model_state: Dict[str, float]) -> None:
        anchor_price_key = self.state_key(PEPPER, "anchor_price")
        anchor_time_key = self.state_key(PEPPER, "anchor_timestamp")
        resid_key = self.state_key(PEPPER, "residual_ema")

        if anchor_price_key not in model_state:
            model_state[anchor_price_key] = smoothed_mid
            model_state[anchor_time_key] = timestamp
            model_state[resid_key] = 0.0

        trend = self.estimate_pepper_trend(timestamp, model_state)
        resid = smoothed_mid - trend
        prev_resid = model_state.get(resid_key, 0.0)

        model_state[resid_key] = (
            (1 - self.PEPPER_RESIDUAL_ALPHA) * prev_resid
            + self.PEPPER_RESIDUAL_ALPHA * resid
        )

    # =======================
    # FAIR VALUE
    # =======================

    def estimate_fair_value(self, product, order_depth, timestamp, model_state):
        mid = self.get_mid_price(order_depth)
        prev_mid = self.get_previous_mid(product, model_state)

        if product == ASH:
            center = model_state.get(self.state_key(ASH, "center"), 10000.0)
            if mid is None:
                return center

            smoothed_mid = self.debounce_mid(mid, prev_mid, self.ASH_REVERSION_COEF)
            return (1 - self.ASH_FAIR_WEIGHT) * center + self.ASH_FAIR_WEIGHT * smoothed_mid

        if product == PEPPER:
            if self.state_key(PEPPER, "anchor_price") not in model_state:
                return mid

            trend = self.estimate_pepper_trend(timestamp, model_state)
            resid_ema = model_state.get(self.state_key(PEPPER, "residual_ema"), 0.0)

            if mid is None:
                return trend + resid_ema

            smoothed_mid = self.debounce_mid(mid, prev_mid, self.PEPPER_REVERSION_COEF)
            spot_resid = smoothed_mid - trend

            return trend + 0.7 * resid_ema + 0.3 * spot_resid

        return mid

    # =======================
    # ORDER LOGIC
    # =======================

    def build_orders(self, product, order_depth, fair_value, position):
        config = self.CONFIGS[product]
        orders = []

        buy_capacity = max(0, config.position_limit - position)
        sell_capacity = max(0, config.position_limit + position)

        buy_capacity = self.take_favorable_asks(
            product, order_depth, fair_value, config.take_buy_edge, buy_capacity, orders
        )

        sell_capacity = self.take_favorable_bids(
            product, order_depth, fair_value, config.take_sell_edge, sell_capacity, orders
        )

        self.place_passive_quotes(
            product,
            order_depth,
            fair_value,
            position,
            buy_capacity,
            sell_capacity,
            config,
            orders,
        )

        return orders

    def take_favorable_asks(self, product, order_depth, fair_value, edge, capacity, orders):
        threshold = math.floor(fair_value - edge)

        for price, volume in sorted(order_depth.sell_orders.items()):
            size = -volume
            if size <= 0 or price > threshold or capacity <= 0:
                break

            trade_size = min(capacity, size)
            orders.append(Order(product, price, trade_size))
            capacity -= trade_size

        return capacity

    def take_favorable_bids(self, product, order_depth, fair_value, edge, capacity, orders):
        threshold = math.ceil(fair_value + edge)

        for price, volume in sorted(order_depth.buy_orders.items(), reverse=True):
            size = volume
            if size <= 0 or price < threshold or capacity <= 0:
                break

            trade_size = min(capacity, size)
            orders.append(Order(product, price, -trade_size))
            capacity -= trade_size

        return capacity

    def place_passive_quotes(
        self,
        product,
        order_depth,
        fair_value,
        position,
        buy_capacity,
        sell_capacity,
        config,
        orders,
    ):
        reservation = fair_value - config.inventory_skew * (position - config.target_position)
        best_bid, best_ask = self.get_best_bid_and_ask(order_depth)

        bid = math.floor(reservation - config.passive_buy_edge)
        ask = math.ceil(reservation + config.passive_sell_edge)

        if best_ask is not None:
            bid = min(bid, best_ask - 1)
        if best_bid is not None:
            ask = max(ask, best_bid + 1)

        if buy_capacity > 0:
            orders.append(Order(product, bid, min(config.passive_size, buy_capacity)))

        if sell_capacity > 0:
            orders.append(Order(product, ask, -min(config.passive_size, sell_capacity)))

    # =======================
    # HELPERS
    # =======================

    def estimate_pepper_trend(self, timestamp, model_state):
        anchor = model_state[self.state_key(PEPPER, "anchor_price")]
        anchor_time = model_state[self.state_key(PEPPER, "anchor_timestamp")]
        return anchor + self.PEPPER_DRIFT_PER_TIMESTAMP * (timestamp - anchor_time)

    def debounce_mid(self, mid, prev_mid, coef):
        if prev_mid is None:
            return mid
        return mid - coef * (mid - prev_mid)

    def get_previous_mid(self, product, state):
        key = self.state_key(product, "prev_mid")
        return state.get(key)

    def get_reversion_coef(self, product):
        return self.ASH_REVERSION_COEF if product == ASH else self.PEPPER_REVERSION_COEF

    def get_best_bid_and_ask(self, order_depth):
        best_bid = max(order_depth.buy_orders) if order_depth.buy_orders else None
        best_ask = min(order_depth.sell_orders) if order_depth.sell_orders else None
        return best_bid, best_ask

    def get_mid_price(self, order_depth):
        bid, ask = self.get_best_bid_and_ask(order_depth)
        if bid is not None and ask is not None:
            return (bid + ask) / 2
        return float(bid or ask) if (bid or ask) else None

    def load_model_state(self, trader_data):
        try:
            return json.loads(trader_data) if trader_data else {}
        except:
            return {}

    def state_key(self, product, field):
        return f"{product}|{field}"