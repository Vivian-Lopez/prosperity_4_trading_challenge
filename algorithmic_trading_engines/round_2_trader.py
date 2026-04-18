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
    z_fair_mult: float
    z_take_discount: float
    min_std: float


class Trader:
    """
    Round 2 version:
    - ASH: slow center + local mean reversion via z-score
    - PEPPER: linear drift + residual mean reversion + local z-score overlay
    - more competitive execution and larger size for 80-lot limits
    """

    CONFIGS: Dict[str, ProductConfig] = {
        ASH: ProductConfig(
            position_limit=80,
            take_buy_edge=1.0,
            take_sell_edge=1.0,
            passive_buy_edge=1.0,
            passive_sell_edge=1.0,
            passive_size=20,
            inventory_skew=0.45,
            target_position=0,
            z_fair_mult=1.4,
            z_take_discount=0.35,
            min_std=4.0,
        ),
        PEPPER: ProductConfig(
            position_limit=80,
            take_buy_edge=0.75,
            take_sell_edge=1.25,
            passive_buy_edge=1.0,
            passive_sell_edge=1.5,
            passive_size=24,
            inventory_skew=0.25,
            target_position=12,
            z_fair_mult=1.1,
            z_take_discount=0.30,
            min_std=4.0,
        ),
    }

    # Local stat estimator
    LOCAL_MEAN_ALPHA = 0.08
    LOCAL_VAR_ALPHA = 0.10

    # ASH model
    ASH_CENTER_ALPHA = 0.04
    ASH_FAIR_WEIGHT = 0.30
    ASH_REVERSION_COEF = 0.55

    # PEPPER model
    PEPPER_DRIFT_PER_TIMESTAMP = 0.10
    PEPPER_RESIDUAL_ALPHA = 0.20
    PEPPER_REVERSION_COEF = 0.45

    # Inventory / quote shaping
    MAX_Z_ABS = 4.0
    MAX_FAIR_ADJUST = 6.0

    def bid(self):
        # Round 2 market access fee bid.
        return 21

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
                model_state=model_state,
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

            self.update_local_stats(product, debounced_mid, model_state)

            if product == ASH:
                self.update_ash_model(debounced_mid, model_state)
            elif product == PEPPER:
                self.update_pepper_model(debounced_mid, state.timestamp, model_state)

            model_state[self.state_key(product, "prev_mid")] = mid_price

    def update_local_stats(self, product: str, price: float, model_state: Dict[str, float]) -> None:
        mean_key = self.state_key(product, "local_mean")
        var_key = self.state_key(product, "local_var")

        prev_mean = float(model_state.get(mean_key, price))
        prev_var = float(model_state.get(var_key, 25.0))

        mean_alpha = self.LOCAL_MEAN_ALPHA
        var_alpha = self.LOCAL_VAR_ALPHA

        new_mean = (1.0 - mean_alpha) * prev_mean + mean_alpha * price
        deviation = price - new_mean
        new_var = (1.0 - var_alpha) * prev_var + var_alpha * (deviation * deviation)

        model_state[mean_key] = new_mean
        model_state[var_key] = max(new_var, 1.0)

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
        config = self.CONFIGS.get(product)

        if config is None:
            return mid_price

        local_mean = float(model_state.get(self.state_key(product, "local_mean"), mid_price if mid_price is not None else 0.0))
        local_std = self.get_local_std(product, model_state, config.min_std)
        z_score = self.compute_z_score(product, mid_price, model_state, config.min_std)

        if product == ASH:
            center = float(model_state.get(self.state_key(ASH, "center"), 10000.0))
            if mid_price is None:
                base_fair = center
            else:
                debounced_mid = self.debounce_mid(mid_price, previous_mid, self.ASH_REVERSION_COEF)
                base_fair = (1.0 - self.ASH_FAIR_WEIGHT) * center + self.ASH_FAIR_WEIGHT * debounced_mid

            # Local reversion overlay: if price is high vs local mean, fair shifts down.
            z_adjust = -config.z_fair_mult * self.clamp(z_score, -self.MAX_Z_ABS, self.MAX_Z_ABS)
            z_adjust = self.clamp(z_adjust, -self.MAX_FAIR_ADJUST, self.MAX_FAIR_ADJUST)

            # Small pull toward local mean if center lags.
            mean_pull = 0.10 * (local_mean - base_fair)
            return base_fair + z_adjust + mean_pull

        if product == PEPPER:
            if self.state_key(PEPPER, "anchor_price") not in model_state:
                return mid_price

            trend_value = self.estimate_pepper_trend(timestamp, model_state)
            residual_ema = float(model_state.get(self.state_key(PEPPER, "residual_ema"), 0.0))

            if mid_price is None:
                base_fair = trend_value + residual_ema
            else:
                debounced_mid = self.debounce_mid(mid_price, previous_mid, self.PEPPER_REVERSION_COEF)
                spot_residual = debounced_mid - trend_value
                base_fair = trend_value + 0.75 * residual_ema + 0.25 * spot_residual

            # Still mean-revert locally around the drift path.
            z_adjust = -config.z_fair_mult * self.clamp(z_score, -self.MAX_Z_ABS, self.MAX_Z_ABS)
            z_adjust = self.clamp(z_adjust, -self.MAX_FAIR_ADJUST, self.MAX_FAIR_ADJUST)

            # Tiny additional pull toward local mean, but weaker than ASH because PEPPER trends.
            mean_pull = 0.05 * (local_mean - base_fair)
            return base_fair + z_adjust + mean_pull

        return mid_price

    def build_orders(
        self,
        product: str,
        order_depth: OrderDepth,
        fair_value: float,
        current_position: int,
        model_state: Dict[str, float],
    ) -> List[Order]:
        config = self.CONFIGS.get(product)
        if config is None:
            return []

        z_score = self.compute_z_score(product, self.get_mid_price(order_depth), model_state, config.min_std)

        orders: List[Order] = []
        remaining_buy = max(0, config.position_limit - current_position)
        remaining_sell = max(0, config.position_limit + current_position)

        buy_edge = self.dynamic_take_buy_edge(config, z_score)
        sell_edge = self.dynamic_take_sell_edge(config, z_score)

        remaining_buy = self.take_favorable_asks(
            product=product,
            order_depth=order_depth,
            fair_value=fair_value,
            edge=buy_edge,
            remaining_buy=remaining_buy,
            orders=orders,
        )
        remaining_sell = self.take_favorable_bids(
            product=product,
            order_depth=order_depth,
            fair_value=fair_value,
            edge=sell_edge,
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
            z_score=z_score,
            orders=orders,
        )
        return orders

    def dynamic_take_buy_edge(self, config: ProductConfig, z_score: float) -> float:
        # More willing to buy when z is negative (cheap vs local mean).
        bonus = max(0.0, -z_score) * config.z_take_discount
        return max(0.0, config.take_buy_edge - bonus)

    def dynamic_take_sell_edge(self, config: ProductConfig, z_score: float) -> float:
        # More willing to sell when z is positive (rich vs local mean).
        bonus = max(0.0, z_score) * config.z_take_discount
        return max(0.0, config.take_sell_edge - bonus)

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
        z_score: float,
        orders: List[Order],
    ) -> None:
        reservation_price = self.inventory_adjusted_reservation_price(
            fair_value=fair_value,
            current_position=current_position,
            target_position=config.target_position,
            inventory_skew=config.inventory_skew,
        )

        # Lean quotes a touch with z-score:
        # negative z => want to buy more / sell less
        # positive z => want to sell more / buy less
        reservation_price += 0.20 * self.clamp(-z_score, -3.0, 3.0)

        best_bid, best_ask = self.get_best_bid_and_ask(order_depth)

        bid_edge = config.passive_buy_edge
        ask_edge = config.passive_sell_edge

        # If inventory is stretched, widen the side that adds risk and tighten the side that reduces it.
        pos_gap = current_position - config.target_position
        if pos_gap > 15:
            bid_edge += 0.5
            ask_edge = max(0.5, ask_edge - 0.5)
        elif pos_gap < -15:
            ask_edge += 0.5
            bid_edge = max(0.5, bid_edge - 0.5)

        bid_quote = math.floor(reservation_price - bid_edge)
        ask_quote = math.ceil(reservation_price + ask_edge)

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

        # Scale passive size with available room, but keep it capped.
        if remaining_buy > 0:
            bid_size = min(config.passive_size, remaining_buy)
            if current_position < config.target_position - 20:
                bid_size = min(remaining_buy, bid_size + 8)
            orders.append(Order(product, int(bid_quote), int(bid_size)))

        if remaining_sell > 0:
            ask_size = min(config.passive_size, remaining_sell)
            if current_position > config.target_position + 20:
                ask_size = min(remaining_sell, ask_size + 8)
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

    def compute_z_score(
        self,
        product: str,
        mid_price: Optional[float],
        model_state: Dict[str, float],
        min_std: float,
    ) -> float:
        if mid_price is None:
            return 0.0
        mean_key = self.state_key(product, "local_mean")
        var_key = self.state_key(product, "local_var")
        local_mean = float(model_state.get(mean_key, mid_price))
        local_var = float(model_state.get(var_key, min_std * min_std))
        local_std = max(math.sqrt(max(local_var, 1.0)), min_std)
        return (mid_price - local_mean) / local_std

    def get_local_std(self, product: str, model_state: Dict[str, float], min_std: float) -> float:
        var_key = self.state_key(product, "local_var")
        local_var = float(model_state.get(var_key, min_std * min_std))
        return max(math.sqrt(max(local_var, 1.0)), min_std)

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

    def clamp(self, value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))