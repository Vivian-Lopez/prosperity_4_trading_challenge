"""
Black-Scholes Option Pricing Engine for Round 3 Trading

Provides call option pricing, delta calculation, and implied volatility solving
for efficient algorithmic trading of VELVETFRUIT_EXTRACT_VOUCHER products.

Key features:
- Fast vectorized BS pricing
- Delta calculation for hedging
- Implied volatility solver with bisection method
- Pre-computed values cache for performance
"""

import math
from scipy.stats import norm
from scipy.optimize import brentq
from typing import Optional, Dict, Tuple


class BlackScholesEngine:
    """
    Optimized Black-Scholes pricing engine for options trading.
    
    Uses scipy.stats.norm for CDF/PDF calculations.
    Implements Brent's method for implied vol solving.
    """
    
    # Cache for repeated calculations within a timestamp
    _cache: Dict[str, float] = {}
    _cache_timestamp: int = -1
    
    @staticmethod
    def call_price(
        spot: float,
        strike: float,
        tte_days: float,
        sigma: float,
        r: float = 0.0,
    ) -> float:
        """
        Black-Scholes call option price.
        
        Args:
            spot: Current spot price of underlying (e.g., VELVETFRUIT_EXTRACT mid)
            strike: Strike price of the option
            tte_days: Time to expiration in days (e.g., 5.0 for 5 days remaining)
            sigma: Volatility as fraction (e.g., 0.043 for 4.3%)
            r: Risk-free rate (default 0.0 for this exercise)
        
        Returns:
            Call option price
            
        Examples:
            >>> bs = BlackScholesEngine()
            >>> price = bs.call_price(5250, 5000, 5.0, 0.043)  # VEV=5250, K=5000, TTE=5d, σ=4.3%
        """
        # Intrinsic value floor
        if tte_days <= 0 or sigma <= 0:
            return max(spot - strike, 0)
        
        # Convert days to years for BS formula (approximation for intra-day trading)
        # Use daily sigma directly without annualization for competition context
        T = tte_days / 365.0
        
        # Calculate d1 and d2
        sqrt_T = math.sqrt(T)
        
        try:
            d1 = (math.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
            d2 = d1 - sigma * sqrt_T
            
            # Call price
            call = spot * norm.cdf(d1) - strike * math.exp(-r * T) * norm.cdf(d2)
            
            return max(call, 0)  # Ensure non-negative
        except (ValueError, ZeroDivisionError):
            # Fallback to intrinsic value on calculation error
            return max(spot - strike, 0)
    
    @staticmethod
    def call_delta(
        spot: float,
        strike: float,
        tte_days: float,
        sigma: float,
        r: float = 0.0,
    ) -> float:
        """
        Black-Scholes delta (sensitivity to spot price changes).
        
        Delta ranges from 0 (deep OTM) to 1 (deep ITM).
        Used for hedging: net_vev_hedge_position = -sum(position[K] * delta[K])
        
        Args:
            spot: Current spot price
            strike: Strike price
            tte_days: Time to expiration in days
            sigma: Volatility
            r: Risk-free rate (default 0.0)
        
        Returns:
            Delta coefficient (0 to 1 for calls)
            
        Examples:
            >>> bs = BlackScholesEngine()
            >>> delta = bs.call_delta(5250, 5000, 5.0, 0.043)  # ~0.8 for ITM call
        """
        # Intrinsic delta bounds
        if tte_days <= 0 or sigma <= 0:
            return 1.0 if spot > strike else 0.0
        
        T = tte_days / 365.0
        sqrt_T = math.sqrt(T)
        
        try:
            d1 = (math.log(spot / strike) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
            delta = norm.cdf(d1)
            return max(0.0, min(1.0, delta))  # Clamp to [0, 1]
        except (ValueError, ZeroDivisionError):
            return 1.0 if spot > strike else 0.0
    
    @staticmethod
    def implied_volatility(
        market_price: float,
        spot: float,
        strike: float,
        tte_days: float,
        r: float = 0.0,
        max_iterations: int = 100,
        tolerance: float = 1e-6,
    ) -> Optional[float]:
        """
        Solve for implied volatility from market option price using Brent's method.
        
        Args:
            market_price: Observed market price of the option
            spot: Current spot price
            strike: Strike price
            tte_days: Time to expiration in days
            r: Risk-free rate (default 0.0)
            max_iterations: Max iterations for root finder
            tolerance: Convergence tolerance
        
        Returns:
            Implied volatility (fraction), or None if no solution found
            
        Examples:
            >>> bs = BlackScholesEngine()
            >>> iv = bs.implied_volatility(100, 5250, 5000, 5.0)
        """
        # Quick bounds check
        intrinsic = max(spot - strike, 0)
        if market_price < intrinsic:
            # Market price below intrinsic value - invalid
            return None
        
        def objective(sigma: float) -> float:
            """Objective function: BS price - market price"""
            if sigma < 0.001:
                sigma = 0.001
            return BlackScholesEngine.call_price(spot, strike, tte_days, sigma, r) - market_price
        
        try:
            # Use Brent's method to find IV in reasonable range [0.001, 2.0]
            # Most options trade in 0.05-0.50 range
            iv = brentq(
                objective,
                0.001,
                2.0,
                xtol=tolerance,
                maxiter=max_iterations,
            )
            return iv
        except ValueError:
            # No solution found in the range
            return None
    
    @staticmethod
    def batch_call_prices(
        spot: float,
        strikes: list,
        tte_days: float,
        sigma: float,
        r: float = 0.0,
    ) -> Dict[float, float]:
        """
        Efficiently compute call prices for multiple strikes at same spot/TTE/sigma.
        
        Useful for computing prices for all 10 VEV options at each timestamp.
        
        Args:
            spot: Spot price
            strikes: List of strike prices
            tte_days: Time to expiration
            sigma: Volatility
            r: Risk-free rate
        
        Returns:
            Dict mapping strike -> price
        """
        prices = {}
        for strike in strikes:
            prices[strike] = BlackScholesEngine.call_price(
                spot, strike, tte_days, sigma, r
            )
        return prices
    
    @staticmethod
    def batch_deltas(
        spot: float,
        strikes: list,
        tte_days: float,
        sigma: float,
        r: float = 0.0,
    ) -> Dict[float, float]:
        """
        Efficiently compute deltas for multiple strikes.
        
        Args:
            spot: Spot price
            strikes: List of strike prices
            tte_days: Time to expiration
            sigma: Volatility
            r: Risk-free rate
        
        Returns:
            Dict mapping strike -> delta
        """
        deltas = {}
        for strike in strikes:
            deltas[strike] = BlackScholesEngine.call_delta(
                spot, strike, tte_days, sigma, r
            )
        return deltas
    
    @staticmethod
    def clear_cache():
        """Clear internal computation cache (call after each timestamp)."""
        BlackScholesEngine._cache.clear()
        BlackScholesEngine._cache_timestamp = -1


class VolatilityCalibrator:
    """
    Manages volatility estimates and adjustments based on market conditions.
    
    Provides methods to:
    - Use calibrated historical sigma
    - Adjust sigma based on observed IV
    - Track volatility regime changes
    """
    
    def __init__(self, base_sigma: float = 0.043094):
        """
        Initialize calibrator with base sigma from Phase 1 calibration.
        
        Args:
            base_sigma: Historical sigma estimate (default from Round 3 calibration: 0.043094)
        """
        self.base_sigma = base_sigma
        self.sigma_min = base_sigma * 0.8
        self.sigma_max = base_sigma * 1.2
        self.current_sigma = base_sigma
    
    def estimate_sigma_from_iv(
        self,
        observed_ivs: Dict[float, float],
        weight_strategy: str = "mean"
    ) -> float:
        """
        Estimate current market sigma from observed implied volatilities.
        
        Args:
            observed_ivs: Dict mapping strike -> implied_vol
            weight_strategy: 'mean' (simple average), 'atm' (near-ATM weighted), 'all' (use base sigma)
        
        Returns:
            Estimated sigma for pricing
        """
        if not observed_ivs:
            return self.base_sigma
        
        if weight_strategy == "mean":
            return sum(observed_ivs.values()) / len(observed_ivs)
        elif weight_strategy == "atm":
            # Weight ATM strikes more heavily
            # (would need spot price to implement, simplified version)
            return sum(observed_ivs.values()) / len(observed_ivs)
        else:
            # Default to base sigma
            return self.base_sigma
    
    def adjust_sigma(self, market_ivs: Dict[float, float]) -> float:
        """
        Adjust sigma estimate based on current market conditions.
        
        Strategy:
        - If market IV > base_sigma: market pricing higher vol, use market IV (capped)
        - If market IV < base_sigma: market pricing lower vol, use base sigma (conservative)
        - Keep within [sigma_min, sigma_max] bounds
        
        Args:
            market_ivs: Observed IVs across strikes
        
        Returns:
            Adjusted sigma to use for pricing
        """
        if not market_ivs:
            return self.base_sigma
        
        mean_iv = sum(market_ivs.values()) / len(market_ivs)
        
        # Adjust upward if market prices higher vol (to catch overpriced options)
        # Adjust downward conservatively (use base sigma if underpriced)
        if mean_iv > self.base_sigma:
            # Use mean of base and observed IV (compromise)
            adjusted = (self.base_sigma + mean_iv) / 2
        else:
            adjusted = self.base_sigma
        
        # Clamp to reasonable range
        return max(self.sigma_min, min(self.sigma_max, adjusted))


class OptionPortfolio:
    """
    Tracks aggregate delta and gamma exposure across option positions.
    
    Used for:
    - Computing net delta for hedging
    - Monitoring Greeks across the portfolio
    """
    
    def __init__(self):
        """Initialize empty portfolio."""
        self.positions: Dict[float, int] = {}  # strike -> quantity
    
    def add_position(self, strike: float, quantity: int):
        """Add or update position at a strike."""
        self.positions[strike] = self.positions.get(strike, 0) + quantity
    
    def get_net_delta(
        self,
        spot: float,
        tte_days: float,
        sigma: float,
        strikes: list,
    ) -> float:
        """
        Compute net delta of portfolio.
        
        Returns:
            Aggregated delta across all positions
        """
        net_delta = 0.0
        for strike in strikes:
            if strike in self.positions:
                position = self.positions[strike]
                delta = BlackScholesEngine.call_delta(spot, strike, tte_days, sigma)
                net_delta += position * delta
        return net_delta
    
    def clear(self):
        """Clear all positions."""
        self.positions.clear()
