"""
Real Estate Monte Carlo Valuation Model
Simulates property market value distributions accounting for price/sqm variance,
renovation costs, and liquidity discounts.
"""

import numpy as np
import pandas as pd


def run_montecarlo_valuation(
    commercial_sqm: float,
    price_sqm_min: float,
    price_sqm_mode: float,
    price_sqm_max: float,
    reno_cost_min: float = 0.0,
    reno_cost_mode: float = 0.0,
    reno_cost_max: float = 0.0,
    discount_min: float = 0.0,
    discount_max: float = 0.05,
    n_simulations: int = 10_000,
    seed: int = 42,
) -> dict:
    """Run a Monte Carlo valuation simulation for a single property."""
    rng = np.random.default_rng(seed)

    simulated_price_sqm = rng.triangular(
        left=price_sqm_min,
        mode=price_sqm_mode,
        right=price_sqm_max,
        size=n_simulations,
    )

    if reno_cost_max > 0:
        simulated_reno = rng.triangular(
            left=reno_cost_min,
            mode=reno_cost_mode,
            right=reno_cost_max,
            size=n_simulations,
        )
    else:
        simulated_reno = np.zeros(n_simulations)

    simulated_discount = rng.uniform(
        low=discount_min,
        high=discount_max,
        size=n_simulations,
    )

    gross_values = commercial_sqm * simulated_price_sqm
    net_values = (gross_values * (1.0 - simulated_discount)) - simulated_reno

    summary = {
        "simulations": n_simulations,
        "mean_value": float(np.mean(net_values)),
        "std_dev": float(np.std(net_values)),
        "p10_conservative": float(np.percentile(net_values, 10)),
        "p25": float(np.percentile(net_values, 25)),
        "p50_median": float(np.percentile(net_values, 50)),
        "p75": float(np.percentile(net_values, 75)),
        "p90_optimistic": float(np.percentile(net_values, 90)),
    }
    return summary


if __name__ == "__main__":
    results = run_montecarlo_valuation(
        commercial_sqm=101.0,
        price_sqm_min=1650.0,
        price_sqm_mode=1850.0,
        price_sqm_max=2100.0,
        reno_cost_min=5000.0,
        reno_cost_mode=10000.0,
        reno_cost_max=18000.0,
        discount_min=0.02,
        discount_max=0.08,
        n_simulations=10_000,
    )

    df_summary = pd.DataFrame(
        list(results.items()), columns=["Metric", "Value (EUR)"]
    )
    print("\n--- Monte Carlo Valuation Summary ---")
    print(df_summary.to_string(index=False))
