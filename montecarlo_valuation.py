import sys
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
    discount_min: float = 0.02,
    discount_max: float = 0.08,
    n_simulations: int = 10_000,
    random_seed: int = 42,
) -> dict:
    """
    Run a Monte Carlo valuation simulation for a residential/commercial property.
    """
    rng = np.random.default_rng(random_seed)

    # Triangular distribution for unit market price (EUR/sqm)
    simulated_price_sqm = rng.triangular(
        left=price_sqm_min,
        mode=price_sqm_mode,
        right=price_sqm_max,
        size=n_simulations,
    )

    # Triangular distribution for renovation/capex costs (EUR)
    if reno_cost_max > 0:
        simulated_reno = rng.triangular(
            left=reno_cost_min,
            mode=reno_cost_mode,
            right=reno_cost_max,
            size=n_simulations,
        )
    else:
        simulated_reno = np.zeros(n_simulations)

    # Uniform distribution for negotiation discount
    simulated_discount = rng.uniform(
        low=discount_min,
        high=discount_max,
        size=n_simulations,
    )

    gross_value = commercial_sqm * simulated_price_sqm
    net_value = gross_value * (1.0 - simulated_discount) - simulated_reno

    return {
        "simulations": float(n_simulations),
        "mean_value": float(np.mean(net_value)),
        "std_dev": float(np.std(net_value)),
        "p10_conservative": float(np.percentile(net_value, 10)),
        "p25": float(np.percentile(net_value, 25)),
        "p50_median": float(np.percentile(net_value, 50)),
        "p75": float(np.percentile(net_value, 75)),
        "p90_optimistic": float(np.percentile(net_value, 90)),
    }


if __name__ == "__main__":
    args = sys.argv[1:]

    def get_arg(index: int, default: float) -> float:
        return float(args[index]) if index < len(args) and args[index] != "" else default

    results = run_montecarlo_valuation(
        commercial_sqm=get_arg(0, 101.0),
        price_sqm_min=get_arg(1, 1650.0),
        price_sqm_mode=get_arg(2, 1850.0),
        price_sqm_max=get_arg(3, 2100.0),
        reno_cost_min=get_arg(4, 5000.0),
        reno_cost_mode=get_arg(5, 10000.0),
        reno_cost_max=get_arg(6, 18000.0),
        discount_min=get_arg(7, 0.02),
        discount_max=get_arg(8, 0.08),
        n_simulations=10_000,
    )

    df_summary = pd.DataFrame(
        list(results.items()), columns=["Metric", "Value (EUR)"]
    )
    print("\n--- Monte Carlo Valuation Summary ---")
    print(df_summary.to_string(index=False))
