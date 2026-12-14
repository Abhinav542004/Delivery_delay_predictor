"""Generate synthetic Indian logistics shipment data for delay prediction."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_shipments(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic dataset of Indian logistics shipments."""
    rng = np.random.default_rng(seed)

    couriers = ["BlueDart", "Delhivery", "DTDC", "Xpressbees", "Ecom Express"]
    courier_probs = [0.22, 0.28, 0.18, 0.17, 0.15]

    hubs = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Chennai", "Kolkata"]
    hub_probs = [0.22, 0.22, 0.18, 0.14, 0.13, 0.11]

    payment_modes = ["Prepaid", "COD"]
    payment_probs = [0.55, 0.45]

    weather_conditions = ["Clear", "Rainy", "Foggy"]
    weather_probs = [0.65, 0.22, 0.13]

    distance_km = rng.integers(30, 2201, size=n_rows)
    weight_kg = np.round(rng.uniform(0.3, 25.0, size=n_rows), 2)
    order_value_inr = rng.integers(250, 35001, size=n_rows)
    courier_partner = rng.choice(couriers, size=n_rows, p=courier_probs)
    origin_hub = rng.choice(hubs, size=n_rows, p=hub_probs)
    payment_mode = rng.choice(payment_modes, size=n_rows, p=payment_probs)
    weather_condition = rng.choice(weather_conditions, size=n_rows, p=weather_probs)

    courier_effect = {
        "BlueDart": -0.55,
        "Delhivery": -0.10,
        "Xpressbees": 0.20,
        "DTDC": 0.50,
        "Ecom Express": 0.80,
    }
    hub_effect = {
        "Bengaluru": -0.10,
        "Hyderabad": -0.05,
        "Chennai": 0.00,
        "Mumbai": 0.15,
        "Delhi": 0.20,
        "Kolkata": 0.25,
    }
    payment_effect = {"Prepaid": 0.00, "COD": 0.60}
    weather_effect = {"Clear": 0.00, "Rainy": 1.15, "Foggy": 1.45}

    logit = (
        -1.15
        + 1.75 * ((distance_km - 1000.0) / 700.0)
        + 0.75 * ((weight_kg - 12.0) / 8.0)
        - 0.15 * ((order_value_inr - 15000.0) / 10000.0)
        + np.vectorize(courier_effect.get)(courier_partner)
        + np.vectorize(hub_effect.get)(origin_hub)
        + np.vectorize(payment_effect.get)(payment_mode)
        + np.vectorize(weather_effect.get)(weather_condition)
        + rng.normal(0.0, 0.35, size=n_rows)
    )

    delay_prob = 1.0 / (1.0 + np.exp(-logit))
    is_delayed = rng.binomial(1, delay_prob)

    return pd.DataFrame(
        {
            "distance_km": distance_km,
            "weight_kg": weight_kg,
            "order_value_inr": order_value_inr,
            "courier_partner": courier_partner,
            "origin_hub": origin_hub,
            "payment_mode": payment_mode,
            "weather_condition": weather_condition,
            "is_delayed": is_delayed,
        }
    )


def main() -> None:
    """Generate and save the synthetic shipments dataset."""
    base_dir = Path(__file__).resolve().parent
    output_path = base_dir / "data" / "shipments.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_shipments()
    df.to_csv(output_path, index=False)

    delay_rate = df["is_delayed"].mean() * 100
    print(f"Saved {len(df)} rows to {output_path}")
    print(f"Overall delay rate: {delay_rate:.2f}%")


if __name__ == "__main__":
    main()
