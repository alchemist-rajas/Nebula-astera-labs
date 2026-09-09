import csv
import json
import os
import numpy as np

from src.workload_generator import WorkloadGenerator
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


NUM_TOKENS = 10000
NUM_EXPERTS = 8
TOP_K = 2

DISTRIBUTIONS = ["balanced", "moderate", "skewed"]
HBM_CAPACITIES = range(0, NUM_EXPERTS + 1)

RESULTS_DIR = "results"
CSV_PATH = os.path.join(RESULTS_DIR, "distribution_sweep.csv")
JSON_PATH = os.path.join(RESULTS_DIR, "distribution_sweep.json")


def run_experiment(distribution, hbm_capacity, seed=42):
    np.random.seed(seed)

    generator = WorkloadGenerator(
        num_experts=NUM_EXPERTS,
        top_k=TOP_K
    )

    trace = generator.generate_trace(
        num_tokens=NUM_TOKENS,
        distribution=distribution
    )

    profiler = ExpertProfiler(trace, NUM_EXPERTS)
    profile = profiler.generate_profile()

    placement = PlacementPolicy(
        hbm_capacity_experts=hbm_capacity
    )

    placement_map = placement.generate_placement_map(profile)

    simulator = MemorySimulator()

    result = simulator.simulate(
        trace,
        placement_map
    )

    experts = profile["experts"]

    hbm_coverage = sum(
        expert["frequency"]
        for expert in experts[:hbm_capacity]
    )

    return {
        "distribution": distribution,
        "seed": seed,
        "num_tokens": NUM_TOKENS,
        "num_experts": NUM_EXPERTS,
        "top_k": TOP_K,
        "hbm_capacity_experts": hbm_capacity,

        "hbm_coverage_percent": round(
            hbm_coverage * 100, 2
        ),

        "hbm_accesses": result["hbm_accesses"],
        "cxl_accesses": result["cxl_accesses"],
        "hbm_hit_rate_percent": result["hbm_hit_rate"],

        "total_latency_ns": result["total_latency_ns"],

        "latency_per_token_ns":
            result["effective_latency_per_token_ns"]
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    rows = []

    for distribution in DISTRIBUTIONS:
        for capacity in HBM_CAPACITIES:
            rows.append(
                run_experiment(
                    distribution,
                    capacity
                )
            )

    # ---------------------------------------------------------
    # CSV
    # ---------------------------------------------------------

    with open(CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys()
        )

        writer.writeheader()
        writer.writerows(rows)

    # ---------------------------------------------------------
    # JSON
    # ---------------------------------------------------------

    output = {
        "experiment": "HBM capacity vs workload distribution",
        "configuration": {
            "num_tokens": NUM_TOKENS,
            "num_experts": NUM_EXPERTS,
            "top_k": TOP_K,
            "hbm_latency_ns": 30,
            "cxl_latency_ns": 200
        },
        "results": rows
    }

    with open(JSON_PATH, "w") as f:
        json.dump(
            output,
            f,
            indent=2
        )

    print(f"Saved CSV:  {CSV_PATH}")
    print(f"Saved JSON: {JSON_PATH}")
    print(f"Total experiment points: {len(rows)}")


if __name__ == "__main__":
    main()