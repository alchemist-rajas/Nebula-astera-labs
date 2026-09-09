import numpy as np

from src.tiny_moe import MoE
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


def generate_trace(num_tokens=10000, num_experts=8):
    np.random.seed(42)

    moe = MoE(
        num_experts=num_experts,
        top_k=2
    )

    moe.generate_activation_log(
        num_tokens=num_tokens,
        workload_type="skewed"
    )

    return moe.activation_log


def run_experiment(
    trace,
    profile,
    expert_size_mb,
    num_experts=8,
    hbm_capacity=3,
):
    sim = MemorySimulator(
        hbm_bandwidth_gbps=1000.0,
        cxl_bandwidth_gbps=64.0,
        expert_size_mb=expert_size_mb,
    )

    results = {}

    # --------------------------------------------------
    # 1. Pure CXL
    # --------------------------------------------------

    cxl_placement = {
        expert["expert_id"]: "CXL"
        for expert in profile["experts"]
    }

    results["Pure CXL"] = sim.simulate(
        trace,
        cxl_placement,
    )

    # --------------------------------------------------
    # 2. Static frequency-based placement
    # --------------------------------------------------

    policy = PlacementPolicy(
        hbm_capacity_experts=hbm_capacity
    )

    static_placement = policy.generate_placement_map(
        profile
    )

    results["Static 3-HBM"] = sim.simulate(
        trace,
        static_placement,
    )

    # --------------------------------------------------
    # 3. Dynamic migration
    # --------------------------------------------------

    migration_placement = {
        expert["expert_id"]: "CXL"
        for expert in profile["experts"]
    }

    results["Dynamic Migration"] = sim.simulate(
        trace,
        migration_placement,
        migration=True,
        hbm_capacity=hbm_capacity,
        migration_threshold=1,
    )

    return results


def main():

    num_tokens = 10000
    num_experts = 8
    hbm_capacity = 3

    # --------------------------------------------------
    # Generate ONE trace
    # --------------------------------------------------

    trace = generate_trace(
        num_tokens=num_tokens,
        num_experts=num_experts,
    )

    profiler = ExpertProfiler(
        trace,
        num_experts,
    )

    profile = profiler.generate_profile()

    # --------------------------------------------------
    # Experiments
    # --------------------------------------------------

    expert_sizes = [
        32.0,
        64.0,
        128.0,
        256.0,
    ]

    for size in expert_sizes:

        results = run_experiment(
            trace,
            profile,
            expert_size_mb=size,
            num_experts=num_experts,
            hbm_capacity=hbm_capacity,
        )

        print()
        print(f"Expert size: {size:.0f} MB")
        print("-" * 75)

        for architecture, result in results.items():

            print(
                f"{architecture:<20}"
                f"lat/token = "
                f"{result['effective_latency_per_token_ns']:.1f} ns   "
                f"HBM hit = "
                f"{result['hbm_hit_rate']:.2f}%   "
                f"migrations = "
                f"{result['migrations']}"
            )


if __name__ == "__main__":
    main()