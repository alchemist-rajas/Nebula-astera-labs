import numpy as np

from src.workload_generator import WorkloadGenerator
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


def main():

    np.random.seed(42)

    num_tokens = 10000
    num_experts = 8
    hbm_capacity = 2

    # ================================================
    # One temporal trace
    # ================================================

    generator = WorkloadGenerator(
        num_experts=num_experts,
        top_k=2
    )

    trace = generator.generate_trace(
        num_tokens=num_tokens,
        distribution="temporal"
    )

    profiler = ExpertProfiler(
        trace,
        num_experts
    )

    profile = profiler.generate_profile()

    # ================================================
    # Policies
    # ================================================

    cxl_placement = {
        expert["expert_id"]: "CXL"
        for expert in profile["experts"]
    }

    static_policy = PlacementPolicy(
        hbm_capacity_experts=hbm_capacity
    )

    static_placement = (
        static_policy.generate_placement_map(profile)
    )

    # ================================================
    # Expert sizes
    # ================================================

    expert_sizes = [
        32.0,
        64.0,
        128.0,
    ]

    for size in expert_sizes:

        print()
        print(f"Expert size: {size:.0f} MB")
        print("-" * 80)

        # --------------------------------------------
        # Pure CXL
        # --------------------------------------------

        sim = MemorySimulator(
            expert_size_mb=size
        )

        result = sim.simulate(
            trace,
            cxl_placement
        )

        print(
            f"{'Pure CXL':<20}"
            f"{result['effective_latency_per_token_ns']:>10.1f} ns"
            f"   HBM hit: {result['hbm_hit_rate']:>6.2f}%"
        )

        # --------------------------------------------
        # Static
        # --------------------------------------------

        sim = MemorySimulator(
            expert_size_mb=size
        )

        result = sim.simulate(
            trace,
            static_placement
        )

        print(
            f"{'Static 2-HBM':<20}"
            f"{result['effective_latency_per_token_ns']:>10.1f} ns"
            f"   HBM hit: {result['hbm_hit_rate']:>6.2f}%"
        )

        # --------------------------------------------
        # Dynamic + LRU
        # --------------------------------------------

        sim = MemorySimulator(
            expert_size_mb=size
        )

        result = sim.simulate(
            trace,
            cxl_placement,
            migration=True,
            hbm_capacity=hbm_capacity,
            migration_threshold=1,
        )

        print(
            f"{'Dynamic + LRU':<20}"
            f"{result['effective_latency_per_token_ns']:>10.1f} ns"
            f"   HBM hit: {result['hbm_hit_rate']:>6.2f}%"
            f"   migrations: {result['migrations']}"
            f"   evictions: {result['evictions']}"
        )


if __name__ == "__main__":
    main()