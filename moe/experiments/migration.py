import numpy as np

from src.tiny_moe import MoE
from src.profiler import ExpertProfiler
from src.memory_simulator import MemorySimulator


def generate_trace(
    num_tokens=10000,
    num_experts=8,
):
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


def run_migration_experiment(
    expert_size_mb,
    threshold,
    hbm_capacity=3,
    num_tokens=10000,
    num_experts=8,
):
    trace = generate_trace(
        num_tokens=num_tokens,
        num_experts=num_experts,
    )

    profiler = ExpertProfiler(
        trace,
        num_experts
    )

    profile = profiler.generate_profile()

    # Start everything in CXL.
    initial_placement = {
        expert["expert_id"]: "CXL"
        for expert in profile["experts"]
    }

    sim = MemorySimulator(
        hbm_bandwidth_gbps=1000.0,
        cxl_bandwidth_gbps=64.0,
        expert_size_mb=expert_size_mb,
    )

    result = sim.simulate(
        trace,
        initial_placement,
        migration=True,
        hbm_capacity=hbm_capacity,
        migration_threshold=threshold,
    )

    return result


def main():

    expert_sizes = [
        32.0,
        64.0,
        128.0,
        256.0,
    ]

    thresholds = [
        1,
        2,
        5,
        10,
        50,
        100,
    ]

    for size in expert_sizes:

        print(f"\nExpert size: {size:.0f} MB")
        print("-" * 70)

        for threshold in thresholds:

            result = run_migration_experiment(
                expert_size_mb=size,
                threshold=threshold,
            )

            print(
                f"threshold={threshold:<4} "
                f"lat/token={result['effective_latency_per_token_ns']:.1f} ns "
                f"migrations={result['migrations']:<2} "
                f"HBM hit={result['hbm_hit_rate']:.2f}%"
            )


if __name__ == "__main__":
    main()