import numpy as np

from src.tiny_moe import MoE
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


NUM_TOKENS = 5000
NUM_EXPERTS = 8
TOP_K = 2

EXPERT_SIZES = [32.0, 64.0, 128.0, 256.0]
CXL_BANDWIDTHS = [16.0, 32.0, 64.0, 128.0, 256.0]


def generate_trace(num_tokens=NUM_TOKENS):
    np.random.seed(42)

    moe = MoE(
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
    )

    moe.generate_activation_log(
        num_tokens=num_tokens,
        workload_type="skewed",
    )

    return moe.activation_log


def build_profile(trace):
    profiler = ExpertProfiler(
        trace,
        NUM_EXPERTS,
    )

    return profiler.generate_profile()


def run_simulation(
    trace,
    profile,
    hbm_capacity,
    expert_size,
    cxl_bandwidth,
    migration=False,
):
    policy = PlacementPolicy(
        hbm_capacity_experts=hbm_capacity
    )

    placement_map = policy.generate_placement_map(
        profile
    )

    simulator = MemorySimulator(
        hbm_latency_ns=30.0,
        cxl_latency_ns=200.0,
        hbm_bandwidth_gbps=1000.0,
        cxl_bandwidth_gbps=cxl_bandwidth,
        expert_size_mb=expert_size,
    )

    return simulator.simulate(
        trace,
        placement_map,
        migration=migration,
        hbm_capacity=hbm_capacity,
    )


def main():

    print("\n" + "=" * 90)
    print("CXL BANDWIDTH & EXPERT TRANSFER EVALUATION")
    print("=" * 90)

    trace = generate_trace()
    profile = build_profile(trace)

    # ---------------------------------------------------------
    # Part 1: Expert-size sensitivity
    # ---------------------------------------------------------

    print("\nEXPERIMENT 1: Expert Size Sensitivity")
    print("-" * 90)

    print(
        f"{'Expert':<12}"
        f"{'Pure CXL':<18}"
        f"{'Static 3-HBM':<18}"
        f"{'Dynamic Migration':<22}"
        f"{'Migrations':<12}"
    )

    for expert_size in EXPERT_SIZES:

        pure_cxl = run_simulation(
            trace,
            profile,
            hbm_capacity=0,
            expert_size=expert_size,
            cxl_bandwidth=64.0,
            migration=False,
        )

        static = run_simulation(
            trace,
            profile,
            hbm_capacity=3,
            expert_size=expert_size,
            cxl_bandwidth=64.0,
            migration=False,
        )

        dynamic = run_simulation(
            trace,
            profile,
            hbm_capacity=3,
            expert_size=expert_size,
            cxl_bandwidth=64.0,
            migration=True,
        )

        print(
            f"{int(expert_size):<4} MB      "
            f"{pure_cxl['effective_latency_per_token_ns']:<18.1f}"
            f"{static['effective_latency_per_token_ns']:<18.1f}"
            f"{dynamic['effective_latency_per_token_ns']:<22.1f}"
            f"{dynamic['migrations']:<12}"
        )

    # ---------------------------------------------------------
    # Part 2: CXL bandwidth sensitivity
    # ---------------------------------------------------------

    print("\n")
    print("EXPERIMENT 2: CXL Bandwidth Sensitivity")
    print("-" * 90)

    print(
        f"{'CXL BW':<12}"
        f"{'Static 3-HBM':<20}"
        f"{'Dynamic Migration':<22}"
        f"{'Migration Cost':<20}"
    )

    expert_size = 64.0

    for bandwidth in CXL_BANDWIDTHS:

        static = run_simulation(
            trace,
            profile,
            hbm_capacity=3,
            expert_size=expert_size,
            cxl_bandwidth=bandwidth,
            migration=False,
        )

        dynamic = run_simulation(
            trace,
            profile,
            hbm_capacity=3,
            expert_size=expert_size,
            cxl_bandwidth=bandwidth,
            migration=True,
        )

        print(
            f"{int(bandwidth):<4} GB/s    "
            f"{static['effective_latency_per_token_ns']:<20.1f}"
            f"{dynamic['effective_latency_per_token_ns']:<22.1f}"
            f"{dynamic['migration_latency_ns']:<20.1f}"
        )

    print("=" * 90)


if __name__ == "__main__":
    main()