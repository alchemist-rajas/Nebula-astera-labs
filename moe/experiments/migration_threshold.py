import numpy as np

from src.tiny_moe import MoE
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


NUM_TOKENS = 5000
NUM_EXPERTS = 8
TOP_K = 2
HBM_CAPACITY = 3
EXPERT_SIZE_MB = 64.0
CXL_BANDWIDTH = 64.0

THRESHOLDS = [
    1,
    2,
    5,
    10,
    25,
    50,
    100,
    250,
    500,
]


def generate_trace():

    np.random.seed(42)

    moe = MoE(
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
    )

    moe.generate_activation_log(
        num_tokens=NUM_TOKENS,
        workload_type="skewed",
    )

    return moe.activation_log


def main():

    trace = generate_trace()

    profiler = ExpertProfiler(
        trace,
        NUM_EXPERTS,
    )

    profile = profiler.generate_profile()

    policy = PlacementPolicy(
        hbm_capacity_experts=HBM_CAPACITY
    )

    placement = policy.generate_placement_map(
        profile
    )

    print("\n" + "=" * 95)
    print("MIGRATION THRESHOLD SENSITIVITY")
    print("=" * 95)

    print(
        f"{'Threshold':<12}"
        f"{'Latency/token':<20}"
        f"{'HBM Hit %':<15}"
        f"{'Migrations':<15}"
        f"{'Evictions':<15}"
        f"{'Migration MB':<15}"
    )

    print("-" * 95)

    for threshold in THRESHOLDS:

        simulator = MemorySimulator(
            hbm_latency_ns=30.0,
            cxl_latency_ns=200.0,
            hbm_bandwidth_gbps=1000.0,
            cxl_bandwidth_gbps=CXL_BANDWIDTH,
            expert_size_mb=EXPERT_SIZE_MB,
        )

        result = simulator.simulate(
            activation_log=trace,
            placement_map=placement,
            migration=True,
            hbm_capacity=HBM_CAPACITY,
            migration_threshold=threshold,
        )

        print(
            f"{threshold:<12}"
            f"{result['effective_latency_per_token_ns']:<20.1f}"
            f"{result['hbm_hit_rate']:<15.2f}"
            f"{result['migrations']:<15}"
            f"{result['evictions']:<15}"
            f"{result['migration_bytes_mb']:<15.0f}"
        )

    print("=" * 95)


if __name__ == "__main__":
    main()