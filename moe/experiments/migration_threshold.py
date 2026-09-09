import numpy as np

from src.tiny_moe import MoE
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


NUM_TOKENS = 5000
NUM_EXPERTS = 8
TOP_K = 2
HBM_CAPACITY = 2
EXPERT_SIZE_MB = 64.0
CXL_BANDWIDTH = 64.0

THRESHOLDS = [
    1,
    10,
    25,
    50,
    100,
    250,
    500,
    1000
]


def generate_trace():
    np.random.seed(42)
    moe = MoE(
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
    )
    moe.generate_activation_log(
        num_tokens=NUM_TOKENS,
        workload_type="temporal",
    )
    return moe.activation_log


def print_row(name, result):
    """Helper to format and print a single result row cleanly."""
    print(
        f"{name:<15}"
        f"{result['effective_latency_per_token_ns']:<20.1f}"
        f"{result['hbm_hit_rate']:<15.2f}"
        f"{result['migrations']:<15}"
        f"{result['evictions']:<15}"
        f"{result['migration_bytes_mb']:<15.0f}"
    )


def main():
    trace = generate_trace()

    profiler = ExpertProfiler(trace, NUM_EXPERTS)
    profile = profiler.generate_profile()

    # 1. Generate Static Placement (Top-2 in HBM)
    policy = PlacementPolicy(hbm_capacity_experts=HBM_CAPACITY)
    static_placement = policy.generate_placement_map(profile)

    # 2. Generate Pure CXL Placement (Everything in CXL)
    pure_cxl_placement = {
        expert["expert_id"]: "CXL"
        for expert in profile["experts"]
    }

    print("\n" + "=" * 95)
    print("MIGRATION THRESHOLD SENSITIVITY (Temporal Workload)")
    print("=" * 95)
    print(
        f"{'Policy/Thresh':<15}"
        f"{'Latency/token':<20}"
        f"{'HBM Hit %':<15}"
        f"{'Migrations':<15}"
        f"{'Evictions':<15}"
        f"{'Migration MB':<15}"
    )
    print("-" * 95)

    # ==========================================
    # BASELINE 1: Pure CXL
    # ==========================================
    sim_cxl = MemorySimulator(
        hbm_latency_ns=30.0,
        cxl_latency_ns=200.0,
        hbm_bandwidth_gbps=1000.0,
        cxl_bandwidth_gbps=CXL_BANDWIDTH,
        expert_size_mb=EXPERT_SIZE_MB,
    )
    res_cxl = sim_cxl.simulate(
        activation_log=trace,
        placement_map=pure_cxl_placement,
        migration=False,
        hbm_capacity=HBM_CAPACITY,
    )
    print_row("Pure CXL", res_cxl)

    # ==========================================
    # BASELINE 2: Static 2-HBM
    # ==========================================
    sim_static = MemorySimulator(
        hbm_latency_ns=30.0,
        cxl_latency_ns=200.0,
        hbm_bandwidth_gbps=1000.0,
        cxl_bandwidth_gbps=CXL_BANDWIDTH,
        expert_size_mb=EXPERT_SIZE_MB,
    )
    res_static = sim_static.simulate(
        activation_log=trace,
        placement_map=static_placement,
        migration=False,
        hbm_capacity=HBM_CAPACITY,
    )
    print_row("Static 2-HBM", res_static)
    print("-" * 95)

    # ==========================================
    # TEST 3: Dynamic LRU (Varying Thresholds)
    # ==========================================
    for threshold in THRESHOLDS:
        sim_dynamic = MemorySimulator(
            hbm_latency_ns=30.0,
            cxl_latency_ns=200.0,
            hbm_bandwidth_gbps=1000.0,
            cxl_bandwidth_gbps=CXL_BANDWIDTH,
            expert_size_mb=EXPERT_SIZE_MB,
        )
        res_dynamic = sim_dynamic.simulate(
            activation_log=trace,
            placement_map=pure_cxl_placement,  # Start empty to force migrations
            migration=True,
            hbm_capacity=HBM_CAPACITY,
            migration_threshold=threshold,
        )
        print_row(f"Dyn (T={threshold})", res_dynamic)

    print("=" * 95 + "\n")


if __name__ == "__main__":
    main()