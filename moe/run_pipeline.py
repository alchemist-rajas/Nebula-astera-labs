import numpy as np
from tiny_moe import MoE
from profiler import ExpertProfiler
from placement import PlacementPolicy
from memory_simulator import MemorySimulator

def main():
    np.random.seed(42)
    num_tokens = 10000
    num_experts = 8
    hbm_capacity = 3  # We can fit 3 experts in fast memory

    # 1. GENERATE WORKLOAD
    print("1. Generating MoE Trace...")
    moe = MoE(num_experts=num_experts, top_k=2)
    moe.generate_activation_log(num_tokens=num_tokens)
    trace = moe.activation_log

    # 2. PROFILE WORKLOAD
    print("2. Profiling Expert Frequencies...")
    profiler = ExpertProfiler(trace, num_experts)
    profile = profiler.generate_profile()
    
    # 3. APPLY PLACEMENT POLICY
    print(f"3. Mapping Experts to Memory (HBM Capacity: {hbm_capacity})...")
    policy = PlacementPolicy(hbm_capacity_experts=hbm_capacity)
    placement_map = policy.generate_placement_map(profile)
    
    # 4. SIMULATE MEMORY PERFORMANCE
    print("4. Simulating Hardware Latencies...\n")
    sim = MemorySimulator()
    results = sim.simulate(trace, placement_map)

    # OUTPUT RESULTS
    print("=" * 40)
    print("PIPELINE RESULTS")
    print("=" * 40)
    print("Placement Map:")
    for exp_id, tier in sorted(placement_map.items()):
        print(f"  Expert {exp_id}: {tier}")
        
    print("\nSimulation Metrics:")
    print(f"  HBM Hit Rate: {results['hbm_hit_rate']}%")
    print(f"  Total Latency: {results['total_latency_ns']:,} ns")
    print(f"  Avg Latency/Token: {results['effective_latency_per_token_ns']} ns")
    print("=" * 40)

if __name__ == "__main__":
    main()
