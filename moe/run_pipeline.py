import numpy as np
import sys
import os
from src.tiny_moe import MoE
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator

def run_seed_experiment(seed, num_tokens=10000, num_experts=8):
    np.random.seed(seed)
    
    # Suppress MoE print statements
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    moe = MoE(num_experts=num_experts, top_k=2)
    moe.generate_activation_log(num_tokens=num_tokens)
    sys.stdout = old_stdout
    
    trace = moe.activation_log
    profiler = ExpertProfiler(trace, num_experts)
    profile = profiler.generate_profile()
    experts = profile["experts"]
    
    # Calculate cumulative coverages for top 1, 2, and 3
    top_1_cov = experts[0]['cumulative_frequency'] * 100
    top_2_cov = experts[1]['cumulative_frequency'] * 100
    top_3_cov = experts[2]['cumulative_frequency'] * 100
    
    # Calculate latencies for 1, 2, and 3 HBM slots
    latencies = []
    for cap in [1, 2, 3]:
        policy = PlacementPolicy(hbm_capacity_experts=cap)
        placement_map = policy.generate_placement_map(profile)
        sim = MemorySimulator()
        results = sim.simulate(trace, placement_map)
        latencies.append(results['effective_latency_per_token_ns'])
        
    return {
        "Seed": seed,
        "Top-1 Cov": f"{top_1_cov:.1f}%",
        "Top-2 Cov": f"{top_2_cov:.1f}%",
        "Top-3 Cov": f"{top_3_cov:.1f}%",
        "Lat @ 1 HBM": f"{latencies[0]:.1f} ns",
        "Lat @ 2 HBM": f"{latencies[1]:.1f} ns",
        "Lat @ 3 HBM": f"{latencies[2]:.1f} ns"
    }

def main():
    seeds = [42, 123, 999]
    results = [run_seed_experiment(s) for s in seeds]
    
    headers = ["Seed", "Top-1 Cov", "Top-2 Cov", "Top-3 Cov", "Lat @ 1 HBM", "Lat @ 2 HBM", "Lat @ 3 HBM"]
    
    print("\n" + "=" * 80)
    print("Multi-Seed Skew and Latency Analysis")
    print("=" * 80)
    print(f"{headers[0]:<8} {headers[1]:<12} {headers[2]:<12} {headers[3]:<12} {headers[4]:<14} {headers[5]:<14} {headers[6]:<14}")
    print("-" * 80)
    
    for r in results:
        print(f"{r['Seed']:<8} {r['Top-1 Cov']:<12} {r['Top-2 Cov']:<12} {r['Top-3 Cov']:<12} {r['Lat @ 1 HBM']:<14} {r['Lat @ 2 HBM']:<14} {r['Lat @ 3 HBM']:<14}")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()