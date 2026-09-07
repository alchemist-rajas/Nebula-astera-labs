import numpy as np
import matplotlib.pyplot as plt
from tiny_moe import MoE
from profiler import ExpertProfiler
from placement import PlacementPolicy
from memory_simulator import MemorySimulator

def main():
    np.random.seed(42)
    num_tokens = 10000
    num_experts = 8

    moe = MoE(num_experts=num_experts, top_k=2)
    
    # Suppress print statements in MoE for a cleaner sweep output
    import sys, os
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    moe.generate_activation_log(num_tokens=num_tokens)
    sys.stdout = old_stdout
    
    trace = moe.activation_log
    profiler = ExpertProfiler(trace, num_experts)
    profile = profiler.generate_profile()

    capacities = list(range(num_experts + 1))
    latencies = []

    print("Sweeping HBM Capacities (0 to 8)...")
    print(f"{'HBM Cap':<10}{'Hit Rate (%)':<15}{'Avg Latency (ns)'}")
    print("-" * 45)

    for cap in capacities:
        policy = PlacementPolicy(hbm_capacity_experts=cap)
        placement_map = policy.generate_placement_map(profile)

        sim = MemorySimulator()
        results = sim.simulate(trace, placement_map)

        latencies.append(results['effective_latency_per_token_ns'])

        print(f"{cap:<10}{results['hbm_hit_rate']:<15.2f}{results['effective_latency_per_token_ns']}")

    plt.figure(figsize=(8, 5))
    plt.plot(capacities, latencies, marker='o', linestyle='-', color='crimson')
    plt.title('MoE Token Latency vs. HBM Capacity')
    plt.xlabel('HBM Capacity (Number of Experts)')
    plt.ylabel('Average Latency per Token (ns)')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('latency_curve.png', dpi=200)
    print("\nSaved tradeoff curve to latency_curve.png")

if __name__ == "__main__":
    main()