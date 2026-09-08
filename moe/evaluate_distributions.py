import numpy as np
from workload_generator import WorkloadGenerator
from profiler import ExpertProfiler
from placement import PlacementPolicy
from memory_simulator import MemorySimulator

def evaluate_profile(distribution, hbm_capacity=3, num_tokens=10000, num_experts=8):
    gen = WorkloadGenerator(num_experts=num_experts, top_k=2)
    trace = gen.generate_trace(num_tokens=num_tokens, distribution=distribution)
    
    profiler = ExpertProfiler(trace, num_experts)
    profile = profiler.generate_profile()
    
    policy = PlacementPolicy(hbm_capacity_experts=hbm_capacity)
    placement_map = policy.generate_placement_map(profile)
    
    sim = MemorySimulator()
    results = sim.simulate(trace, placement_map)
    
    return results['effective_latency_per_token_ns']

def main():
    np.random.seed(42)
    profiles = ["balanced", "moderate", "skewed"]
    hbm_capacities = [1, 3, 5]
    
    print("\n" + "=" * 65)
    print("Modeled Latency per Token (ns) vs Workload Distribution")
    print("=" * 65)
    print(f"{'Distribution':<15} {'@ 1 HBM Slot':<15} {'@ 3 HBM Slots':<15} {'@ 5 HBM Slots'}")
    print("-" * 65)
    
    for dist in profiles:
        lats = [evaluate_profile(dist, cap) for cap in hbm_capacities]
        print(f"{dist.capitalize():<15} {lats[0]:<15.1f} {lats[1]:<15.1f} {lats[2]:<15.1f}")
    
    print("=" * 65 + "\n")

if __name__ == "__main__":
    main()