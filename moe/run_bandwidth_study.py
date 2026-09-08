import numpy as np
import sys
import os
from tiny_moe import MoE
from profiler import ExpertProfiler
from placement import PlacementPolicy
from memory_simulator import MemorySimulator

def run_bandwidth_evaluation(expert_size_mb, num_tokens=5000, num_experts=8):
    np.random.seed(42)
    
    # 1. Generate standard skewed workload trace
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    moe = MoE(num_experts=num_experts, top_k=2)
    moe.generate_activation_log(num_tokens=num_tokens, workload_type="skewed")
    sys.stdout = old_stdout
    
    trace = moe.activation_log
    profiler = ExpertProfiler(trace, num_experts)
    profile = profiler.generate_profile()
    
    results = {}
    # Compare Pure CXL (0 HBM), Tiered (3 HBM), and Pure HBM (8 HBM)
    for architecture, capacity in [("Pure CXL", 0), ("Tiered (3 HBM)", 3), ("Pure HBM", 8)]:
        policy = PlacementPolicy(hbm_capacity_experts=capacity)
        placement_map = policy.generate_placement_map(profile)
        
        sim = MemorySimulator(
            hbm_bandwidth_gbps=1000.0, 
            cxl_bandwidth_gbps=64.0, 
            expert_size_mb=expert_size_mb
        )
        
        res = sim.simulate(trace, placement_map)
        results[architecture] = res['effective_latency_per_token_ns']
        
    return results

def main():
    # Evaluate across growing MoE expert sizes
    expert_sizes = [32.0, 64.0, 128.0, 256.0]
    
    print("\n" + "=" * 70)
    print("Bandwidth & Transfer Latency Evaluation (Latency per Token in ns)")
    print("=" * 70)
    print(f"{'Expert Size':<15} {'Pure CXL (0 HBM)':<20} {'Tiered (3 HBM)':<20} {'Pure HBM'}")
    print("-" * 70)
    
    for size in expert_sizes:
        res = run_bandwidth_evaluation(size)
        print(f"{int(size)} MB {'':<9} {res['Pure CXL']:<20.1f} {res['Tiered (3 HBM)']:<20.1f} {res['Pure HBM']:.1f}")
    
    print("=" * 70 + "\n")

if __name__ == "__main__":
    main()