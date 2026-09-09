import numpy as np
from src.tiny_moe import MoE
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator

def main():
    expert_counts = [8, 16, 32, 64, 128]
    expert_size_mb = 64.0
    num_tokens = 5000
    fixed_hbm_slots = 4
    
    print("\n" + "=" * 105)
    print(f"SYSTEM SCALING: FIXED CAPACITY EVALUATION (Strictly {fixed_hbm_slots} HBM Slots)")
    print("=" * 105)
    print(f"{'Experts':<10}{'Policy':<18}{'Latency/Tok (ns)':<20}{'HBM Hit %':<15}{'HBM Cap (MB)':<15}{'CXL Cap (MB)':<15}")
    print("-" * 105)

    for num_experts in expert_counts:
        np.random.seed(42)
        
        # 1. Generate workload
        moe = MoE(num_experts=num_experts, top_k=2)
        moe.generate_activation_log(num_tokens=num_tokens, workload_type="skewed")
        trace = moe.activation_log
        
        # 2. Profile
        profiler = ExpertProfiler(trace, num_experts)
        profile = profiler.generate_profile()
        
        total_mem_mb = num_experts * expert_size_mb
        
        # 3. Define the three comparison architectures
        policies = {
            "Pure CXL": (0, {e["expert_id"]: "CXL" for e in profile["experts"]}),
            f"Tiered ({fixed_hbm_slots} HBM)": (
                fixed_hbm_slots, 
                PlacementPolicy(fixed_hbm_slots).generate_placement_map(profile)
            ),
            "Pure HBM": (num_experts, {e["expert_id"]: "HBM" for e in profile["experts"]})
        }
        
        # 4. Simulate and Output
        for name, (cap, placement) in policies.items():
            sim = MemorySimulator(expert_size_mb=expert_size_mb)
            res = sim.simulate(trace, placement_map=placement, hbm_capacity=cap)
            
            hbm_mb = cap * expert_size_mb
            cxl_mb = max(0, total_mem_mb - hbm_mb)
            
            print(f"{num_experts:<10}{name:<18}{res['effective_latency_per_token_ns']:<20.1f}{res['hbm_hit_rate']:<15.2f}{hbm_mb:<15.0f}{cxl_mb:<15.0f}")
            
        print("-" * 105)
        
    print("=" * 105 + "\n")

if __name__ == "__main__":
    main()