def run_pooling_study(num_gpus=4, num_experts=8, expert_size_mb=128.0, hbm_capacity=3):
    print("=" * 70)
    print("Multi-Host CXL Memory Pooling & Capacity Study")
    print("=" * 70)
    
    # 1. Traditional Architecture (No Pooling)
    # Each GPU must hold all 8 experts redundantly
    traditional_capacity = num_gpus * num_experts * expert_size_mb
    
    # 2. CXL Pooled Architecture
    # Each GPU holds its top 3 hot experts in local HBM.
    # The 5 cold experts are stored ONCE in the shared CXL pool.
    hbm_total = num_gpus * hbm_capacity * expert_size_mb
    cxl_pool = (num_experts - hbm_capacity) * expert_size_mb
    pooled_capacity = hbm_total + cxl_pool
    
    savings_mb = traditional_capacity - pooled_capacity
    savings_percent = (savings_mb / traditional_capacity) * 100
    
    print(f"Cluster Size: {num_gpus} GPUs")
    print(f"Expert Size: {int(expert_size_mb)} MB")
    print("-" * 70)
    print(f"Traditional Memory Required:            {int(traditional_capacity)} MB")
    print(f"CXL Pooled Architecture Required:       {int(pooled_capacity)} MB")
    print(f"  -> Total Local HBM (Hot Experts):     {int(hbm_total)} MB")
    print(f"  -> Shared CXL Pool (Cold Experts):    {int(cxl_pool)} MB")
    print("-" * 70)
    print(f"Memory Capacity Savings:                {int(savings_mb)} MB ({savings_percent:.1f}%)")
    print("=" * 70 + "\n")

if __name__ == "__main__":
    run_pooling_study()
