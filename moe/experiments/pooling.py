def main():
    hosts_list = [1, 2, 4, 8, 16]
    num_experts = 64
    expert_size_mb = 64.0
    hbm_slots_per_host = int(num_experts * 0.25) # 16 hot experts per host
    
    print("\n" + "=" * 90)
    print(f"CXL MEMORY POOLING & CAPACITY SAVINGS (Model: {num_experts} Experts, {int(expert_size_mb)} MB each)")
    print("=" * 90)
    print(f"{'Hosts':<10}{'Traditional (MB)':<20}{'CXL Pooled (MB)':<20}{'Savings (MB)':<15}{'Savings %'}")
    print("-" * 90)

    for hosts in hosts_list:
        # Traditional: Every host holds a full copy of the model
        traditional_mb = hosts * num_experts * expert_size_mb
        
        # Pooled: Each host holds its own hot experts. Cold experts are stored ONCE in CXL.
        total_hbm_mb = hosts * hbm_slots_per_host * expert_size_mb
        shared_cxl_mb = (num_experts - hbm_slots_per_host) * expert_size_mb
        pooled_mb = total_hbm_mb + shared_cxl_mb
        
        savings_mb = traditional_mb - pooled_mb
        savings_pct = (savings_mb / traditional_mb) * 100 if traditional_mb > 0 else 0
        
        print(f"{hosts:<10}{traditional_mb:<20.0f}{pooled_mb:<20.0f}{savings_mb:<15.0f}{savings_pct:.1f}%")
        
    print("=" * 90 + "\n")

if __name__ == "__main__":
    main()