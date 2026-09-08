class MemorySimulator:
    def __init__(
        self,
        hbm_latency_ns: float = 30.0,
        cxl_latency_ns: float = 200.0,
        hbm_bandwidth_gbps: float = 1000.0,   # 1 TB/s HBM3
        cxl_bandwidth_gbps: float = 64.0,     # 64 GB/s CXL PCIe Gen 5 x16
        expert_size_mb: float = 64.0          # Size of one expert in MB
    ):
        self.hbm_latency = hbm_latency_ns
        self.cxl_latency = cxl_latency_ns
        self.hbm_bw = hbm_bandwidth_gbps
        self.cxl_bw = cxl_bandwidth_gbps
        self.expert_size_mb = expert_size_mb

        # Calculate transfer time: (MB / (GB/s)) in nanoseconds
        self.hbm_transfer_ns = (self.expert_size_mb / self.hbm_bw) * 1_000_000
        self.cxl_transfer_ns = (self.expert_size_mb / self.cxl_bw) * 1_000_000

    def simulate(self, activation_log, placement_map):
        total_latency_ns = 0.0
        hbm_hits = 0
        cxl_hits = 0
        num_tokens = len(activation_log)

        for entry in activation_log:
            for exp_id in entry['expert_indices']:
                tier = placement_map.get(exp_id, "CXL")
                if tier == "HBM":
                    # Add both base latency and the time it takes to transfer the payload
                    total_latency_ns += (self.hbm_latency + self.hbm_transfer_ns)
                    hbm_hits += 1
                else:
                    total_latency_ns += (self.cxl_latency + self.cxl_transfer_ns)
                    cxl_hits += 1

        total_accesses = hbm_hits + cxl_hits
        return {
            "total_latency_ns": total_latency_ns,
            "hbm_accesses": hbm_hits,
            "cxl_accesses": cxl_hits,
            "hbm_hit_rate": round(hbm_hits / total_accesses * 100, 2) if total_accesses > 0 else 0.0,
            "effective_latency_per_token_ns": round(total_latency_ns / num_tokens, 2) if num_tokens > 0 else 0.0,
            "hbm_transfer_ns": self.hbm_transfer_ns,
            "cxl_transfer_ns": self.cxl_transfer_ns
        }