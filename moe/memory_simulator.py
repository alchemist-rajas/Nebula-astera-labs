class MemorySimulator:
    def __init__(self, hbm_latency_ns=30, cxl_latency_ns=200,hbm_bandwidth_gbps: float = 1000.0, cxl_bandwidth_gbps: float = 64.0,expert_size_mb:float =64.0):
        self.hbm_latency = hbm_latency_ns
        self.cxl_latency = cxl_latency_ns
        self.hbm_bw = hbm_bandwidth_gbps
        self.cxl_bw = cxl_bandwidth_gbps
        self.expert_size_mb = expert_size_mb

        #calculate tranfer time : in nanoseconds
        self.hbm_transfer_time_ns = (self.expert_size_mb /self.hbm_bw) * 1e6  # Convert ms to ns
        self.cxl_transfer_time_ns = (self.expert_size_mb /self.cxl_bw) * 1e6  # Convert ms to ns


    def simulate(self, activation_log, placement_map):
        """Calculates total latency by stepping through the trace."""
        total_latency_ns = 0
        hbm_hits = 0
        cxl_hits = 0
        num_tokens = len(activation_log)

        for entry in activation_log:
            for exp_id in entry['expert_indices']:
                tier = placement_map.get(exp_id, "CXL")
                if tier == "HBM":
                    total_latency_ns += self.hbm_latency
                    hbm_hits += 1
                else:
                    total_latency_ns += self.cxl_latency
                    cxl_hits += 1
                    
        return {
            "total_latency_ns": total_latency_ns,
            "hbm_accesses": hbm_hits,
            "cxl_accesses": cxl_hits,
            "hbm_hit_rate": round(hbm_hits / (hbm_hits + cxl_hits) * 100, 2) if (hbm_hits + cxl_hits) > 0 else 0,
            "effective_latency_per_token_ns": round(total_latency_ns / num_tokens, 2) if num_tokens > 0 else 0,
            "hbm_transfer_time_ns": self.hbm_transfer_time_ns,
            "cxl_transfer_time_ns": self.cxl_transfer_time_ns
        }
