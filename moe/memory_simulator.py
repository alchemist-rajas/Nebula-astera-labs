class MemorySimulator:
    def __init__(self, hbm_latency_ns=30, cxl_latency_ns=200):
        self.hbm_latency = hbm_latency_ns
        self.cxl_latency = cxl_latency_ns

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
            "effective_latency_per_token_ns": round(total_latency_ns / num_tokens, 2) if num_tokens > 0 else 0
        }
