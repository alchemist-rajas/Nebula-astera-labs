class MemorySimulator:
    def __init__(
        self,
        hbm_latency_ns: float = 30.0,
        cxl_latency_ns: float = 200.0,
        hbm_bandwidth_gbps: float = 1000.0,
        cxl_bandwidth_gbps: float = 64.0,
        expert_size_mb: float = 64.0,
    ):
        self.hbm_latency = hbm_latency_ns
        self.cxl_latency = cxl_latency_ns

        self.hbm_bw = hbm_bandwidth_gbps
        self.cxl_bw = cxl_bandwidth_gbps

        self.expert_size_mb = expert_size_mb

        # MB / (GB/s) -> ns
        self.hbm_transfer_ns = (
            self.expert_size_mb / self.hbm_bw
        ) * 1_000_000

        self.cxl_transfer_ns = (
            self.expert_size_mb / self.cxl_bw
        ) * 1_000_000

    def simulate(
        self,
        activation_log,
        placement_map,
        migration=False,
        hbm_capacity=None,
        migration_threshold=1,
    ):
        total_latency_ns = 0.0

        hbm_accesses = 0
        cxl_accesses = 0

        migrations = 0
        migration_bytes_mb = 0.0
        migration_latency_ns = 0.0

        num_tokens = len(activation_log)

        # Initial residency
        resident = dict(placement_map)

        if hbm_capacity is None:
            hbm_capacity = sum(
                1 for tier in resident.values()
                if tier == "HBM"
            )

        hbm_resident = {
            exp_id
            for exp_id, tier in resident.items()
            if tier == "HBM"
        }

        # Number of times each CXL expert has been accessed
        access_counts = {
            exp_id: 0
            for exp_id in resident
        }

        for entry in activation_log:
            for exp_id in entry["expert_indices"]:

                access_counts[exp_id] += 1

                # -------------------------
                # Already in HBM
                # -------------------------
                if resident[exp_id] == "HBM":

                    total_latency_ns += self.hbm_latency
                    hbm_accesses += 1

                    continue

                # -------------------------
                # Currently in CXL
                # -------------------------
                cxl_accesses += 1
                total_latency_ns += self.cxl_latency

                # -------------------------
                # Migration disabled
                # -------------------------
                if not migration:
                    continue

                # Not hot enough yet
                if access_counts[exp_id] < migration_threshold:
                    continue

                # HBM full
                if len(hbm_resident) >= hbm_capacity:
                    continue

                # -------------------------
                # Migrate CXL -> HBM
                # -------------------------
                migration_cost = (
                    self.cxl_latency +
                    self.cxl_transfer_ns
                )

                total_latency_ns += self.cxl_transfer_ns

                migrations += 1
                migration_bytes_mb += self.expert_size_mb
                migration_latency_ns += migration_cost

                resident[exp_id] = "HBM"
                hbm_resident.add(exp_id)

        total_accesses = hbm_accesses + cxl_accesses

        return {
            "total_latency_ns": total_latency_ns,

            "hbm_accesses": hbm_accesses,
            "cxl_accesses": cxl_accesses,

            "hbm_hit_rate": (
                hbm_accesses / total_accesses * 100
                if total_accesses > 0 else 0.0
            ),

            "effective_latency_per_token_ns": (
                total_latency_ns / num_tokens
                if num_tokens > 0 else 0.0
            ),

            "migrations": migrations,
            "migration_bytes_mb": migration_bytes_mb,
            "migration_latency_ns": migration_latency_ns,

            "hbm_transfer_ns": self.hbm_transfer_ns,
            "cxl_transfer_ns": self.cxl_transfer_ns,

            "final_hbm_residency": sorted(hbm_resident),
        }