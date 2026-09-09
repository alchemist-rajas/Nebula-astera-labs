from collections import OrderedDict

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
        evictions = 0

        migration_bytes_mb = 0.0
        migration_latency_ns = 0.0

        eviction_bytes_mb = 0.0
        eviction_latency_ns = 0.0

        num_tokens = len(activation_log)

        resident = dict(placement_map)

        if hbm_capacity is None:
            hbm_capacity = sum(
                1
                for tier in resident.values()
                if tier == "HBM"
            )

        # LRU structure.
        # First = least recently used
        # Last = most recently used
        hbm_resident = OrderedDict()

        for exp_id, tier in resident.items():
            if tier == "HBM":
                hbm_resident[exp_id] = None

        access_counts = {
            exp_id: 0
            for exp_id in resident
        }

        for entry in activation_log:

            for exp_id in entry["expert_indices"]:

                access_counts[exp_id] += 1

                # =========================================
                # HBM
                # =========================================

                if resident[exp_id] == "HBM":

                    total_latency_ns += self.hbm_latency
                    hbm_accesses += 1

                    # Mark as recently used
                    hbm_resident.move_to_end(exp_id)

                    continue

                # =========================================
                # CXL
                # =========================================

                cxl_accesses += 1
                total_latency_ns += self.cxl_latency

                if not migration:
                    continue

                if access_counts[exp_id] < migration_threshold:
                    continue

                # =========================================
                # Evict if HBM is full
                # =========================================

                if len(hbm_resident) >= hbm_capacity:

                    evict_id, _ = hbm_resident.popitem(
                        last=False
                    )

                    resident[evict_id] = "CXL"

                    evictions += 1
                    eviction_bytes_mb += self.expert_size_mb

                    # For now, model eviction as the transfer
                    # of the expert back to CXL.
                    eviction_latency = self.cxl_transfer_ns

                    total_latency_ns += eviction_latency

                    eviction_latency_ns += eviction_latency

                # =========================================
                # Migrate CXL → HBM
                # =========================================

                migration_latency = (
                    self.cxl_latency +
                    self.cxl_transfer_ns
                )

                total_latency_ns += self.cxl_transfer_ns

                migrations += 1
                migration_bytes_mb += self.expert_size_mb
                migration_latency_ns += migration_latency

                resident[exp_id] = "HBM"
                hbm_resident[exp_id] = None

        total_accesses = hbm_accesses + cxl_accesses

        return {
            "total_latency_ns": total_latency_ns,

            "hbm_accesses": hbm_accesses,
            "cxl_accesses": cxl_accesses,

            "hbm_hit_rate": (
                hbm_accesses / total_accesses * 100
                if total_accesses > 0
                else 0.0
            ),

            "effective_latency_per_token_ns": (
                total_latency_ns / num_tokens
                if num_tokens > 0
                else 0.0
            ),

            "migrations": migrations,
            "migration_bytes_mb": migration_bytes_mb,
            "migration_latency_ns": migration_latency_ns,

            "evictions": evictions,
            "eviction_bytes_mb": eviction_bytes_mb,
            "eviction_latency_ns": eviction_latency_ns,

            "hbm_transfer_ns": self.hbm_transfer_ns,
            "cxl_transfer_ns": self.cxl_transfer_ns,

            "final_hbm_residency": list(hbm_resident.keys()),
        }