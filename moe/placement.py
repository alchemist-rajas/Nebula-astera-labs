class PlacementPolicy:
    def __init__(self, hbm_capacity_experts):
        self.hbm_capacity = hbm_capacity_experts

    def generate_placement_map(self, expert_profile):
        """Assigns the top-ranked experts to HBM and the rest to CXL."""
        placement = {}
        experts = expert_profile["experts"]
        
        for i, exp in enumerate(experts):
            if i < self.hbm_capacity:
                placement[exp["expert_id"]] = "HBM"
            else:
                placement[exp["expert_id"]] = "CXL"
                
        return placement
