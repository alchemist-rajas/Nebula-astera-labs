class ExpertProfiler:
    def __init__(self, activation_log, num_experts):
        self.activation_log = activation_log
        self.num_experts = num_experts

    def count_activations(self):
        counts = {i: 0 for i in range(self.num_experts)}
        for entry in self.activation_log:
            for exp_id in entry['expert_indices']:
                counts[exp_id] += 1
        return counts

    def generate_profile(self):
        counts = self.count_activations()
        total = sum(counts.values())
        ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        
        profile = []
        cum_freq = 0.0
        for rank, (exp_id, count) in enumerate(ranked, start=1):
            freq = count / total if total > 0 else 0.0
            cum_freq += freq
            profile.append({
                "rank": rank,
                "expert_id": exp_id,
                "activations": count,
                "frequency": round(freq, 5),
                "cumulative_frequency": round(cum_freq, 5)
            })
            
        return {
            "total_activations": total,
            "experts": profile
        }
