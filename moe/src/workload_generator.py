import numpy as np

class WorkloadGenerator:
    def __init__(self, num_experts=8, top_k=2):
        self.num_experts = num_experts
        self.top_k = top_k

    def generate_trace(self, num_tokens=10000, distribution="balanced"):
        trace = []
        experts = np.arange(self.num_experts)

        if distribution == "balanced":
            # Uniform probability: perfectly trained load-balanced model
            probs = np.ones(self.num_experts) / self.num_experts
        elif distribution == "moderate":
            # Linear decay: realistic partial skew
            probs = np.arange(self.num_experts, 0, -1)
            probs = probs / probs.sum()
        elif distribution == "skewed":
            # Exponential decay: unregularized router collapse
            probs = np.array([2**(-i) for i in range(self.num_experts)])
            probs = probs / probs.sum()
        else:
            raise ValueError("Unknown distribution type")

        for i in range(num_tokens):
            # Select top_k experts per token based on the target distribution
            chosen = np.random.choice(experts, size=self.top_k, replace=False, p=probs)
            trace.append({
                'token_id': i,
                'expert_indices': chosen.tolist()
            })
            
        return trace