import numpy as np


class WorkloadGenerator:
    def __init__(self, num_experts=8, top_k=2, seed=None):
        self.num_experts = num_experts
        self.top_k = top_k
        self.rng = np.random.default_rng(seed)

    def generate_trace(self, num_tokens=10000, distribution="balanced"):
        trace = []
        experts = np.arange(self.num_experts)

        # ---------------------------------------------------------
        # Static distributions
        # ---------------------------------------------------------

        if distribution == "balanced":
            # Every expert is approximately equally likely.
            probs = np.ones(self.num_experts) / self.num_experts

        elif distribution == "moderate":
            # Linear frequency decay.
            probs = np.arange(self.num_experts, 0, -1, dtype=float)
            probs /= probs.sum()

        elif distribution == "skewed":
            # Strong exponential concentration toward low-index experts.
            probs = np.array(
                [2.0 ** (-i) for i in range(self.num_experts)]
            )
            probs /= probs.sum()

        # ---------------------------------------------------------
        # Temporal locality
        # ---------------------------------------------------------

        elif distribution == "temporal":

            phase_size = max(1, num_tokens // 4)

            hot_sets = [
                [0, 1],
                [2, 3],
                [4, 5],
                [0, 1],
            ]

            for i in range(num_tokens):

                phase = min(i // phase_size, 3)
                hot = hot_sets[phase]

                cold = [
                    e for e in experts
                    if e not in hot
                ]

                probs = np.zeros(self.num_experts)

                # 90% probability distributed over hot experts.
                for e in hot:
                    probs[e] = 0.45

                # Remaining 10% distributed over cold experts.
                for e in cold:
                    probs[e] = 0.10 / len(cold)

                chosen = self.rng.choice(
                    experts,
                    size=self.top_k,
                    replace=False,
                    p=probs,
                )

                trace.append({
                    "token_id": i,
                    "expert_indices": chosen.tolist(),
                })

            return trace

        else:
            raise ValueError(
                f"Unknown distribution type: {distribution}"
            )

        # ---------------------------------------------------------
        # Generate static-distribution trace
        # ---------------------------------------------------------

        for i in range(num_tokens):

            chosen = self.rng.choice(
                experts,
                size=self.top_k,
                replace=False,
                p=probs,
            )

            trace.append({
                "token_id": i,
                "expert_indices": chosen.tolist(),
            })

        return trace
