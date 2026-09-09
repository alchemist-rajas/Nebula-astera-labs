import numpy as np

class WorkloadGenerator:
    def __init__(self, num_experts=8, top_k=2):
        self.num_experts = num_experts
        self.top_k = top_k

    def generate_trace(self, num_tokens=10000, distribution="balanced"):

        trace = []
        experts = np.arange(self.num_experts)

        if distribution == "temporal":

            phase_size = num_tokens // 4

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

                # 90% probability on hot experts
                probs = np.zeros(self.num_experts)

                for e in hot:
                    probs[e] = 0.45

                for e in cold:
                    probs[e] = 0.10 / len(cold)

                chosen = np.random.choice(
                    experts,
                    size=self.top_k,
                    replace=False,
                    p=probs
                )

                trace.append({
                    "token_id": i,
                    "expert_indices": chosen.tolist()
                })

        else:
            raise ValueError("Unknown distribution type")

        return trace