import json
import os
import argparse
import numpy as np
from collections import defaultdict
from typing import List, Tuple, Dict
import random


class Expert:
    def __init__(self, expert_id: int, input_dim: int = 64, output_dim: int = 64):
        self.expert_id = expert_id
        self.weights = np.random.randn(input_dim, output_dim) * 0.1
        self.bias = np.random.randn(output_dim) * 0.1
        self.activation_count = 0

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.activation_count += 1
        return np.dot(x, self.weights) + self.bias

    def __repr__(self):
        return f"Expert(id={self.expert_id},activations={self.activation_count})"


class Router:
    def __init__(self, num_experts: int = 8, top_k: int = 2, input_dim: int = 64):
        self.num_experts = num_experts
        self.top_k = top_k
        # Shape: (num_experts, input_dim) for easier dot product with token
        self.router_weights = np.random.randn(num_experts, input_dim) * 0.1

    def compute_scores(self, token: np.ndarray) -> np.ndarray:
       
        scores = np.dot(self.router_weights, token)
        return scores

    def select_experts(self, token: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        scores = self.compute_scores(token)

        sorted_indices = np.argsort(scores)
        expert_indices = sorted_indices[-self.top_k:][::-1]  # descending order

        expert_scores = scores[expert_indices]

        # Optional softmax normalization to make sum to 1
        exp_scores = np.exp(expert_scores - np.max(expert_scores))
        expert_scores = exp_scores / exp_scores.sum()

        return expert_indices, expert_scores

    def __repr__(self):
        return f"Router(num_experts={self.num_experts},top_k={self.top_k})"


class MoE:
    def __init__(self, num_experts: int = 8, top_k: int = 2, input_dim: int = 64, output_dim: int = 64):
        self.num_experts = num_experts
        self.top_k = top_k

        # Creating experts
        print(f"Creating {num_experts} experts...")
        self.experts = [
            Expert(i, input_dim, output_dim)
            for i in range(num_experts)
        ]

        print(f"Creating router with top_k={top_k}...")
        self.router = Router(num_experts, top_k, input_dim)

        self.activation_log = []
        self.token_count = 0

        print(f"-total experts:{num_experts}")
        print(f"top-k:{top_k}")
        print(f"input_dim:{input_dim}")
        print(f"output_dim:{output_dim}")

    def forward_single(self, token: np.ndarray) -> np.ndarray:
        expert_indices, expert_scores = self.router.select_experts(token)

        self.activation_log.append({
            'token_id': self.token_count,
            'expert_indices': expert_indices.tolist(),
            'expert_scores': expert_scores.tolist()
        })

        expert_outputs = []
        for idx, expert_idx in enumerate(expert_indices):
            expert = self.experts[expert_idx]
            output = expert.forward(token)
            weighted_output = output * expert_scores[idx]
            expert_outputs.append(weighted_output)

        final_output = sum(expert_outputs)

        self.token_count += 1
        return final_output

    def forward_batch(self, tokens: List[np.ndarray]) -> List[np.ndarray]:
        outputs = []
        for i, token in enumerate(tokens):
            output = self.forward_single(token)
            outputs.append(output)
        return outputs

    def generate_activation_log(self, num_tokens: int = 20) -> None:
        print(f"Generating activation log for {num_tokens} tokens...")

        print("Generating random tokens...")
        tokens = [np.random.rand(64) for _ in range(num_tokens)]

        print(f"Processing {num_tokens} tokens through MoE...\n")

        for i, token in enumerate(tokens):
            expert_indices, scores = self.router.select_experts(token)

            for expert_id in expert_indices:
                self.experts[expert_id].activation_count += 1

            self.activation_log.append({
                'token_id': i,
                'expert_indices': expert_indices.tolist(),
                'expert_scores': scores.tolist()
            })

            print(f"Token{i:2d}-> {expert_indices} (scores: {scores.round(3)})")

        print(f"\nProcessed {num_tokens} tokens")
        print()

    def get_statistics(self) -> Dict:
        total_activations = sum(e.activation_count for e in self.experts)

        ranked_experts = sorted(
            self.experts,
            key=lambda expert: expert.activation_count,
            reverse=True,
        )

        stats = {
            'total_activations': total_activations,
            'expert_stats': {}
        }

        print("\n" + "=" * 75)
        print("Expert Activation Stats")
        print("=" * 75)
        print(
            f"{'Rank':<7} {'Expert':<8} {'Activations':<13} "
            f"{'Frequency':<12} {'Cumulative':<12} {'Usage'}"
        )
        print("-" * 75)

        cumulative = 0.0

        for rank, expert in enumerate(ranked_experts, start=1):
            count = expert.activation_count
            frequency = (
                count / total_activations * 100
                if total_activations > 0 else 0.0
            )
            cumulative += frequency

            if frequency == 0:
                status = "❌ NEVER USED"
            elif frequency < 5:
                status = "⚠️  UNDERUSED"
            elif frequency > 30:
                status = "⚠️  OVERUSED"
            else:
                status = "✅ BALANCED"

            stats['expert_stats'][expert.expert_id] = {
                'rank': rank,
                'activations': count,
                'frequency': frequency,
                'cumulative_frequency': cumulative,
                'status': status
            }

            print(
                f"{rank:<7} E{expert.expert_id:<7} {count:<13} "
                f"{frequency:>6.1f}%      {cumulative:>6.1f}%      {status}"
            )

        print("=" * 75)
        print(f"Total activations: {total_activations}")

        frequencies = [
            s['frequency'] for s in stats['expert_stats'].values()
        ]

        if len(set(frequencies)) == 1 and frequencies[0] > 0:
            print("✅ Perfect load balancing!")
        elif max(frequencies) - min(frequencies) < 10:
            print("✅ Good load balancing")
        else:
            print("⚠️  Load imbalance detected - some experts are over/under utilized")

        print()
        return stats

    def save_results_json(self, path: str, stats: Dict = None) -> None:
        """Save the activation log and statistics to a JSON file at `path`. If `stats` is not
        provided the method will call get_statistics() to compute it.
        """
        if stats is None:
            stats = self.get_statistics()

        payload = {
            'stats': stats,
            'activation_log': self.activation_log
        }

        dirname = os.path.dirname(path)
        if dirname and not os.path.exists(dirname):
            os.makedirs(dirname, exist_ok=True)

        with open(path, 'w') as f:
            json.dump(payload, f, indent=2)

        print(f"Saved results JSON to {path}")

    def plot_activation_distribution(self, path: str) -> None:
        """Create and save a bar chart (PNG) showing activation counts per expert.
        The function imports matplotlib locally so plotting is optional.
        """
        try:
            import matplotlib.pyplot as plt
        except Exception:
            print("Plotting requires matplotlib. Install it (pip install matplotlib) to enable plotting.")
            return

        counts = [e.activation_count for e in self.experts]
        expert_ids = [e.expert_id for e in self.experts]

        plt.figure(figsize=(8, 4))
        plt.bar(expert_ids, counts, color='C0')
        plt.xlabel('Expert ID')
        plt.ylabel('Activation Count')
        plt.title('Expert Activation Distribution')
        plt.tight_layout()

        dirname = os.path.dirname(path)
        if dirname and not os.path.exists(dirname):
            os.makedirs(dirname, exist_ok=True)

        plt.savefig(path)
        plt.close()

        print(f"Saved activation distribution plot to {path}")

    def display_routing_patterns(self):
        if not self.activation_log:
            print("No activation log available. Run generate_activation_log() first.")
            return

        print("\n" + "=" * 60)
        print("ROUTING PATTERN ANALYSIS")
        print("=" * 60)

        # Count expert co-activations (which experts are selected together)
        co_activation = defaultdict(int)
        for entry in self.activation_log:
            experts = entry['expert_indices']
            if len(experts) >= 2:
                # Sort to ensure consistent ordering
                pair = tuple(sorted(experts[:2]))
                co_activation[pair] += 1

        print("\nTop 5 Expert Pairs (most frequently co-activated):")
        print("-" * 40)
        for pair, count in sorted(co_activation.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"  Experts {pair[0]} & {pair[1]}: {count} times")

        # Show routing diversity
        unique_patterns = len(set(str(e['expert_indices']) for e in self.activation_log))
        print(f"\nRouting diversity: {unique_patterns} different expert combinations used")

        print()


# ============================================================================
# PART 5: DEMONSTRATION AND TESTING
# ============================================================================