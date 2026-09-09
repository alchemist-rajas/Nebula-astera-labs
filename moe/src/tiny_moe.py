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

    def select_experts(self, token_index: int, total_tokens: int, distribution: str = "skewed") -> Tuple[np.ndarray, np.ndarray]:
        if distribution == "balanced":
            probs = np.ones(self.num_experts) / self.num_experts
            
        elif distribution == "moderate":
            # Linear decay: noticeable concentration
            probs = np.arange(self.num_experts, 0, -1, dtype=float)
            probs = probs / probs.sum()
            
        elif distribution == "skewed":
            # Exponential decay: unregularized router collapse
            probs = np.array([2**(-i) for i in range(self.num_experts)], dtype=float)
            probs = probs / probs.sum()
            
        elif distribution == "temporal":
            # Temporal drift: Hot experts shift every 25% of the workload
            phase = int((token_index / total_tokens) * 4)
            base_probs = np.array([2**(-i) for i in range(self.num_experts)], dtype=float)
            # Roll the distribution to new experts based on the current phase
            probs = np.roll(base_probs, shift=(phase * 2))
            probs = probs / probs.sum()
            
        else:
            probs = np.ones(self.num_experts) / self.num_experts

        # Directly sample experts using the defined probability distribution
        expert_indices = np.random.choice(
            self.num_experts, 
            size=self.top_k, 
            replace=False, 
            p=probs
        )
        
        # Generate dummy normalized scores for pipeline compatibility
        expert_scores = np.ones(self.top_k) / self.top_k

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
        expert_indices, expert_scores = self.router.select_experts(self.token_count, 10000, "temporal")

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

    # Inside MoE class
    def generate_activation_log(self, num_tokens: int = 10000, workload_type: str = "skewed") -> None:
        self.activation_log = [] 
        
        for i in range(num_tokens):
            # Pass token_index and num_tokens to support temporal drift
            expert_indices, scores = self.router.select_experts(i, num_tokens, workload_type)

            for expert_id in expert_indices:
                self.experts[expert_id].activation_count += 1

            self.activation_log.append({
                'token_id': i,
                'expert_indices': expert_indices.tolist(),
                'expert_scores': scores.tolist()
            })

    def get_statistics(self, plot_path: str = None) -> Dict:
        total_activations = sum(e.activation_count for e in self.experts)

        ranked_experts = sorted(
            self.experts,
            key=lambda expert: expert.activation_count,
            reverse=True,
        )

        expert_profile = []
        cumulative = 0.0

        print("\n" + "=" * 53)
        print("Expert Activation Stats")
        print("=" * 53)
        print(f"{'Rank':<7}{'Expert':<9}{'Activations':<14}{'Frequency':<12}{'Cumulative'}")
        print("-" * 53)



        for rank, expert in enumerate(ranked_experts, start=1):
            count = expert.activation_count
            frequency = (count / total_activations) if total_activations > 0 else 0.0
            cumulative += frequency

            expert_profile.append({
                'rank': rank,
                'expert_id': expert.expert_id,
                'activations': count,
                'frequency': round(frequency, 5),
                'cumulative_frequency': round(cumulative, 5)
            })

            freq_str = f"{int(round(frequency * 100)):>2d}%"
            cum_str = f"{int(round(cumulative * 100)):>2d}%"
            print(f"{rank:<7}E{expert.expert_id:<8}{count:<14}{freq_str:<12}{cum_str}")

        print("=" * 53)
        print(f"Total activations: {total_activations}")

        percentages = [item['frequency'] * 100 for item in expert_profile]
        if len(set(percentages)) == 1 and percentages[0] > 0:
            print("✅ Perfect load balancing!")
        elif max(percentages) - min(percentages) < 10:
            print("✅ Good load balancing")
        else:
            print("⚠️  Load imbalance detected - some experts are over/under utilized")

        print()

        if plot_path:
            self.plot_activation_distribution(plot_path)

        return {
            'total_activations': total_activations,
            'experts': expert_profile
        }
    


    def save_results_json(self, path: str, stats: Dict = None) -> None:
        """Save the activation log and statistics silently to a JSON file at `path`."""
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


    def plot_activation_distribution(self, path: str, expert_profile: List[Dict] = None) -> None:
        """Create and save a PNG showing both the activation bar chart and ranked summary table."""
        try:
            import matplotlib.pyplot as plt
        except Exception:
            print("Plotting requires matplotlib. Install it (pip install matplotlib).")
            return

        counts = [e.activation_count for e in self.experts]
        expert_ids = [f"E{e.expert_id}" for e in self.experts]

        fig, (ax_bar, ax_table) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={'width_ratios': [1.2, 1]})

        # 1. Bar Chart
        ax_bar.bar(expert_ids, counts, color='steelblue', edgecolor='black', alpha=0.85)
        ax_bar.set_xlabel('Expert')
        ax_bar.set_ylabel('Activations')
        ax_bar.set_title('Expert Activation Distribution')
        ax_bar.grid(axis='y', linestyle='--', alpha=0.6)

        # 2. Ranked Table
        ax_table.axis('off')
        if expert_profile:
            headers = ["Rank", "Expert", "Activations", "Freq", "Cumulative"]
            rows = [
                [
                    row['rank'],
                    f"E{row['expert_id']}",
                    f"{row['activations']:,}",
                    f"{int(round(row['frequency'] * 100))}%",
                    f"{int(round(row['cumulative_frequency'] * 100))}%"
                ]
                for row in expert_profile
            ]
            table = ax_table.table(cellText=rows, colLabels=headers, loc='center', cellLoc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.0, 1.4)
            ax_table.set_title("Ranked Workload Summary", pad=15)

        plt.tight_layout()

        dirname = os.path.dirname(path)
        if dirname and not os.path.exists(dirname):
            os.makedirs(dirname, exist_ok=True)

        plt.savefig(path, dpi=200)
        plt.close()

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


def run_demo(save_json: str = None, save_png: str = None, num_tokens: int = 20):
    print("=" * 60)
    print("TINY MOE DEMONSTRATION")
    print("=" * 60)

    print("\nStep 1: Initializing the MoE system...")
    moe = MoE(
        num_experts=8,
        top_k=2,
        input_dim=64,
        output_dim=64
    )

    print(f"\nStep 2: Processing {num_tokens} tokens...")
    moe.generate_activation_log(num_tokens=num_tokens)

    print("\nStep 3: Analyzing expert utilization & generating plot...")
    # Passing save_png generates the plot immediately while the stats table prints
    stats = moe.get_statistics(plot_path=save_png)

    print(stats["total_activations"])
    print(stats["experts"][0])

    print("\nStep 4: Analyzing routing patterns...")
    moe.display_routing_patterns()

    if save_json:
        # Silently writes results.json without terminal output
        moe.save_results_json(save_json, stats)

    print("\n" + "=" * 60)
    print("DEMONSTRATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    np.random.seed(42)
    parser = argparse.ArgumentParser(
        description="Run Tiny MoE"
    )

    parser.add_argument(
        "--num-tokens",
        type=int,
        default=20,
        help="Number of tokens to process"
    )

    args = parser.parse_args()

    script_dir = os.path.dirname(
        os.path.abspath(__file__)
    )

    results_dir = os.path.join(
        script_dir,
        "results"
    )

    json_path = os.path.join(
        results_dir,
        "results.json"
    )

    png_path = os.path.join(
        results_dir,
        "activations.png"
    )

    run_demo(
        save_json=json_path,
        save_png=png_path,
        num_tokens=args.num_tokens
    )