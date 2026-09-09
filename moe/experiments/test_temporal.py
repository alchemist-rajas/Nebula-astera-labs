import numpy as np

from src.workload_generator import WorkloadGenerator
from src.profiler import ExpertProfiler


np.random.seed(42)

generator = WorkloadGenerator(
    num_experts=8,
    top_k=2
)

trace = generator.generate_trace(
    num_tokens=10000,
    distribution="temporal"
)


# Overall profile
profiler = ExpertProfiler(trace, 8)
profile = profiler.generate_profile()

print("\nOverall expert frequencies")
print("-" * 40)

for expert in profile["experts"]:
    print(
        f"E{expert['expert_id']}: "
        f"{expert['activations']:5d} "
        f"({expert['frequency'] * 100:.2f}%)"
    )


# Profile each phase separately
print("\nPer-phase expert frequencies")
print("-" * 60)

phase_size = 2500

for phase in range(4):

    phase_trace = trace[
        phase * phase_size:
        (phase + 1) * phase_size
    ]

    profiler = ExpertProfiler(
        phase_trace,
        8
    )

    profile = profiler.generate_profile()

    print(f"\nPhase {phase + 1}")

    for expert in profile["experts"][:4]:
        print(
            f"E{expert['expert_id']}: "
            f"{expert['activations']:5d} "
            f"({expert['frequency'] * 100:.2f}%)"
        )