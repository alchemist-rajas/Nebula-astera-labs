# Progress Report: CXL-Based Memory Optimization for MoE Models

## 1. Problem Statement & Objective
As Artificial Intelligence scales from dense Transformer architectures to Mixture-of-Experts (MoE) models, achieving timing closure and avoiding memory bottlenecks becomes critical . GPU High Bandwidth Memory (HBM) provides extreme bandwidth but suffers from strict capacity limitations, making it impossible to store all expert weights on-chip for massive models. Compute Express Link (CXL) enables memory expansion and disaggregation, offering a high-capacity tier for offloading parameters . 

This project develops a trace-driven simulation framework to evaluate memory tiering strategies across HBM and CXL, aiming to maximize inference performance while minimizing hardware costs.

## 2. Methodology & Architecture (Phase 1)
To isolate workload dynamics from hardware specifications, we developed a decoupled, four-stage Python simulation pipeline:
* **Workload Generator (`tiny_moe.py`)**: Simulates MoE token routing, utilizing a Top-K routing mechanism to generate chronological expert activation traces.
* **Profiler (`profiler.py`)**: An analytics engine that ingests activation traces to calculate access frequencies, cumulative coverage, and expert rankings without computing neural network arithmetic.
* **Placement Policy (`placement.py`)**: A memory controller logic block that maps the highest-ranked (hot) experts to HBM and assigns the remaining (cold) experts to the CXL memory pool based on configurable capacity constraints .
* **Memory Simulator (`memory_simulator.py`)**: An analytical engine that replays the trace against the placement map. It calculates effective token latency by applying a 30 ns penalty for HBM hits and a 200 ns penalty for CXL hits, reflecting the 100–300 ns latency typical of CXL-attached local devices.

## 3. Initial Findings: The Impact of Routing Skew
Our initial parametric sweep (varying HBM capacity from 0 to 8 expert slots) yielded significant insights regarding workload distribution. 

In an unregularized environment, the MoE routing mechanism exhibits extreme load imbalance (Router Collapse). Analysis of 10,000 synthetic tokens revealed that the top three experts commanded **97.25%** of all memory accesses. Consequently, dedicating just three HBM slots resulted in an average latency of **69.35 ns/token**—nearly matching the theoretical minimum (60 ns) for a dual-expert retrieval. Conversely, a CXL-only architecture (0 HBM slots) resulted in **400.0 ns/token**. 

This extreme skew validates the core thesis: static memory allocation is highly inefficient for MoE inference. Offloading infrequently accessed (cold) experts to a CXL 3.0 shared memory pool—which supports scalable bandwidth up to 64 GB/s per x16 link and true multi-host memory sharing—preserves HBM capacity without degrading latency. 



## Multi-Seed Robustness

To determine whether the observed expert-access skew was specific to a
single random initialization, the synthetic MoE workload was evaluated
using three random seeds.

| Seed | Top-1 Coverage | Top-2 Coverage | Top-3 Coverage |
|------|----------------|----------------|----------------|
| 42   | 39.3%          | 78.1%          | 97.2%          |
| 123  | 29.1%          | 56.0%          | 82.8%          |
| 999  | 49.8%          | 91.4%          | 99.3%          |

All three seeds produced non-uniform expert utilization, although the
degree of concentration varied considerably. The top-three coverage
ranged from 82.8% to 99.3%.

This indicates that the synthetic router can produce substantial expert
load imbalance, but the exact distribution is sensitive to the random
initialization. Therefore, subsequent experiments should use controlled
routing distributions as well as randomly generated workloads.

## 4. Next Steps (Phase 2 & 3)
* **Real-World Trace Integration**: Transition the workload generator from synthetic routing to ingesting open-source MoE routing logs (e.g., Mixtral) to plot a smoother, highly realistic latency-capacity tradeoff curve .
* **CXL 3.0 Memory Pooling**: Expand the simulation to model multiple hosts actively sharing a single CXL 3.0 memory pool, quantifying the reduction in total memory over-provisioning.
* **Cycle-Accurate Simulation**: Feed the optimized trace placements into DRAMSim3 or a C++ discrete-event simulator to measure link congestion and queueing delays accurately . 
* **Interactive Dashboard**: Wrap the simulation pipeline into a Plotly-based interactive dashboard to visualize the latency vs. bandwidth tradeoffs dynamically .
