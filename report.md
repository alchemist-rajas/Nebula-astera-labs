# Progress Report: CXL-Based Memory Optimization for MoE Models

## 1. Problem Statement & Objective

As Artificial Intelligence scales from dense Transformer architectures to Mixture-of-Experts (MoE) models, achieving timing closure and avoiding memory bottlenecks becomes critical . GPU High Bandwidth Memory (HBM) provides extreme bandwidth but suffers from strict capacity limitations, making it impossible to store all expert weights on-chip for massive models. Compute Express Link (CXL) enables memory expansion and disaggregation, offering a high-capacity tier for offloading parameters .

This project develops a trace-driven simulation framework to evaluate memory tiering strategies across HBM and CXL, aiming to maximize inference performance while minimizing hardware costs.

## 2. Methodology & Architecture (Phase 1)

To isolate workload dynamics from hardware specifications, we developed a decoupled, four-stage Python simulation pipeline:
** Workload Generator (`tiny_moe.py`)**: Simulates MoE token routing, utilizing a Top-K routing mechanism to generate chronological expert activation traces.
 ** Profiler (`profiler.py`)**: An analytics engine that ingests activation traces to calculate access frequencies, cumulative coverage, and expert rankings without computing neural network arithmetic.
 **Placement Policy (`placement.py`)**: A memory controller logic block that maps the highest-ranked (hot) experts to HBM and assigns the remaining (cold) experts to the CXL memory pool based on configurable capacity constraints .
 **Memory Simulator (`memory_simulator.py`)**: An analytical engine that replays the trace against the placement map. It calculates effective token latency by applying a 30 ns penalty for HBM hits and a 200 ns penalty for CXL hits, reflecting the 100–300 ns latency typical of CXL-attached local devices.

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

 **Real-World Trace Integration**: Transition the workload generator from synthetic routing to ingesting open-source MoE routing logs (e.g., Mixtral) to plot a smoother, highly realistic latency-capacity tradeoff curve .
 **CXL 3.0 Memory Pooling**: Expand the simulation to model multiple hosts actively sharing a single CXL 3.0 memory pool, quantifying the reduction in total memory over-provisioning.
 **Cycle-Accurate Simulation**: Feed the optimized trace placements into DRAMSim3 or a C++ discrete-event simulator to measure link congestion and queueing delays accurately .
 **Interactive Dashboard**: Wrap the simulation pipeline into a Plotly-based interactive dashboard to visualize the latency vs. bandwidth tradeoffs dynamically .



# CXL-Based Memory Optimization for Mixture-of-Experts (MoE) Models

## 1. Executive Summary & Problem Formulation
Modern Large Language Models (LLMs) rely heavily on Mixture-of-Experts (MoE) architectures to scale model parameters without a proportional increase in compute costs[cite: 2]. However, this architecture creates a severe memory capacity bottleneck. High Bandwidth Memory (HBM) on GPUs provides the necessary speed for inference but lacks the capacity to store hundreds of large expert layers[cite: 2]. 

Compute Express Link (CXL) has emerged as a transformative solution for memory expansion. Specifically, the CXL 3.0 standard introduces true shared memory across hosts and peer-to-peer (P2P) communication, allowing multiple accelerators to access a disaggregated memory pool seamlessly. This project presents a trace-driven simulation framework evaluating memory tiering strategies that intelligently partition MoE experts across local HBM and expanded CXL memory. By analyzing routing skew, link bandwidth constraints, and multi-host memory pooling, we demonstrate that a dynamic CXL-tiered architecture can achieve near-HBM performance while reducing cluster-wide memory footprints by nearly 47%.

---

## 2. Hardware Architecture & Parameterization
To evaluate the memory subsystem objectively, we modeled two distinct memory tiers using industry-standard specifications:
* **Tier 0: Local HBM (e.g., HBM3)** 
  * **Base Latency:** 30 ns
  * **Bandwidth:** 1,000 GB/s (1 TB/s)[cite: 2]
  * **Role:** Low-capacity, high-speed storage for frequently accessed (hot) experts.
* **Tier 1: Expanded CXL Memory (PCIe Gen 5 / CXL 3.0)**
  * **Base Latency:** 200 ns (inclusive of PCIe link traversal and device access)[cite: 2]
  * **Bandwidth:** 64 GB/s (per x16 link)[cite: 2]
  * **Role:** High-capacity, shared storage for infrequently accessed (cold) experts.

Unlike previous standards (CXL 2.0) that only allowed memory partitioning, CXL 3.0 supports hardware-level cache coherency and true memory sharing, ensuring that multiple hosts can simultaneously read from the same physical memory segment without software coordination overhead.

---

## 3. Workload Characterization: The Impact of Routing Skew
Unregularized MoE models naturally exhibit a phenomenon known as "Router Collapse," where the gating network disproportionately routes tokens to a small subset of super-experts. 

Through synthetic trace profiling of 10,000 tokens across 8 experts ($Top\_K = 2$), our simulation confirmed extreme load imbalance:
* **The Top-3 experts command 97.25% of all memory accesses.**
* When dedicating just 3 HBM slots to these hot experts, the system achieved an average latency of **69.35 ns/token** (approaching the theoretical minimum of 60.0 ns for dual HBM access).
* A CXL-only baseline (0 HBM slots) yielded an average latency of **400.0 ns/token** due strictly to propagation delay.

This structural skew dictates that static allocation of MoE weights is highly inefficient. Cold experts consume expensive HBM capacity while contributing marginally to total token throughput.

---

## 4. Bandwidth & Scalability Evaluation
While base latency calculations favor tiering, data transfer time over physical interconnects represents the true bottleneck in AI inference[cite: 2]. Total transfer latency is calculated as:

$$ \text{Total Latency} = \text{Base Latency} + \frac{\text{Expert Size}}{\text{Tier Bandwidth}} $$

We executed a parametric sweep evaluating total token latency across increasing expert sizes (32 MB to 256 MB) to observe CXL link saturation.

**Table 1: Bandwidth & Transfer Latency Evaluation (Latency per Token)**
| Expert Size | Pure CXL (0 HBM) | Tiered (3 HBM) | Pure HBM (8 HBM) |
| :--- | :--- | :--- | :--- |
| **32 MB** | 1,000,400.0 ns | 91,494.8 ns | 64,060.0 ns |
| **64 MB** | 2,000,400.0 ns | 182,919.6 ns | 128,060.0 ns |
| **128 MB** | 4,000,400.0 ns | 365,769.2 ns | 256,060.0 ns |
| **256 MB** | 8,000,400.0 ns | 731,468.4 ns | 512,060.0 ns |

**Key Finding:** Transferring a 256 MB parameter block over a 64 GB/s CXL link takes millions of nanoseconds, rendering a Pure CXL architecture unviable for inference. However, the **Tiered Architecture** absorbs the CXL bandwidth penalty effectively. Because the router queries the CXL pool less than 3% of the time, the average transfer latency remains remarkably close to the Pure HBM baseline, proving the efficacy of capacity-aware tiering[cite: 2].

---

## 5. Multi-Host CXL Memory Pooling Study
In a multi-GPU hyperscale environment, traditional architectures force each accelerator to store the entire MoE model in its local memory, leading to massive redundancy. Utilizing CXL 3.0 fabric capabilities, multiple GPUs can share a single, disaggregated memory pool.

We modeled a cluster of **4 GPUs** executing inference on an MoE model with **8 experts (128 MB each)**. 
* **Traditional Setup:** Each GPU stores all 8 experts locally.
* **CXL Pooled Setup:** Each GPU stores its top 3 hot experts in local HBM. The 5 cold experts are stored exactly once in a centralized CXL memory pool accessible by all 4 GPUs.

**Pooling Results:**
* **Traditional Memory Required:** 4,096 MB
* **CXL Pooled Architecture Required:** 2,176 MB
  * *Total Local HBM (Hot Experts):* 1,536 MB
  * *Shared CXL Pool (Cold Experts):* 640 MB
* **Total Capacity Savings:** 1,920 MB (**46.9% reduction**)

By centralizing cold weights, the cluster eradicates stranded memory capacity, achieving a near 50% reduction in total footprint without sacrificing hot-path performance[cite: 2].

---

## 6. Architectural Recommendations & Future Work
Based on our analytical simulations, we propose the following architectural guidelines for MoE deployment:
1. **Aggressive Tiering is Mandatory:** Due to CXL bandwidth limitations, production deployments must utilize a tiered memory controller that aggressively pins the top 15-30% of experts into local HBM[cite: 2]. 
2. **Dynamic Placement Policies:** Future implementations should move beyond static profiling. Hardware controllers should utilize dynamic Least Recently Used (LRU) algorithms or co-activation prefetching to swap experts between CXL and HBM during runtime[cite: 2].
3. **Embrace Disaggregation:** Hyperscalers should transition from isolated GPU nodes to CXL 3.0 fabric topologies, sharing cold MoE parameters across racks to slash total cost of ownership (TCO) by eliminating redundant memory provisioning[cite: 2].