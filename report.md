# CXL-Based Memory Optimization for MoE Models

## 1. Executive Summary

Mixture-of-Experts (MoE) models activate only a small subset of experts
per token, which creates an opportunity for memory tiering: frequently
accessed experts can be kept in fast, capacity-limited HBM, while
infrequently accessed experts can reside in larger, higher-latency
CXL-attached memory.

This project builds a trace-driven simulation framework — synthetic MoE
workload generator, profiler, placement policy, and analytical memory
simulator — to study that trade-off, and evaluates it across workload
skew, HBM capacity, bandwidth, expert migration, system scaling, and
multi-host CXL pooling. An interactive Streamlit dashboard exposes all
of these experiments for live exploration.

The central result: a small, **fixed** HBM tier (256 MB) sustains a
~92% HBM hit rate and ~85–88 ns/token even as the total expert
population scales from 8 to 128 experts (512 MB → 8 GB of parameters).
Static, frequency-based placement is an effective baseline; naive
dynamic migration is *not* automatically beneficial once transfer cost
is modeled explicitly. CXL pooling across hosts reduces redundant
memory capacity by up to 70.3% at 16 hosts.

Under the assumptions of this analytical model, the answer to the
project's core research question — **can expert-level routing
information be used to make useful HBM/CXL memory-placement decisions
for MoE inference?** — is yes.

------------------------------------------------------------------------

## 2. Problem Statement

Mixture-of-Experts (MoE) models increase model capacity by activating
only a subset of experts for each token. This creates an opportunity
for memory tiering: frequently accessed experts can be kept in
high-bandwidth local HBM, while less frequently accessed experts can
reside in a larger, slower CXL-attached memory tier.

This project develops a trace-driven simulation framework to study
that trade-off, covering the full set of target deliverables: an
HBM+CXL architecture model, MoE workload analysis,
latency/bandwidth/scalability evaluation, expert placement, CXL
expansion/pooling, an HBM-only versus HBM+CXL simulation framework,
and an interactive dashboard.

------------------------------------------------------------------------

## 3. Background

### 3.1 Mixture-of-Experts

An MoE layer contains multiple expert networks and a router that
selects a small number of experts for each token, so total parameter
memory can be much larger than the parameters actually touched per
token.

The key workload property investigated here is **expert-access skew**:
if a small subset of experts receives a large fraction of accesses, a
limited HBM tier may capture most of the hot-path traffic.

### 3.2 HBM and CXL

HBM is treated as the fast, capacity-constrained memory tier. CXL-attached
memory is treated as the larger, slower tier. The project uses an
abstract first-order model rather than claiming hardware measurements.

Baseline simulator parameters:

| Parameter | HBM | CXL |
|---|---:|---:|
| Base access latency | 30 ns | 200 ns |
| Nominal bandwidth | 1000 GB/s | 64 GB/s |
| Expert size (transfer studies) | 64 MB | 64 MB |

This tiering motivation is consistent with prior CXL memory-tiering
work (OSDI '24), which shows that hardware-managed tiering — treating
local memory as a cache for CXL memory — leaves some workloads
sensitive to local-memory miss rate and CXL access latency. This
project differs in its unit of placement: instead of general-purpose
memory pages or cache lines, it uses **MoE experts as the placement
unit**, exploiting the router's own workload information. That
framing motivates the project's central research question:

> Can expert-level routing information be used to make useful HBM/CXL
> memory-placement decisions for MoE inference?

------------------------------------------------------------------------

## 4. Project Architecture

The software is organized as a trace-driven pipeline:

```text
MoE / Synthetic Workload
          |
          v
    Activation Trace
          |
          v
       Profiler
          |
          v
   Expert Frequency
          |
          v
  Placement Policy
          |
      +---+---+
      |       |
     HBM     CXL
      |       |
      +---+---+
          |
          v
   Memory Simulator
          |
          v
      Results
```

Source layout:

```text
src/
├── tiny_moe.py
├── workload_generator.py
├── profiler.py
├── placement.py
└── memory_simulator.py

experiments/
├── bandwidth.py
└── pooling.py

app.py              # Streamlit dashboard
```

------------------------------------------------------------------------

## 5. Workload Generation and Profiling

### 5.1 Base Synthetic MoE

The initial prototype implements 8 experts, top-2 routing, a
64-dimensional token representation, activation logging, and
deterministic experiments through fixed random seeds. For 10,000
tokens at top-2 routing this produces 10,000 × 2 = 20,000 expert
activations.

### 5.2 Controlled Distributions

The workload generator supports four controlled expert-access
patterns:

1. **Balanced** — experts receive approximately uniform traffic.
2. **Moderate** — activation probability decreases gradually across experts.
3. **Skewed** — a small number of experts receive most activations.
4. **Temporal** — execution is divided into phases with different hot-expert sets, to evaluate changing popularity over time.

This lets the memory-tiering experiments vary workload locality
independently of the memory-system parameters.

### 5.3 Profiler

The profiler consumes the activation trace and computes, per expert:
activation count, normalized access frequency, rank, and cumulative
coverage. For total activations \(N\) and expert \(i\) with \(A_i\)
activations:

$$f_i = \frac{A_i}{N}$$

Experts ordered by decreasing frequency give cumulative top-\(K\)
coverage:

$$C(K) = \sum_{i=1}^{K} f_i$$

The placement policy sorts experts by measured frequency and assigns
the hottest experts to HBM until the configured HBM capacity is
exhausted.

------------------------------------------------------------------------

## 6. Memory Simulation Model

### 6.1 Resident-Access Model

Charging every activation the full transfer cost \(L_{tier} +
S_{expert}/B_{tier}\) implicitly assumes the complete expert parameter
block is re-transferred on every activation — this produced
unrealistically large latencies and was not adopted as the default. A
**resident** expert access instead pays only the tier's base access
latency:

$$T_{resident} = L_{tier}, \quad L_{HBM} = 30\text{ ns}, \quad L_{CXL} = 200\text{ ns}$$

The full-transfer calculation is retained separately for explicit
migration events (§8).

### 6.2 Migration Model

An expert initially resident in CXL can be migrated into HBM. The
migration itself costs a full CXL transfer:

$$T_{migration} = L_{CXL} + \frac{S}{B_{CXL}}$$

After migration, subsequent accesses use the HBM resident-access cost
\(T_{HBM} = L_{HBM}\). This distinguishes three access types: a cold
expert (plain CXL access), a hot expert becoming resident (migration
cost + subsequent HBM accesses), and an already-hot expert (plain HBM
access).

### 6.3 Scope of the Model

This is a **first-order analytical model**. It does not currently
model request queues, bandwidth contention, simultaneous expert
accesses, CXL link/switch congestion, multi-host traffic contention,
GPU compute/memory overlap, or end-to-end Transformer inference time.
Absolute latency values should be read as a comparison of
architectural policies, not measured hardware performance — this
caveat applies to every result in §7.

------------------------------------------------------------------------

## 7. Experimental Evaluation

Unless otherwise noted, experiments use: top-2 routing, 64 MB experts,
HBM latency 30 ns, CXL latency 200 ns, HBM bandwidth 1000 GB/s, CXL
bandwidth 64 GB/s, 5,000–10,000 tokens, and 8–128 experts. HBM
placement is frequency-based (§5.3) unless migration is explicitly
evaluated.

### 7.1 Workload Skew

A first experiment (10,000 tokens, 8 experts, seed 42) produced a
strongly non-uniform access distribution:

| Rank | Expert | Activations | Frequency |
|---:|---|---:|---:|
| 1 | E0 | 7,859 | 39.3% |
| 2 | E3 | 7,764 | 38.8% |
| 3 | E5 | 3,827 | 19.1% |
| 4 | E2 | 238 | 1.2% |
| 5 | E7 | 187 | 0.9% |
| 6 | E1 | 54 | 0.3% |
| 7 | E6 | 46 | 0.2% |
| 8 | E4 | 25 | 0.1% |

The top three experts account for ≈97.2% of activations. This is
described as **synthetic expert-load imbalance** rather than router
collapse, since the router is untrained and no load-balancing failure
has been demonstrated.

**Multi-seed robustness.** Three seeds were evaluated to check whether
this skew was an artifact of one initialization:

| Seed | Top-1 Coverage | Top-2 Coverage | Top-3 Coverage |
|---:|---:|---:|---:|
| 42 | 39.3% | 78.1% | 97.2% |
| 123 | 29.1% | 56.0% | 82.8% |
| 999 | 49.8% | 91.4% | 99.3% |

All three seeds show substantial non-uniformity (top-3 coverage
82.8%–99.3%), motivating the controlled balanced/moderate/skewed/temporal
distributions used in the rest of the evaluation.

### 7.2 HBM Capacity Sweep Across Distributions

Sweeping HBM capacity from 0 to 8 experts against the three static
workload distributions:

![Latency vs HBM capacity across workload distributions](plots/latency_vs_hbm_distribution.png)

- Balanced workloads benefit gradually from added HBM capacity.
- Moderately skewed workloads see a stronger benefit from the first few HBM slots.
- Highly skewed workloads see a large benefit from a small HBM tier, then diminishing returns.

This supports the working hypothesis that **greater expert-access
concentration implies greater benefit from a limited HBM capacity**.

### 7.3 Baseline Architecture Comparison

Three baseline architectures were compared directly: Pure HBM (all
experts resident in HBM), Pure CXL (all experts resident in CXL), and
Static HBM+CXL (hottest experts in HBM, remainder in CXL). Under the
modeled system, Pure HBM latency is ≈60 ns/token (top-k=2), Pure CXL
is ≈400 ns/token, and static tiering falls between the two depending
on the fraction of accesses served from HBM — approaching HBM
performance without requiring the full expert set to fit in HBM.

### 7.4 Migration and Temporal-Locality Sensitivity

A migration-aware policy was evaluated against the skewed and temporal
workloads, varying the migration threshold (accesses required before
promoting an expert from CXL to HBM):

**Skewed workload, 64 MB experts, 64 GB/s CXL:**

| Threshold | Latency/token (ns) | HBM Hit (%) | Migrations | Migration MB |
|---:|---:|---:|---:|---:|
| 1 | 1,122,555.4 | 71.94 | 2,806 | 179,584 |
| 10 | 1,087,754.0 | 72.36 | 2,719 | 174,016 |
| 25 | 1,028,951.5 | 73.08 | 2,572 | 164,608 |
| 50 | 945,348.3 | 74.03 | 2,363 | 151,232 |
| 100 | 798,942.5 | 75.74 | 1,997 | 127,808 |
| 250 | 508,531.5 | 78.97 | 1,271 | 81,344 |
| 500 | 222,520.7 | 82.14 | 556 | 35,584 |

**Temporal workload:**

| Threshold | Latency/token (ns) | HBM Hit (%) | Migrations | Evictions |
|---:|---:|---:|---:|---:|
| 1 | 2,089,037.6 | 47.77 | 5,223 | 5,221 |
| 10 | 2,056,637.3 | 47.86 | 5,142 | 5,140 |
| 25 | 2,001,036.6 | 48.05 | 5,003 | 5,001 |
| 50 | 1,896,234.5 | 48.67 | 4,741 | 4,739 |
| 100 | 1,690,230.6 | 49.82 | 4,226 | 4,224 |
| 250 | 1,134,624.2 | 51.71 | 2,837 | 2,835 |
| 500 | 593,446.2 | 45.24 | 1,484 | 1,482 |
| 1000 | 82,734.3 | 19.33 | 207 | 205 |

Higher thresholds reduce migration/transfer traffic and raise the hit
rate, but under the current transfer-cost model, **naive dynamic
migration is not competitive with static frequency-based placement** —
a single 64 MB CXL transfer is expensive relative to the modeled
access latencies. This does not mean migration is universally
ineffective; it means migration policies must weigh transfer cost,
reuse distance, and temporal locality before moving large experts.

### 7.5 Bandwidth and Expert-Size Sensitivity

For static placement, expert size barely affects latency, since
resident accesses pay only base latency. For migration, expert size
has a direct, linear effect on transfer time (CXL bandwidth fixed at
64 GB/s):

| Expert Size | Pure CXL | Static 3-HBM | Dynamic Migration |
|---:|---:|---:|---:|
| 32 MB | 400.0 ns | 112.4 ns | 561,355.4 ns |
| 64 MB | 400.0 ns | 112.4 ns | 1,122,555.4 ns |
| 128 MB | 400.0 ns | 112.4 ns | 2,244,955.4 ns |
| 256 MB | 400.0 ns | 112.4 ns | 4,489,755.4 ns |

CXL bandwidth has the inverse relationship with migration cost:

| CXL Bandwidth | Static 3-HBM | Dynamic Migration |
|---:|---:|---:|
| 16 GB/s | 112.4 ns | 4,489,755.4 ns |
| 32 GB/s | 112.4 ns | 2,244,955.4 ns |
| 64 GB/s | 112.4 ns | 1,122,555.4 ns |
| 128 GB/s | 112.4 ns | 561,355.4 ns |
| 256 GB/s | 112.4 ns | 280,755.4 ns |

CXL bandwidth matters far more for explicit expert movement than for
simply accessing already-resident experts.

### 7.6 System Scaling — Proportional HBM Capacity

Increasing the number of experts while holding HBM at 25% of the
expert count (64 MB experts):

| Experts | Policy | Latency/token (ns) | HBM Hit (%) | HBM (MB) | CXL (MB) |
|---:|---|---:|---:|---:|---:|
| 8 | Pure CXL | 400.0 | 0.00 | 0 | 512 |
| 8 | Static HBM+CXL | 164.2 | 69.36 | 128 | 384 |
| 16 | Static HBM+CXL | 86.6 | 92.19 | 256 | 768 |
| 32 | Static HBM+CXL | 62.0 | 99.41 | 512 | 1,536 |
| 64 | Static HBM+CXL | 60.0 | 100.00 | 1,024 | 3,072 |
| 128 | Static HBM+CXL | 60.0 | 100.00 | 2,048 | 6,144 |

A fixed HBM *fraction* captures most accesses for sufficiently skewed
workloads, and continues to scale in absolute size as the expert count
grows.

### 7.7 System Scaling — Fixed HBM Capacity

A stronger test fixes HBM at exactly 4 experts (256 MB) while the
total expert count grows from 8 to 128:

| Experts | Policy | Latency/token (ns) | HBM Hit (%) | HBM (MB) | CXL (MB) |
|---:|---|---:|---:|---:|---:|
| 8 | Pure CXL | 400.0 | 0.00 | 0 | 512 |
| 8 | Tiered (4 HBM) | 84.9 | 92.69 | 256 | 256 |
| 8 | Pure HBM | 60.0 | 100.00 | 512 | 0 |
| 16 | Tiered (4 HBM) | 86.6 | 92.19 | 256 | 768 |
| 32 | Tiered (4 HBM) | 87.9 | 91.80 | 256 | 1,792 |
| 64 | Tiered (4 HBM) | 87.8 | 91.83 | 256 | 3,840 |
| 128 | Tiered (4 HBM) | 87.8 | 91.81 | 256 | 7,936 |

This is one of the central results of the study: total expert memory
grows from 512 MB to 8 GB while HBM stays fixed at 256 MB, yet the
static frequency-based policy sustains ≈92% HBM hit rate and
≈85–88 ns/token throughout — versus 8 GB of HBM required for a
pure-HBM configuration at 128 experts.

### 7.8 CXL Memory Pooling

A multi-host pooling model was evaluated with 64 experts, 64 MB per
expert, and 16 hot experts kept locally per host (25% local HBM); cold
experts are stored once in a shared CXL pool rather than replicated
per host:

| Hosts | Traditional (MB) | CXL Pooled (MB) | Savings (MB) | Savings (%) |
|---:|---:|---:|---:|---:|
| 1 | 4,096 | 4,096 | 0 | 0.0 |
| 2 | 8,192 | 5,120 | 3,072 | 37.5 |
| 4 | 16,384 | 7,168 | 9,216 | 56.2 |
| 8 | 32,768 | 11,264 | 21,504 | 65.6 |
| 16 | 65,536 | 19,456 | 46,080 | 70.3 |

Capacity savings grow with cluster size because the cold expert set is
shared rather than replicated on every host — 46,080 MB (70.3%) saved
at 16 hosts. This is currently an analytical capacity model; it does
not yet account for cross-host CXL traffic contention (§6.3, §9).

------------------------------------------------------------------------

## 8. Interactive Dashboard

A Streamlit + Plotly dashboard (`app.py`) exposes the full pipeline
for live exploration, with sidebar controls for workload (expert
count, top-k, token count, distribution, seed) and memory-system
parameters (HBM/CXL latency, bandwidth, expert size). It is organized
into six tabs:

- **Overview** — architecture summary and a live Pure HBM / Static / Pure CXL comparison for the current configuration.
- **Workload** — activation frequency and cumulative coverage for the current trace.
- **Tiering** — interactive HBM-capacity slider showing which experts land in HBM vs. CXL.
- **Scaling** — the fixed-HBM scaling experiment (§7.7) reproduced live.
- **Pooling** — the multi-host CXL pooling experiment (§7.8).
- **Bandwidth / Migration** — expert-size and CXL-bandwidth sensitivity, and migration-threshold sweeps (§7.4, §7.5), reproduced live with adjustable parameters.

This satisfies the project's interactive-demo requirement and doubles
as the basis for the demo video.

------------------------------------------------------------------------

## 9. Key Findings

1. **MoE routing locality enables expert-level memory tiering.** A small subset of experts accounts for most activations under skewed workloads.
2. **Static frequency-based placement is an effective baseline.** Hot experts in HBM, cold experts in CXL, with no learned or adaptive policy required.
3. **CXL provides capacity, not HBM-equivalent latency.** Tiering retains most of HBM's performance while expanding usable capacity.
4. **Migration has a real transfer-cost penalty.** Large expert transfers over a bandwidth-limited CXL link can dominate the latency benefit of promoting an expert to HBM.
5. **A fixed HBM budget supports large model growth under skewed routing.** 256 MB of HBM sustains ~92% hit rate as total expert memory grows from 512 MB to 8 GB.
6. **CXL pooling gets more valuable as hosts scale.** Sharing cold experts instead of replicating them yields 70.3% modeled memory savings at 16 hosts.

------------------------------------------------------------------------

## 10. Limitations

The current implementation is an analytical simulation, not a
hardware-level CXL system. It does not currently model: request queues
or contention, CXL switch congestion, multiple simultaneous memory
requests, GPU compute/memory overlap, real CXL hardware timing or
protocol behavior, end-to-end Transformer inference, multi-host CXL
traffic contention, or hardware-level cache coherence. Traces are also
synthetic and the router is untrained. Absolute latency values should
be read as a comparison of architectural policies and trends, not
measured hardware performance.

------------------------------------------------------------------------

## 11. Status and Remaining Work

```text
[✓] Environment / background study (MoE, HBM/CXL)
[✓] Tiny MoE prototype + activation trace generation
[✓] Profiler, frequency-based placement, resident-access simulator
[✓] Multi-seed skew analysis + controlled workload distributions
[✓] HBM capacity sweep across distributions
[✓] HBM-only / CXL-only / static-tiering baseline comparison
[✓] Bandwidth & expert-size sensitivity study
[✓] Explicit migration model + threshold sensitivity
[✓] System scaling experiments (proportional and fixed HBM)
[✓] Multi-host CXL pooling (analytical capacity model)
[✓] Interactive Streamlit/Plotly dashboard
[ ] Real MoE routing trace (currently synthetic only)
[ ] Bandwidth/traffic contention modeling
[ ] Final architectural recommendations write-up
[ ] Demo video
```

------------------------------------------------------------------------

## 12. Conclusion

A small HBM tier can retain most of a skewed MoE workload's accesses
while CXL supplies the remaining capacity: in the fixed-capacity
scaling experiment, 256 MB of HBM sustained ≈92% hit rate and
≈85–88 ns/token while the expert set scaled from 8 to 128 experts.
Dynamic migration is not automatically beneficial — when experts are
large and CXL bandwidth is limited, migration traffic can outweigh the
benefit of promoting an expert to HBM, which argues for placement
strategies that lean on routing frequency and temporal locality rather
than naive reactive migration. For multi-host systems, CXL pooling
gives an additional capacity benefit by sharing cold experts instead
of replicating them, reaching 70.3% memory savings at 16 hosts.

Overall, under the assumptions of this analytical model, the answer to
the project's research question is **yes**: expert-level routing
information can drive useful HBM/CXL memory-placement decisions for
MoE inference, with static frequency-based placement as a simple and
effective baseline and CXL pooling as a strong capacity lever in
multi-host configurations.
