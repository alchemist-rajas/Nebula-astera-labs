# CXL-Based Memory Optimization for MoE Models

## 1. Problem Statement

Mixture-of-Experts (MoE) models increase model capacity by activating
only a subset of experts for each token. This creates an opportunity for
memory tiering: frequently accessed experts can be kept in
high-bandwidth local HBM, while less frequently accessed experts can
reside in a larger, slower CXL-attached memory tier.

This project develops a trace-driven simulation framework to study that
trade-off. The initial implementation uses synthetic MoE routing traces
and a Python-level HBM/CXL analytical model. The planned final
evaluation will compare workload distributions, HBM capacity, latency,
bandwidth, and eventually real MoE traces and CXL pooling.

The project deliverables include an HBM+CXL architecture model, MoE
workload analysis, latency/bandwidth/scalability evaluation, expert
placement, CXL expansion/pooling, an HBM-only versus HBM+CXL simulation
framework, and an interactive demonstration/dashboard.
fileciteturn10file6

------------------------------------------------------------------------

## 2. Background

### 2.1 Mixture-of-Experts

An MoE layer contains multiple expert networks and a router that selects
a small number of experts for each token. This means the total parameter
memory can be much larger than the parameters actually involved in
processing any individual token.

The key workload property investigated here is **expert-access skew**:
if a small subset of experts receives a large fraction of accesses, a
limited HBM tier may capture most of the hot-path traffic.

### 2.2 HBM and CXL

HBM is treated as the fast, capacity-constrained memory tier.
CXL-attached memory is treated as the larger, slower tier.

The project uses an abstract first-order model rather than claiming
hardware measurements. The initial simulator parameters are:

  Parameter                                       HBM       CXL
  --------------------------------------- ----------- ---------
  Base access latency                           30 ns    200 ns
  Nominal bandwidth                         1000 GB/s   64 GB/s
  Expert size used for transfer studies         64 MB     64 MB

The CXL memory-tiering motivation is consistent with prior work showing
that higher-latency CXL memory creates a need to keep frequently
accessed data in faster local memory. The OSDI'24 material also
discusses hardware-managed tiering and the remaining performance
sensitivity of some workloads to local-memory misses.
fileciteturn10file8turn10file9

------------------------------------------------------------------------

## 3. Project Architecture

The software is organized as a trace-driven pipeline:

``` text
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

Current source components:

``` text
src/
├── tiny_moe.py
├── workload_generator.py
├── profiler.py
├── placement.py
└── memory_simulator.py
```

Experiment scripts are kept separately:

``` text
experiments/
├── bandwidth.py
└── pooling.py
```

Additional evaluation/driver scripts are currently in the project root
and will be consolidated later if necessary.

------------------------------------------------------------------------

## 4. Workload Generation

### 4.1 Initial Synthetic MoE

The initial prototype implements:

-   8 experts
-   top-2 routing
-   64-dimensional token representation
-   activation logging
-   deterministic experiments through fixed random seeds

For 10,000 tokens and top-2 routing:

\[ 10,000 `\times 2`{=tex} = 20,000 \]

expert activations are generated.

### 4.2 Controlled Distributions

The workload generator was subsequently extended to produce controlled
expert-access distributions:

1.  **Balanced**
2.  **Moderately skewed**
3.  **Highly skewed**

This allows the memory-tiering experiment to vary workload locality
independently of the memory-system parameters.

------------------------------------------------------------------------

# 5. Workload Profiling

The profiler consumes the activation trace and calculates:

-   activation count per expert
-   access frequency
-   expert ranking
-   cumulative frequency/coverage
-   routing-pattern statistics

The placement policy then sorts experts by measured frequency and places
the hottest experts in HBM until the configured HBM capacity is
exhausted.

For (N) total activations and expert (i):

\[ f_i = `\frac{A_i}{N}`{=tex} \]

where (A_i) is the number of activations of expert (i).

The cumulative coverage of the top (K) experts is:

\[ C(K)=`\sum`{=tex}\_{i=1}\^{K} f_i \]

with experts ordered by decreasing frequency.

------------------------------------------------------------------------

# 6. Preliminary Results

## 6.1 Initial Random-Router Workload

A first experiment using 10,000 synthetic tokens and 8 experts produced
a strongly non-uniform access distribution.

For one representative seed:

    Rank Expert     Activations   Frequency
  ------ -------- ------------- -----------
       1 E0                7859       39.3%
       2 E3                7764       38.8%
       3 E5                3827       19.1%
       4 E2                 238        1.2%
       5 E7                 187        0.9%
       6 E1                  54        0.3%
       7 E6                  46        0.2%
       8 E4                  25        0.1%

The top three experts therefore account for approximately:

\[ 39.3 + 38.8 + 19.1 =`approx 97.2%` \]

of all expert activations.

This is described as **synthetic expert-load imbalance**, rather than
router collapse, because the current router is not trained and no
load-balancing failure has been demonstrated.

------------------------------------------------------------------------

## 6.2 Multi-Seed Robustness

To determine whether the observed skew was specific to one random
initialization, three seeds were evaluated.

    Seed   Top-1 Coverage   Top-2 Coverage   Top-3 Coverage
  ------ ---------------- ---------------- ----------------
      42            39.3%            78.1%            97.2%
     123            29.1%            56.0%            82.8%
     999            49.8%            91.4%            99.3%

All three seeds produced substantial non-uniformity, but the degree of
concentration varied considerably. Top-three coverage ranged from 82.8%
to 99.3%.

This motivated the introduction of controlled balanced, moderate, and
highly-skewed workloads for subsequent experiments.

------------------------------------------------------------------------

# 7. HBM Capacity Experiment

The first controlled experiment passes the three workload distributions
through the same:

``` text
Profiler → Frequency Placement → Memory Simulator
```

pipeline while sweeping the number of experts that can fit in HBM.

The resulting experiment is stored as structured CSV/JSON data rather
than relying only on terminal output.

### Figure 1

**Latency vs HBM Capacity Across Workload Distributions**

The figure compares balanced, moderate, and highly-skewed workloads as
HBM capacity increases from zero to all eight experts.
![latency vs hbm](/home/rajas/projects/nebula-astera/plots/latency_vs_hbm_distribution.png)



### Observation

The three workloads show a consistent qualitative relationship:

-   Balanced workloads benefit more gradually from additional HBM
    capacity.
-   Moderately skewed workloads obtain a stronger benefit from the first
    few HBM slots.
-   Highly skewed workloads obtain a large benefit from a small HBM
    tier, followed by diminishing returns.

This supports the working hypothesis:

\[ `\boxed{
\text{Greater expert-access concentration}
\Rightarrow
\text{greater benefit from limited HBM capacity}
}`{=tex} \]

The exact numerical latency values are treated as **model outputs**, not
measured hardware performance.

------------------------------------------------------------------------

# 8. Memory Simulation Model

## 8.1 Resident-Access Model

The initial simulator charged every expert activation with:

\[ L\_{`\text{tier}`{=tex}}+
`\frac{S_{\text{expert}}}{B_{\text{tier}}}`{=tex} \]

This implicitly assumed that the complete expert parameter block was
transferred on every activation.

That assumption produced extremely large latency values and was not
suitable as the default resident-access model.

The simulator was therefore changed so that a resident expert activation
pays only the tier's base access latency by default:

\[ T\_{`\text{resident}`{=tex}} = L\_{`\text{tier}`{=tex}} \]

Current default:

\[ L\_{HBM}=30 ns \]

\[ L\_{CXL}=200 ns \]

The full-transfer calculation remains available as a separate modelling
assumption for later bandwidth/migration experiments.

------------------------------------------------------------------------

# 9. Current Experimental Interpretation

The current model should be interpreted as a **first-order analytical
memory-access model**.

It does not yet model:

-   request queues
-   bandwidth contention
-   simultaneous expert accesses
-   cache/residency state
-   CXL link congestion
-   expert migration
-   multi-host traffic
-   GPU execution overlap
-   end-to-end model inference time

Therefore, the current latency curves establish the relationship between
expert locality and an abstract memory-access cost, rather than claiming
realistic end-to-end inference latency.

This distinction will be maintained in later experiments.

------------------------------------------------------------------------

# 10. Next Experimental Stage: Migration and Bandwidth

The next simulator extension will model an expert that is initially
resident in CXL but is migrated into HBM.

For an expert of size (S):

\[ T\_{`\text{migration}`{=tex}} = L\_{CXL} + `\frac{S}{B_{CXL}}`{=tex}
\]

After migration, subsequent accesses can use HBM:

\[ T\_{`\text{HBM access}`{=tex}}=L\_{HBM} \]

This creates a more realistic distinction between:

``` text
Cold expert:
CXL access

Hot expert becoming resident:
CXL → HBM migration + HBM accesses

Already-hot expert:
HBM access
```

The resulting experiment will compare static placement against
migration-aware placement.

------------------------------------------------------------------------

# 11. Planned Bandwidth Experiments

The bandwidth model will vary:

-   expert parameter size
-   HBM bandwidth
-   CXL bandwidth
-   number of expert migrations
-   fraction of accesses served by CXL

The objective is to determine when CXL bandwidth becomes a significant
performance bottleneck.

A later version may incorporate bandwidth contention rather than
assuming every request independently receives the full nominal link
bandwidth.

------------------------------------------------------------------------

# 12. Planned Real MoE Workload

The synthetic workload is being used to validate the simulation
framework before introducing a real model.

The next workload stage is to obtain routing traces from an open-source
MoE model, such as a small Mixtral- or Switch-Transformer-style
configuration, subject to available compute resources.

The desired trace format remains independent of the model:

``` text
token_id
expert_indices
routing_scores (optional)
timestamp / sequence position (optional)
```

This allows the same profiler and placement simulator to process both
synthetic and real workloads.

------------------------------------------------------------------------

# 13. Planned Baselines

The final evaluation will compare at least:

### HBM-only

All experts are resident in HBM.

### CXL-only

All experts are resident in CXL memory.

### Static frequency-based tiering

The hottest experts are placed in HBM and the remaining experts in CXL.

### Migration-aware tiering

An extension in which expert movement between tiers is explicitly
modelled.

The primary normalized metric will be slowdown relative to the HBM-only
baseline:

\[ Slowdown = `\frac{T_{\text{policy}}}`{=tex}
{T\_{`\text{HBM-only}`{=tex}}} \]

------------------------------------------------------------------------

# 14. CXL Expansion and Pooling

The project specification also calls for CXL memory expansion and
pooling. fileciteturn10file6

A simplified multi-host scenario will compare:

``` text
Traditional:
Each host stores all experts locally.

Pooled:
Each host stores hot experts locally,
while cold experts are stored once in shared CXL memory.
```

The study will vary:

-   number of hosts
-   number of experts
-   expert size
-   number of hot experts
-   local HBM capacity
-   shared CXL capacity

The current pooling calculations are treated as analytical capacity
scenarios. A more detailed multi-host simulator remains future work.

------------------------------------------------------------------------

# 15. Related Work

The OSDI'24 CXL memory-tiering work motivates the general hot/cold
memory-tiering problem. It describes hardware-managed tiering in which
local memory acts as a cache for CXL memory and shows that some
workloads remain sensitive to local-memory misses and memory latency.
fileciteturn10file4turn10file9

The project differs in its unit of placement: instead of general-purpose
memory pages/cache lines, the proposed system uses **MoE experts as the
placement unit**, exploiting the router's workload information.

This leads to the main research question:

> Can expert-level routing information be used to make useful HBM/CXL
> memory-placement decisions for MoE inference?

------------------------------------------------------------------------

# 16. Limitations

Current limitations:

1.  Initial traces are synthetic.
2.  The synthetic router is not trained.
3.  Current memory simulation is analytical rather than cycle-accurate.
4.  Bandwidth contention is not yet modelled.
5.  Expert residency and migration are not yet modelled.
6.  No physical CXL hardware measurements have been performed.
7.  The current placement policy uses only frequency.
8.  Temporal changes in expert popularity have not yet been evaluated.

These limitations define the next development stages rather than being
hidden assumptions.

------------------------------------------------------------------------

# 17. Roadmap

``` text
[✓] Environment setup
[✓] HBM/CXL background study
[✓] MoE background study
[✓] Tiny MoE prototype
[✓] Activation trace generation
[✓] Basic profiler
[✓] Frequency-based placement
[✓] Latency-only simulator
[✓] Multi-seed skew analysis
[✓] Controlled workload distributions
[✓] HBM capacity sweep
[✓] Structured CSV/JSON experiment output
[✓] First comparison figure
[ ] Explicit migration model
[ ] Bandwidth sensitivity study
[ ] Bandwidth contention
[ ] Real MoE routing trace
[ ] HBM-only baseline
[ ] CXL-only baseline
[ ] Full tiering comparison
[ ] Multi-host CXL pooling
[ ] Scaling experiments
[ ] Dashboard
[ ] Final recommendations
[ ] Final report
```

------------------------------------------------------------------------

# 18. Current Status

The project has progressed from a Tiny MoE prototype to a reproducible
first-order experimental framework.

The current validated pipeline is:

``` text
Controlled workload
       ↓
Activation trace
       ↓
Profiler
       ↓
Frequency-ranked experts
       ↓
HBM/CXL placement
       ↓
Resident-access latency model
       ↓
Structured experiment results
       ↓
Latency vs HBM-capacity analysis
```

The next major technical milestone is to introduce **explicit expert
migration and bandwidth cost**, after which the same experiments can be
repeated under a more realistic memory model.

------------------------------------------------------------------------

# Appendix A --- Experiment Log

## Experiment 001 --- Initial Synthetic Routing

-   Experts: 8
-   Top-k: 2
-   Tokens: 10,000
-   Total activations: 20,000
-   Seed: 42

Top-3 coverage:

\[ 97.2% \]

Status: Complete.

## Experiment 002 --- Multi-Seed Robustness

Seeds:

``` text
42, 123, 999
```

Top-3 coverage:

``` text
97.2%, 82.8%, 99.3%
```

Status: Complete.

## Experiment 003 --- Controlled Workload Capacity Sweep

Workloads:

``` text
balanced
moderate
skewed
```

HBM capacity:

``` text
0–8 experts
```

Output:

``` text
results/distribution_sweep.csv
results/distribution_sweep.json
```

Status: Complete.
