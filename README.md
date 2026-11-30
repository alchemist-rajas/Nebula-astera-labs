# CXL-Based Memory Optimization for MoE Models

A trace-driven simulation framework for exploring **expert-aware memory
tiering** in Mixture-of-Experts (MoE) inference systems using **High
Bandwidth Memory (HBM)** and **Compute Express Link (CXL)-attached
memory**.

The project studies whether MoE routing information can guide the
placement of frequently accessed experts in fast, capacity-limited HBM
while keeping less frequently accessed experts in larger, higher-latency
CXL memory.

## Overview

Mixture-of-Experts models activate only a small subset of their experts
for each token. Consequently, the total parameter memory can be
substantially larger than the memory actively accessed during inference.

This project uses that access locality to investigate a two-tier memory
architecture:

-   **HBM:** Fast, local, capacity-constrained memory for frequently
    accessed (hot) experts.
-   **CXL memory:** Larger, higher-latency memory for less frequently
    accessed (cold) experts.

The framework generates synthetic expert-activation traces, profiles
expert access frequencies, assigns experts to memory tiers, and
estimates memory-access latency using an analytical simulator. A
Streamlit dashboard provides an interactive interface for exploring the
experiments.

> **Important:** This is an analytical, trace-driven simulation. Its
> latency values are model estimates, not measurements from a physical
> CXL system.

## Research Question

Can expert-level routing information be used to make useful HBM/CXL
memory-placement decisions for MoE inference?

The project evaluates this question through workload-skew analysis,
HBM-capacity sweeps, memory-tier comparisons, migration-cost
sensitivity, system scaling, and multi-host CXL pooling.

## Architecture and Workflow

The simulation follows this pipeline:

``` text
Synthetic MoE / Workload Generator
                |
                v
         Activation Trace
                |
                v
             Profiler
                |
                v
        Expert Access Frequency
                |
                v
          Placement Policy
                |
          +-----+-----+
          |           |
         HBM         CXL
          |           |
          +-----+-----+
                |
                v
        Memory Simulator
                |
                v
        Latency / Hit-Rate Results
                |
                v
       Streamlit Dashboard
```

### Main Components

1.  **MoE workload generation:** Generates token-to-expert activation
    traces using configurable routing distributions.
2.  **Profiler:** Computes activation counts, normalized access
    frequencies, expert rankings, and cumulative coverage.
3.  **Placement policy:** Sorts experts by access frequency and places
    the hottest experts in HBM until the configured capacity is
    exhausted.
4.  **Memory simulator:** Estimates access and migration costs for HBM
    and CXL.
5.  **Experiments:** Evaluates workload skew, capacity, migration,
    bandwidth, scaling, and memory pooling.
6.  **Dashboard:** Exposes the pipeline and experiment parameters
    through an interactive Streamlit application.

## Workload Models

The workload generator supports four expert-access distributions:

  -----------------------------------------------------------------------
  Distribution                        Description
  ----------------------------------- -----------------------------------
  Balanced                            Experts receive approximately
                                      uniform traffic.

  Moderate                            Activation probability decreases
                                      gradually across experts.

  Skewed                              A small number of experts receive
                                      most activations.

  Temporal                            Different expert sets become
                                      popular during different execution
                                      phases.
  -----------------------------------------------------------------------

The initial synthetic MoE prototype uses:

-   8 experts
-   Top-2 routing
-   64-dimensional token representations
-   Activation logging
-   Fixed random seeds for reproducible experiments

For example, 10,000 tokens with top-2 routing produce 20,000 expert
activations.

## Memory Model

The baseline analytical simulator uses the following parameters:

  Parameter                                 HBM       CXL
  --------------------------------- ----------- ---------
  Base access latency                     30 ns    200 ns
  Nominal bandwidth                   1000 GB/s   64 GB/s
  Expert size in transfer studies         64 MB     64 MB

### Resident Access

An expert already resident in a memory tier incurs that tier's base
access latency:

\[ T\_{`\text{resident}`{=tex}} = L\_{`\text{tier}`{=tex}} \]

Thus, the model uses 30 ns for an HBM-resident access and 200 ns for a
CXL-resident access.

### Expert Migration

When an expert is promoted from CXL to HBM, the model charges a full CXL
transfer:

\[ T\_{`\text{migration}`{=tex}} = L\_{`\text{CXL}`{=tex}} +
`\frac{S_{\text{expert}}}{B_{\text{CXL}}}`{=tex} \]

After migration, subsequent resident accesses use the HBM access
latency. This distinction is important: the simulator does not charge
the full expert-transfer cost on every ordinary activation.

## Placement Policy

The baseline policy is **static frequency-based placement**:

1.  Generate an activation trace.
2.  Count activations for every expert.
3.  Calculate normalized access frequencies.
4.  Rank experts from most frequently accessed to least frequently
    accessed.
5.  Place the hottest experts in HBM until its capacity is exhausted.
6.  Place the remaining experts in CXL.

This policy uses observed workload frequency and does not require a
learned or adaptive placement model.

The experiments also evaluate migration-aware placement by varying the
access threshold required to promote an expert from CXL to HBM.

## Experiments and Results

### 1. Workload Skew

In one 10,000-token, 8-expert experiment (seed 42), the three most
frequently accessed experts accounted for approximately **97.2% of all
activations**.

Across three tested seeds, top-3 cumulative coverage ranged from **82.8%
to 99.3%**. This motivated the use of controlled balanced, moderate,
skewed, and temporal distributions.

### 2. HBM Capacity Sweep

The experiments show that the benefit of additional HBM depends on
workload locality:

-   Balanced workloads benefit gradually as HBM capacity increases.
-   Moderately skewed workloads benefit more strongly from the first few
    HBM slots.
-   Highly skewed workloads obtain substantial benefit from a small HBM
    tier, followed by diminishing returns.

### 3. Architecture Comparison

The report compares three configurations:

-   **Pure HBM:** All experts reside in HBM.
-   **Pure CXL:** All experts reside in CXL.
-   **Static HBM+CXL:** The hottest experts reside in HBM and the
    remaining experts reside in CXL.

For top-2 routing under the modeled parameters, the reported approximate
latencies are:

  Architecture               Modeled latency
  ---------------- -------------------------
  Pure HBM                       60 ns/token
  Pure CXL                      400 ns/token
  Static HBM+CXL     Depends on HBM hit rate

Static tiering provides a middle ground: it approaches HBM performance
without requiring the entire expert set to fit in HBM.

### 4. Migration and Temporal Locality

Migration experiments vary the number of accesses required before
promoting an expert from CXL to HBM.

The results show that naive dynamic migration is not automatically
beneficial. Transferring a large expert over a bandwidth-limited CXL
link can cost more than the latency saved by subsequent HBM accesses.

Migration policies therefore need to account for transfer cost, reuse
distance, and temporal locality.

### 5. Bandwidth and Expert-Size Sensitivity

For resident accesses under this model, changing expert size has little
effect on latency. For migration, transfer time increases linearly with
expert size and decreases as CXL bandwidth increases.

This makes CXL bandwidth particularly important for explicit expert
movement.

### 6. Fixed-HBM System Scaling

One of the central results fixes HBM capacity at **256 MB (four 64 MB
experts)** while increasing the total number of experts from 8 to 128.

  ---------------------------------------------------------------------------
         Experts   Total expert   HBM capacity   HBM hit rate   Latency/token
                         memory                               
  -------------- -------------- -------------- -------------- ---------------
               8         512 MB         256 MB         92.69%         84.9 ns

              16           1 GB         256 MB         92.19%         86.6 ns

              32           2 GB         256 MB         91.80%         87.9 ns

              64           4 GB         256 MB         91.83%         87.8 ns

             128           8 GB         256 MB         91.81%         87.8 ns
  ---------------------------------------------------------------------------

Under the modeled skewed workload, the static frequency-based policy
sustains approximately **92% HBM hit rate** and **85--88 ns/token**,
even as total expert memory grows from 512 MB to 8 GB.

### 7. Multi-Host CXL Pooling

The pooling experiment considers 64 experts of 64 MB each, with 16 hot
experts kept locally per host. Cold experts are stored once in a shared
CXL pool instead of being replicated at every host.

  --------------------------------------------------------------------------
           Hosts    Traditional         Pooled Capacity saved        Savings
                       capacity       capacity                
  -------------- -------------- -------------- -------------- --------------
               1       4,096 MB       4,096 MB           0 MB           0.0%

               2       8,192 MB       5,120 MB       3,072 MB          37.5%

               4      16,384 MB       7,168 MB       9,216 MB          56.2%

               8      32,768 MB      11,264 MB      21,504 MB          65.6%

              16      65,536 MB      19,456 MB      46,080 MB          70.3%
  --------------------------------------------------------------------------

The analytical pooling model reports up to **70.3% memory-capacity
savings at 16 hosts** by sharing cold experts rather than replicating
them.

## Interactive Dashboard

The Streamlit + Plotly dashboard provides six tabs:

  -----------------------------------------------------------------------
  Tab                                 Functionality
  ----------------------------------- -----------------------------------
  Overview                            Architecture summary and Pure HBM /
                                      Static HBM+CXL / Pure CXL
                                      comparison

  Workload                            Expert activation frequency and
                                      cumulative coverage

  Tiering                             HBM-capacity slider and expert
                                      placement visualization

  Scaling                             Fixed-HBM system-scaling experiment

  Pooling                             Multi-host CXL pooling experiment

  Bandwidth / Migration               Expert-size, CXL-bandwidth, and
                                      migration-threshold sensitivity
  -----------------------------------------------------------------------

The dashboard exposes workload parameters such as expert count, top-k,
token count, distribution, and seed, along with memory parameters such
as HBM/CXL latency, bandwidth, and expert size.

## Repository Structure

The report describes the following source and experiment layout:

``` text
.
├── src/
│   ├── tiny_moe.py
│   ├── workload_generator.py
│   ├── profiler.py
│   ├── placement.py
│   └── memory_simulator.py
│
├── experiments/
│   ├── bandwidth.py
│   └── pooling.py
│
└── app.py
```

The exact layout in your GitHub repository may contain additional files
(for example, configuration files, scripts, or a dashboard directory).
Update this tree to match the actual repository before publishing.

## Setup and Running

The report identifies the dashboard as a Streamlit application but does
not specify a complete dependency list or exact launch command. The
following is a typical setup for a Python project using Streamlit:

### 1. Clone the repository

``` bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

### 2. Create and activate a virtual environment

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

If the repository contains a `requirements.txt`:

``` bash
pip install -r requirements.txt
```

Otherwise, install the dependencies required by the actual source files.
The dashboard described in the report uses Streamlit and Plotly; the
workload and simulation components may require additional packages.

### 4. Launch the dashboard

Run the command from the directory containing the Streamlit entry-point
file:

``` bash
streamlit run app.py
```

If your repository keeps the dashboard in a subdirectory, use its actual
path instead (for example, `streamlit run demo/app.py`).

## Key Findings

1.  **MoE routing locality enables expert-level memory tiering.** A
    small subset of experts can account for most activations under
    skewed workloads.
2.  **Static frequency-based placement is an effective baseline.**
    Frequently accessed experts are placed in HBM, while less frequently
    accessed experts remain in CXL.
3.  **CXL adds capacity, not HBM-equivalent latency.** Tiering can
    retain much of HBM's modeled performance while expanding usable
    memory capacity.
4.  **Migration has a transfer-cost penalty.** Large expert transfers
    over a bandwidth-limited CXL link can outweigh the benefit of
    promotion.
5.  **A fixed HBM budget can support larger expert populations.** In the
    fixed-capacity experiment, 256 MB of HBM sustains approximately 92%
    hit rate as total expert memory grows to 8 GB.
6.  **CXL pooling becomes more valuable as host count increases.** The
    model reports 70.3% capacity savings at 16 hosts.

## Limitations

The current implementation is an analytical simulation, not a
hardware-level CXL system. It does not model:

-   Request queues or bandwidth contention.
-   Simultaneous memory requests.
-   CXL switch congestion.
-   GPU compute/memory overlap.
-   End-to-end Transformer inference time.
-   Real CXL hardware timing or protocol behavior.
-   Multi-host CXL traffic contention.
-   Hardware-level cache coherence.

The activation traces are synthetic and the router is untrained.
Therefore, absolute latency values should be interpreted as comparisons
of architectural policies and modeled trends, not as measured hardware
performance.

## Future Work

Potential extensions consistent with the limitations of the current
model include:

-   Modeling request queues and concurrent memory traffic.
-   Adding CXL link and switch contention.
-   Incorporating traces from a trained MoE model.
-   Evaluating more realistic temporal-locality-aware migration
    policies.
-   Modeling GPU compute/memory overlap and end-to-end inference.
-   Validating the analytical model against hardware-level or
    cycle-level simulation.

## Conclusion

This project investigates expert-aware HBM/CXL memory tiering for MoE
inference through a trace-driven analytical simulation framework. Its
results indicate that static frequency-based placement can preserve a
high HBM hit rate with a small fixed HBM budget under skewed workloads,
while CXL pooling can reduce duplicated cold-expert capacity across
hosts.

The central conclusion is that MoE routing information can guide useful
memory-placement decisions under the assumptions of the model, with
static frequency-based placement serving as an effective baseline.

------------------------------------------------------------------------

## Project Information

**Project:** CXL-Based Memory Optimization for MoE Models\
**Author:** Rajas Katole\
**Institution:** IIT Bombay\
**Project context:** Nebula @ IIT Bombay Design Challenge
