import sys
from pathlib import Path

import streamlit as st
import pandas as pd

# Allow imports from project root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.workload_generator import WorkloadGenerator
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


st.set_page_config(
    page_title="MoE HBM + CXL Simulator",
    layout="wide",
)


# ============================================================
# Header
# ============================================================

st.title("CXL-Based Memory Optimization for MoE Models")

st.markdown(
    """
    **Trace-driven simulation of expert placement across HBM and CXL memory.**

    The simulator profiles expert access frequency, places hot experts
    in HBM, and evaluates the resulting memory-access performance.
    """
)


# ============================================================
# Configuration
# ============================================================

st.sidebar.header("Workload Configuration")

num_experts = st.sidebar.number_input(
    "Number of experts",
    min_value=2,
    max_value=64,
    value=8,
    step=1,
)

num_tokens = st.sidebar.number_input(
    "Number of tokens",
    min_value=100,
    max_value=100000,
    value=10000,
    step=100,
)

top_k = st.sidebar.number_input(
    "Top-K routing",
    min_value=1,
    max_value=min(8, num_experts),
    value=2,
    step=1,
)

distribution = st.sidebar.selectbox(
    "Workload distribution",
    [
        "balanced",
        "moderate",
        "skewed",
        "temporal",
    ],
)

hbm_capacity = st.sidebar.number_input(
    "HBM capacity (experts)",
    min_value=0,
    max_value=num_experts,
    value=min(2, num_experts),
    step=1,
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=999999,
    value=42,
    step=1,
)


st.sidebar.header("Memory System")

hbm_latency = st.sidebar.number_input(
    "HBM latency (ns)",
    min_value=1.0,
    value=30.0,
)

cxl_latency = st.sidebar.number_input(
    "CXL latency (ns)",
    min_value=1.0,
    value=200.0,
)

hbm_bandwidth = st.sidebar.number_input(
    "HBM bandwidth (GB/s)",
    min_value=1.0,
    value=1000.0,
)

cxl_bandwidth = st.sidebar.number_input(
    "CXL bandwidth (GB/s)",
    min_value=1.0,
    value=64.0,
)

expert_size = st.sidebar.number_input(
    "Expert size (MB)",
    min_value=1.0,
    value=64.0,
)


run = st.sidebar.button(
    "Run Simulation",
    type="primary",
    use_container_width=True,
)


# ============================================================
# Simulation
# ============================================================

if run:

    # --------------------------------------------------------
    # 1. Generate workload
    # --------------------------------------------------------

    generator = WorkloadGenerator(
        num_experts=num_experts,
        top_k=top_k,
        seed=seed,
    )

    trace = generator.generate_trace(
        num_tokens=num_tokens,
        distribution=distribution,
    )

    # --------------------------------------------------------
    # 2. Profile
    # --------------------------------------------------------

    profiler = ExpertProfiler(
        trace,
        num_experts,
    )

    profile = profiler.generate_profile()

    # --------------------------------------------------------
    # 3. Placement
    # --------------------------------------------------------

    placement_policy = PlacementPolicy(
        hbm_capacity_experts=hbm_capacity,
    )

    placement = placement_policy.generate_placement_map(
        profile
    )

    # --------------------------------------------------------
    # 4. Simulate static placement
    # --------------------------------------------------------

    simulator = MemorySimulator(
        hbm_latency_ns=hbm_latency,
        cxl_latency_ns=cxl_latency,
        hbm_bandwidth_gbps=hbm_bandwidth,
        cxl_bandwidth_gbps=cxl_bandwidth,
        expert_size_mb=expert_size,
    )

    result = simulator.simulate(
        activation_log=trace,
        placement_map=placement,
        migration=False,
        hbm_capacity=hbm_capacity,
    )

    # ========================================================
    # Results
    # ========================================================

    st.header("Simulation Results")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "HBM Hit Rate",
        f"{result['hbm_hit_rate']:.2f}%",
    )

    col2.metric(
        "CXL Accesses",
        f"{result['cxl_accesses']:,}",
    )

    col3.metric(
        "Avg Latency / Token",
        f"{result['effective_latency_per_token_ns']:.2f} ns",
    )

    col4.metric(
        "Total Latency",
        f"{result['total_latency_ns']:.0f} ns",
    )

    # ========================================================
    # Profile
    # ========================================================

    st.header("Expert Access Profile")

    profile_df = pd.DataFrame(profile["experts"])

    st.bar_chart(
        profile_df.set_index("expert_id")["activations"]
    )

    # ========================================================
    # Placement
    # ========================================================

    st.header("Expert Placement")

    hbm_experts = [
        exp_id
        for exp_id, tier in placement.items()
        if tier == "HBM"
    ]

    cxl_experts = [
        exp_id
        for exp_id, tier in placement.items()
        if tier == "CXL"
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("HBM")
        st.write(
            hbm_experts if hbm_experts else "None"
        )

    with col2:
        st.subheader("CXL")
        st.write(
            cxl_experts if cxl_experts else "None"
        )

    # ========================================================
    # Detailed table
    # ========================================================

    st.header("Placement + Frequency")

    display_df = profile_df.copy()

    display_df["tier"] = display_df["expert_id"].map(
        placement
    )

    display_df["frequency"] = (
        display_df["frequency"] * 100
    ).round(2)

    display_df = display_df[
        [
            "rank",
            "expert_id",
            "activations",
            "frequency",
            "tier",
        ]
    ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.info(
        "Configure the workload and memory system on the left, "
        "then click Run Simulation."
    )