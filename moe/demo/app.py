import sys
from pathlib import Path

import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
# Allow imports from project root.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.workload_generator import WorkloadGenerator
from src.profiler import ExpertProfiler
from src.placement import PlacementPolicy
from src.memory_simulator import MemorySimulator


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="MoE HBM + CXL Simulator",
    page_icon="",
    layout="wide",
)

st.title("CXL-Based Memory Optimization for MoE Models")
st.caption(
    "Trace-driven simulation of expert placement across fast HBM and "
    "capacity-oriented CXL memory."
)


# ============================================================
# Shared helpers
# ============================================================

def generate_workload(num_experts, top_k, num_tokens, distribution, seed):
    generator = WorkloadGenerator(
        num_experts=num_experts,
        top_k=top_k,
        seed=seed,
    )
    return generator.generate_trace(
        num_tokens=num_tokens,
        distribution=distribution,
    )


def profile_workload(trace, num_experts):
    return ExpertProfiler(trace, num_experts).generate_profile()


def make_simulator(
    hbm_latency,
    cxl_latency,
    hbm_bandwidth,
    cxl_bandwidth,
    expert_size,
):
    return MemorySimulator(
        hbm_latency_ns=hbm_latency,
        cxl_latency_ns=cxl_latency,
        hbm_bandwidth_gbps=hbm_bandwidth,
        cxl_bandwidth_gbps=cxl_bandwidth,
        expert_size_mb=expert_size,
    )


def run_static(trace, profile, hbm_slots, *,
               hbm_latency=30.0,
               cxl_latency=200.0,
               hbm_bandwidth=1000.0,
               cxl_bandwidth=64.0,
               expert_size=64.0):
    placement = PlacementPolicy(
        hbm_capacity_experts=hbm_slots
    ).generate_placement_map(profile)

    sim = make_simulator(
        hbm_latency,
        cxl_latency,
        hbm_bandwidth,
        cxl_bandwidth,
        expert_size,
    )

    result = sim.simulate(
        activation_log=trace,
        placement_map=placement,
        migration=False,
        hbm_capacity=hbm_slots,
    )
    return result, placement


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:
    st.header("Workload Configuration")

    num_experts = st.number_input(
        "Number of experts",
        min_value=2,
        max_value=128,
        value=8,
        step=1,
    )

    num_tokens = st.number_input(
        "Number of tokens",
        min_value=100,
        max_value=100000,
        value=10000,
        step=100,
    )

    top_k = st.number_input(
        "Top-K routing",
        min_value=1,
        max_value=min(8, num_experts),
        value=min(2, num_experts),
        step=1,
    )

    distribution = st.selectbox(
        "Workload distribution",
        ["balanced", "moderate", "skewed", "temporal"],
        index=2,
    )

    hbm_capacity = st.number_input(
        "HBM capacity (experts)",
        min_value=0,
        max_value=num_experts,
        value=min(3, num_experts),
        step=1,
    )

    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=999999,
        value=42,
        step=1,
    )

    st.divider()
    st.header("Memory System")

    hbm_latency = st.number_input(
        "HBM latency (ns)",
        min_value=1.0,
        value=30.0,
    )

    cxl_latency = st.number_input(
        "CXL latency (ns)",
        min_value=1.0,
        value=200.0,
    )

    hbm_bandwidth = st.number_input(
        "HBM bandwidth (GB/s)",
        min_value=1.0,
        value=1000.0,
    )

    cxl_bandwidth = st.number_input(
        "CXL bandwidth (GB/s)",
        min_value=1.0,
        value=64.0,
    )

    expert_size = st.number_input(
        "Expert size (MB)",
        min_value=1.0,
        value=64.0,
    )

    run = st.button(
        "Run Simulation",
        type="primary",
        width="stretch",
    )


# ============================================================
# Session-state simulation
# ============================================================

if run:
    trace = generate_workload(
        num_experts,
        top_k,
        num_tokens,
        distribution,
        seed,
    )
    profile = profile_workload(trace, num_experts)
    result, placement = run_static(
        trace,
        profile,
        hbm_capacity,
        hbm_latency=hbm_latency,
        cxl_latency=cxl_latency,
        hbm_bandwidth=hbm_bandwidth,
        cxl_bandwidth=cxl_bandwidth,
        expert_size=expert_size,
    )

    st.session_state["trace"] = trace
    st.session_state["profile"] = profile
    st.session_state["result"] = result
    st.session_state["placement"] = placement
    st.session_state["config"] = {
        "num_experts": num_experts,
        "top_k": top_k,
        "num_tokens": num_tokens,
        "distribution": distribution,
        "hbm_capacity": hbm_capacity,
        "seed": seed,
        "hbm_latency": hbm_latency,
        "cxl_latency": cxl_latency,
        "hbm_bandwidth": hbm_bandwidth,
        "cxl_bandwidth": cxl_bandwidth,
        "expert_size": expert_size,
    }


# ============================================================
# Tabs
# ============================================================

tabs = st.tabs([
    "Overview",
    "Workload",
    "Tiering",
    "Scaling",
    "Pooling",
    "Bandwidth / Migration",
])


# ============================================================
# Overview
# ============================================================

with tabs[0]:
    st.subheader("Architecture Overview")

    st.markdown(
        """
        **Core idea:** MoE routing creates an expert-access distribution.
        Frequently accessed experts are placed in local HBM, while the
        remaining experts use larger CXL-attached memory.

        ```text
                     MoE Router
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
                    /          \
                   v            v
                 HBM          CXL
              Hot experts   Cold experts
                    %          /
                     %        /
                      v      v
                  Memory Simulator
                         |
                         v
                      Results
        ```
        """
    )

    if "result" not in st.session_state:
        st.info("Run the simulation from the sidebar to populate the dashboard.")
    else:
        result = st.session_state["result"]
        profile = st.session_state["profile"]
        placement = st.session_state["placement"]
        cfg = st.session_state["config"]

        hbm_mb = cfg["hbm_capacity"] * cfg["expert_size"]
        cxl_mb = (cfg["num_experts"] - cfg["hbm_capacity"]) * cfg["expert_size"]

        st.caption(
            f"{cfg['num_experts']} experts | top-k={cfg['top_k']} | "
            f"{cfg['distribution']} workload | {cfg['expert_size']:.0f} MB/expert"
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("HBM Hit Rate", f"{result['hbm_hit_rate']:.2f}%")
        c2.metric(
            "Latency / Token",
            f"{result['effective_latency_per_token_ns']:.2f} ns",
        )
        c3.metric("HBM Capacity", f"{hbm_mb:.0f} MB")
        c4.metric("CXL Capacity", f"{cxl_mb:.0f} MB")

        st.divider()

        st.subheader("Architecture Comparison")

        trace = st.session_state["trace"]

        policies = {
            "Pure HBM": cfg["num_experts"],
            "Static HBM+CXL": cfg["hbm_capacity"],
            "Pure CXL": 0,
        }

        comparison = []
        for name, slots in policies.items():
            r, _ = run_static(
                trace,
                profile,
                slots,
                hbm_latency=cfg["hbm_latency"],
                cxl_latency=cfg["cxl_latency"],
                hbm_bandwidth=cfg["hbm_bandwidth"],
                cxl_bandwidth=cfg["cxl_bandwidth"],
                expert_size=cfg["expert_size"],
            )
            comparison.append({
                "Architecture": name,
                "Latency (ns/token)": r["effective_latency_per_token_ns"],
                "HBM Hit (%)": r["hbm_hit_rate"],
                "HBM (MB)": slots * cfg["expert_size"],
                "CXL (MB)": (cfg["num_experts"] - slots) * cfg["expert_size"],
            })

        comparison_df = pd.DataFrame(comparison)

        st.dataframe(
            comparison_df.style.format({
                "Latency (ns/token)": "{:.1f}",
                "HBM Hit (%)": "{:.2f}",
                "HBM (MB)": "{:.0f}",
                "CXL (MB)": "{:.0f}",
            }),
            width="stretch",
            hide_index=True,
        )

        fig = px.bar(
            comparison_df,
            x="Architecture",
            y="Latency (ns/token)",
            title="Modeled Memory-Access Latency",
        )
        st.plotly_chart(fig, width="stretch")

        st.caption(
            "These are modeled memory-access costs, not measured end-to-end "
            "MoE inference latency."
        )


# ============================================================
# Workload
# ============================================================

with tabs[1]:
    st.subheader("MoE Workload Analysis")

    if "profile" not in st.session_state:
        st.info("Run the simulation first.")
    else:
        profile_df = pd.DataFrame(st.session_state["profile"]["experts"])

        c1, c2, c3 = st.columns(3)
        total_activations = int(profile_df["activations"].sum())
        c1.metric("Total Activations", f"{total_activations:,}")
        c2.metric("Experts", len(profile_df))
        c3.metric(
            "Top-3 Coverage",
            f"{profile_df.head(3)['frequency'].sum() * 100:.2f}%"
            if len(profile_df) >= 3
            else f"{profile_df['frequency'].sum() * 100:.2f}%",
        )

        freq_df = profile_df.sort_values(
            "activations", ascending=False
        ).copy()
        freq_df["Expert"] = "E" + freq_df["expert_id"].astype(str)

        fig = px.bar(
            freq_df,
            x="Expert",
            y="activations",
            title="Expert Activation Frequency",
            labels={"activations": "Activations"},
        )
        st.plotly_chart(fig, width="stretch")

        coverage_df = freq_df.copy()
        coverage_df["rank"] = range(1, len(coverage_df) + 1)
        coverage_df["cumulative_coverage"] = (
            coverage_df["frequency"].cumsum() * 100
        )

        fig = px.line(
            coverage_df,
            x="rank",
            y="cumulative_coverage",
            markers=True,
            title="Cumulative Activation Coverage",
            labels={
                "rank": "Expert Rank",
                "cumulative_coverage": "Coverage (%)",
            },
        )
        fig.update_yaxes(range=[0, 100])
        st.plotly_chart(fig, width="stretch")

        st.dataframe(
            freq_df[
                ["rank", "expert_id", "activations", "frequency"]
            ].style.format({
                "frequency": "{:.2%}",
            }),
            width="stretch",
            hide_index=True,
        )


# ============================================================
# Tiering
# ============================================================

with tabs[2]:
    st.subheader("Expert-Aware HBM/CXL Tiering")

    if "profile" not in st.session_state:
        st.info("Run the simulation first.")
    else:
        profile = st.session_state["profile"]
        profile_df = pd.DataFrame(profile["experts"])

        tier_slots = st.slider(
            "HBM capacity for placement",
            min_value=0,
            max_value=st.session_state["config"]["num_experts"],
            value=st.session_state["config"]["hbm_capacity"],
            step=1,
        )

        trace = st.session_state["trace"]
        cfg = st.session_state["config"]

        tier_result, tier_placement = run_static(
            trace,
            profile,
            tier_slots,
            hbm_latency=cfg["hbm_latency"],
            cxl_latency=cfg["cxl_latency"],
            hbm_bandwidth=cfg["hbm_bandwidth"],
            cxl_bandwidth=cfg["cxl_bandwidth"],
            expert_size=cfg["expert_size"],
        )

        hbm_experts = [
            e for e, tier in tier_placement.items() if tier == "HBM"
        ]
        cxl_experts = [
            e for e, tier in tier_placement.items() if tier == "CXL"
        ]

        c1, c2, c3 = st.columns(3)
        c1.metric("HBM Hit Rate", f"{tier_result['hbm_hit_rate']:.2f}%")
        c2.metric(
            "Latency / Token",
            f"{tier_result['effective_latency_per_token_ns']:.2f} ns",
        )
        c3.metric(
            "HBM Capacity",
            f"{tier_slots * cfg['expert_size']:.0f} MB",
        )

        left, right = st.columns(2)

        with left:
            st.markdown("### HBM — Hot Experts")
            if hbm_experts:
                st.write(", ".join(f"E{x}" for x in hbm_experts))
            else:
                st.write("None")

        with right:
            st.markdown("### CXL — Cold Experts")
            if cxl_experts:
                st.write(", ".join(f"E{x}" for x in cxl_experts))
            else:
                st.write("None")

        display_df = profile_df.copy()
        display_df["Tier"] = display_df["expert_id"].map(tier_placement)
        display_df["Frequency"] = display_df["frequency"] * 100

        display_df = display_df[
            ["rank", "expert_id", "activations", "Frequency", "Tier"]
        ].rename(columns={
            "rank": "Rank",
            "expert_id": "Expert",
            "activations": "Activations",
        })

        st.dataframe(
            display_df.style.format({
                "Frequency": "{:.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

        st.markdown(
            """
            **Placement policy:** experts are ranked by observed activation
            frequency and the hottest experts are assigned to HBM until the
            configured HBM capacity is exhausted.
            """
        )


# ============================================================
# Scaling
# ============================================================

@st.cache_data(show_spinner=False)
def scaling_experiment(expert_counts, num_tokens, expert_size):
    rows = []

    for n in expert_counts:
        trace = generate_workload(
            n, 2, num_tokens, "skewed", 42
        )
        profile = profile_workload(trace, n)
        hbm_slots = min(4, n)

        for policy, slots in [
            ("Pure CXL", 0),
            ("Tiered (4 HBM)", hbm_slots),
            ("Pure HBM", n),
        ]:
            result, _ = run_static(
                trace,
                profile,
                slots,
                expert_size=expert_size,
            )

            rows.append({
                "Experts": n,
                "Policy": policy,
                "Latency": result["effective_latency_per_token_ns"],
                "HBM Hit": result["hbm_hit_rate"],
                "HBM MB": slots * expert_size,
                "CXL MB": (n - slots) * expert_size,
            })

    return pd.DataFrame(rows)


with tabs[3]:
    st.subheader("System Scaling")

    st.markdown(
        """
        **Fixed-HBM experiment:** HBM is restricted to four experts while the
        total MoE expert count increases. This shows whether CXL can provide
        capacity scaling without proportionally increasing HBM.
        """
    )

    scaling_df = scaling_experiment(
        (8, 16, 32, 64, 128),
        5000,
        64.0,
    )

    tiered = scaling_df[
        scaling_df["Policy"] == "Tiered (4 HBM)"
    ]

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "HBM Capacity",
        f"{tiered['HBM MB'].iloc[-1]:.0f} MB fixed",
    )
    c2.metric(
        "128-Expert CXL",
        f"{tiered['CXL MB'].iloc[-1]:.0f} MB",
    )
    c3.metric(
        "128-Expert HBM Hit",
        f"{tiered['HBM Hit'].iloc[-1]:.2f}%",
    )

    fig = px.line(
        scaling_df,
        x="Experts",
        y="Latency",
        color="Policy",
        markers=True,
        log_y=False,
        title="Latency as the MoE Expert Set Grows",
        labels={"Latency": "Modeled latency (ns/token)"},
    )
    st.plotly_chart(fig, width="stretch")

    cap_df = tiered.melt(
        id_vars=["Experts"],
        value_vars=["HBM MB", "CXL MB"],
        var_name="Tier",
        value_name="Capacity (MB)",
    )

    fig = px.bar(
        cap_df,
        x="Experts",
        y="Capacity (MB)",
        color="Tier",
        barmode="stack",
        title="Memory Capacity Scaling — Fixed 4-Expert HBM Tier",
    )
    st.plotly_chart(fig, width="stretch")

    hit_fig = px.line(
        tiered,
        x="Experts",
        y="HBM Hit",
        markers=True,
        title="HBM Hit Rate with Fixed HBM Capacity",
        labels={"HBM Hit": "HBM hit rate (%)"},
    )
    st.plotly_chart(hit_fig, width="stretch")

    st.dataframe(
        scaling_df.style.format({
            "Latency": "{:.1f}",
            "HBM Hit": "{:.2f}",
            "HBM MB": "{:.0f}",
            "CXL MB": "{:.0f}",
        }),
        width="stretch",
        hide_index=True,
    )


# ============================================================
# Pooling
# ============================================================

@st.cache_data(show_spinner=False)
def pooling_experiment(
    hosts_list=(1, 2, 4, 8, 16),
    num_experts=64,
    expert_size=64.0,
    hot_fraction=0.25,
):
    hot_slots = int(num_experts * hot_fraction)
    rows = []

    for hosts in hosts_list:
        traditional = hosts * num_experts * expert_size
        local_hbm = hosts * hot_slots * expert_size
        shared_cxl = (num_experts - hot_slots) * expert_size
        pooled = local_hbm + shared_cxl
        savings = traditional - pooled

        rows.append({
            "Hosts": hosts,
            "Traditional MB": traditional,
            "CXL Pooled MB": pooled,
            "Savings MB": savings,
            "Savings %": savings / traditional * 100,
        })

    return pd.DataFrame(rows)


with tabs[4]:
    st.subheader("CXL Memory Pooling")

    st.markdown(
        """
        Each host keeps its hot experts in local HBM while cold experts are
        stored once in shared CXL memory. The model measures capacity savings
        from avoiding full expert-set replication across hosts.
        """
    )

    pool_df = pooling_experiment()

    last = pool_df.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Hosts", f"{int(last['Hosts'])}")
    c2.metric(
        "Pooled Memory",
        f"{last['CXL Pooled MB'] / 1024:.1f} GB",
    )
    c3.metric(
        "Capacity Saved",
        f"{last['Savings %']:.1f}%",
    )

    fig = px.line(
        pool_df,
        x="Hosts",
        y="Savings %",
        markers=True,
        title="CXL Pooling Capacity Savings",
        labels={"Savings %": "Memory capacity savings (%)"},
    )
    fig.update_yaxes(range=[0, 100])
    st.plotly_chart(fig, width="stretch")

    fig = px.bar(
        pool_df,
        x="Hosts",
        y=["Traditional MB", "CXL Pooled MB"],
        barmode="group",
        title="Traditional Replication vs CXL Pooling",
        labels={"value": "Memory capacity (MB)", "variable": "Architecture"},
    )
    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        pool_df.style.format({
            "Traditional MB": "{:.0f}",
            "CXL Pooled MB": "{:.0f}",
            "Savings MB": "{:.0f}",
            "Savings %": "{:.1f}%",
        }),
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Pooling numbers are analytical capacity scenarios; they do not model "
        "multi-host CXL traffic contention."
    )
# ============================================================
# BANDWIDTH / MIGRATION TAB
# ============================================================

with tabs[5]:
    st.header("Bandwidth & Migration Analysis")

    st.markdown(
        """
        This experiment evaluates when dynamic expert migration is useful
        and how strongly its performance depends on CXL bandwidth and expert size.

        **Key idea:** migrating an expert from CXL to HBM requires transferring
        the complete expert over the CXL link. Therefore, migration cost is
        highly sensitive to both expert size and available CXL bandwidth.
        """
    )

    st.divider()

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------

    st.subheader("Reference Configuration")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        bw_experts = st.metric("Experts", "8")

    with col2:
        bw_tokens = st.metric("Tokens", "5,000")

    with col3:
        bw_topk = st.metric("Top-k", "2")

    with col4:
        bw_hbm = st.metric("HBM Capacity", "3 experts")

    st.caption(
        "Results use the analytical memory model used throughout the project. "
        "Latency is modeled memory-access cost, not measured end-to-end inference latency."
    )

    st.divider()

    # --------------------------------------------------------
    # Experiment 1: Expert size sensitivity
    # --------------------------------------------------------

    st.subheader("1. Expert Size Sensitivity")

    st.markdown(
        """
        **CXL bandwidth = 64 GB/s**

        Larger experts require more data to be transferred whenever an expert
        migrates from CXL memory into HBM.
        """
    )

    expert_sizes = [32, 64, 128, 256]

    size_pure_cxl = []
    size_static = []
    size_dynamic = []

    for expert_size in expert_sizes:
        sim = MemorySimulator(
            hbm_latency_ns=30,
            cxl_latency_ns=200,
            hbm_bandwidth_gbps=1000,
            cxl_bandwidth_gbps=64,
            expert_size_mb=expert_size,
        )

        # Same skewed workload used by the completed bandwidth experiment
        generator = WorkloadGenerator(
            num_experts=8,
            top_k=2,
            seed=42,
        )

        trace = generator.generate_trace(
            num_tokens=5000,
            distribution="skewed",
        )

        profile = profile_workload(trace, 8)

        placement = PlacementPolicy(
         hbm_capacity_experts=3
        ).generate_placement_map(profile)

        # Pure CXL
        pure_cxl = sim.simulate(
            trace,
            placement_map={i: "CXL" for i in range(8)},
            migration=False,
        )

        # Static placement
        static = sim.simulate(
            trace,
            placement_map=placement,
            migration=False,
        )

        # Dynamic migration
        dynamic = sim.simulate(
            trace,
            placement_map=placement,
            migration=True,
            hbm_capacity=3,
            migration_threshold=1,
        )

        size_pure_cxl.append(pure_cxl["effective_latency_per_token_ns"])
        size_static.append(static["effective_latency_per_token_ns"])
        size_dynamic.append(dynamic["effective_latency_per_token_ns"])

    size_df = pd.DataFrame(
        {
            "Expert Size (MB)": expert_sizes,
            "Pure CXL (ns/token)": size_pure_cxl,
            "Static HBM+CXL (ns/token)": size_static,
            "Dynamic Migration (ns/token)": size_dynamic,
        }
    )

    st.dataframe(
        size_df.style.format(
            {
                "Pure CXL (ns/token)": "{:.1f}",
                "Static HBM+CXL (ns/token)": "{:.1f}",
                "Dynamic Migration (ns/token)": "{:.1f}",
            }
        ),
        width='stretch'

,
        hide_index=True,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=expert_sizes,
            y=size_pure_cxl,
            mode="lines+markers",
            name="Pure CXL",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=expert_sizes,
            y=size_static,
            mode="lines+markers",
            name="Static HBM+CXL",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=expert_sizes,
            y=size_dynamic,
            mode="lines+markers",
            name="Dynamic Migration",
        )
    )

    fig.update_layout(
        title="Latency vs Expert Size",
        xaxis_title="Expert Size (MB)",
        yaxis_title="Latency (ns/token)",
        hovermode="x unified",
    )

    st.plotly_chart(fig, width='stretch'

)

    st.info(
        "Observation: static placement is almost insensitive to expert size "
        "because resident accesses pay only the modeled tier latency. "
        "Dynamic migration scales strongly with expert size because transfer "
        "cost dominates."
    )

    st.divider()

    # --------------------------------------------------------
    # Experiment 2: CXL bandwidth sensitivity
    # --------------------------------------------------------

    st.subheader("2. CXL Bandwidth Sensitivity")

    st.markdown(
        """
        **Expert size = 64 MB**

        Increasing CXL bandwidth reduces the time required to move an expert
        between CXL memory and HBM.
        """
    )

    bandwidths = [16, 32, 64, 128, 256]

    bw_pure_cxl = []
    bw_static = []
    bw_dynamic = []

    generator = WorkloadGenerator(
        num_experts=8,
        top_k=2,
        seed=42,
    )

    trace = generator.generate_trace(
        num_tokens=5000,
        distribution="skewed",
    )

    profile = profile_workload(trace, 8)

    placement = PlacementPolicy(
        hbm_capacity_experts=3
    ).generate_placement_map(profile)

    for bandwidth in bandwidths:

        sim = MemorySimulator(
            hbm_latency_ns=30,
            cxl_latency_ns=200,
            hbm_bandwidth_gbps=1000,
            cxl_bandwidth_gbps=bandwidth,
            expert_size_mb=64,
        )

        # Pure CXL
        pure_cxl = sim.simulate(
            trace,
            placement_map={i: "CXL" for i in range(8)},
            migration=False,
        )

        # Static placement
        static = sim.simulate(
            trace,
            placement_map=placement,
            migration=False,
        )

        # Dynamic migration
        dynamic = sim.simulate(
            trace,
            placement_map=placement,
            migration=True,
            hbm_capacity=3,
            migration_threshold=1,
        )

        bw_pure_cxl.append(
            pure_cxl["effective_latency_per_token_ns"]
        )

        bw_static.append(
            static["effective_latency_per_token_ns"]
        )

        bw_dynamic.append(
            dynamic["effective_latency_per_token_ns"]
        )

    bandwidth_df = pd.DataFrame(
        {
            "CXL Bandwidth (GB/s)": bandwidths,
            "Pure CXL (ns/token)": bw_pure_cxl,
            "Static HBM+CXL (ns/token)": bw_static,
            "Dynamic Migration (ns/token)": bw_dynamic,
        }
    )

    st.dataframe(
        bandwidth_df.style.format(
            {
                "Pure CXL (ns/token)": "{:.1f}",
                "Static HBM+CXL (ns/token)": "{:.1f}",
                "Dynamic Migration (ns/token)": "{:.1f}",
            }
        ),
        width='stretch'

,
        hide_index=True,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=bandwidths,
            y=bw_pure_cxl,
            mode="lines+markers",
            name="Pure CXL",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=bandwidths,
            y=bw_static,
            mode="lines+markers",
            name="Static HBM+CXL",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=bandwidths,
            y=bw_dynamic,
            mode="lines+markers",
            name="Dynamic Migration",
        )
    )

    fig.update_layout(
        title="Latency vs CXL Bandwidth",
        xaxis_title="CXL Bandwidth (GB/s)",
        yaxis_title="Latency (ns/token)",
        hovermode="x unified",
    )

    st.plotly_chart(fig, width='stretch'

)

    st.info(
        "Observation: migration latency falls approximately inversely with "
        "CXL bandwidth, while static placement remains nearly unchanged in "
        "this first-order model."
    )

    st.divider()

    # --------------------------------------------------------
    # Experiment 3: Migration threshold
    # --------------------------------------------------------

    st.subheader("3. Migration Threshold Sensitivity")

    st.markdown(
        """
        A migration threshold controls how many accesses an expert must receive
        before migration is triggered.

        Higher thresholds reduce unnecessary migration traffic, at the cost of
        delaying promotion of frequently accessed experts.
        """
    )

    thresholds = [1, 2, 5, 10, 25, 50, 100, 250, 500]

    threshold_latency = []
    threshold_hit = []
    threshold_migrations = []

    generator = WorkloadGenerator(
        num_experts=8,
        top_k=2,
        seed=42,
    )

    trace = generator.generate_trace(
        num_tokens=5000,
        distribution="skewed",
    )

    profile = profile_workload(trace, 8)

    placement = PlacementPolicy(
        hbm_capacity_experts=3
    ).generate_placement_map(profile)

    for threshold in thresholds:

        sim = MemorySimulator(
            hbm_latency_ns=30,
            cxl_latency_ns=200,
            hbm_bandwidth_gbps=1000,
            cxl_bandwidth_gbps=64,
            expert_size_mb=64,
        )

        result = sim.simulate(
            trace,
            placement_map=placement,
            migration=True,
            hbm_capacity=3,
            migration_threshold=threshold,
        )

        threshold_latency.append(
            result["effective_latency_per_token_ns"]
        )

        threshold_hit.append(
            result["hbm_hit_rate"] * 100
        )

        threshold_migrations.append(
            result.get("migrations", 0)
        )

    threshold_df = pd.DataFrame(
        {
            "Threshold": thresholds,
            "Latency (ns/token)": threshold_latency,
            "HBM Hit Rate (%)": threshold_hit,
            "Migrations": threshold_migrations,
        }
    )

    st.dataframe(
        threshold_df.style.format(
            {
                "Latency (ns/token)": "{:.1f}",
                "HBM Hit Rate (%)": "{:.2f}",
                "Migrations": "{:.0f}",
            }
        ),
        width='stretch'

,
        hide_index=True,
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=thresholds,
            y=threshold_latency,
            mode="lines+markers",
            name="Latency",
        )
    )

    fig.update_layout(
        title="Migration Threshold vs Latency",
        xaxis_title="Migration Threshold",
        yaxis_title="Latency (ns/token)",
        xaxis_type="log",
    )

    st.plotly_chart(fig, width='stretch'

)

    col1, col2 = st.columns(2)

    with col1:
        fig_hit = go.Figure()

        fig_hit.add_trace(
            go.Scatter(
                x=thresholds,
                y=threshold_hit,
                mode="lines+markers",
                name="HBM Hit Rate",
            )
        )

        fig_hit.update_layout(
            title="Migration Threshold vs HBM Hit Rate",
            xaxis_title="Migration Threshold",
            yaxis_title="HBM Hit Rate (%)",
            xaxis_type="log",
        )

        st.plotly_chart(fig_hit, width='stretch'

)

    with col2:
        fig_mig = go.Figure()

        fig_mig.add_trace(
            go.Scatter(
                x=thresholds,
                y=threshold_migrations,
                mode="lines+markers",
                name="Migrations",
            )
        )

        fig_mig.update_layout(
            title="Migration Threshold vs Migration Count",
            xaxis_title="Migration Threshold",
            yaxis_title="Number of Migrations",
            xaxis_type="log",
        )

        st.plotly_chart(fig_mig, width='stretch'

)

    st.warning(
        "Key result: increasing the migration threshold reduces migration "
        "traffic, but dynamic migration can still be much slower than static "
        "expert placement because the transfer cost of a 64 MB expert is large "
        "relative to the modeled HBM/CXL access latency."
    )

    st.divider()

    # --------------------------------------------------------
    # Final takeaway
    # --------------------------------------------------------

    st.subheader("Design Takeaway")

    st.markdown(
        """
        ### Static placement is the current winner

        The experiments support three conclusions:

        1. **Expert size matters for migration.**  
           Larger experts increase migration transfer time linearly.

        2. **CXL bandwidth matters for migration.**  
           Higher bandwidth reduces transfer time, approximately inversely
           with bandwidth.

        3. **Routing-aware static placement is preferable in this model.**  
           Frequently activated experts should be placed in HBM ahead of
           execution, while colder experts remain in CXL memory.

        Therefore, the main architectural benefit demonstrated by this project
        is not that CXL replaces HBM, but that **CXL provides capacity expansion
        while expert-aware placement preserves much of HBM's performance.**
        """
    )