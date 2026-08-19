import streamlit as st
import numpy as np
import pandas as pd
import plotly.express as px

# Import your existing backend logic
from main import load_real_world_data, generate_synthetic_market_data
from pipelines import (
    optimize_pipeline_1,
    optimize_pipeline_2,
    optimize_pipeline_3,
    optimize_pipeline_4,
    calculate_metrics,
)
from ensemble import compute_ensemble_weights

# Page Configuration
st.set_page_config(
    page_title="Quantitative Portfolio Engine",
    page_icon="🚀",
    layout="wide"
)

st.title("🚀 Quantitative Portfolio Optimization Engine")
st.markdown("Multi-Pipeline Soliton Wave Dynamics & Machine Intelligence Framework")

# ==========================================
# SIDEBAR CONTROLS
# ==========================================
st.sidebar.header("Configuration Panel")

use_synthetic = st.sidebar.checkbox("Use Synthetic Data Streams", value=False)

default_tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]
selected_tickers = st.sidebar.multiselect(
    "Asset Universe (Real-World yfinance)",
    options=default_tickers,
    default=default_tickers
)

period = st.sidebar.selectbox("Historical Period", ["1y", "2y", "5y"], index=1)

run_button = st.sidebar.button("Run Optimization Engine", type="primary")

# ==========================================
# MAIN EXECUTION & DASHBOARD
# ==========================================
if run_button:
    with st.spinner("Fetching market streams and executing optimization pipelines..."):
        
        # 1. Load Data
        if use_synthetic:
            market_data = generate_synthetic_market_data(num_assets=len(selected_tickers), num_periods=504)
            active_tickers = selected_tickers[:market_data.shape[1]]
            st.info("Using generated synthetic return matrix.")
        else:
            if not selected_tickers:
                st.warning("Please select at least one ticker.")
                st.stop()
            try:
                market_data, active_tickers = load_real_world_data(tickers=selected_tickers, period=period)
                st.success(f"Loaded real-world data successfully! Active Tickers: {active_tickers}")
            except Exception as e:
                st.error(f"Error downloading data via yfinance: {e}")
                st.stop()

        # 2. Execute Pipelines
        weights_p1 = optimize_pipeline_1(market_data, generations=20)
        weights_p2 = optimize_pipeline_2(market_data)
        weights_p3 = optimize_pipeline_3(market_data)
        weights_p4 = optimize_pipeline_4(tickers=active_tickers, period=period)
        
        # 3. Calculate Metrics
        metrics_p1 = calculate_metrics(weights_p1, market_data)
        metrics_p2 = calculate_metrics(weights_p2, market_data)
        metrics_p3 = calculate_metrics(weights_p3, market_data)
        metrics_p4 = calculate_metrics(weights_p4, market_data)
        
        # 4. Ensemble & Benchmark
        weights_list = [weights_p1, weights_p2, weights_p3, weights_p4]
        metrics_list = [metrics_p1, metrics_p2, metrics_p3, metrics_p4]
        
        weights_ensemble, pipeline_scalars = compute_ensemble_weights(weights_list, metrics_list)
        metrics_ensemble = calculate_metrics(weights_ensemble, market_data)
        
        num_assets = market_data.shape[1]
        weights_benchmark = np.ones(num_assets) / num_assets
        metrics_benchmark = calculate_metrics(weights_benchmark, market_data)

    # ==========================================
    # DISPLAY METRICS TABLE
    # ==========================================
    st.subheader("📊 Performance Benchmark Comparison")
    
    comparison_data = {
        "Strategy Metric": list(metrics_p1.keys()),
        "P1 (GA)": list(metrics_p1.values()),
        "P2 (RMT)": list(metrics_p2.values()),
        "P3 (HRP)": list(metrics_p3.values()),
        "P4 (KP Soliton)": list(metrics_p4.values()),
        "Ensemble": list(metrics_ensemble.values()),
        "Benchmark (1/N)": list(metrics_benchmark.values()),
    }
    
    df_metrics = pd.DataFrame(comparison_data)
    st.dataframe(df_metrics.set_index("Strategy Metric"), width="stretch")

    # ==========================================
    # VISUALISATIONS SECTION 1: BAR CHARTS + RAW TABLES
    # ==========================================
    st.markdown("---")
    st.subheader("📈 Comparative Allocation & Blending Visuals")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("##### Pipeline Asset Weights (Bar View)")
        df_weights = pd.DataFrame({
            "Pipeline 1 (GA)": weights_p1,
            "Pipeline 2 (RMT)": weights_p2,
            "Pipeline 3 (HRP)": weights_p3,
            "Pipeline 4 (KP)": weights_p4,
            "Ensemble": weights_ensemble,
            "Benchmark": weights_benchmark
        }, index=active_tickers)
        st.bar_chart(df_weights)
        
        with st.expander("View Raw Asset Weights Table"):
            st.dataframe(df_weights, width="stretch")

    with col2:
        st.markdown("##### Ensemble Blending Scalars (Bar View)")
        df_scalars = pd.DataFrame({
            "Blending Weight": pipeline_scalars
        }, index=["Pipeline 1 (GA)", "Pipeline 2 (RMT)", "Pipeline 3 (HRP)", "Pipeline 4 (KP Soliton)"])
        st.bar_chart(df_scalars)
        
        with st.expander("View Raw Blending Scalars Table"):
            st.dataframe(df_scalars, width="stretch")

    # ==========================================
    # VISUALISATIONS SECTION 2: PIE CHARTS (SCALED BY ENSEMBLE)
    # ==========================================
    st.markdown("---")
    st.subheader("🎯 Proportional Allocation Breakdown (Pie View)")
    
    pie_col1, pie_col2 = st.columns(2)
    
    with pie_col1:
        st.markdown("##### Final Ensemble Asset Allocation")
        df_ensemble_weights = pd.DataFrame({
            "Asset": active_tickers,
            "Weight": weights_ensemble
        })
        fig_weights = px.pie(
            df_ensemble_weights, 
            names="Asset", 
            values="Weight", 
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.RdBu
        )
        fig_weights.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_weights, width="stretch")

    with pie_col2:
        st.markdown("##### Pipeline Contribution Weights")
        df_pipeline_scalars = pd.DataFrame({
            "Pipeline": ["Pipeline 1 (GA)", "Pipeline 2 (RMT)", "Pipeline 3 (HRP)", "Pipeline 4 (KP Soliton)"],
            "Scalar Weight": pipeline_scalars
        })
        fig_scalars = px.pie(
            df_pipeline_scalars, 
            names="Pipeline", 
            values="Scalar Weight", 
            hole=0.4,
            color_discrete_sequence=px.colors.sequential.Viridis
        )
        fig_scalars.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_scalars, width="stretch")

else:
    st.info("👈 Use the sidebar controls and click **Run Optimization Engine** to generate the dashboard interface.")