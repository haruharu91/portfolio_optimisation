import numpy as np
import pytest
from main import generate_synthetic_market_data, load_real_world_data
from pipelines import (
    optimize_pipeline_1,
    optimize_pipeline_2,
    optimize_pipeline_3,
    optimize_pipeline_4,
    calculate_metrics,
)
from ensemble import compute_ensemble_weights


def test_generate_synthetic_market_data():
    data = generate_synthetic_market_data(num_assets=5, num_periods=100)
    assert data.shape == (100, 5)
    assert not np.isnan(data).any()


def test_pipeline_outputs():
    data = generate_synthetic_market_data(num_assets=6, num_periods=100)
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"]

    weights_p1 = optimize_pipeline_1(data, generations=2)
    weights_p2 = optimize_pipeline_2(data)
    weights_p3 = optimize_pipeline_3(data)
    weights_p4 = optimize_pipeline_4(tickers=tickers)

    for weights in [weights_p1, weights_p2, weights_p3, weights_p4]:
        assert weights.shape == (6,)
        np.testing.assert_allclose(np.sum(weights), 1.0, rtol=1e-5)
        assert (weights >= 0).all()


def test_calculate_metrics():
    data = generate_synthetic_market_data(num_assets=6, num_periods=100)
    weights = np.array([1/6] * 6)
    metrics = calculate_metrics(weights, data)

    assert "Total Return" in metrics
    assert "Annualized Volatility" in metrics
    assert "Sharpe Ratio" in metrics
    assert "Max Drawdown" in metrics


def test_compute_ensemble_weights():
    data = generate_synthetic_market_data(num_assets=6, num_periods=100)
    w1 = np.array([0.2, 0.2, 0.2, 0.1, 0.1, 0.2])
    w2 = np.array([0.1, 0.3, 0.2, 0.2, 0.1, 0.1])
    w3 = np.array([0.2, 0.1, 0.3, 0.1, 0.2, 0.1])
    w4 = np.array([0.25, 0.25, 0.1, 0.1, 0.1, 0.2])
    
    m1 = calculate_metrics(w1, data)
    m2 = calculate_metrics(w2, data)
    m3 = calculate_metrics(w3, data)
    m4 = calculate_metrics(w4, data)

    weights_list = [w1, w2, w3, w4]
    metrics_list = [m1, m2, m3, m4]

    ensemble_weights, pipeline_scalars = compute_ensemble_weights(weights_list, metrics_list)
    
    assert ensemble_weights.shape == (6,)
    np.testing.assert_allclose(np.sum(ensemble_weights), 1.0, rtol=1e-5)
    assert len(pipeline_scalars) == 4