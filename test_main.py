import numpy as np
import pytest
from main import (
    calculate_metrics,
    generate_synthetic_market_data,
    information_theoretic_clustering_weights,
    numpy_autoencoder,
    optimize_pipeline_1,
    optimize_pipeline_2,
    run_genetic_swarm_step,
    simple_wavelet_denoise,
)


def test_generate_synthetic_market_data():
  data = generate_synthetic_market_data(num_assets=5, num_periods=100)
  assert data.shape == (100, 5)
  assert not np.isnan(data).any()


def test_simple_wavelet_denoise():
  data = generate_synthetic_market_data(num_assets=4, num_periods=50)
  smoothed = simple_wavelet_denoise(data, window=3)
  assert smoothed.shape == data.shape
  assert not np.isnan(smoothed).any()


def test_genetic_swarm_step():
  data = generate_synthetic_market_data(num_assets=4, num_periods=50)
  population = np.random.uniform(0, 1, (10, 4))
  population /= np.sum(population, axis=1, keepdims=True)

  next_gen = run_genetic_swarm_step(population, data)
  assert next_gen.shape == population.shape
  # Check that weights sum to 1 for each individual
  np.testing.assert_allclose(np.sum(next_gen, axis=1), 1.0, rtol=1e-5)


def test_numpy_autoencoder():
  data = generate_synthetic_market_data(num_assets=5, num_periods=100)
  reconstructed = numpy_autoencoder(data, latent_dim=2)
  assert reconstructed.shape == data.shape
  assert not np.isnan(reconstructed).any()


def test_information_theoretic_clustering_weights():
  data = generate_synthetic_market_data(num_assets=6, num_periods=100)
  weights = information_theoretic_clustering_weights(data)
  assert weights.shape == (6,)
  np.testing.assert_allclose(np.sum(weights), 1.0, rtol=1e-5)
  assert (weights >= 0).all()


def test_pipeline_outputs():
  data = generate_synthetic_market_data(num_assets=4, num_periods=100)

  weights_p1 = optimize_pipeline_1(data, generations=5)
  weights_p2 = optimize_pipeline_2(data)

  assert weights_p1.shape == (4,)
  assert weights_p2.shape == (4,)
  np.testing.assert_allclose(np.sum(weights_p1), 1.0, rtol=1e-5)
  np.testing.assert_allclose(np.sum(weights_p2), 1.0, rtol=1e-5)


def test_calculate_metrics():
  data = generate_synthetic_market_data(num_assets=4, num_periods=100)
  weights = np.array([0.25, 0.25, 0.25, 0.25])
  metrics = calculate_metrics(weights, data)

  assert "Total Return" in metrics
  assert "Annualized Volatility" in metrics
  assert "Sharpe Ratio" in metrics
  assert "Max Drawdown" in metrics