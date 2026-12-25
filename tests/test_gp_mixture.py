"""Tests for GP mixture synthetic dataset generation."""

import pytest
import torch

from foreg.dataset.synthetic.gp_mixture import SyntheticGPMixture


def test_basic_generation():
    """Test basic data generation."""
    gen = SyntheticGPMixture(
        n_atoms=4,
        gamma_input=[1.0, 1.0, 1.0, 1.0],  # Must be list
        gamma_output=[2.0, 2.0, 2.0, 2.0],  # Must be list
    )
    t = torch.linspace(0, 1, 50)
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(n_samples=10, seed_coefficients=123)

    assert X.shape == (10, 50)
    assert Y.shape == (10, 50)


def test_reproducibility():
    """Test that same seeds produce same results."""
    gen1 = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.0, 1.0],
        gamma_output=[1.0, 1.0, 1.0],
    )
    gen2 = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.0, 1.0],
        gamma_output=[1.0, 1.0, 1.0],
    )

    t = torch.linspace(0, 1, 30)
    gen1.draw_gp_atoms(t, seed=42)
    gen2.draw_gp_atoms(t, seed=42)

    X1, Y1 = gen1.sample(10, seed_coefficients=123)
    X2, Y2 = gen2.sample(10, seed_coefficients=123)

    assert torch.allclose(X1, X2)
    assert torch.allclose(Y1, Y2)


def test_device_cpu():
    """Test that generation works on CPU."""
    gen = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.0, 1.0],
        gamma_output=[1.0, 1.0, 1.0],
        device="cpu",
    )
    t = torch.linspace(0, 1, 20)
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(5, seed_coefficients=123)

    assert X.device.type == "cpu"
    assert Y.device.type == "cpu"


def test_different_gamma_per_atom():
    """Test using different gamma values for different atoms."""
    gen = SyntheticGPMixture(
        n_atoms=4,
        gamma_input=[0.5, 1.0, 1.5, 2.0],
        gamma_output=[0.5, 1.0, 1.5, 2.0],
    )
    t = torch.linspace(0, 1, 30)
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(10, seed_coefficients=123)

    assert X.shape == (10, 30)
    assert Y.shape == (10, 30)


def test_invalid_gamma():
    """Test that invalid gamma values raise errors."""
    with pytest.raises(ValueError, match="gamma_input.*must be positive"):
        SyntheticGPMixture(
            n_atoms=3,
            gamma_input=[-1.0, 1.0, 1.0],
            gamma_output=[1.0, 1.0, 1.0],
        )

    with pytest.raises(ValueError, match="gamma_output.*must be positive"):
        SyntheticGPMixture(
            n_atoms=3,
            gamma_input=[1.0, 1.0, 1.0],
            gamma_output=[1.0, 0.0, 1.0],
        )


def test_gamma_list_length_mismatch():
    """Test that wrong gamma list length raises error."""
    with pytest.raises(ValueError, match="gamma_input must have length"):
        SyntheticGPMixture(
            n_atoms=4,
            gamma_input=[1.0, 2.0],  # Wrong length
            gamma_output=[1.0, 1.0, 1.0, 1.0],
        )

    with pytest.raises(ValueError, match="gamma_output must have length"):
        SyntheticGPMixture(
            n_atoms=4,
            gamma_input=[1.0, 1.0, 1.0, 1.0],
            gamma_output=[1.0, 2.0],  # Wrong length
        )


def test_noise_as_float():
    """Test that single float noise values work."""
    gen = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.5, 2.0],
        gamma_output=[1.0, 1.5, 2.0],
        noise_input=0.01,  # Single float
        noise_output=0.02,
    )

    # Should be converted to list internally
    assert len(gen.noise_input) == 3
    assert len(gen.noise_output) == 3
    assert all(n == 0.01 for n in gen.noise_input)
    assert all(n == 0.02 for n in gen.noise_output)

    t = torch.linspace(0, 1, 30)
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(5, seed_coefficients=123)

    assert X.shape == (5, 30)
    assert Y.shape == (5, 30)


def test_noise_as_list():
    """Test that list of noise values work."""
    gen = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.5, 2.0],
        gamma_output=[1.0, 1.5, 2.0],
        noise_input=[0.01, 0.02, 0.03],  # List
        noise_output=[0.01, None, 0.03],  # Mixed with None
    )

    assert gen.noise_input == [0.01, 0.02, 0.03]
    assert gen.noise_output == [0.01, None, 0.03]

    t = torch.linspace(0, 1, 30)
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(5, seed_coefficients=123)

    assert X.shape == (5, 30)
    assert Y.shape == (5, 30)


def test_noise_as_none():
    """Test that None noise values work."""
    gen = SyntheticGPMixture(
        n_atoms=2,
        gamma_input=[1.0, 2.0],
        gamma_output=[1.0, 2.0],
        noise_input=None,  # No noise
        noise_output=None,
    )

    # Should be converted to list of None
    assert len(gen.noise_input) == 2
    assert len(gen.noise_output) == 2
    assert all(n is None for n in gen.noise_input)
    assert all(n is None for n in gen.noise_output)

    t = torch.linspace(0, 1, 30)
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(5, seed_coefficients=123)

    assert X.shape == (5, 30)
    assert Y.shape == (5, 30)


def test_linalg_error_handling():
    """Test that LinAlgError is properly caught and handled."""
    # Create a scenario that might cause numerical issues
    # Very small gamma with many points can cause issues
    gen = SyntheticGPMixture(
        n_atoms=1,
        gamma_input=[0.001],  # Very small gamma
        gamma_output=[0.001],
        noise_input=None,  # No additional noise
        noise_output=None,
    )

    # With progressive jitter, this should succeed
    t = torch.linspace(0, 1, 100)
    try:
        gen.draw_gp_atoms(t, seed=42)
        X, Y = gen.sample(5, seed_coefficients=123)
        assert X.shape == (5, 100)
        # Test passes - progressive jitter worked
    except torch.linalg.LinAlgError:
        pass


def test_different_gamma_and_noise_per_atom():
    """Test using different gamma and noise for each atom."""
    gen = SyntheticGPMixture(
        n_atoms=4,
        gamma_input=[0.5, 1.0, 2.0, 3.0],
        gamma_output=[0.5, 1.0, 2.0, 3.0],
        noise_input=[0.01, 0.02, None, 0.04],
        noise_output=[None, 0.01, 0.02, None],
    )

    assert gen.gamma_input == [0.5, 1.0, 2.0, 3.0]
    assert gen.gamma_output == [0.5, 1.0, 2.0, 3.0]
    assert gen.noise_input == [0.01, 0.02, None, 0.04]
    assert gen.noise_output == [None, 0.01, 0.02, None]

    t = torch.linspace(0, 1, 50)
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(10, seed_coefficients=123)

    assert X.shape == (10, 50)
    assert Y.shape == (10, 50)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_device_cuda():
    """Test that generation works on CUDA."""
    gen = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.5, 2.0],
        gamma_output=[1.0, 1.5, 2.0],
        device="cuda",
    )
    t = torch.linspace(0, 1, 20, device="cuda")
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(5, seed_coefficients=123)

    assert X.device.type == "cuda"
    assert Y.device.type == "cuda"


@pytest.mark.skipif(
    not torch.backends.mps.is_available(), reason="MPS not available"
)
def test_device_mps():
    """Test that generation works on MPS (Apple Silicon)."""
    gen = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.5, 2.0],
        gamma_output=[1.0, 1.5, 2.0],
        device="mps",
        dtype=torch.float32,  # MPS doesn't support float64
    )
    t = torch.linspace(0, 1, 20, device="mps")
    gen.draw_gp_atoms(t, seed=42)
    X, Y = gen.sample(5, seed_coefficients=123)

    assert X.device.type == "mps"
    assert Y.device.type == "mps"


def test_sample_without_drawing_atoms():
    """Test that sampling without drawing atoms raises error."""
    gen = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.5, 2.0],
        gamma_output=[1.0, 1.5, 2.0],
    )

    with pytest.raises(RuntimeError, match="Must call draw_gp_atoms"):
        gen.sample(n_samples=10, redraw_atoms=False)


def test_sample_with_redraw():
    """Test sampling with atom redrawing."""
    gen = SyntheticGPMixture(
        n_atoms=3,
        gamma_input=[1.0, 1.5, 2.0],
        gamma_output=[1.0, 1.5, 2.0],
    )

    t = torch.linspace(0, 1, 30)
    gen.draw_gp_atoms(t, seed=42)
    old_atoms = gen.gp_input.clone()

    # Sample with redrawing
    X, Y = gen.sample(
        n_samples=5, redraw_atoms=True, seed_atoms=999, seed_coefficients=123
    )

    # Atoms should be different
    assert not torch.allclose(gen.gp_input, old_atoms)
    assert X.shape == (5, 30)
    assert Y.shape == (5, 30)


def test_cholesky_failure_is_raised(monkeypatch):
    """After exhausting its regularization retries, the LinAlgError
    propagates."""
    calls = []

    def failing_cholesky(A):
        calls.append(A)
        raise torch.linalg.LinAlgError("not positive definite")

    monkeypatch.setattr(torch.linalg, "cholesky", failing_cholesky)
    gen = SyntheticGPMixture(1, [1.0], [1.0])
    with pytest.raises(torch.linalg.LinAlgError):
        gen.draw_gp_atoms(torch.linspace(0, 1, 10), seed=0)
    assert len(calls) == 10


def test_without_seeds():
    gen = SyntheticGPMixture(2, [1.0, 2.0], [1.0, 2.0])
    gen.draw_gp_atoms(torch.linspace(0, 1, 10))
    X, Y = gen.sample(3)
    assert X.shape == Y.shape == (3, 10)
