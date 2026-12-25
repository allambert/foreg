"""Tests for Gaussian (RBF) kernel implementation."""

import pytest
import torch

from foreg.kernel.gaussian import Gaussian


class TestGaussianKernel:
    """Tests for the Gaussian kernel implementation."""

    def test_basic_covariance(self):
        """Test basic covariance matrix computation."""
        kernel = Gaussian(gamma=1.0)
        x = torch.linspace(0, 1, 10)
        K = kernel(x)

        # Check shape
        assert K.shape == (10, 10)

        # Check symmetry
        assert torch.allclose(K, K.T)

        # Check diagonal is all ones (self-similarity)
        assert torch.allclose(K.diag(), torch.ones(10))

        # Check positive definiteness (all eigenvalues >= 0)
        eigvals = torch.linalg.eigvalsh(K)
        assert torch.all(eigvals >= -1e-6)  # Allow small numerical errors

    def test_gamma_parameterization(self):
        """Test that gamma parameter works correctly."""
        x = torch.tensor([[0.0], [1.0]])

        # gamma = 1.0: k(0, 1) = exp(-1.0 * ||0-1||^2) = exp(-1.0)
        kernel = Gaussian(gamma=1.0)
        K = kernel(x)
        expected = torch.exp(torch.tensor(-1.0))
        assert torch.allclose(K[0, 1], expected)

        # gamma = 0.5: k(0, 1) = exp(-0.5 * 1) = exp(-0.5)
        kernel = Gaussian(gamma=0.5)
        K = kernel(x)
        expected = torch.exp(torch.tensor(-0.5))
        assert torch.allclose(K[0, 1], expected)

        # gamma = 2.0: k(0, 1) = exp(-2.0 * 1) = exp(-2.0)
        kernel = Gaussian(gamma=2.0)
        K = kernel(x)
        expected = torch.exp(torch.tensor(-2.0))
        assert torch.allclose(K[0, 1], expected)

    def test_larger_gamma_more_localized(self):
        """Test that larger gamma produces more localized kernels."""
        x = torch.linspace(0, 1, 10)

        kernel_small = Gaussian(gamma=0.5)
        K_small = kernel_small(x)

        kernel_large = Gaussian(gamma=5.0)
        K_large = kernel_large(x)

        # For distant points, larger gamma should give smaller correlation
        assert K_small[0, -1] > K_large[0, -1]

        # For nearby points, difference should be smaller
        assert K_small[0, 1] > K_large[0, 1]

    def test_cross_covariance(self):
        """Test cross-covariance between different inputs."""
        kernel = Gaussian(gamma=1.0)
        x1 = torch.linspace(0, 1, 5)
        x2 = torch.linspace(0, 1, 8)

        K = kernel(x1, x2)

        # Check shape
        assert K.shape == (5, 8)

        # Check that it's not symmetric (different sizes)
        assert K.shape[0] != K.shape[1]

        # Self-covariance at same points should be 1
        K_self = kernel(x1, x1)
        assert torch.allclose(K_self.diag(), torch.ones(5))

    def test_multidimensional_input(self):
        """Test kernel with multidimensional inputs."""
        kernel = Gaussian(gamma=1.0)
        x = torch.randn(10, 3)  # 10 points in 3D
        K = kernel(x)

        assert K.shape == (10, 10)
        assert torch.allclose(K, K.T)
        assert torch.allclose(K.diag(), torch.ones(10))

    def test_invalid_gamma(self):
        """Test that invalid gamma values raise errors."""
        with pytest.raises(ValueError, match="gamma must be positive"):
            Gaussian(gamma=0.0)

        with pytest.raises(ValueError, match="gamma must be positive"):
            Gaussian(gamma=-1.0)

    def test_dimension_mismatch(self):
        """Test that mismatched dimensions raise errors."""
        kernel = Gaussian(gamma=1.0)
        x1 = torch.randn(10, 3)  # 3D
        x2 = torch.randn(10, 5)  # 5D

        with pytest.raises(ValueError, match="Feature dimensions must match"):
            kernel(x1, x2)

    def test_1d_vs_2d_input(self):
        """Test that 1D and 2D inputs give same results."""
        kernel = Gaussian(gamma=1.0)

        # 1D input
        x_1d = torch.linspace(0, 1, 10)
        K_1d = kernel(x_1d)

        # 2D input (reshaped)
        x_2d = x_1d.unsqueeze(-1)
        K_2d = kernel(x_2d)

        assert torch.allclose(K_1d, K_2d)

    def test_zero_distance(self):
        """Test that zero distance gives kernel value of 1."""
        kernel = Gaussian(gamma=1.0)
        x = torch.tensor([[1.0, 2.0, 3.0]])
        K = kernel(x)

        assert torch.allclose(K, torch.ones(1, 1))

    def test_large_distance(self):
        """Test that large distances give small kernel values."""
        kernel = Gaussian(gamma=1.0)
        x = torch.tensor([[0.0], [10.0]])
        K = kernel(x)

        # exp(-1.0 * 100) should be very small
        assert K[0, 1] < 1e-40

    def test_repr(self):
        """Test string representation."""
        kernel = Gaussian(gamma=1.5)
        repr_str = repr(kernel)

        assert "Gaussian" in repr_str
        assert "1.5" in repr_str

    def test_different_dtypes(self):
        """Test kernel works with different dtypes."""
        kernel = Gaussian(gamma=1.0)

        # Float32
        x_f32 = torch.linspace(0, 1, 10, dtype=torch.float32)
        K_f32 = kernel(x_f32)
        assert K_f32.dtype == torch.float32

        # Float64
        x_f64 = torch.linspace(0, 1, 10, dtype=torch.float64)
        K_f64 = kernel(x_f64)
        assert K_f64.dtype == torch.float64

    def test_batch_computation(self):
        """Test that kernel handles batches correctly."""
        kernel = Gaussian(gamma=1.0)

        # 100 points in 5D
        x = torch.randn(100, 5)
        K = kernel(x)

        assert K.shape == (100, 100)
        assert torch.allclose(K, K.T)
        assert torch.allclose(K.diag(), torch.ones(100))

    def test_gradient_flow(self):
        """Test that gradients flow through kernel computation."""
        kernel = Gaussian(gamma=1.0)
        x = torch.randn(10, 2, requires_grad=True)
        K = kernel(x)

        # Compute some loss
        loss = K.sum()
        loss.backward()

        # Check that gradients exist
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x))

    def test_device_cpu(self):
        """Test kernel works on CPU."""
        kernel = Gaussian(gamma=1.0)
        x = torch.linspace(0, 1, 10, device="cpu")
        K = kernel(x)

        assert K.device.type == "cpu"

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA not available"
    )
    def test_device_cuda(self):
        """Test kernel works on CUDA."""
        kernel = Gaussian(gamma=1.0)
        x = torch.linspace(0, 1, 10, device="cuda")
        K = kernel(x)

        assert K.device.type == "cuda"

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="MPS not available"
    )
    def test_device_mps(self):
        """Test kernel works on MPS (Apple Silicon)."""
        kernel = Gaussian(gamma=1.0)
        x = torch.linspace(0, 1, 10, device="mps")
        K = kernel(x)

        assert K.device.type == "mps"

    def test_manual_computation_correctness(self):
        """Test kernel computation against manual calculation."""
        kernel = Gaussian(gamma=0.5)
        x = torch.tensor([[0.0], [1.0], [2.0]])
        K = kernel(x)

        # Manually compute expected values
        # K[0,0] = exp(-0.5 * 0) = 1
        # K[0,1] = exp(-0.5 * 1) = exp(-0.5)
        # K[0,2] = exp(-0.5 * 4) = exp(-2.0)
        # K[1,2] = exp(-0.5 * 1) = exp(-0.5)

        assert torch.allclose(K[0, 0], torch.tensor(1.0))
        assert torch.allclose(K[0, 1], torch.exp(torch.tensor(-0.5)))
        assert torch.allclose(K[0, 2], torch.exp(torch.tensor(-2.0)))
        assert torch.allclose(K[1, 2], torch.exp(torch.tensor(-0.5)))


def test_gaussian_kernel_never_exceeds_one():
    """Rounding in the squared distance expansion must not give k > 1."""
    torch.manual_seed(0)
    x = 1e3 * torch.randn(50, 7, dtype=torch.float64)
    K = Gaussian(gamma=1e-3)(x, x.clone())
    assert K.max() <= 1.0
