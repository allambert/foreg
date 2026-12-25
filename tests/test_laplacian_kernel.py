"""Tests for Laplacian kernel implementation."""

import pytest
import torch

from foreg.kernel.laplacian import Laplacian


class TestLaplacianKernel:
    """Tests for the Laplacian kernel implementation."""

    def test_basic_covariance(self):
        """Test basic covariance matrix computation."""
        kernel = Laplacian(gamma=1.0)
        x = torch.linspace(0, 1, 10)
        K = kernel(x)

        # Check shape
        assert K.shape == (10, 10)

        # Check symmetry
        assert torch.allclose(K, K.T)

        # Check diagonal is all ones (self-similarity)
        assert torch.allclose(K.diag(), torch.ones(10))

        # Check positive semi-definiteness (all eigenvalues >= 0)
        eigvals = torch.linalg.eigvalsh(K)
        assert torch.all(eigvals >= -1e-6)  # Allow small numerical errors

    def test_gamma_parameterization(self):
        """Test that gamma parameter works correctly with L1 distance."""
        x = torch.tensor([[0.0], [1.0]])

        # gamma = 1.0: k(0, 1) = exp(-1.0 * |0-1|) = exp(-1.0)
        kernel = Laplacian(gamma=1.0)
        K = kernel(x)
        expected = torch.exp(torch.tensor(-1.0))
        assert torch.allclose(K[0, 1], expected)

        # gamma = 0.5: k(0, 1) = exp(-0.5 * 1) = exp(-0.5)
        kernel = Laplacian(gamma=0.5)
        K = kernel(x)
        expected = torch.exp(torch.tensor(-0.5))
        assert torch.allclose(K[0, 1], expected)

        # gamma = 2.0: k(0, 1) = exp(-2.0 * 1) = exp(-2.0)
        kernel = Laplacian(gamma=2.0)
        K = kernel(x)
        expected = torch.exp(torch.tensor(-2.0))
        assert torch.allclose(K[0, 1], expected)

    def test_larger_gamma_more_localized(self):
        """Test that larger gamma produces more localized kernels."""
        x = torch.linspace(0, 1, 10)

        kernel_small = Laplacian(gamma=0.5)
        K_small = kernel_small(x)

        kernel_large = Laplacian(gamma=5.0)
        K_large = kernel_large(x)

        # For distant points, larger gamma should give smaller correlation
        assert K_small[0, -1] > K_large[0, -1]

        # For nearby points, difference should be smaller
        assert K_small[0, 1] > K_large[0, 1]

    def test_cross_covariance(self):
        """Test cross-covariance between different inputs."""
        kernel = Laplacian(gamma=1.0)
        x1 = torch.linspace(0, 1, 5)
        x2 = torch.linspace(0, 1, 8)

        K = kernel(x1, x2)

        # Check shape
        assert K.shape == (5, 8)

        # Check that it's not square (different sizes)
        assert K.shape[0] != K.shape[1]

        # Self-covariance at same points should be 1
        K_self = kernel(x1, x1)
        assert torch.allclose(K_self.diag(), torch.ones(5))

    def test_multidimensional_input(self):
        """Test kernel with multidimensional inputs."""
        kernel = Laplacian(gamma=1.0)
        x = torch.randn(10, 3)  # 10 points in 3D
        K = kernel(x)

        assert K.shape == (10, 10)
        assert torch.allclose(K, K.T)
        assert torch.allclose(K.diag(), torch.ones(10))

    def test_invalid_gamma(self):
        """Test that invalid gamma values raise errors."""
        with pytest.raises(ValueError, match="gamma must be positive"):
            Laplacian(gamma=0.0)

        with pytest.raises(ValueError, match="gamma must be positive"):
            Laplacian(gamma=-1.0)

    def test_dimension_mismatch(self):
        """Test that mismatched dimensions raise errors."""
        kernel = Laplacian(gamma=1.0)
        x1 = torch.randn(10, 3)  # 3D
        x2 = torch.randn(10, 5)  # 5D

        with pytest.raises(ValueError, match="Feature dimensions must match"):
            kernel(x1, x2)

    def test_1d_vs_2d_input(self):
        """Test that 1D and 2D inputs give same results."""
        kernel = Laplacian(gamma=1.0)

        # 1D input
        x_1d = torch.linspace(0, 1, 10)
        K_1d = kernel(x_1d)

        # 2D input (reshaped)
        x_2d = x_1d.unsqueeze(-1)
        K_2d = kernel(x_2d)

        assert torch.allclose(K_1d, K_2d)

    def test_zero_distance(self):
        """Test that zero distance gives kernel value of 1."""
        kernel = Laplacian(gamma=1.0)
        x = torch.tensor([[1.0, 2.0, 3.0]])
        K = kernel(x)

        assert torch.allclose(K, torch.ones(1, 1))

    def test_large_distance(self):
        """Test that large distances give small kernel values."""
        kernel = Laplacian(gamma=1.0)
        x = torch.tensor([[0.0], [10.0]])
        K = kernel(x)

        # exp(-1.0 * 10) should be very small
        assert K[0, 1] < 1e-4

    def test_repr(self):
        """Test string representation."""
        kernel = Laplacian(gamma=1.5)
        repr_str = repr(kernel)

        assert "Laplacian" in repr_str
        assert "1.5" in repr_str

    def test_different_dtypes(self):
        """Test kernel works with different dtypes."""
        kernel = Laplacian(gamma=1.0)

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
        kernel = Laplacian(gamma=1.0)

        # 100 points in 5D
        x = torch.randn(100, 5)
        K = kernel(x)

        assert K.shape == (100, 100)
        assert torch.allclose(K, K.T)
        assert torch.allclose(K.diag(), torch.ones(100))

    def test_gradient_flow(self):
        """Test that gradients flow through kernel computation."""
        kernel = Laplacian(gamma=1.0)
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
        kernel = Laplacian(gamma=1.0)
        x = torch.linspace(0, 1, 10, device="cpu")
        K = kernel(x)

        assert K.device.type == "cpu"

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA not available"
    )
    def test_device_cuda(self):
        """Test kernel works on CUDA."""
        kernel = Laplacian(gamma=1.0)
        x = torch.linspace(0, 1, 10, device="cuda")
        K = kernel(x)

        assert K.device.type == "cuda"

    @pytest.mark.skipif(
        not torch.backends.mps.is_available(), reason="MPS not available"
    )
    def test_device_mps(self):
        """Test kernel works on MPS (Apple Silicon)."""
        kernel = Laplacian(gamma=1.0)
        x = torch.linspace(0, 1, 10, device="mps")
        K = kernel(x)

        assert K.device.type == "mps"

    def test_manual_computation_correctness(self):
        """Test kernel computation against manual calculation."""
        kernel = Laplacian(gamma=0.5)
        x = torch.tensor([[0.0], [1.0], [2.0]])
        K = kernel(x)

        # Manually compute expected values using L1 distance
        # K[0,0] = exp(-0.5 * 0) = 1
        # K[0,1] = exp(-0.5 * 1) = exp(-0.5)
        # K[0,2] = exp(-0.5 * 2) = exp(-1.0)
        # K[1,2] = exp(-0.5 * 1) = exp(-0.5)

        assert torch.allclose(K[0, 0], torch.tensor(1.0))
        assert torch.allclose(K[0, 1], torch.exp(torch.tensor(-0.5)))
        assert torch.allclose(K[0, 2], torch.exp(torch.tensor(-1.0)))
        assert torch.allclose(K[1, 2], torch.exp(torch.tensor(-0.5)))

    def test_l1_vs_l2_distance(self):
        """Test that Laplacian uses L1 distance (not L2 like Gaussian)."""
        from foreg.kernel.gaussian import Gaussian

        # For points with different coordinates
        x = torch.tensor([[0.0, 0.0], [1.0, 1.0]])

        laplacian = Laplacian(gamma=1.0)
        K_lap = laplacian(x)

        # L1 distance: |1-0| + |1-0| = 2
        # Laplacian: exp(-1.0 * 2) = exp(-2)
        expected_lap = torch.exp(torch.tensor(-2.0))
        assert torch.allclose(K_lap[0, 1], expected_lap)

        # Gaussian uses L2 distance: sqrt((1-0)^2 + (1-0)^2) = sqrt(2)
        # Squared L2: 2
        # Gaussian: exp(-1.0 * 2) = exp(-2)
        gaussian = Gaussian(gamma=1.0)
        K_gauss = gaussian(x)
        expected_gauss = torch.exp(torch.tensor(-2.0))
        assert torch.allclose(K_gauss[0, 1], expected_gauss)

        # For this specific case they happen to be equal, but let's test
        # a case where they differ
        x2 = torch.tensor([[0.0, 0.0], [1.0, 0.0]])

        K_lap2 = laplacian(x2)
        K_gauss2 = gaussian(x2)

        # L1 distance: |1-0| + |0-0| = 1
        # L2 squared distance: (1-0)^2 + (0-0)^2 = 1
        # In this case they're also equal, but the computation is different

        # Let's use a case that shows the difference
        x3 = torch.tensor([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])

        K_lap3 = laplacian(x3)
        # L1 distance from [0,0] to [2,0]: 2
        # L1 distance from [0,0] to [0,2]: 2
        # L1 distance from [2,0] to [0,2]: 2 + 2 = 4
        assert torch.allclose(K_lap3[0, 1], torch.exp(torch.tensor(-2.0)))
        assert torch.allclose(K_lap3[0, 2], torch.exp(torch.tensor(-2.0)))
        assert torch.allclose(K_lap3[1, 2], torch.exp(torch.tensor(-4.0)))

    def test_symmetry_detailed(self):
        """Test kernel symmetry with random inputs."""
        kernel = Laplacian(gamma=1.5)
        x = torch.randn(20, 5)
        K = kernel(x)

        # Check element-wise symmetry
        for i in range(K.shape[0]):
            for j in range(i + 1, K.shape[1]):
                assert torch.allclose(K[i, j], K[j, i])

    def test_positive_values(self):
        """Test that all kernel values are positive (between 0 and 1)."""
        kernel = Laplacian(gamma=1.0)
        x = torch.randn(50, 10)
        K = kernel(x)

        # All values should be between 0 and 1
        assert torch.all(K >= 0)
        assert torch.all(K <= 1)

        # Diagonal should be exactly 1
        assert torch.allclose(K.diag(), torch.ones(50))

    def test_monotonicity(self):
        """Test that kernel value decreases with distance."""
        kernel = Laplacian(gamma=1.0)

        # Points at increasing distances from origin
        x = torch.tensor([[0.0], [0.5], [1.0], [2.0], [5.0]])
        K = kernel(x)

        # Kernel values from point 0 should decrease with distance
        correlations = K[0, :]
        for i in range(len(correlations) - 1):
            assert correlations[i] >= correlations[i + 1]

    def test_different_gamma_comparison(self):
        """Compare kernel behavior with different gamma values."""
        x = torch.linspace(0, 2, 20).unsqueeze(-1)

        gammas = [0.5, 1.0, 2.0, 5.0]
        kernels = [Laplacian(gamma=g) for g in gammas]

        # At distance 1.0
        x_test = torch.tensor([[0.0], [1.0]])
        values = [k(x_test)[0, 1].item() for k in kernels]

        # Values should decrease as gamma increases
        for i in range(len(values) - 1):
            assert values[i] > values[i + 1]
