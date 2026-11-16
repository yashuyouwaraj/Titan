"""Tests for weight initialization utilities."""

import numpy as np
import pytest

from titan_ai.nn.init.initialization import (
    kaiming_normal_,
    kaiming_uniform_,
    normal_,
    ones_,
    uniform_,
    xavier_normal_,
    xavier_uniform_,
    zeros_,
)
from titan_ai.tensor import Tensor


class TestUniform:
    """Test uniform initialization."""

    def test_uniform_shape(self) -> None:
        """Test uniform produces correct shape."""
        tensor = Tensor.empty((3, 4))
        uniform_(tensor, 0.0, 1.0)

        assert tensor.shape == (3, 4)

    def test_uniform_range(self) -> None:
        """Test uniform values are in range."""
        tensor = Tensor.empty((1000,))
        uniform_(tensor, -1.0, 1.0)

        data = tensor.numpy()
        assert np.all(data >= -1.0)
        assert np.all(data <= 1.0)


class TestNormal:
    """Test normal initialization."""

    def test_normal_shape(self) -> None:
        """Test normal produces correct shape."""
        tensor = Tensor.empty((3, 4))
        normal_(tensor, 0.0, 1.0)

        assert tensor.shape == (3, 4)

    def test_normal_stats(self) -> None:
        """Test normal has reasonable statistics."""
        tensor = Tensor.empty((10000,))
        normal_(tensor, 0.0, 1.0)

        data = tensor.numpy()
        assert abs(np.mean(data)) < 0.1  # Mean near 0
        assert abs(np.std(data) - 1.0) < 0.1  # Std near 1


class TestZerosOnes:
    """Test zeros and ones initialization."""

    def test_zeros(self) -> None:
        """Test zeros fills with zeros."""
        tensor = Tensor.empty((3, 4))
        zeros_(tensor)

        np.testing.assert_allclose(tensor.numpy(), np.zeros((3, 4)))

    def test_ones(self) -> None:
        """Test ones fills with ones."""
        tensor = Tensor.empty((3, 4))
        ones_(tensor)

        np.testing.assert_allclose(tensor.numpy(), np.ones((3, 4)))


class TestXavierUniform:
    """Test Xavier uniform initialization."""

    def test_xavier_uniform_shape(self) -> None:
        """Test Xavier uniform produces correct shape."""
        tensor = Tensor.empty((10, 20))
        xavier_uniform_(tensor)

        assert tensor.shape == (10, 20)

    def test_xavier_uniform_stats(self) -> None:
        """Test Xavier uniform has reasonable variance."""
        tensor = Tensor.empty((100, 200))
        xavier_uniform_(tensor)

        data = tensor.numpy()
        # Variance should be approximately 2 / (fan_in + fan_out)
        expected_var = 2.0 / (200 + 100)
        actual_var = np.var(data)
        assert abs(actual_var - expected_var) < 0.1


class TestXavierNormal:
    """Test Xavier normal initialization."""

    def test_xavier_normal_shape(self) -> None:
        """Test Xavier normal produces correct shape."""
        tensor = Tensor.empty((10, 20))
        xavier_normal_(tensor)

        assert tensor.shape == (10, 20)

    def test_xavier_normal_stats(self) -> None:
        """Test Xavier normal has reasonable variance."""
        tensor = Tensor.empty((100, 200))
        xavier_normal_(tensor)

        data = tensor.numpy()
        # Variance should be approximately 2 / (fan_in + fan_out)
        expected_var = 2.0 / (200 + 100)
        actual_var = np.var(data)
        assert abs(actual_var - expected_var) < 0.1


class TestKaimingUniform:
    """Test Kaiming uniform initialization."""

    def test_kaiming_uniform_shape(self) -> None:
        """Test Kaiming uniform produces correct shape."""
        tensor = Tensor.empty((10, 20))
        kaiming_uniform_(tensor)

        assert tensor.shape == (10, 20)

    def test_kaiming_uniform_stats(self) -> None:
        """Test Kaiming uniform has reasonable variance."""
        tensor = Tensor.empty((100, 200))
        kaiming_uniform_(tensor, nonlinearity="relu")

        data = tensor.numpy()
        # Variance should be approximately 2 / fan_in for ReLU
        expected_var = 2.0 / 200
        actual_var = np.var(data)
        assert abs(actual_var - expected_var) < 0.1


class TestKaimingNormal:
    """Test Kaiming normal initialization."""

    def test_kaiming_normal_shape(self) -> None:
        """Test Kaiming normal produces correct shape."""
        tensor = Tensor.empty((10, 20))
        kaiming_normal_(tensor)

        assert tensor.shape == (10, 20)

    def test_kaiming_normal_stats(self) -> None:
        """Test Kaiming normal has reasonable variance."""
        tensor = Tensor.empty((100, 200))
        kaiming_normal_(tensor, nonlinearity="relu")

        data = tensor.numpy()
        # Variance should be approximately 2 / fan_in for ReLU
        expected_var = 2.0 / 200
        actual_var = np.var(data)
        assert abs(actual_var - expected_var) < 0.1


class TestFanCalculation:
    """Test fan-in/fan-out calculation."""

    def test_fan_2d(self) -> None:
        """Test fan calculation for 2D tensor."""
        from titan_ai.nn.init.initialization import calculate_fan_in_fan_out

        fan_in, fan_out = calculate_fan_in_fan_out((10, 20))

        assert fan_in == 20
        assert fan_out == 10

    def test_fan_unsupported(self) -> None:
        """Test fan calculation raises error for unsupported shape."""
        from titan_ai.nn.init.initialization import calculate_fan_in_fan_out

        with pytest.raises(ValueError, match="Unsupported shape"):
            calculate_fan_in_fan_out((10, 20, 30))
