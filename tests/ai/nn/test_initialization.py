"""Tests for weight initialization utilities."""

import math

import numpy as np
import pytest

from titan_ai.nn.init.initialization import (
    calculate_fan_in_fan_out,
    constant_,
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
from titan_ai.tensor.dtypes.dtypes import Dtype

_SAMPLE_SIZE = 40_000


def _assert_variance(actual: float, expected: float, rtol: float = 0.05) -> None:
    """Compare an empirical variance against its distribution target."""
    assert actual == pytest.approx(expected, rel=rtol), (actual, expected)


def _assert_mean_near_zero(data: np.ndarray, expected_std: float) -> None:
    """Check the empirical mean within sampling error of the std."""
    bound = 6.0 * expected_std / math.sqrt(data.size)
    assert abs(float(np.mean(data))) < bound


class TestUniform:
    """Test uniform initialization."""

    def test_uniform_shape(self) -> None:
        """Test uniform produces correct shape."""
        tensor = Tensor.empty((3, 4))
        uniform_(tensor, 0.0, 1.0)
        assert tensor.shape == (3, 4)

    def test_uniform_range_and_coverage(self) -> None:
        """Test uniform respects the bounds and reaches near them."""
        tensor = Tensor.empty((_SAMPLE_SIZE,))
        uniform_(tensor, -2.0, 5.0)
        data = tensor.numpy()
        assert np.all(data >= -2.0)
        assert np.all(data <= 5.0)
        assert float(np.min(data)) < -1.9
        assert float(np.max(data)) > 4.9

    def test_uniform_statistics(self) -> None:
        """Test uniform mean and variance against U(a, b) moments."""
        a, b = -3.0, 1.0
        tensor = Tensor.empty((_SAMPLE_SIZE,))
        uniform_(tensor, a, b)
        data = tensor.numpy()
        _assert_mean_near_zero(data - (a + b) / 2.0, math.sqrt((b - a) ** 2 / 12.0))
        _assert_variance(float(np.var(data)), (b - a) ** 2 / 12.0)


class TestNormal:
    """Test normal initialization."""

    def test_normal_shape(self) -> None:
        """Test normal produces correct shape."""
        tensor = Tensor.empty((3, 4))
        normal_(tensor, 0.0, 1.0)
        assert tensor.shape == (3, 4)

    def test_normal_stats(self) -> None:
        """Test normal mean and variance against N(0, 1) moments."""
        tensor = Tensor.empty((_SAMPLE_SIZE,))
        normal_(tensor, 0.0, 1.0)
        data = tensor.numpy()
        _assert_mean_near_zero(data, 1.0)
        _assert_variance(float(np.var(data)), 1.0)

    def test_normal_custom_mean_and_std(self) -> None:
        """Test normal honors custom mean and std."""
        tensor = Tensor.empty((_SAMPLE_SIZE,))
        normal_(tensor, 2.0, 3.0)
        data = tensor.numpy()
        assert float(np.mean(data)) == pytest.approx(2.0, abs=0.1)
        assert float(np.std(data)) == pytest.approx(3.0, rel=0.05)


class TestZerosOnesConstant:
    """Test constant-valued fills."""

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

    def test_constant(self) -> None:
        """Test constant fills every element with the given value."""
        tensor = Tensor.empty((2, 5))
        constant_(tensor, -1.25)
        np.testing.assert_allclose(tensor.numpy(), np.full((2, 5), -1.25))


class TestXavierUniform:
    """Test Xavier uniform initialization."""

    def test_xavier_uniform_shape(self) -> None:
        """Test Xavier uniform produces correct shape."""
        tensor = Tensor.empty((10, 20))
        xavier_uniform_(tensor)
        assert tensor.shape == (10, 20)

    def test_xavier_uniform_stats(self) -> None:
        """Test Xavier uniform variance matches 2 / (fan_in + fan_out)."""
        tensor = Tensor.empty((100, 200))
        xavier_uniform_(tensor)
        data = tensor.numpy()
        expected_var = 2.0 / (200 + 100)
        _assert_variance(float(np.var(data)), expected_var)
        bound = math.sqrt(6.0 / (200 + 100))
        assert float(np.max(np.abs(data))) <= bound * (1.0 + 1e-12)
        assert float(np.max(np.abs(data))) > 0.9 * bound

    def test_xavier_uniform_gain_scales_bound(self) -> None:
        """Test the gain parameter scales the sampling bound."""
        tensor = Tensor.empty((100, 200))
        xavier_uniform_(tensor, gain=2.0)
        data = tensor.numpy()
        bound = 2.0 * math.sqrt(6.0 / (200 + 100))
        assert float(np.max(np.abs(data))) <= bound * (1.0 + 1e-12)
        assert float(np.max(np.abs(data))) > 0.9 * bound


class TestXavierNormal:
    """Test Xavier normal initialization."""

    def test_xavier_normal_shape(self) -> None:
        """Test Xavier normal produces correct shape."""
        tensor = Tensor.empty((10, 20))
        xavier_normal_(tensor)
        assert tensor.shape == (10, 20)

    def test_xavier_normal_stats(self) -> None:
        """Test Xavier normal variance matches 2 / (fan_in + fan_out)."""
        tensor = Tensor.empty((100, 200))
        xavier_normal_(tensor)
        data = tensor.numpy()
        expected_var = 2.0 / (200 + 100)
        _assert_variance(float(np.var(data)), expected_var)
        _assert_mean_near_zero(data, math.sqrt(expected_var))


class TestKaimingUniform:
    """Test Kaiming uniform initialization."""

    def test_kaiming_uniform_shape(self) -> None:
        """Test Kaiming uniform produces correct shape."""
        tensor = Tensor.empty((10, 20))
        kaiming_uniform_(tensor)
        assert tensor.shape == (10, 20)

    def test_kaiming_uniform_stats(self) -> None:
        """Test Kaiming uniform variance matches 2 / fan_in for ReLU gain."""
        tensor = Tensor.empty((100, 200))
        kaiming_uniform_(tensor, nonlinearity="relu")
        data = tensor.numpy()
        expected_var = 2.0 / 200
        _assert_variance(float(np.var(data)), expected_var)
        bound = math.sqrt(3.0 * 2.0 / 200)
        assert float(np.max(np.abs(data))) <= bound * (1.0 + 1e-12)
        assert float(np.max(np.abs(data))) > 0.9 * bound

    def test_kaiming_uniform_fan_out_mode(self) -> None:
        """Test fan_out mode switches the fan used for the bound."""
        tensor = Tensor.empty((100, 200))
        kaiming_uniform_(tensor, mode="fan_out", nonlinearity="relu")
        data = tensor.numpy()
        expected_var = 2.0 / 100
        _assert_variance(float(np.var(data)), expected_var)

    def test_kaiming_uniform_leaky_relu_gain(self) -> None:
        """Test the leaky ReLU slope changes the sampling bound."""
        slope = 0.2
        tensor = Tensor.empty((100, 200))
        kaiming_uniform_(tensor, a=slope, nonlinearity="leaky_relu")
        data = tensor.numpy()
        gain = math.sqrt(2.0 / (1.0 + slope**2))
        bound = math.sqrt(3.0) * gain / math.sqrt(200)
        assert float(np.max(np.abs(data))) <= bound * (1.0 + 1e-12)
        assert float(np.max(np.abs(data))) > 0.9 * bound

    def test_kaiming_uniform_invalid_nonlinearity(self) -> None:
        """Test unsupported nonlinearities are rejected."""
        tensor = Tensor.empty((10, 20))
        with pytest.raises(ValueError, match="Unsupported nonlinearity"):
            kaiming_uniform_(tensor, nonlinearity="selu")

    def test_kaiming_uniform_invalid_mode(self) -> None:
        """Test unsupported fan modes are rejected."""
        tensor = Tensor.empty((10, 20))
        with pytest.raises(ValueError, match="Unsupported fan mode"):
            kaiming_uniform_(tensor, mode="fan_avg")


class TestKaimingNormal:
    """Test Kaiming normal initialization."""

    def test_kaiming_normal_shape(self) -> None:
        """Test Kaiming normal produces correct shape."""
        tensor = Tensor.empty((10, 20))
        kaiming_normal_(tensor)
        assert tensor.shape == (10, 20)

    def test_kaiming_normal_stats(self) -> None:
        """Test Kaiming normal variance matches 2 / fan_in for ReLU gain."""
        tensor = Tensor.empty((100, 200))
        kaiming_normal_(tensor, nonlinearity="relu")
        data = tensor.numpy()
        expected_var = 2.0 / 200
        _assert_variance(float(np.var(data)), expected_var)
        _assert_mean_near_zero(data, math.sqrt(expected_var))

    def test_kaiming_normal_fan_out_mode(self) -> None:
        """Test fan_out mode switches the fan used for the std."""
        tensor = Tensor.empty((100, 200))
        kaiming_normal_(tensor, mode="fan_out", nonlinearity="relu")
        data = tensor.numpy()
        _assert_variance(float(np.var(data)), 2.0 / 100)

    def test_kaiming_normal_tanh_gain(self) -> None:
        """Test the tanh gain path changes the std as documented."""
        tensor = Tensor.empty((100, 200))
        kaiming_normal_(tensor, nonlinearity="tanh")
        data = tensor.numpy()
        expected_var = (5.0 / 3.0) ** 2 / 200
        _assert_variance(float(np.var(data)), expected_var)


class TestDtypeAndDevicePreservation:
    """Test initialization preserves tensor dtype and device."""

    def test_float32_dtype_preserved(self) -> None:
        """Test fills keep float32 storage dtype."""
        tensor = Tensor.empty((10, 10), dtype=Dtype.float32)
        xavier_uniform_(tensor)
        assert tensor.dtype == Dtype.float32
        assert tensor.numpy().dtype == np.float32

    def test_int64_dtype_preserved_for_constant_fills(self) -> None:
        """Test constant fills keep integer storage dtype."""
        tensor = Tensor.empty((4,), dtype=Dtype.int64)
        constant_(tensor, 7)
        assert tensor.dtype == Dtype.int64
        np.testing.assert_allclose(tensor.numpy(), [7, 7, 7, 7])

    def test_device_preserved(self) -> None:
        """Test fills keep the tensor device."""
        tensor = Tensor.empty((4, 4))
        normal_(tensor, 0.0, 1.0)
        assert tensor.device.type == "cpu"


class TestFanCalculation:
    """Test fan-in/fan-out calculation."""

    def test_fan_2d(self) -> None:
        """Test fan calculation for 2D tensors."""
        fan_in, fan_out = calculate_fan_in_fan_out((10, 20))
        assert fan_in == 20
        assert fan_out == 10

    def test_fan_unsupported_1d(self) -> None:
        """Test fan calculation raises for 1D tensors."""
        with pytest.raises(ValueError, match="Unsupported shape"):
            calculate_fan_in_fan_out((10,))

    def test_fan_unsupported_3d(self) -> None:
        """Test fan calculation raises for 3D tensors."""
        with pytest.raises(ValueError, match="Unsupported shape"):
            calculate_fan_in_fan_out((10, 20, 30))
