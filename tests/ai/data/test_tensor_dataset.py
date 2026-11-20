"""Tests for TensorDataset."""

import numpy as np
import pytest

from titan_ai.data.tensor_dataset import TensorDataset
from titan_ai.tensor import Tensor


class TestTensorDataset:
    def test_single_tensor(self) -> None:
        """Test TensorDataset with a single tensor."""
        data = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        dataset = TensorDataset(data)

        assert len(dataset) == 3
        assert dataset[0].numpy().tolist() == [1.0, 2.0]
        assert dataset[1].numpy().tolist() == [3.0, 4.0]
        assert dataset[2].numpy().tolist() == [5.0, 6.0]

    def test_multiple_tensors(self) -> None:
        """Test TensorDataset with multiple tensors."""
        features = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        targets = Tensor([0, 1, 2])
        dataset = TensorDataset(features, targets)

        assert len(dataset) == 3

        feat, target = dataset[0]
        assert feat.numpy().tolist() == [1.0, 2.0]
        # Target is now wrapped as Tensor([0]) due to scalar indexing
        assert target.numpy().tolist() == [0]

        feat, target = dataset[1]
        assert feat.numpy().tolist() == [3.0, 4.0]
        assert target.numpy().item() == 1

    def test_mismatched_dimensions(self) -> None:
        """Test TensorDataset with mismatched tensor dimensions."""
        features = Tensor([[1.0, 2.0], [3.0, 4.0]])
        targets = Tensor([0, 1, 2])

        with pytest.raises(ValueError, match="expected 2"):
            TensorDataset(features, targets)

    def test_empty_tensors(self) -> None:
        """Test TensorDataset with no tensors."""
        with pytest.raises(ValueError, match="requires at least one"):
            TensorDataset()

    def test_repr(self) -> None:
        """Test TensorDataset representation."""
        data = Tensor([[1.0, 2.0], [3.0, 4.0]])
        dataset = TensorDataset(data)

        assert repr(dataset) == "TensorDataset(len=2)"
