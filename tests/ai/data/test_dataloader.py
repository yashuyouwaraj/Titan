"""Tests for DataLoader."""

import numpy as np
import pytest

from titan_ai.data.dataloader import DataLoader, default_collate
from titan_ai.data.tensor_dataset import TensorDataset
from titan_ai.tensor import Tensor


class TestDataLoader:
    def test_batch_iteration(self) -> None:
        """Test DataLoader batch iteration."""
        data = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
        dataset = TensorDataset(data)
        loader = DataLoader(dataset, batch_size=2)

        batches = list(loader)
        assert len(batches) == 2

        assert batches[0].shape == (2, 2)
        assert batches[1].shape == (2, 2)

    def test_batch_size(self) -> None:
        """Test different batch sizes."""
        data = Tensor([[i] for i in range(10)])
        dataset = TensorDataset(data)

        loader = DataLoader(dataset, batch_size=3)
        assert len(loader) == 4  # 10 samples, batch size 3 = 4 batches (3, 3, 3, 1)

    def test_drop_last(self) -> None:
        """Test drop_last behavior."""
        data = Tensor([[i] for i in range(10)])
        dataset = TensorDataset(data)

        loader = DataLoader(dataset, batch_size=3, drop_last=True)
        assert len(loader) == 3  # 10 samples, batch size 3, drop last = 3 batches (3, 3, 3)

        batches = list(loader)
        assert len(batches) == 3
        assert all(batch.shape[0] == 3 for batch in batches)

    def test_shuffle(self) -> None:
        """Test shuffle behavior."""
        data = Tensor([[i] for i in range(10)])
        dataset = TensorDataset(data)

        loader_no_shuffle = DataLoader(dataset, batch_size=10, shuffle=False)
        loader_shuffle = DataLoader(dataset, batch_size=10, shuffle=True, seed=42)

        batch_no_shuffle = list(loader_no_shuffle)[0]
        batch_shuffle = list(loader_shuffle)[0]

        # Shuffled batch should be different from unshuffled
        assert not np.array_equal(batch_no_shuffle.numpy(), batch_shuffle.numpy())

    def test_deterministic_seed(self) -> None:
        """Test deterministic behavior with seed."""
        data = Tensor([[i] for i in range(10)])
        dataset = TensorDataset(data)

        loader1 = DataLoader(dataset, batch_size=10, shuffle=True, seed=42)
        loader2 = DataLoader(dataset, batch_size=10, shuffle=True, seed=42)

        batch1 = list(loader1)[0]
        batch2 = list(loader2)[0]

        # Same seed should produce same order
        np.testing.assert_array_equal(batch1.numpy(), batch2.numpy())

    def test_invalid_batch_size(self) -> None:
        """Test invalid batch size."""
        data = Tensor([[1.0, 2.0]])
        dataset = TensorDataset(data)

        with pytest.raises(ValueError, match="batch_size must be positive"):
            DataLoader(dataset, batch_size=0)

        with pytest.raises(ValueError, match="batch_size must be positive"):
            DataLoader(dataset, batch_size=-1)

    def test_empty_dataset(self) -> None:
        """Test empty dataset."""
        data = Tensor([])
        dataset = TensorDataset(data)

        loader = DataLoader(dataset, batch_size=10)
        assert len(loader) == 0
        assert list(loader) == []

    def test_tuple_samples(self) -> None:
        """Test DataLoader with tuple samples."""
        features = Tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        targets = Tensor([0, 1, 2])
        dataset = TensorDataset(features, targets)

        loader = DataLoader(dataset, batch_size=2)

        batches = list(loader)
        assert len(batches) == 2

        batch_features, batch_targets = batches[0]
        assert batch_features.shape == (2, 2)
        # Targets are wrapped as 1D tensors due to scalar indexing
        assert batch_targets.shape == (2, 1)

    def test_default_collate(self) -> None:
        """Test default collate function."""
        samples = [Tensor([1.0, 2.0]), Tensor([3.0, 4.0]), Tensor([5.0, 6.0])]
        batch = default_collate(samples)

        assert batch.shape == (3, 2)
        np.testing.assert_array_equal(batch.numpy(), [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    def test_default_collate_tuples(self) -> None:
        """Test default collate with tuple samples."""
        samples = [
            (Tensor([1.0]), Tensor([0])),
            (Tensor([2.0]), Tensor([1])),
            (Tensor([3.0]), Tensor([2])),
        ]
        batch = default_collate(samples)

        assert isinstance(batch, tuple)
        assert len(batch) == 2
        assert batch[0].shape == (3, 1)
        # Targets are also 1D due to being wrapped
        assert batch[1].shape == (3, 1)

    def test_default_collate_empty(self) -> None:
        """Test default collate with empty batch."""
        with pytest.raises(ValueError, match="Cannot collate an empty batch"):
            default_collate([])
