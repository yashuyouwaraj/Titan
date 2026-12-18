"""Tests for dataset utilities (Subset and random_split)."""

import pytest

from titan_ai.data.dataset import Dataset
from titan_ai.data.tensor_dataset import TensorDataset
from titan_ai.data.utilities import Subset, random_split
from titan_ai.tensor import Tensor


class DummyDataset(Dataset):
    """Dummy dataset for testing."""

    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


class TestSubset:
    def test_subset_indexing(self) -> None:
        """Test Subset indexing."""
        data = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        dataset = DummyDataset(data)
        subset = Subset(dataset, [0, 2, 4, 6, 8])

        assert len(subset) == 5
        assert subset[0] == 0
        assert subset[1] == 2
        assert subset[2] == 4
        assert subset[3] == 6
        assert subset[4] == 8

    def test_subset_with_tensor_dataset(self) -> None:
        """Test Subset with TensorDataset."""
        features = Tensor([[i] for i in range(10)])
        dataset = TensorDataset(features)
        subset = Subset(dataset, [0, 2, 4])

        assert len(subset) == 3
        assert subset[0].numpy().item() == 0
        assert subset[1].numpy().item() == 2
        assert subset[2].numpy().item() == 4

    def test_subset_repr(self) -> None:
        """Test Subset representation."""
        data = [0, 1, 2]
        dataset = DummyDataset(data)
        subset = Subset(dataset, [0, 1])

        assert repr(subset) == "Subset(len=2)"


class TestRandomSplit:
    def test_random_split_sizes(self) -> None:
        """Test random split produces correct sizes."""
        data = [i for i in range(100)]
        dataset = DummyDataset(data)

        train_dataset, val_dataset = random_split(dataset, train_ratio=0.8, seed=42)

        assert len(train_dataset) == 80
        assert len(val_dataset) == 20

    def test_random_split_no_overlap(self) -> None:
        """Test random split has no overlap."""
        data = [i for i in range(100)]
        dataset = DummyDataset(data)

        train_dataset, val_dataset = random_split(dataset, train_ratio=0.8, seed=42)

        train_indices = set(train_dataset.indices)
        val_indices = set(val_dataset.indices)

        assert len(train_indices.intersection(val_indices)) == 0

    def test_random_split_reproducibility(self) -> None:
        """Test random split is reproducible with same seed."""
        data = [i for i in range(100)]
        dataset = DummyDataset(data)

        train1, val1 = random_split(dataset, train_ratio=0.8, seed=42)
        train2, val2 = random_split(dataset, train_ratio=0.8, seed=42)

        assert train1.indices == train2.indices
        assert val1.indices == val2.indices

    def test_random_split_different_seeds(self) -> None:
        """Test random split differs with different seeds."""
        data = [i for i in range(100)]
        dataset = DummyDataset(data)

        train1, val1 = random_split(dataset, train_ratio=0.8, seed=42)
        train2, val2 = random_split(dataset, train_ratio=0.8, seed=43)

        assert train1.indices != train2.indices
        assert val1.indices != val2.indices

    def test_random_split_invalid_ratio(self) -> None:
        """Test random split with invalid ratio."""
        data = [i for i in range(100)]
        dataset = DummyDataset(data)

        with pytest.raises(ValueError, match="train_ratio must be between 0 and 1"):
            random_split(dataset, train_ratio=1.5)

        with pytest.raises(ValueError, match="train_ratio must be between 0 and 1"):
            random_split(dataset, train_ratio=0.0)

        with pytest.raises(ValueError, match="train_ratio must be between 0 and 1"):
            random_split(dataset, train_ratio=-0.1)

    def test_random_split_small_dataset(self) -> None:
        """Test random split with small dataset."""
        data = [0, 1, 2, 3, 4]
        dataset = DummyDataset(data)

        train_dataset, val_dataset = random_split(dataset, train_ratio=0.6, seed=42)

        assert len(train_dataset) == 3
        assert len(val_dataset) == 2
        assert len(train_dataset) + len(val_dataset) == len(dataset)
