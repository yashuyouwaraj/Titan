"""Tests for Dataset base class."""

import pytest

from titan_ai.data.dataset import Dataset


class DummyDataset(Dataset):
    """Dummy dataset for testing."""

    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return len(self.data)


class TestDataset:
    def test_dataset_indexing(self) -> None:
        """Test dataset indexing."""
        data = [1, 2, 3, 4, 5]
        dataset = DummyDataset(data)

        assert dataset[0] == 1
        assert dataset[2] == 3
        assert dataset[4] == 5

    def test_dataset_length(self) -> None:
        """Test dataset length."""
        data = [1, 2, 3, 4, 5]
        dataset = DummyDataset(data)

        assert len(dataset) == 5

    def test_dataset_repr(self) -> None:
        """Test dataset representation."""
        data = [1, 2, 3]
        dataset = DummyDataset(data)

        assert repr(dataset) == "DummyDataset(len=3)"

    def test_abstract_methods(self) -> None:
        """Test that Dataset is abstract."""
        with pytest.raises(TypeError):
            Dataset()
