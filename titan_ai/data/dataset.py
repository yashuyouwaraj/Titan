"""Base Dataset abstraction for Titan AI."""

from abc import ABC, abstractmethod
from typing import Any


class Dataset(ABC):
    """Abstract base class for all datasets.

    A dataset represents a collection of samples that can be indexed.
    Subclasses should implement __len__ and __getitem__.

    Example:
        class MyDataset(Dataset):
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx]
    """

    @abstractmethod
    def __getitem__(self, index: int) -> Any:
        """Get a sample at the given index.

        Args:
            index: Index of the sample to retrieve.

        Returns:
            The sample at the given index. Can be a Tensor, tuple, or any other structure.
        """
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of samples in the dataset.

        Returns:
            Number of samples.
        """
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(len={len(self)})"
