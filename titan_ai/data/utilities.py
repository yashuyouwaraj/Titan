"""Dataset utilities including Subset and random_split."""

import random
from typing import Any, Sequence

from titan_ai.data.dataset import Dataset


class Subset(Dataset):
    """Subset of a dataset at specified indices.

    Args:
        dataset: The dataset to subset.
        indices: Indices to include in the subset.

    Example:
        >>> full_dataset = TensorDataset(features, targets)
        >>> train_indices = [0, 1, 2, 3]
        >>> train_dataset = Subset(full_dataset, train_indices)
    """

    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = indices

    def __getitem__(self, index: int) -> Any:
        """Get a sample at the given index in the subset.

        Args:
            index: Index in the subset.

        Returns:
            Sample from the underlying dataset.
        """
        return self.dataset[self.indices[index]]

    def __len__(self) -> int:
        """Return the number of samples in the subset."""
        return len(self.indices)


def random_split(
    dataset: Dataset,
    train_ratio: float = 0.8,
    seed: int | None = None,
) -> tuple[Subset, Subset]:
    """Randomly split a dataset into train and validation subsets.

    Args:
        dataset: The dataset to split.
        train_ratio: Fraction of data to use for training (default: 0.8).
        seed: Random seed for reproducibility (default: None).

    Returns:
        Tuple of (train_dataset, validation_dataset).

    Raises:
        ValueError: If train_ratio is not between 0 and 1.

    Example:
        >>> dataset = TensorDataset(features, targets)
        >>> train_dataset, val_dataset = random_split(dataset, train_ratio=0.8, seed=42)
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")

    dataset_size = len(dataset)
    train_size = int(dataset_size * train_ratio)
    val_size = dataset_size - train_size

    # Generate random indices
    rng = random.Random(seed)
    indices = list(range(dataset_size))
    rng.shuffle(indices)

    # Split indices
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    return train_dataset, val_dataset
