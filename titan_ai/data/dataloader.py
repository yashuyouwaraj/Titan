"""DataLoader for batching and iterating over datasets."""

import random
from typing import TYPE_CHECKING, Any, Callable, Iterator, List

from titan_ai.data.dataset import Dataset

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


def default_collate(batch: List[Any]) -> Any:
    """Default collate function that batches samples.

    Args:
        batch: List of samples from the dataset.

    Returns:
        Batched samples. If samples are Tensors, returns a stacked Tensor.
        If samples are tuples, returns a tuple of batched components.
    """
    if not batch:
        raise ValueError("Cannot collate an empty batch")

    # Check if samples are tuples
    if isinstance(batch[0], tuple):
        # Collate each component separately
        num_components = len(batch[0])
        collated = []
        for i in range(num_components):
            component_batch = [sample[i] for sample in batch]
            collated.append(default_collate(component_batch))
        return tuple(collated)

    # Check if samples are Tensors or have numpy method
    if hasattr(batch[0], "numpy"):
        # Stack tensors along new dimension
        import numpy as np

        from titan_ai.tensor import Tensor

        numpy_batch = np.stack([sample.numpy() for sample in batch])
        return Tensor(numpy_batch)

    # Check if samples are lists (e.g., from Tensor indexing)
    if isinstance(batch[0], list):
        import numpy as np

        from titan_ai.tensor import Tensor

        numpy_batch = np.stack([np.array(sample) for sample in batch])
        return Tensor(numpy_batch)

    # Default: return as list
    return batch


class DataLoader:
    """Data loader that batches and shuffles data from a Dataset.

    Args:
        dataset: Dataset to load data from.
        batch_size: Number of samples per batch. Default: 1.
        shuffle: Whether to shuffle the data. Default: False.
        drop_last: Whether to drop the last incomplete batch. Default: False.
        collate_fn: Function to collate samples into a batch. Default: default_collate.
        seed: Random seed for reproducibility. Default: None.

    Example:
        >>> dataset = TensorDataset(features, targets)
        >>> loader = DataLoader(dataset, batch_size=32, shuffle=True)
        >>> for batch_features, batch_targets in loader:
        ...     # Training step
        ...     pass
    """

    def __init__(
        self,
        dataset: Dataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        collate_fn: Callable[[List[Any]], Any] = default_collate,
        seed: int | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.collate_fn = collate_fn
        self.seed = seed

        # Initialize random state
        self._rng = random.Random(seed)

    def __iter__(self) -> Iterator[Any]:
        """Iterate over batches of data."""
        indices = list(range(len(self.dataset)))

        if self.shuffle:
            self._rng.shuffle(indices)

        # Process batches
        for start_idx in range(0, len(indices), self.batch_size):
            end_idx = start_idx + self.batch_size
            batch_indices = indices[start_idx:end_idx]

            # Check if we should drop this batch
            if len(batch_indices) < self.batch_size and self.drop_last:
                continue

            # Collect samples
            batch = [self.dataset[idx] for idx in batch_indices]

            # Collate into batch
            yield self.collate_fn(batch)

    def __len__(self) -> int:
        """Return the number of batches per epoch."""
        dataset_size = len(self.dataset)
        if self.drop_last:
            return dataset_size // self.batch_size
        return (dataset_size + self.batch_size - 1) // self.batch_size

    def __repr__(self) -> str:
        return (
            f"DataLoader(dataset={self.dataset}, batch_size={self.batch_size}, "
            f"shuffle={self.shuffle}, drop_last={self.drop_last})"
        )
