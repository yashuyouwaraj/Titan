"""TensorDataset for pairing feature and target tensors."""

from typing import TYPE_CHECKING, Tuple

from titan_ai.data.dataset import Dataset

if TYPE_CHECKING:
    from titan_ai.tensor.core.tensor import Tensor


class TensorDataset(Dataset):
    """Dataset wrapping one or more Tensors.

    Each sample is retrieved by indexing tensors along the first dimension.

    Args:
        *tensors: One or more Tensors to wrap. The first dimension is the sample dimension.

    Example:
        >>> features = Tensor([[1.0, 2.0], [3.0, 4.0]])
        >>> targets = Tensor([0, 1])
        >>> dataset = TensorDataset(features, targets)
        >>> dataset[0]
        (Tensor([1.0, 2.0]), Tensor(0))
    """

    def __init__(self, *tensors: "Tensor") -> None:
        if len(tensors) == 0:
            raise ValueError("TensorDataset requires at least one Tensor")

        # Validate all tensors have the same first dimension
        first_size = tensors[0].shape[0]
        for i, tensor in enumerate(tensors):
            if tensor.shape[0] != first_size:
                raise ValueError(
                    f"Tensor at index {i} has size {tensor.shape[0]} "
                    f"but expected {first_size}"
                )

        self.tensors = tensors

    def __getitem__(self, index: int) -> "Tensor | Tuple[Tensor, ...]":
        """Get a sample at the given index.

        Args:
            index: Index of the sample to retrieve.

        Returns:
            If one Tensor is provided, returns that Tensor.
            If multiple Tensors are provided, returns a tuple of Tensors.
        """
        if len(self.tensors) == 1:
            sample = self.tensors[0][index]
            # If scalar indexing returned a Python scalar, wrap it back
            if not hasattr(sample, "shape"):
                from titan_ai.tensor import Tensor

                sample = Tensor([sample])
            return sample
        samples = []
        for tensor in self.tensors:
            sample = tensor[index]
            # If scalar indexing returned a Python scalar, wrap it back
            if not hasattr(sample, "shape"):
                from titan_ai.tensor import Tensor

                sample = Tensor([sample])
            samples.append(sample)
        return tuple(samples)

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return self.tensors[0].shape[0]
