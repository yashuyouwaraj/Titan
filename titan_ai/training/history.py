"""Training history for storing metrics across epochs."""

from typing import Any


class History:
    """Stores training and validation metrics across epochs.

    Args:
        history: Optional initial history dictionary. List values are copied;
            scalar values start a new one-element series.

    Example:
        >>> history = History()
        >>> history["train_loss"] = 1.0
        >>> history["val_loss"] = 0.8
    """

    def __init__(self, history: dict[str, Any] | None = None) -> None:
        self._history: dict[str, list[Any]] = {}
        if history is not None:
            for key, value in history.items():
                if isinstance(value, list):
                    self._history[key] = value.copy()
                else:
                    self._history[key] = [value]

    def __setitem__(self, key: str, value: Any) -> None:
        """Append a metric value for the current epoch."""
        if key not in self._history:
            self._history[key] = []
        self._history[key].append(value)

    def __getitem__(self, key: str) -> list[Any]:
        """Return the recorded series for a metric."""
        return self._history.get(key, [])

    def keys(self) -> list[str]:
        """Return all metric keys."""
        return list(self._history.keys())

    def to_dict(self) -> dict[str, list[Any]]:
        """Return the history as a dictionary."""
        return {k: v.copy() for k, v in self._history.items()}

    def clear(self) -> None:
        """Clear all history."""
        self._history.clear()

    def __repr__(self) -> str:
        return f"History(keys={self.keys()})"
