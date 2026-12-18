"""Training package for Titan AI.

Only the components that are implemented and tested are exported here. The
Trainer, callbacks, checkpointing, and metric helpers planned for the next
milestone will be added to this namespace as they land; importing them here
before they exist would break ``import titan_ai.training``.
"""

from titan_ai.training.history import History

__all__ = ["History"]
