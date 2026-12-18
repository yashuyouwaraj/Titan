"""Titan AI Neural Network Module."""

from titan_ai.nn.activations.functional import gelu, relu, sigmoid, tanh
from titan_ai.nn.init.initialization import (
    constant_,
    kaiming_normal_,
    kaiming_uniform_,
    normal_,
    ones_,
    uniform_,
    xavier_normal_,
    xavier_uniform_,
    zeros_,
)
from titan_ai.nn.layers.linear import Linear
from titan_ai.nn.losses.functional import (
    binary_cross_entropy_loss,
    cross_entropy_loss,
    mse_loss,
)
from titan_ai.nn.module import Module
from titan_ai.nn.parameter import Parameter

__all__ = [
    # Core
    "Module",
    "Parameter",
    # Layers
    "Linear",
    # Activations
    "relu",
    "sigmoid",
    "tanh",
    "gelu",
    # Losses
    "mse_loss",
    "binary_cross_entropy_loss",
    "cross_entropy_loss",
    # Initialization
    "uniform_",
    "normal_",
    "zeros_",
    "ones_",
    "constant_",
    "xavier_uniform_",
    "xavier_normal_",
    "kaiming_uniform_",
    "kaiming_normal_",
]
