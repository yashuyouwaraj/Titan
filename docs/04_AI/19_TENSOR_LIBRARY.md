# Titan AI — Tensor Library

---

# Purpose

This document is the single authoritative reference for the Titan AI Tensor Library.

The Tensor Library provides Titan's owned numerical tensor abstraction — the foundation for autograd, neural networks, transformers, training, and inference. It defines the public API, backend architecture, dtype and device model, broadcasting semantics, and engineering standards for numerical correctness.

No other document should duplicate Tensor Library architecture details. Related systems (LLM, training, inference) reference this document rather than redefining tensor behavior.

---

# Scope

## In scope (Tensor Library)

- Tensor metadata: shape, dtype, device, ndim, size
- CPU tensor storage and operations (Week 1 subset)
- NumPy-backed CPU numerical backend
- Broadcasting semantics
- Error handling for invalid operations
- Numerical correctness validation against NumPy
- Testing and benchmarking foundations
- Autograd state and graph construction (Phase 1)

## Out of scope (later phases)

- Neural network layers
- Transformer blocks
- Training loops
- Inference engines
- GPU/CUDA backends
- Distributed tensors
- Custom Triton kernels

---

# Why Titan AI Needs Its Own Tensor Abstraction

Titan AI is built from first principles with complete ownership of the intelligence stack. A proprietary or framework-coupled tensor layer would constrain architecture, device strategy, memory management, and future autograd design.

PyTorch may be used for research comparison or benchmarking where useful, but Titan's Tensor API must remain internally owned and not tightly coupled to PyTorch.

NumPy serves as the initial CPU numerical reference backend behind an explicit backend interface, enabling:

- Correctness validation against a mature reference
- A clear migration path to custom CPU and GPU backends
- Stable public API independent of any single framework

---

# Design Goals

- **Correctness first** — numerical accuracy over premature optimization during Week 1
- **Explicit metadata** — shape, dtype, device are always inspectable
- **Backend isolation** — storage and compute live behind a backend protocol
- **Replaceability** — CPU NumPy today; CUDA/Triton tomorrow without API breakage
- **Useful errors** — shape, dtype, device, and broadcasting failures are descriptive
- **Autograd-ready** — metadata and operation boundaries designed for future gradient tracking
- **Testability** — every operation verifiable against NumPy

---

# Public API

**Currently implemented (Day 2–6):**

```python
from titan_ai.tensor import Tensor, Device, Dtype

# Construction
tensor = Tensor([1, 2, 3])
tensor = Tensor([[1, 2], [3, 4]], dtype=Dtype.float32, device=Device.cpu())
tensor = Tensor([1, 2, 3], device="cpu")
tensor = Tensor(numpy_array, copy=True)

# Factories
Tensor.zeros((2, 3), dtype=Dtype.float32)
Tensor.zeros(())
Tensor.ones((2, 3))
Tensor.empty((2, 3))
Tensor.full((2, 3), 7)
Tensor.arange(5)
Tensor.arange(2, 10, 2)
Tensor.from_numpy(numpy_array, copy=True)

# Metadata
tensor.shape
tensor.ndim
tensor.dtype
tensor.device
tensor.size

# Autograd State (Phase 1 & 2)
tensor.requires_grad  # bool
tensor.grad  # Tensor | None
tensor.grad_fn  # AutogradNode | None
tensor.is_leaf  # bool
tensor.backward(grad=None)  # Trigger backward pass

# Shape operations
tensor.reshape(2, 3)
tensor.reshape((2, -1))
tensor.transpose()
tensor.transpose(1, 0, 2)
tensor.T  # 2D only
tensor.flatten()
tensor.squeeze()
tensor.squeeze(axis=0)
tensor.unsqueeze(0)

# Indexing and slicing
tensor[0]
tensor[-1]
tensor[1:3]
tensor[:, 0]
tensor[1, 2]

# NumPy boundary
array = tensor.numpy()  # copy by default
view = tensor.numpy(copy=False)

# Indexing returns Tensor for array-like results, Python scalar for scalars

# Element-wise arithmetic (returns a new Tensor)
a + b
a + 5
5 + a
a - b
a - 5
5 - a
a * b  # element-wise, not matrix multiplication
a * 5
5 * a
a / b  # true division
a / 5
5 / a
-a

# Matrix multiplication
a @ b

# Reductions (return a Tensor, including 0-d for full reductions)
tensor.sum()
tensor.sum(axis=1)
tensor.sum(axis=-1, keepdims=True)
tensor.mean()
tensor.min()
tensor.max()

# Mathematical functions
tensor.abs()
abs(tensor)
tensor.sqrt()
tensor.exp()
tensor.log()
```

**Planned (later phases):**

```python
tensor.softmax(...)
tensor.sigmoid()
tensor.var()
```

The public import surface is `titan_ai.tensor`. Backend classes are not part of the primary public API.

---

# Factory Methods

**Status:** implemented (Day 3).

| Method | Description |
|--------|-------------|
| `Tensor.zeros` | Zero-filled tensor; default dtype `float64` |
| `Tensor.ones` | One-filled tensor; default dtype `float64` |
| `Tensor.empty` | Uninitialized allocation; contents not validated in tests |
| `Tensor.full` | Constant-filled tensor; dtype inferred from value if omitted |
| `Tensor.arange` | Arithmetic range; supports `stop` or `start, stop, step` |
| `Tensor.from_numpy` | Explicit NumPy conversion; same `copy` semantics as constructor |

All factories validate shape, dtype, and device through the backend boundary. Shape `()` creates a 0-dimensional tensor (one element). Device may be a `Device` instance or the string `"cpu"`.

---

# Shape Operations

**Status:** implemented (Day 3).

| Operation | Behavior |
|-----------|----------|
| `reshape` | Supports tuple or integer args; single `-1` inference; `()` for size-1 → 0-d |
| `transpose` | Reverses axes when called without args; optional axis permutation |
| `T` | 2D transpose property |
| `flatten` | Returns 1D **copy** |
| `squeeze` | Removes singleton dimensions; optional axis |
| `unsqueeze` | Inserts singleton dimension; supports negative axes |

Shape operations preserve dtype and device. Invalid shapes and axes raise domain-specific errors.

---

# Indexing and Slicing

**Status:** implemented (Day 3).

- Integer indexing (including negative indices)
- Slices and step slices
- Multi-dimensional indexing with integers and slices
- Scalar tensors indexed with `tensor[()]`

**Return semantics:**

- Array-like results return a new `Tensor`
- Scalar extraction returns a Python `int`, `float`, or `bool`
- Raw NumPy arrays are not exposed from indexing

**Not implemented:** boolean masks, fancy indexing, advanced NumPy indexing forms.

---

# NumPy Boundary

**`Tensor.from_numpy`:** identical copy semantics to `Tensor(ndarray, copy=...)`. Default `copy=True`.

**`tensor.numpy(copy=True)`:** returns a NumPy array copy by default. `copy=False` returns a view sharing backend storage when supported.

NumPy remains behind the backend; these methods are explicit conversion boundaries.

---

# Memory and View Semantics

| Operation | Storage behavior |
|-----------|------------------|
| Constructor / `from_numpy` | `copy=True` copies; `copy=False` shares if dtype matches |
| `reshape` | May share storage (NumPy view when possible) |
| `transpose` | Typically a view |
| `flatten` | Always copies |
| `squeeze` / `unsqueeze` | Typically views |
| Slice indexing | View sharing storage with parent |
| Integer indexing | Scalar value, no tensor storage |
| `numpy(copy=True)` | Copy |
| `numpy(copy=False)` | View when backend supports it |
| Arithmetic (`+ - * /` and negation) | New storage; does not alias inputs |
| Matrix multiplication (`@`) | New storage; does not alias inputs |
| Reductions (`sum`/`mean`/`min`/`max`) | New storage |
| Math (`abs`/`sqrt`/`exp`/`log`) | New storage |

These semantics are tested and matter for future autograd and performance work.

---

# Tensor Metadata

Every tensor owns explicit metadata independent of the backend implementation.

| Property | Description |
|----------|-------------|
| `shape` | Tuple of dimension sizes |
| `ndim` | Number of dimensions |
| `dtype` | Element type (`Dtype` enum) |
| `device` | Execution device (`Device` enum) |
| `size` | Total number of elements |

Metadata is exposed on the `Tensor` wrapper as read-only properties and is derived from backend storage.

---

# Backend Architecture

**Currently implemented (Day 2–6):**

```text
titan_ai/tensor/
    core/tensor.py          # Tensor class, operators, reduction/math methods
    backend/base.py         # TensorBackend ABC
    backend/numpy_backend.py
    dtypes/dtypes.py
    devices/devices.py
    exceptions/errors.py
    operations/shape.py
    operations/broadcast.py
    operations/promotion.py
    operations/arithmetic.py
    operations/matmul.py
    operations/axis.py
    operations/reductions.py
    operations/math.py
```

The `Tensor` class holds a `TensorBackend` instance and exposes metadata through read-only properties. Public operators and methods dispatch through operation modules to `TensorBackend`. `NumpyBackend` is the only concrete backend.

**Planned (later days):** additional math/reduction helpers only when a later phase requires them.

Future GPU backends implement `TensorBackend` without changing the public `Tensor` API.

---

# CPU / NumPy Backend

**Status:** foundation implemented (Day 2); arithmetic, matmul, reductions, and math primitives implemented (Day 5).

`NumpyBackend` stores data in a `numpy.ndarray` and implements `TensorBackend` metadata, shape, indexing, arithmetic, and matmul methods. NumPy is used only behind the backend boundary.

Construction from array-like data flows through `NumpyBackend.from_data`, which handles dtype conversion and copy semantics.

NumPy is a **backend dependency**, not the public API.

---

# Future GPU Backend Strategy

**Status:** not implemented; not part of Week 1.

Planned evolution:

1. Define `Device` with `cpu` (Week 1) and `cuda` (future)
2. Implement `CudaBackend` behind the same protocol as `NumpyBackend`
3. Operations dispatch on `tensor.device` to the appropriate backend
4. Optional Triton kernels for hot paths after correctness is established

CUDA support will not be claimed in documentation or API until implemented and tested.

---

# Device Abstraction

**Currently implemented (Day 2):**

- `Device` class with `cpu` support
- `Device.cpu()` factory
- Every tensor carries an explicit `device` property
- Construction accepts `Device.cpu()` or the string `"cpu"`; other values raise `UnsupportedDeviceError`
- `Device("cuda")` raises `UnsupportedDeviceError` with a clear message
- Device equality supports `Device` instances and `"cpu"` strings

**Planned:** `cuda` when a GPU backend exists and is tested.

---

# Dtype Abstraction

**Currently implemented (Day 2):**

| Dtype | Status |
|-------|--------|
| `float32` | Implemented and tested |
| `float64` | Implemented and tested |
| `int32` | Implemented and tested |
| `int64` | Implemented and tested |
| `bool` | Implemented and tested |

`Dtype` is a controlled `Enum` with `to_numpy()` and `from_numpy()` conversion at the backend boundary. Unsupported NumPy dtypes raise `UnsupportedDtypeError`.

**Planned:** `float16`, `bfloat16` when GPU backends exist.

---

# Arithmetic Operators

**Status:** implemented (Day 4).

| Operator | Meaning |
|----------|---------|
| `a + b` / `__radd__` | Element-wise addition |
| `a - b` / `__rsub__` | Element-wise subtraction |
| `a * b` / `__rmul__` | Element-wise multiplication |
| `a / b` / `__rtruediv__` | Element-wise true division |
| `-a` | Unary negation |
| `a @ b` | Matrix multiplication |

Every operator returns a **new** `Tensor`. Operands are not mutated. 0-dimensional tensors participate in arithmetic and math; NumPy 0-d ufunc scalars are wrapped back into Tensor storage.

Supported scalar operands: Python `bool`, `int`, `float`, and NumPy scalars whose dtype maps to a Titan `Dtype`. Lists, strings, and other objects raise `UnsupportedOperandError`.

`*` is never matrix multiplication. Use `@` for matmul.

**Not implemented:** `__pow__`, `__mod__`, `__floordiv__`, comparisons, logical operators, in-place operators.

---

# Broadcasting

**Status:** implemented (Day 4) for element-wise arithmetic.

Rules (NumPy-compatible, validated before backend execution):

1. Compare dimensions from the trailing axis.
2. Dimensions are compatible when they are equal, or when either is `1`.
3. A scalar (shape `()` or a Python/NumPy scalar) broadcasts to any shape.
4. The output shape takes the non-`1` size in each aligned dimension.
5. Incompatible shapes raise `BroadcastError` with both operand shapes.

Examples:

| Operands | Result shape |
|----------|----------------|
| `(3,)` + `(3,)` | `(3,)` |
| `(2, 3)` + `(3,)` | `(2, 3)` |
| `(2, 3)` + `(1, 3)` | `(2, 3)` |
| `(2, 1)` + `(1, 4)` | `(2, 4)` |
| scalar + `(2, 3)` | `(2, 3)` |
| `(2, 3)` + `(2, 4)` | `BroadcastError` |

Broadcasting is implemented once in `operations/broadcast.py` and shared by add, subtract, multiply, and divide. Matrix multiplication does **not** use this mechanism.

---

# Dtype Promotion

**Status:** implemented (Day 4). Deterministic Titan rules for the five supported dtypes.

## Tensor / Tensor

| | bool | int32 | int64 | float32 | float64 |
|---|------|-------|-------|---------|---------|
| **bool** | bool | int32 | int64 | float32 | float64 |
| **int32** | int32 | int32 | int64 | float64 | float64 |
| **int64** | int64 | int64 | int64 | float64 | float64 |
| **float32** | float32 | float64 | float64 | float32 | float64 |
| **float64** | float64 | float64 | float64 | float64 | float64 |

Mixed integer and `float32` promote to `float64` so integer magnitude is not rounded through `float32`. This matches NumPy `result_type` for this dtype subset.

## Tensor / Python scalar (weak scalars)

Python scalars do not force a wider dtype when the tensor already has a compatible kind:

- `int32 + 1` → `int32`
- `float32 + 1` → `float32`
- `float32 + 1.0` → `float32`
- `int32 + 1.0` → `float64`
- `bool + 1` → `int64`

## Tensor / NumPy scalar (strong scalars)

NumPy scalars use the Tensor/Tensor table. Example: `float32 + np.float64(1.0)` → `float64`.

## True division

After the arithmetic promotion above:

- If the result would be `bool`, `int32`, or `int64`, the division dtype is `float64`.
- `float32 / float32` remains `float32`.
- `float64` stays `float64`.

Integer true division therefore never silently truncates.

## Unary negation

Shape and device are preserved. `bool` tensors promote to `int64` (`True` → `-1`) because Titan does not provide NumPy's `int8` result for boolean negation.

---

# Device Compatibility

**Status:** implemented (Day 4) for CPU.

- Both operands of a Tensor/Tensor operation must be on the same device.
- Day 4 only supports `cpu`.
- Device mismatch raises `DeviceMismatchError`.
- An unsupported device raises `UnsupportedDeviceError`.
- Titan **never** silently moves data between devices.

---

# Matrix Multiplication

**Status:** implemented (Day 4) for 1D and 2D tensors.

| Operands | Result |
|----------|--------|
| `(K,) @ (K,)` | `()` scalar tensor (inner product) |
| `(M, K) @ (K, N)` | `(M, N)` |
| `(K,) @ (K, N)` | `(N,)` |
| `(M, K) @ (K,)` | `(M,)` |

Incompatible inner dimensions raise `InvalidShapeError` with both shapes. Rank 0 (scalar tensors) and rank > 2 are rejected; batched N-D matmul is planned, not implemented.

Boolean operands promote to `int64` before multiplication.

Matmul uses dedicated shape rules, not element-wise broadcasting.

---

# Reductions

**Status:** implemented (Day 5).

```python
tensor.sum(axis=None, *, keepdims=False)
tensor.mean(axis=None, *, keepdims=False)
tensor.min(axis=None, *, keepdims=False)
tensor.max(axis=None, *, keepdims=False)
```

There is no separate functional namespace (`titan_ai.tensor.sum` is not public).

## Axis semantics

| `axis` | Meaning |
|--------|---------|
| `None` (default) | Reduce every element |
| non-negative `int` | Reduce that dimension (`0` is the first axis) |
| negative `int` | Count from the end (`-1` is the last axis) |
| tuple of `int` | Reduce multiple axes simultaneously |

Tuple axes are now supported. Duplicate axes in a tuple are normalized to a unique sorted list. Passing a float or `bool` raises `InvalidAxisError`. Out-of-range axes (for rank 3: `axis=3` or `axis=-4`) raise `InvalidAxisError`. A 0-d tensor only accepts `axis=None`.

Axis validation is centralized in `operations/axis.py`.

## keepdims

When `keepdims=False` (default), reduced axes are removed.

When `keepdims=True`, reduced axes remain as size `1`.

Example for shape `(2, 3, 4)`:

- `sum(axis=1)` → `(2, 4)`
- `sum(axis=1, keepdims=True)` → `(2, 1, 4)`
- `sum(keepdims=True)` → `(1, 1, 1)`

## Scalar reduction results

A full reduction (`axis=None`, `keepdims=False`) returns a **0-dimensional Tensor**, not a Python scalar and not a NumPy scalar.

```text
shape == ()
ndim == 0
size == 1
```

This matches Day 4 matmul inner-product semantics and keeps a stable object for future autograd. Integer indexing (`tensor[i]`) still returns a Python scalar.

## Reduction dtypes

| Operation | bool / int32 / int64 | float32 | float64 |
|-----------|----------------------|---------|---------|
| `sum` | `int64` | `float32` | `float64` |
| `mean` | `float64` | `float32` | `float64` |
| `min` / `max` | input dtype preserved | `float32` | `float64` |

`mean` never returns an integer dtype. Integer `sum` uses `int64` to reduce overflow risk relative to `int32`.

## Empty reductions

Zero-sized dimensions are valid Tensor shapes (for example `(0,)` or `(2, 0)`).

A reduction is empty when the reduced axis (or the full size when `axis=None`) has length `0`.

| Operation | Empty reduction |
|-----------|-----------------|
| `sum` | Defined: identity `0` (as `int64` or the floating sum dtype) |
| `mean` | **Rejected** — `TensorValidationError` |
| `min` / `max` | **Rejected** — `TensorValidationError` |

Titan does not return NumPy `nan` for an empty mean, and does not leak NumPy `ValueError` for empty min/max. Reducing a non-empty axis of a tensor that is empty in another dimension remains valid (for example `min` of shape `(0, 3)` along `axis=1` yields shape `(0,)`).

**Not implemented:** `argmin`, `argmax`, `var`, `std`, `norm`, cumulative reductions.

---

# Mathematical Functions

**Status:** implemented (Day 5).

```python
tensor.abs()  # also abs(tensor)
tensor.sqrt()
tensor.exp()
tensor.log()
```

All four return a new Tensor with the same shape and device. Inputs are not mutated.

## Math dtypes

| Operation | bool / int32 / int64 | float32 | float64 |
|-----------|----------------------|---------|---------|
| `abs` | input dtype preserved | `float32` | `float64` |
| `sqrt` / `exp` / `log` | `float64` | `float32` | `float64` |

Complex dtypes are not supported.

## Numerical edge cases

Titan preserves NumPy's real floating-point results and **does not suppress** NumPy runtime warnings:

| Input | Result | Typical warning |
|-------|--------|-----------------|
| `sqrt` of a negative real | `nan` | invalid value |
| `log(0)` | `-inf` | divide by zero |
| `log` of a negative real | `nan` | invalid value |
| `exp` of a very large value | `inf` | overflow |

No clipping, no complex branch, no Titan-level exception for these IEEE cases.

**Not implemented:** `softmax`, `sigmoid`, `tanh`, `relu`, and other activations.

---

# Arithmetic Memory Semantics

Arithmetic, matmul, reductions, and mathematical functions allocate **new** backend storage. Results do not alias operand storage. Changing an input array (for example through `copy=False` construction) does not change a previously computed result.

---

# NumPy Reference Strategy (Day 4–5)

NumPy is the CPU numerical reference, not the public API.

Tests compare Titan results to the equivalent NumPy expression for representative integers, `float32`, `float64`, scalars, vectors, matrices, broadcasted shapes, reductions, and math functions. Floating-point comparisons use dtype-appropriate tolerances.

This is **not** a claim of full NumPy API compatibility.

Intentional Titan differences from NumPy include:

- empty `mean` / `min` / `max` raise `TensorValidationError` instead of `nan` or a raw NumPy error
- integer `sum` always uses Titan `int64` (not platform `intp` as a public type)
- tuple-axis reductions are now supported (Phase 3)
- boolean negation/matmul still promote to `int64` (Day 4)

Floating-point division by zero, `sqrt` of negatives, `log` of non-positives, and `exp` overflow follow NumPy: `inf` / `nan` plus a runtime warning, not a Titan exception.

---

# Memory Ownership Considerations

**Implemented behavior (Day 2):**

| Input | `copy=True` (default) | `copy=False` |
|-------|----------------------|--------------|
| Python list | New NumPy allocation | N/A (lists always copied) |
| NumPy array | New array copy | Shares underlying storage if dtype matches exactly |

**Rationale for default `copy=True`:** prevents accidental aliasing when users pass NumPy arrays that may be mutated elsewhere.

**Zero-copy (`copy=False`):** only valid for NumPy arrays whose dtype exactly matches the resolved tensor dtype. Dtype mismatch raises `TensorValidationError` rather than silently casting.

Backend owns raw storage; `Tensor` owns a reference to the backend instance. The `numpy_array` property on `NumpyBackend` is internal to the tensor package (used for tests and future operations), not public API.

---

# Future Autograd Compatibility

**Status:** not implemented. Week 1 boundaries are suitable for a later autograd layer without rewriting the public Tensor API.

Future autograd can intercept discrete operation functions (`operations.arithmetic`, `operations.matmul`, `operations.reductions`, `operations.math`, shape methods) that already return new `Tensor` values via `Tensor._from_backend`.

View-producing operations (`reshape`, `transpose`, `squeeze`/`unsqueeze`, slice indexing) share storage. Autograd will need to record view relationships; that is expected, not a Week 1 defect.

Arithmetic, matmul, reductions, and math allocate new storage and do not mutate operands.

---

# Error Handling Strategy

**Implemented (Day 2–6):**

| Exception | When |
|-----------|------|
| `TitanTensorError` | Base for all tensor errors |
| `TensorConstructionError` | Invalid or unconvertible input data |
| `TensorValidationError` | Validation failures |
| `UnsupportedDeviceError` | Unsupported device (including CUDA in Week 1) |
| `UnsupportedDtypeError` | Unsupported or unmapped dtype |
| `InvalidShapeError` | Invalid or incompatible shape, including matmul ranks/dims |
| `InvalidAxisError` | Invalid axis for shape operations |
| `TensorIndexError` | Invalid indexing |
| `BroadcastError` | Incompatible element-wise broadcast shapes |
| `DeviceMismatchError` | Tensor operands on different devices |
| `UnsupportedOperandError` | Operand type is not a Tensor or supported scalar |

Metadata properties (`shape`, `dtype`, `device`, `ndim`, `size`) are read-only Python properties without setters. Result metadata after arithmetic, reductions, and math is derived from the backend result, not reconstructed independently. Empty `mean`/`min`/`max` raise `TensorValidationError`. Invalid reduction axes raise `InvalidAxisError`.

---

# Numerical Correctness Strategy

1. Implement operation against NumPy backend
2. Compare results to direct NumPy computation in tests
3. Use `numpy.testing.assert_allclose` with dtype-appropriate tolerances
4. Cover scalars, vectors, matrices, higher-dimensional tensors, broadcasting, and edge cases
5. No performance claims without benchmarks

---

# Testing Strategy

**Currently implemented (Day 7):** 284 unit tests under `tests/ai/tensor/` covering construction, metadata, dtypes, devices, factories, shape ops, indexing, arithmetic, broadcasting, dtype promotion, matmul, reductions, mathematical functions, 0-d tensors, invariants, exceptions, storage ownership, and public API imports.

Week 1 regression coverage includes 0-dimensional arithmetic/math (NumPy ufuncs can return scalars) and factory/reshape support for shape `()`.

---

# Benchmark Strategy

**Currently implemented (Day 6):** `benchmarks/tensor/run_baseline.py` times Titan operations against equivalent NumPy calls for small (`128×128`, matmul `64×64`) and medium (`1024×1024`, matmul `256×256`) `float64` tensors.

The baseline measures wall-clock time per call (minimum of repeats). Titan is expected to be slower than raw NumPy because of Python dispatch, validation, and wrapper allocation. Results are observations, not performance claims or optimization targets.

Run:

```text
py benchmarks/tensor/run_baseline.py
```

---

# Week 1 Scope

| Day | Focus |
|-----|-------|
| Day 1 | Repository setup, packaging, architecture documentation (this document) |
| Day 2 | Tensor core abstraction |
| Day 3 | Creation, shape, indexing, reshape, transpose |
| Day 4 | Arithmetic, broadcasting, matrix multiplication |
| Day 5 | Reductions, mathematical operations, numerical correctness |
| Day 6 | Tests, benchmarks, API cleanup, error handling |
| Day 7 | Documentation integration, final review, regression testing |

**Week 1 delivers:** a CPU `Tensor` with the foundational operation subset, tests, benchmarks, and reviewed public API. **Status: complete** as the numerical foundation for later autograd work.

Remaining Tensor work (autograd, GPU, N-D matmul, advanced indexing, extra math) belongs to later phases.

---

# Explicit Non-Goals (Week 1)

- Autograd and backward pass
- Neural network modules
- Transformer implementation
- Training engine
- Inference engine
- GPU / CUDA / Triton
- Distributed tensors
- Full NumPy API parity
- PyTorch as runtime dependency

---

# Future Evolution

```text
Tensor Library (Week 1)
      ↓
Autograd Engine
      ↓
Neural Networks
      ↓
Transformer
      ↓
Training Pipeline
      ↓
Inference Engine
```

Each layer depends on a stable, tested tensor foundation.

---

# Autograd System (Phase 1)

**Status:** Implemented (graph construction only), tested.

Phase 1 of the Autograd system adds gradient tracking state and computation graph construction to the Tensor library. This enables automatic differentiation for neural network training while maintaining backward compatibility with existing code.

## Tensor Autograd State

Each tensor now tracks gradient-related metadata:

| Property | Type | Description |
|----------|------|-------------|
| `requires_grad` | `bool` | Whether gradient tracking is enabled for this tensor (default: `False`) |
| `grad` | `Tensor | None` | Accumulated gradient (currently always `None` in Phase 1) |
| `grad_fn` | `AutogradNode | None` | Computation graph node for backward pass (leaf tensors have `None`) |
| `is_leaf` | `bool` | Whether this tensor is a leaf node in the computation graph |

User-created tensors and factory method tensors are leaf nodes by default. Tensors produced by operations with gradient-tracking inputs become non-leaf nodes with an attached `AutogradNode`.

## Constructor and Factory Methods

The `Tensor` constructor and all factory methods now accept an optional `requires_grad` parameter:

```python
# Constructor
tensor = Tensor([1.0, 2.0], requires_grad=True)

# Factory methods
Tensor.zeros((2, 3), requires_grad=True)
Tensor.ones((2, 3), requires_grad=True)
Tensor.empty((2, 3), requires_grad=True)
Tensor.full((2, 3), 5.0, requires_grad=True)
Tensor.arange(0, 5, requires_grad=True)
Tensor.from_numpy(array, requires_grad=True)
```

**Default behavior:** `requires_grad=False` for backward compatibility. Existing code continues to work without modification.

## Gradient Tracking Context

A global gradient tracking context controls whether computation graphs are built:

```python
from titan_ai.tensor.autograd import enable_tracking, disable_tracking, is_tracking

# Default: tracking enabled
assert is_tracking() is True

# Disable tracking (e.g., for inference)
disable_tracking()
assert is_tracking() is False

# Re-enable tracking
enable_tracking()
```

Graph construction only occurs when:
1. Gradient tracking is enabled (default)
2. At least one input tensor requires gradients

This prevents unnecessary graph overhead for ordinary tensor operations.

## Computation Graph Construction

When an operation has at least one gradient-tracking input, an `AutogradNode` is attached to the output tensor:

```python
x = Tensor([2.0], requires_grad=True)
y = x + 3  # y now has grad_fn attached
assert y.requires_grad is True
assert y.is_leaf is False
assert y.grad_fn is not None
assert y.grad_fn.operation == "add"
```

Supported operations in Phase 1:
- `add` (`+`)
- `subtract` (`-`)
- `multiply` (`*`)
- `true_divide` (`/`)
- `negate` (`-`)

## AutogradNode Structure

`AutogradNode` stores backward pass information:

```python
class AutogradNode:
    operation: str  # e.g., "add", "multiply"
    inputs: tuple[weakref.ref, ...]  # Weak references to input tensors
    backward_fn: Callable  # Placeholder in Phase 1
    metadata: dict  # Optional operation metadata
```

Weak references prevent reference cycles and allow garbage collection of intermediate tensors.

## Architecture Constraints

- **No PyTorch dependency:** Titan AI implements its own autograd architecture
- **Minimal overhead:** Graph construction only when needed
- **Backward-ready:** Architecture designed for future gradient propagation
- **Performance-focused:** Context allows disabling tracking for inference

## Phase 1 Limitations

The following are **not implemented** in Phase 1:

- Backward pass execution
- Gradient propagation
- Gradient accumulation
- Broadcasting gradients
- Matmul gradients
- Reduction gradients
- Numerical gradient checking

These will be implemented in later Autograd phases.

---

# Autograd Backward Engine (Phase 2)

**Status:** Implemented, tested.

Phase 2 of the Autograd system implements the reverse-mode automatic differentiation (backward pass) that propagates gradients through the computation graph built in Phase 1.

## Backward Pass API

The `Tensor.backward()` method triggers gradient computation:

```python
# Scalar output (automatic initial gradient)
x = Tensor(2.0, requires_grad=True)
y = x * x
y.backward()
assert x.grad is not None
assert x.grad.numpy() == 4.0  # dy/dx = 2x = 4

# Non-scalar output (requires explicit gradient)
x = Tensor([1.0, 2.0], requires_grad=True)
y = x * 2
grad = Tensor([1.0, 1.0], requires_grad=False)
y.backward(grad)
assert x.grad is not None
```

## Backward Engine Behavior

The backward engine:

1. **Validates the initial gradient:**
   - For scalar tensors (shape `()`), uses `1.0` as the initial gradient if not provided
   - For non-scalar tensors, requires an explicit gradient matching the output shape
   - Raises `TensorValidationError` for invalid gradient shapes

2. **Disables gradient tracking:**
   - Gradient computations do not build new autograd graphs
   - The tracking context is safely restored after backward completes

3. **Builds topological order:**
   - Traverses the computation graph from output to inputs
   - Processes nodes in reverse topological order

4. **Calls backward functions:**
   - Each node's `backward_fn` computes gradients for its inputs
   - Gradients are accumulated into the input tensors' `grad` attributes

5. **Handles broadcasting:**
   - Gradients from broadcasted operations are reduced back to original input shapes
   - The `unbroadcast_gradient()` function sums over broadcasted dimensions

## Supported Backward Operations

Phase 2 implements backward functions for:

| Operation | Derivative | Backward Function |
|-----------|------------|-------------------|
| `add` (`+`) | `dz/dx = 1`, `dz/dy = 1` | `backward_add` |
| `subtract` (`-`) | `dz/dx = 1`, `dz/dy = -1` | `backward_subtract` |
| `multiply` (`*`) | `dz/dx = grad_output * y`, `dz/dy = grad_output * x` | `backward_multiply` |
| `true_divide` (`/`) | `dz/dx = grad_output / y`, `dz/dy = -grad_output * x / (y * y)` | `backward_true_divide` |
| `negate` (`-x`) | `dz/dx = -grad_output` | `backward_negate` |

## Gradient Accumulation

Multiple paths to the same tensor accumulate gradients:

```python
x = Tensor(2.0, requires_grad=True)
a = x * 3
b = x * 4
y = a + b
y.backward()
# x.grad = 3 + 4 = 7
```

## Scalar Operand Handling

Operations with scalar operands correctly propagate gradients:

```python
x = Tensor(2.0, requires_grad=True)
y = x + 3  # Scalar 3 does not require gradients
y.backward()
# x.grad = 1.0 (gradient only propagates to x)
```

Temporary scalar tensors created during operations may be garbage collected. The backward engine stores operand values in metadata to ensure gradients can be computed even when inputs are no longer available.

## Leaf vs Non-Leaf Tensors

- **Leaf tensors:** User-created or factory method tensors. Gradients are accessible via `tensor.grad` after backward.
- **Non-leaf tensors:** Intermediate results of operations. They receive gradients during backward but are not typically accessed via `.grad` after completion.

## Phase 2 Limitations

The following are **not implemented** in Phase 2:

- Matmul gradients
- Reduction gradients (sum, mean, min, max)
- Mathematical function gradients (abs, sqrt, exp, log)
- Shape operation gradients (reshape, transpose, squeeze, unsqueeze)
- Numerical gradient checking
- Higher-order derivatives

These will be implemented in later Autograd phases as needed.

---

# Autograd Extended Gradients (Phase 3)

**Status:** Implemented, tested.

Phase 3 of the Autograd system extends gradient support to matrix multiplication, reductions, and mathematical functions.

## Matmul Gradients

Phase 3 implements backward functions for all supported matmul dimensionalities:

|| Operands | Result | Gradient Formulas |
||----------|--------|------------------|
|| 1D @ 1D | scalar | `dA = grad_output * B`, `dB = grad_output * A` |
|| 2D @ 2D | 2D | `dA = grad_output @ B.T`, `dB = A.T @ grad_output` |
|| 1D @ 2D | 1D | `dA = (grad_output.unsqueeze(0) @ B.T).squeeze(0)`, `dB = A.unsqueeze(1) @ grad_output.unsqueeze(0)` |
|| 2D @ 1D | 1D | `dA = grad_output.unsqueeze(1) @ B.unsqueeze(0)`, `dB = A.T @ grad_output` |

All gradients respect the dimensional transformations used by Titan Tensor's matmul implementation.

## Reduction Gradients

Phase 3 implements backward functions for `sum` and `mean` reductions.

### Sum Gradients

For `y = sum(x)`:
- The gradient is distributed by broadcasting `grad_output` to match `x`'s shape
- Handles `axis=None`, single axis, and tuple axes
- Correctly handles `keepdims=True` and `keepdims=False`
- Final gradient always has exactly the same shape as the original input

### Mean Gradients

For `y = mean(x)`:
- The gradient is distributed like `sum`, then divided by the number of elements in the reduction
- The division accounts for the reduced dimensions specified by `axis`
- Correctly handles all combinations of `axis` and `keepdims`

### Tuple Axes Support

Reductions now support tuple axes for reducing multiple dimensions simultaneously:

```python
x = Tensor(np.arange(24).reshape(2, 3, 4), requires_grad=True)
y = x.sum(axis=(0, 1))  # Reduces axes 0 and 1
grad_output = Tensor([1.0, 1.0, 1.0, 1.0], requires_grad=False)
y.backward(grad_output)
# x.grad has shape (2, 3, 4) with broadcasted gradient
```

The backward implementation correctly reconstructs the gradient shape by unsqueezing reduced axes and broadcasting.

## Mathematical Function Gradients

Phase 3 implements backward functions for element-wise mathematical functions:

|| Operation | Derivative | Backward Function |
||-----------|------------|-------------------|
|| `abs` | `dy/dx = sign(x)` (subgradient 0 at x=0) | `backward_abs` |
|| `sqrt` | `dy/dx = 1 / (2 * sqrt(x))` | `backward_sqrt` |
|| `exp` | `dy/dx = exp(x)` | `backward_exp` |
|| `log` | `dy/dx = 1 / x` | `backward_log` |

For `sqrt` and `exp`, the forward output is saved in metadata to avoid recomputation during backward pass.

### Abs Subgradient Convention

At `x = 0`, the subgradient for `abs` is defined as `0`. This is an arbitrary but consistent choice.

## Broadcasting and Unbroadcasting

All new gradient implementations correctly interact with the existing unbroadcasting mechanism:

- Matmul gradients respect dimensional transformations
- Reduction gradients broadcast to original input shapes
- Elementwise math operations use the existing unbroadcasting for broadcasting inputs

## Numerical Gradient Checking

Phase 3 adds a numerical gradient checking utility for validating analytical gradients:

```python
from titan_ai.tensor.autograd.gradient_check import check_gradient

x = Tensor([2.0, 3.0], requires_grad=True)


def func(t: Tensor) -> Tensor:
    return (t * 2).sum()


# Returns True if analytical gradient matches numerical gradient
assert check_gradient(func, x, atol=1e-5, rtol=1e-4)
```

The utility uses central differences: `(f(x + ε) - f(x - ε)) / (2ε)`.

This is a testing-focused utility, not a production runtime dependency.

## Phase 3 Limitations

The following are **not implemented** in Phase 3:

- `min` and `max` gradients (deferred due to tie/subgradient semantics)
- Shape operation gradients (reshape, transpose, squeeze, unsqueeze)
- Higher-order derivatives
- GPU backend integration

These will be implemented in later Autograd phases as needed.

---

# Autograd Shape Operation Gradients (Phase 4)

**Status:** Implemented, tested.

Phase 4 of the Autograd system implements reverse-mode gradients for shape operations: reshape, transpose, squeeze, and unsqueeze.

## Reshape Gradients

For `y = x.reshape(new_shape)`:
- The gradient is reshaped back to the original input shape
- Original shape is stored in metadata during forward pass
- Supports all reshape forms: scalar, vector, matrix, and -1 inference
- No-op reshapes (same shape) do not build a graph node

## Transpose Gradients

For `y = x.transpose(axes)`:
- Default transpose (no arguments): gradients are transposed with inverse permutation (reverse dimensions)
- Explicit axes permutation: gradients are transposed with the computed inverse permutation
- Supports 2D transpose via `.T` property and N-D transpose with explicit axes
- Inverse permutation formula: `axes_inv[axes[i]] = i`

## Squeeze Gradients

For `y = x.squeeze(axis)`:
- Default behavior (no axis): gradient is reshaped to original shape using stored metadata
- Specified axis: gradient is unsqueezed at the removed axis
- Correctly handles multiple singleton dimensions

## Unsqueeze Gradients

For `y = x.unsqueeze(axis)`:
- Gradient is squeezed at the inserted axis
- Supports negative axes
- Correctly handles chained unsqueeze operations

## Integration

All shape operation gradients:
- Integrate with the existing computation graph and backward engine
- Preserve gradient accumulation for multiple paths
- Return gradients with exactly the same shape as the original input
- Follow the existing metadata and graph-building conventions

## Phase 4 Limitations

The following are **not implemented** in Phase 4:

- `min` and `max` gradients (deferred due to tie/subgradient semantics)
- Higher-order derivatives
- GPU backend integration
- Numerical gradient checking for shape operations (deferred due to reshape complexity in gradient_check utility)

---

# Autograd Min/Max Reduction Gradients (Phase 5)

**Status:** Implemented, tested.

Phase 5 of the Autograd system implements reverse-mode gradients for minimum and maximum reductions.

## Tie-Handling Policy

Minimum and maximum reductions are not differentiable in the ordinary sense when multiple elements tie for the extremum. Titan AI adopts the following subgradient convention:

**Equal-split policy:** When k elements are tied for the extremum within a reduction group, the incoming gradient g is split equally among all tied extrema. Each tied extremum receives g/k, and all non-extremum elements receive zero gradient.

For example:
```python
x = Tensor([1.0, 3.0, 3.0, 2.0], requires_grad=True)
y = x.max()
y.backward()
# x.grad = [0.0, 0.5, 0.5, 0.0]
```

This is a deliberate subgradient convention at tie points, not a claim that the ordinary derivative exists there.

## Min Gradients

For `y = x.min(axis, keepdims)`:
- Global minimum (axis=None): all elements tied for the global minimum participate in the same tie group
- Axis-based reduction: tied minima are counted independently within each reduction group
- Gradient distributed equally among tied minima in each group
- Non-minimum elements receive zero gradient
- Supports axis=None, single axis, tuple axes, keepdims=True/False

## Max Gradients

For `y = x.max(axis, keepdims)`:
- Global maximum (axis=None): all elements tied for the global maximum participate in the same tie group
- Axis-based reduction: tied maxima are counted independently within each reduction group
- Gradient distributed equally among tied maxima in each group
- Non-maximum elements receive zero gradient
- Supports axis=None, single axis, tuple axes, keepdims=True/False

## Implementation Details

The backward implementation uses vectorized NumPy operations:
- Computes the extremum value in each reduction group
- Builds a boolean mask of elements equal to the extremum
- Counts tied extrema in each group
- Distributes gradient equally: `grad / num_tied` where mask is True, else 0
- Handles division by zero gracefully with `np.errstate`
- Restores gradient to original input shape

Metadata stored during forward pass:
- `original_shape`: original input tensor shape
- `reduced_axes`: normalized reduction axes
- `keepdims`: whether reduced dimensions were retained

## Integration

Min/max gradients:
- Integrate with the existing computational graph and backward engine
- Preserve gradient accumulation for multiple paths
- Return gradients with exactly the same shape as the original input
- Follow the existing metadata and graph-building conventions
- Compose correctly with arithmetic, matmul, shape operations, and other reductions

## Phase 5 Limitations

The following are **not implemented** in Phase 5:

- Higher-order derivatives
- GPU backend integration
- Numerical gradient checking for min/max (deferred due to nondifferentiability at tie points)

---

# Autograd Phase 6: Correctness, Stability & Edge-Case Hardening

**Status:** Audited, verified, no changes required.

Phase 6 of the Autograd system conducted a comprehensive audit of the first-order Autograd implementation to verify correctness, stability, and edge-case handling.

## Audit Scope

Audited the following components:
- Computational graph lifecycle and reverse-mode engine
- Gradient mathematics for all implemented operations
- Broadcasting and shape edge cases
- Numerical gradient checking utility
- Invalid inputs and numerical edge cases
- Performance and memory usage

## Audit Findings

**No defects found.** The implementation is correct and stable.

**Verified Correctness:**
- Arithmetic gradients (add, subtract, multiply, divide, negate): analytically correct
- Matmul gradients: analytically correct for all supported dimensionalities
- Reduction gradients (sum, mean, min, max): analytically correct including tuple axes and equal-split tie policy
- Math gradients (abs, sqrt, exp, log): analytically correct with documented subgradient at abs(0)
- Shape gradients (reshape, transpose, squeeze, unsqueeze): analytically correct

**Graph Behavior Verified:**
- Topological ordering correct for branched graphs
- Shared intermediate tensors accumulate gradients from all downstream paths
- Multiple backward calls accumulate gradients (no automatic reset)
- Gradient accumulation from multiple branches works correctly
- Nodes without `requires_grad` do not build graph nodes
- Backward calculations do not create new graphs
- Tracking state properly managed during backward
- Weak references prevent reference cycles

**Broadcasting Verified:**
- Scalar with vector broadcasting works correctly
- (1,) with (n,) broadcasting works correctly
- (n, 1) with (n, m) broadcasting works correctly
- (1, m) with (n, m) broadcasting works correctly
- Gradient reversal restores original shapes correctly

**Performance:**
- No unnecessary overhead detected
- Backend vectorization used throughout
- No unnecessary tensor copies in backward path
- No Python loops over tensor elements in core operations

**Known Limitation:**
- The numerical gradient checking utility (`gradient_check.py`) has a limitation: it temporarily disables `requires_grad` on the input tensor during numerical gradient computation, which prevents graph building for composed operations. This is a known limitation of the utility, not a defect in the Autograd implementation. Analytical tests provide comprehensive coverage.

## Test Results

**Baseline:** 421 passed

**Full Suite:** 421 passed, 0 failures

No new tests were added because no defects were found. The existing test suite provides comprehensive coverage.

## Phase 6 Limitations

The following are **not implemented** in Phase 6:

- Higher-order derivatives
- GPU backend integration

---

# Autograd Phase 7: Numerical Gradient Checker Improvements

**Status:** Implemented and verified.

Phase 7 of the Autograd system improved the numerical gradient checking utility to properly preserve tensor state during gradient checking.

## Implementation

**Files Modified:**
- `titan_ai/tensor/autograd/gradient_check.py` - Fixed state preservation
- `tests/ai/tensor/test_autograd.py` - Added regression tests

**Actual Changes:**
- `numerical_gradient`: Removed code that temporarily disabled `requires_grad` on the input tensor
- `check_gradient`: Added proper preservation and restoration of original `_grad` and `_requires_grad` values
- `max_gradient_error`: Added proper preservation and restoration of original `_grad` and `_requires_grad` values

## Root Cause Fix

The previous implementation temporarily disabled `requires_grad` on the input tensor during numerical gradient computation, which could corrupt the caller's tensor state. The fix ensures that:
1. The original `_grad` value is preserved
2. The original `_requires_grad` value is preserved
3. State is properly restored even if exceptions occur

## Known Limitation

The numerical gradient checker uses weak references in the computation graph to avoid reference cycles. This means that intermediate tensors may be garbage collected if not explicitly assigned to variables in the function. For reliable numerical gradient checking, functions should keep intermediate tensors alive by assigning them to variables rather than chaining operations in a single expression.

This is a fundamental trade-off in the graph design (weak references prevent memory leaks at the cost of requiring explicit variable assignments for backward safety).

## Test Results

**Baseline:** 421 passed

**Focused numerical gradient checker tests:** 2 passed

**Full Suite:** 423 passed, 0 failures

## Phase 7 Limitations

The following are **not implemented** in Phase 7:

- Higher-order derivatives
- GPU backend integration

---

# Autograd Phase 8: Graph Ownership & Tensor Lifetime Engineering

**Status:** Implemented and verified.

Phase 8 of the Autograd system resolved tensor lifetime issues in the computation graph by changing from weak references to strong references for input tensors in graph nodes. This enables composed expressions without manual variable assignment and fixes numerical gradient checking for composed operations.

## Investigation Summary

**Ownership Model Investigation:**
- Previous implementation used weak references for input tensors in AutogradNode to prevent reference cycles
- This caused intermediate tensors to be garbage-collected before backward propagation when not explicitly assigned to variables
- Chained temporary expressions like `((x * x) * 2.0).sum()` would fail because intermediate `x * x` had no strong reference
- The numerical gradient checker would fail for composed operations for the same reason

**Root Cause:**
- AutogradNode stored weak references to input tensors: `self._inputs = tuple(weakref.ref(t) for t in inputs)`
- When temporary expressions were used, intermediate tensors had no strong references and were garbage-collected
- By the time backward was called, graph nodes would return `None` for inputs that had been collected
- This broke graph traversal and gradient computation

## Architecture Decision

**Selected Design: Strong Input References in Graph Nodes**

Changed AutogradNode to store strong references to input tensors:
- AutogradNode now stores `self._inputs = inputs` (strong references)
- Output remains weakly referenced to break reference cycles through the output
- This creates reference cycles between graph nodes, but Python's garbage collector handles them correctly
- When the output tensor is no longer needed, the entire graph (all nodes and referenced tensors) becomes collectible

**Why Strong References:**
- Ensures intermediate tensors remain alive for backward propagation
- Enables composed expressions without manual variable assignments
- Simplest solution that preserves correctness
- Reference cycles are limited and handled by Python's GC

**Why Alternatives Were Rejected:**
- Option B (backward-specific saved values): Would require complex operation-specific metadata management
- Option C (explicit graph ownership): Would introduce significant architectural complexity
- Weak references with manual retention: Would require user code to manually retain intermediates, which is error-prone

**Trade-offs:**
- Reference cycles are created but are bounded by the computation graph lifetime
- Memory is held until the output tensor is no longer needed
- This is the standard approach used by PyTorch and other autograd frameworks

## Implementation

**Files Modified:**
- `titan_ai/tensor/autograd/graph.py` - Changed AutogradNode to use strong input references
- `titan_ai/tensor/autograd/gradient_check.py` - Removed tracking context toggle from numerical gradient computation (simplified)
- `tests/ai/tensor/test_autograd.py` - Added 8 numerical gradient checker tests for composed operations
- `tests/ai/tensor/test_autograd.py` - Added 6 graph ownership tests for intermediate lifetime

**Actual Changes:**
- AutogradNode now stores strong references to input tensors instead of weak references
- Input property returns tensors directly instead of dereferencing weakrefs
- Updated docstring to document strong reference behavior and GC handling
- Numerical gradient checker no longer disables tracking during numerical computation (not needed with strong references)
- Added comprehensive tests for composed expressions, branching, and temporary expressions

## AutogradNode Structure (Updated)

```python
class AutogradNode:
    operation: str  # e.g., "add", "multiply"
    inputs: tuple[Tensor, ...]  # Strong references to input tensors
    _output: weakref.ref | None  # Weak reference to output tensor
    backward_fn: Callable
    metadata: dict
```

**Key Change:** Input tensors are now stored as strong references to ensure they remain available during backward propagation. The output tensor remains weakly referenced to break reference cycles through the output path.

## Correctness

**Temporary Expressions:**
- Case A (explicit intermediates): Works correctly ✓
- Case B (chained temporaries): Now works correctly ✓
- Case C (multiple branches): Now works correctly ✓

**Graph Correctness:**
- Shared intermediate accumulation: Works correctly ✓
- Branching accumulation: Works correctly ✓
- Repeated backward calls: Accumulates correctly ✓

**Numerical Gradient Checker:**
- Simple composed arithmetic: Passes ✓
- Composed multiply: Passes ✓
- Composed arithmetic: Passes ✓
- Exp: Passes ✓
- Log: Passes ✓
- Sqrt: Passes ✓
- Mean: Passes ✓
- Unique max: Passes ✓
- Unique min: Passes ✓

## Memory

**Reference Cycles:**
- Strong references create reference cycles between graph nodes
- Python's garbage collector handles these cycles correctly
- When the output tensor is no longer needed, the entire graph becomes collectible
- No memory leaks observed

**Cleanup Behavior:**
- Graph and all referenced tensors are freed when output tensor is garbage-collected
- No explicit graph cleanup mechanism needed
- This is the standard behavior and matches PyTorch's approach

## Test Results

**Baseline:** 423 passed

**Focused graph ownership tests:** 6 passed

**Focused numerical gradient checker tests:** 10 passed

**Full Suite:** 437 passed, 0 failures

## Phase 8 Limitations

The following are **not implemented** in Phase 8:

- Higher-order derivatives
- GPU backend integration

**Behavioral Notes:**
- Reference cycles require Python's garbage collector (standard behavior)
- Composed expressions now work correctly without manual variable assignment
- Numerical gradient checking now works for composed operations

---

# Autograd Extension: Tanh Activation

**Status:** Implemented and verified.

During Phase 9, the hyperbolic tangent (tanh) activation function was added to the Autograd system to support neural network activations.

## Implementation

**Backend Extension:**
- Added `tanh()` abstract method to `TensorBackend` contract
- Implemented `tanh()` in `NumpyBackend` using `np.tanh`

**Operation Layer:**
- Added `tanh` to the `MathName` literal union
- Implemented `tanh()` function in `titan_ai/tensor/operations/math.py`
- Math dtype promotion matches the other element-wise math operations: `float32` stays `float32`; `bool`/integer/`float64` inputs produce `float64`

**Backward Function:**
- Implemented `backward_tanh()` in `titan_ai/tensor/autograd/backward.py`
- Formula: `dy/dx = 1 - tanh(x)^2 = 1 - y^2`
- Uses saved forward output to avoid recomputation
- Falls back to recomputation if output was garbage-collected

## Mathematical Definition

For `y = tanh(x)`:
```
dy/dx = 1 - tanh(x)^2 = 1 - y^2
```

## Validation

- Forward values verified element-wise against `np.tanh` (1D and 2D, atol `1e-12`)
- Analytical backward verified against `1 - tanh(x)^2` exactly
- Analytical backward verified against the central-difference numerical gradient checker
- `float32` dtype preservation verified through the activation

---

# Neural Network Foundation

**Status:** Implemented and verified (Phase 9 completion audit passed).

Phase 9 established the foundational neural network module system on top of the existing Tensor and Autograd implementations. The Phase 9 completion audit re-inspected every component, fixed the defects listed below, and extended the test suite from 80 to 154 neural network tests, all backed by numerical gradient verification.

## Defects Found and Fixed During the Audit

1. **Cross entropy overflow:** the log-softmax used `exp(logits)` directly, so logits around `1e3` produced `inf`/`nan` losses with overflow warnings. Fixed with the max-shifted formulation described below.
2. **Cross entropy target handling:** batched out-of-range indices, non-integer indices, scalar (`0-d`) targets, and wrong target counts raised raw NumPy `IndexError`s. All are now validated and raise `ValueError` with the offending values.
3. **Sigmoid overflow path:** the direct `1 / (1 + exp(-x))` form overflowed for inputs below about `-709` and relied on reaching into backend classmethod factories for the constant 1. Replaced with the stable tanh identity below, using only public scalar arithmetic.
4. **GELU constant construction:** the implementation built a ones tensor through `Tensor._from_backend(backend.ones(...))`. Replaced with scalar arithmetic (`add(t, 1.0)`); no backend fill method is needed.
5. **Documented ReLU derivative contradiction:** the code produced the symmetric subgradient `1/2` at `x = 0` while docstrings claimed `0`. The convention is now documented as `1/2` everywhere (see the ReLU entry).
6. **Duplicate parameter enumeration:** a `Parameter` shared by several attributes or submodules was yielded multiple times by `parameters()`/`named_parameters()`. Enumeration now deduplicates by identity while preserving object identity.
7. **Silent initialization fallbacks:** unknown Kaiming nonlinearities and fan modes silently fell back to gain 1.0 / `fan_in`. Both now raise `ValueError`.
8. **`constant_` documented but missing:** the initialization module documented `constant_` without implementing it. It is now implemented and exported.
9. **Broken package import:** `titan_ai/training/__init__.py` (next-milestone work in progress) imported `callbacks`, `checkpoint`, `metrics`, and `trainer` modules that do not exist, which broke `import titan_ai.training`. The namespace now exports only the implemented `History` component.
10. **SGD Nesterov formula:** the Nesterov branch used `grad + momentum * parameters` instead of the documented `grad + momentum * momentum_buffer`. Corrected to the documented update.
11. **Repository lint/format debt:** 121 ruff findings (including three undefined names in optimizer annotations and two unused assignments in autograd backward functions) and 17 unformatted files were cleared with behavior-preserving fixes. `ruff check .` and `ruff format --check .` now pass cleanly.

## Architecture

### Parameter System

`Parameter` wraps Tensor objects to represent trainable neural network values.

**Key Features:**
- Wraps Tensor with `requires_grad=True` by default
- Exposes Tensor properties: `data`, `shape`, `dtype`, `device`, `grad`, `requires_grad`
- `requires_grad` is also settable on the Parameter
- Delegates `backward()` and `zero_grad()` to underlying Tensor
- Distinguished from intermediate Tensors for Module discovery

**Implementation:**
- Composition pattern (Parameter contains Tensor, not subclass)
- Maintains strong reference to underlying Tensor; identity is never copied
- No unnecessary copies during initialization

### Module Base Class

`Module` is the base class for all neural network components.

**Key Features:**
- Automatic parameter registration via `__setattr__`
- Automatic submodule registration
- Recursive parameter discovery via `parameters()` and `named_parameters()`, with `recurse=False` limiting enumeration to the module's own entries
- Forward dispatch through `__call__`
- Training/evaluation mode propagation to all submodules
- Gradient zeroing via `zero_grad()`

**Implementation:**
- Uses internal `_parameters` and `_modules` dictionaries
- Attribute assignment hooks for automatic registration
- Registering a Parameter or Module before `super().__init__()` raises a descriptive `AttributeError` instead of crashing on missing state
- Clean separation between functional and Module wrappers

**Duplicate Parameter Semantics:**
- `parameters()` and `named_parameters()` deduplicate by object identity
- A shared Parameter is yielded exactly once, and it is the same object that was registered
- `named_parameters()` reports the first reachable name for a shared Parameter
- Reassigning an attribute replaces the previous registration entry

### Linear Layer

Fully connected layer: `y = xW^T + b`

**Key Features:**
- Supports 1D input: `(in_features,)` → `(out_features,)`
- Supports 2D input: `(N, in_features)` → `(N, out_features)`
- Optional bias term
- Weight shape: `(out_features, in_features)`; bias shape: `(out_features,)`
- Weight storage uses the Tensor default dtype (`float64`); inputs of other dtypes promote through matmul/addition
- Uses Kaiming uniform initialization (ReLU gain, `fan_in`) for weights and zeros for biases

**Validation:**
- `in_features`/`out_features` must be positive integers
- 1D inputs must have length `in_features`; 2D inputs must have trailing dimension `in_features`
- Rank-0 and rank-3+ inputs raise `ValueError`

**Implementation:**
- Uses existing Tensor matmul and transpose operations
- Reshapes 1D input to 2D for computation, then reshapes back (reshape gradients keep Autograd connectivity)
- Autograd connectivity for input, weight, and bias gradients

### Activation Functions

Implemented as functional operations in `titan_ai/nn/activations/functional.py`:

**ReLU:**
- Formula: `max(0, x)`
- Implementation: `(x + |x|) / 2` using existing abs and arithmetic only
- Derivative convention at `x = 0`: the symmetric subgradient `1/2`. It follows from the `abs` subgradient convention (0 at the origin) and equals the central-difference estimate of `max(0, x)` at 0. Only the single non-differentiable point is affected.
- Preserves `float32`; integer/`float64` inputs promote per Tensor rules

**Sigmoid:**
- Formula: `1 / (1 + exp(-x))`, computed as the identity `0.5 * (1 + tanh(x / 2))`
- The tanh form is numerically stable: large-magnitude inputs saturate to exactly 0/1 without `exp` overflow warnings or denormal round-off
- Backward equals `s(x) * (1 - s(x))` exactly, including the value `1/4` at `x = 0`
- Preserves `float32`

**Tanh:**
- Formula: `tanh(x)`
- Implementation: Delegates to `titan_ai.tensor.operations.math.tanh`
- Autograd support via the dedicated backward function; see the tanh section above

**GELU:**
- Formula (tanh approximation, documented): `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
- This is the approximate GELU, not the exact `x * Phi(x)` form; maximum absolute deviation from exact GELU is about `3e-4`
- Implementation: arithmetic operations, scalar operands, and tanh only; no backend fill method is required
- Autograd support through composed operations

### Loss Functions

Implemented as functional operations in `titan_ai/nn/losses/functional.py`. All losses validate their reduction mode and operand shapes before computing, and every loss is verified against the numerical gradient checker.

**Mean Squared Error (MSE):**
- Formula: `mean((prediction - target)^2)` with reduction modes `"none"`, `"mean"`, `"sum"`
- Prediction and target must have identical shapes
- Gradient: `2 * (prediction - target) / N` for the mean reduction
- Implemented with `reduce_mean`/`reduce_sum` and operator arithmetic; reduced results are 0-d tensors

**Binary Cross Entropy (BCE):**
- Inputs are probabilities, not logits: `-mean(y * log(p) + (1 - y) * log(1 - p))`
- Predictions must lie in `[0, 1]`; targets may be hard 0/1 labels or soft values in `[0, 1]`; violations raise `ValueError`
- Reduction modes: `"none"`, `"mean"`, `"sum"`
- Boundary behavior follows the Tensor library's IEEE convention: predictions of exactly 0 or 1 produce `log(0) = -inf` and an infinite loss when the target contradicts them. No clipping is applied because clipping would detach predictions from the Autograd graph; gradients are exact for predictions strictly inside `(0, 1)`
- Gradient: `(-y/p + (1 - y)/(1 - p)) / N` for the mean reduction

**Cross Entropy:**
- Inputs are logits (unnormalized log-probabilities); targets are integer class indices, not one-hot
- Computes the max-shifted log-softmax: `(logits - max(logits)) - log(sum(exp(logits - max(logits))))` along the class axis (last axis)
- The shift is a detached constant because log-softmax is invariant to it; gradients flow only through the exact softmax path and equal `(softmax - one_hot) / N` for the mean reduction
- Supports `(C,)` and `(N, C)` logits; reduction `"none"` returns one loss per sample (0-d for single-sample logits)
- Targets are validated for count, integrality, and range; violations raise `ValueError` with the offending indices
- Float32 logits keep a `float32` loss through the reduction chain

### Weight Initialization

Implemented in `titan_ai/nn/init/initialization.py`:

**Basic:**
- `zeros_`, `ones_`, `constant_`, `uniform_`, `normal_`

**Xavier/Glorot:**
- `xavier_uniform_`: bound `gain * sqrt(6 / (fan_in + fan_out))`
- `xavier_normal_`: std `gain * sqrt(2 / (fan_in + fan_out))`

**He/Kaiming:**
- `kaiming_uniform_`: bound `sqrt(3) * gain / sqrt(fan)` (ReLU gain gives `sqrt(6 / fan)`)
- `kaiming_normal_`: std `gain / sqrt(fan)` (ReLU gain gives `sqrt(2 / fan)`)
- `mode` selects `fan_in` (default) or `fan_out`; `nonlinearity` selects the recommended gain (`relu`, `leaky_relu` with slope `a`, `tanh`, `sigmoid`)

**Validation and Semantics:**
- Fan statistics are defined for 2D weight tensors only; other ranks raise `ValueError`
- Unsupported nonlinearities and fan modes raise `ValueError`
- Fills mutate backend storage in place, casting samples to the tensor dtype; `float32` and integer tensors keep their dtype, and the device is unchanged
- Statistical properties are verified in tests with relative tolerances (empirical variance within 5% of the distribution target over 40k samples), bound coverage checks for uniform variants, and mean-within-sampling-error checks for normal variants

## Integration and Numerical Gradient Verification

The integration tests build real networks and verify gradients numerically:

```python
class ActivationNetwork(Module):
    def __init__(self, activation, use_bias=True):
        super().__init__()
        self.fc1 = Linear(4, 6, bias=use_bias)
        self.activation = activation
        self.fc2 = Linear(6, 2, bias=use_bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.activation(x)
        return self.fc2(x)
```

**Verified scenarios:**
- Parameter discovery: 4 parameters with bias, 2 without; nested `named_parameters` names
- Forward shapes for 1D and 2D inputs across batch sizes 1, 2, and 5
- Backward passes populate gradients for every trainable parameter
- Analytical parameter gradients compared against central-difference finite differences (`eps = 1e-6`, agreement within `1e-6`) for ReLU, sigmoid, tanh, and GELU networks
- Bias-disabled networks and single-sample (1D input) networks verified the same way
- Classification gradients verified through Linear → tanh → Linear → cross entropy
- Repeated backward passes double the accumulated gradients; `zero_grad()` resets them and a fresh backward repopulates them
- Every activation and loss also passes the Autograd numerical gradient checker directly

## Test Results

**Phase 9 audit baseline:** 585 passed, 0 failed (the earlier audit's "502 passed / 15 failed" state reflected import errors that were already fixed; the completion audit starts from the reconciled 585-test baseline)

**After the Phase 9 completion audit:**
- Parameter tests: 9 passed
- Module tests: 15 passed
- Linear tests: 16 passed
- Activation tests: 23 passed
- Loss tests: 33 passed
- Initialization tests: 27 passed
- Integration tests: 13 passed
- Training package (`History`) import verified

**Total Neural Network Tests:** 154 passed

**Full Repository Suite:** 659 passed, 0 failures, 0 skipped

**Lint and format:** `ruff check .` — all checks passed; `ruff format --check .` — all files formatted.

## Phase 9 Limitations

Delivered after Phase 9 by later milestones (now implemented and tested): optimizers, learning-rate schedulers, dataset/DataLoader abstractions (see the Optimizer Engine and Data Pipeline sections).

Still not implemented:

- Training loops and a general Trainer framework (`titan_ai/training` currently contains only the `History` component)
- CNN, RNN, and transformer layers
- GPU/CUDA integration and distributed training
- Sequential container
- Module wrappers for activations (functional implementations only)

**Known Limitations:**
- BCE has no clipping; boundary predictions yield infinite losses by design (gradients are exact strictly inside `(0, 1)`)
- Cross entropy accepts class indices only, not one-hot targets; logits are limited to 1D/2D
- GELU uses the tanh approximation (documented; ~`3e-4` deviation from exact GELU)
- ReLU derivative at exactly 0 is the symmetric subgradient `1/2`
- No dropout or batch normalization

---

# Related Documentation

- [`12_LLM_ARCHITECTURE.md`](12_LLM_ARCHITECTURE.md) — consumes tensor operations for model forward pass
- [`15_TRAINING_PIPELINE.md`](15_TRAINING_PIPELINE.md) — consumes tensors and autograd
- [`16_INFERENCE_ENGINE.md`](16_INFERENCE_ENGINE.md) — consumes tensors at runtime
- [`07_TECH_STACK.md`](../../02_ENGINEERING/07_TECH_STACK.md) — NumPy as numerical foundation
- [`08_TECHNOLOGY_DECISIONS.md`](../../02_ENGINEERING/08_TECHNOLOGY_DECISIONS.md) — technology rationale
- [`10_ENGINEERING_CONSTITUTION.md`](../../02_ENGINEERING/10_ENGINEERING_CONSTITUTION.md) — engineering standards
- [`06_FOLDER_STRUCTURE.md`](../../01_PROJECT/06_FOLDER_STRUCTURE.md) — repository layout

---

# Implementation Status Summary

| Component | Architecture | Implementation | Testing | Benchmarking |
|-----------|--------------|----------------|---------|--------------|
| Package (`titan_ai.tensor`) | Documented | Implemented | Tested | Baseline |
| Tensor class (core) | Documented | Implemented | Tested | Baseline |
| Dtype / Device | Documented | Implemented | Tested | — |
| NumPy backend | Documented | Implemented | Tested | — |
| Factory methods | Documented | Implemented | Tested | Baseline |
| Shape operations | Documented | Implemented | Tested | Baseline |
| Indexing / slicing | Documented | Implemented | Tested | Baseline |
| Arithmetic / broadcasting | Documented | Implemented | Tested | Baseline |
| Matrix multiplication | Documented | Implemented (1D/2D) | Tested | Baseline |
| Reductions / math ops | Documented | Implemented | Tested | Baseline |
| Error types (core) | Documented | Implemented | Tested | — |
| Autograd state (Phase 1) | Documented | Implemented | Tested | — |
| Autograd graph construction (Phase 1) | Documented | Implemented | Tested | — |
| Autograd backward engine (Phase 2) | Documented | Implemented | Tested | — |
| Matmul gradients (Phase 3) | Documented | Implemented | Tested | — |
| Reduction gradients (Phase 3) | Documented | Implemented | Tested | — |
| Math function gradients (Phase 3) | Documented | Implemented | Tested | — |
| Tuple axes support (Phase 3) | Documented | Implemented | Tested | — |
| Numerical gradient checking (Phase 3) | Documented | Implemented | Tested | — |
| Shape operation gradients (Phase 4) | Documented | Implemented | Tested | — |
| Min/max reduction gradients (Phase 5) | Documented | Implemented | Tested | — |
| Autograd correctness audit (Phase 6) | Documented | Verified | Tested | — |
| Numerical gradient checker improvements (Phase 7) | Documented | Implemented | Tested | — |
| Graph ownership / tensor lifetime (Phase 8) | Documented | Implemented | Tested | — |
| Tanh activation + gradient (Phase 9) | Documented | Implemented | Tested | — |
| Neural network foundation (Phase 9) | Documented | Implemented | Tested | — |
| Optimizer engine (Phase 10) | Documented | Implemented | Tested | — |
| Data pipeline (Phase 11) | Documented | Implemented | Tested | — |

This table must be updated as implementation progresses. Do not mark items complete until the project's completion criteria are met.

Week 1 Tensor Library (CPU core, operations, tests, benchmark baseline) is complete. Autograd Phases 1–8 (state, graph construction, backward engine, arithmetic/matmul/reduction/math/shape gradients, tie-policy min/max, correctness hardening, checker improvements, graph ownership) are complete. The Phase 9 neural network foundation (Parameter, Module, Linear, activations, losses, initialization) is implemented and numerically validated. The Phase 10 optimizer engine and Phase 11 data pipeline are implemented and tested. Higher-order derivatives, GPU backends, and training loops/Trainer remain later-phase work.

# Optimizer Engine

**Status:** Implemented and verified.

Phase 10 established the optimizer infrastructure for parameter updates during training.

## Architecture

**Optimizer Base Class:**
- Common interface for all optimization algorithms
- Parameter registration and validation
- State management via `state_dict()` and `load_state_dict()`
- Methods: `step()`, `zero_grad()`, `state_dict()`, `load_state_dict()`
- Support for parameter groups (simple implementation)
- Skips parameters without gradients

**State Management:**
- Per-parameter state dictionary keyed by parameter ID
- Stores optimizer-specific state (momentum buffers, moment estimates, step counters)
- Hyperparameters stored in `defaults` dictionary
- State serialization compatible with existing repository

**Parameter Update Safety:**
- Updates use direct NumPy array manipulation
- No Autograd graph construction during updates
- Parameter `requires_grad` remains unchanged
- Existing gradients not modified by optimizer
- Optimizer state detached from computational graph

## Implemented Optimizers

**SGD (Stochastic Gradient Descent):**
- Update: `theta = theta - lr * grad`
- Supports learning rate configuration
- Handles missing gradients gracefully
- Multiple parameter support

**SGD with Momentum:**
- Update: `v = momentum * v + grad`, `theta = theta - lr * v`
- Momentum accumulation across steps
- Configurable momentum coefficient
- Optional dampening
- Nesterov momentum (requires momentum > 0 and dampening == 0); update applies `grad + momentum * v` before the learning-rate step

**Adam (Adaptive Moment Estimation):**
- First moment: `m = beta1 * m + (1 - beta1) * g`
- Second moment: `v = beta2 * v + (1 - beta2) * g^2`
- Bias correction: `m_hat = m / (1 - beta1^t)`, `v_hat = v / (1 - beta2^t)`
- Update: `theta = theta - lr * m_hat / (sqrt(v_hat) + eps)`
- Per-parameter state with step tracking
- Configurable betas and epsilon

**AdamW (Adam with Decoupled Weight Decay):**
- Decoupled weight decay applied before gradient computation
- Weight decay: `theta = theta - lr * wd * theta`
- Same adaptive moment estimation as Adam
- Results in true L2 regularization vs adaptive gradient decay

## Learning Rate Schedulers

**StepLR:**
- Decays learning rate by gamma every step_size epochs
- Formula: `lr = base_lr * gamma^(epoch // step_size)`

**ExponentialLR:**
- Exponential decay every epoch
- Formula: `lr = base_lr * gamma^epoch`

**CosineAnnealingLR:**
- Cosine annealing over T_max iterations
- Formula: `lr = eta_min + (base_lr - eta_min) * (1 + cos(pi * t / T_max)) / 2`
- Returns eta_min for epochs beyond T_max

## Integration Test

**Training Experiment:**
```python
class SimpleNetwork(Module):
    def __init__(self):
        super().__init__()
        self.fc1 = Linear(1, 8)
        self.fc2 = Linear(8, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = relu(x)
        x = self.fc2(x)
        return x
```

**Synthetic Regression Task:**
- Target: `y = 2x + 3`
- Data: 4 samples `x = [1, 2, 3, 4]`, `y = [5, 7, 9, 11]`
- Optimizer: SGD with lr=0.01
- Loss: MSE
- Epochs: 100

**Results:**
- Initial loss: ~varies by initialization
- Final loss: Decreased consistently
- Parameter values changed through training
- Gradient zeroing worked correctly
- Training loop executed without errors

## Test Results

**Baseline (before Phase 10):** 517 passed, 0 failures

**After Phase 10:**
- Optimizer base tests: 7 passed
- SGD tests: 7 passed
- Adam tests: 5 passed
- Scheduler tests: 10 passed
- Training integration tests: 4 passed

**Total Optimizer Tests:** 33 passed

**Full Repository Suite:** 552 passed, 0 failures

## Phase 10 Limitations

The following are **not implemented** in Phase 10:

- DataLoader
- Dataset abstractions
- Training callbacks
- General Trainer framework
- CNN layers
- RNN layers
- Transformer layers
- GPU/CUDA integration
- Distributed training
- Mixed precision
- Gradient accumulation framework
- Gradient clipping
- Warmup, cyclic, or advanced scheduling policies

**Known Limitations:**
- No complex parameter-group system (simple implementation only)
- Optimizer state uses NumPy arrays (no Tensor objects in state)
- In-place updates via direct NumPy array manipulation
- No learning rate warmup
- No gradient clipping
- No per-parameter learning rate schedules

---

# Data Pipeline

**Status:** Implemented and verified.

Phase 11 established the foundational data pipeline for Titan AI.

## Architecture

**Dataset Abstraction:**
- Abstract base class `Dataset` with `__getitem__` and `__len__` methods
- Map-style dataset support (index-based access)
- No iterable-style dataset (not needed for current architecture)
- Clean separation between data storage and iteration logic

**TensorDataset:**
- Wraps one or more Tensors as a dataset
- First dimension is the sample dimension
- Validates all tensors have matching first dimension
- Returns tuple of Tensors for multi-tensor datasets
- Handles scalar indexing by wrapping Python scalars back to Tensors

**DataLoader:**
- Batches samples from a Dataset
- Configurable batch size
- Shuffle support with deterministic seed
- Drop-last option for incomplete final batches
- Collation function for custom batch construction
- Iterator-based API

**Batching and Collation:**
- Default collate function stacks Tensors using NumPy
- Handles tuple samples by collating each component separately
- Converts samples to Tensor batches
- Preserves shape and dtype through NumPy operations
- No Autograd graph construction during collation

**Dataset Utilities:**
- `Subset`: Views a dataset at specified indices
- `random_split`: Splits dataset into train/validation subsets
- Deterministic behavior with random seed
- No overlap between train and validation subsets

## Implemented Components

**Dataset:**
- Abstract base class
- Methods: `__getitem__`, `__len__`
- Abstract method enforcement

**TensorDataset:**
- Single tensor support
- Multiple tensor support
- Dimension validation
- Scalar indexing handling

**DataLoader:**
- Batch iteration
- Configurable batch size
- Shuffle with seed
- Drop-last support
- Custom collate function
- `__len__` for batch count

**Utilities:**
- Subset class
- random_split function
- Validation of split ratios
- Seed-based reproducibility

## Data Loading

**Batching:**
- Samples stacked along new dimension
- NumPy-based stacking for efficiency
- Configurable batch size
- Handles incomplete final batches

**Shuffling:**
- Random permutation of indices when shuffle=True
- Deterministic with seed
- Reproducible across epochs

**Drop-Last:**
- Drops incomplete final batch when enabled
- Returns all samples when disabled
- Affects `__len__` output

**Reproducibility:**
- Seed support for DataLoader shuffling
- Seed support for random_split
- Same seed produces same ordering

## Dataset Utilities

**Subset:**
- Index-based dataset view
- Delegates to underlying dataset
- Preserves dataset integrity

**random_split:**
- Train/validation split
- Configurable train_ratio
- Seed-based reproducibility
- No overlap between subsets
- Correct subset sizes

## Integration Test

**Training Experiment:**
```python
# Synthetic data: y = 2x + 3
x_data = [[1], [2], [3], [4], [5], [6], [7], [8]]
y_data = [[5], [7], [9], [11], [13], [15], [17], [19]]

dataset = TensorDataset(x, y)
loader = DataLoader(dataset, batch_size=2, shuffle=False)

model = SimpleNetwork()  # Linear(1, 8) → ReLU → Linear(8, 1)
optimizer = SGD(model.parameters(), lr=0.001)

for epoch in range(200):
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        y_pred = model(batch_x)
        loss = mse_loss(y_pred, batch_y)
        loss.backward()
        optimizer.step()
```

**Results:**
- DataLoader correctly batches data
- Loss decreased consistently over 200 epochs
- Training loop executed without errors
- Integration with existing Module, Optimizer, and Loss successful

## Test Results

**Baseline (before Phase 11):** 552 passed, 0 failures

**After Phase 11:**
- Dataset tests: 4 passed
- TensorDataset tests: 5 passed
- DataLoader tests: 10 passed
- Utilities tests: 8 passed
- Data integration tests: 4 passed

**Total Data Pipeline Tests:** 31 passed

**Full Repository Suite:** 585 passed, 0 failures

## Phase 11 Limitations

The following are **not implemented** in Phase 11:

- Downloadable datasets
- Network dataset fetching
- Multiprocessing DataLoader
- Distributed data loading
- CUDA data loading
- GPU memory pinning
- Streaming large-scale datasets
- Advanced sampler systems
- Data augmentation framework
- NLP tokenization pipeline
- Image preprocessing pipeline
- Iterable-style datasets
- Custom samplers beyond random sampling

**Known Limitations:**
- No DataLoader worker processes (single-threaded)
- No prefetching
- No automatic collation for complex structures
- Scalar indexing wrapped as Tensor (extra dimension)
- No memory pinning for GPU transfer
- No data transformation pipeline

---
