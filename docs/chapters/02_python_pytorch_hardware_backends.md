# Chapter 02: What "Python" Really Means — PyTorch and Hardware Backends

---

## Purpose

This chapter clarifies a common misconception: when developers say "LLMs in Python,"
they do not mean the Python interpreter is doing the heavy computation. Python is the
user-facing interface. The actual number-crunching happens in native code (C++, CUDA,
ROCm, or Metal) selected at runtime based on available hardware. Understanding this
layered architecture is essential for performance reasoning and debugging.

---

## Core Concepts

### PyTorch as a translation layer

PyTorch sits between Python and hardware. When you call `torch.matmul(a, b)`:

1. Python calls into the PyTorch Python C extension (`_C`).
2. PyTorch dispatches to the correct backend based on the tensor's device attribute.
3. On CPU: dispatches to ATen (C++ tensor library), which may call OpenBLAS or MKL.
4. On CUDA GPU: dispatches to CUDA kernels (compiled C++/CUDA code).
5. On AMD GPU: dispatches through ROCm's HIP layer (same CUDA API surface, different
   compiler).
6. On Apple Silicon: dispatches to Metal Performance Shaders (MPS).

From Python you write `a @ b`. From the hardware's perspective, thousands of GPU threads
execute a tiled matrix multiplication kernel.

### The four backends

| Backend | Device string | Hardware | Language |
|---------|--------------|----------|----------|
| CPU | `"cpu"` | Any x86/ARM CPU | C++ (ATen, BLAS) |
| CUDA | `"cuda"` | Nvidia GPUs | CUDA C++ |
| ROCm | `"cuda"` | AMD GPUs | HIP (CUDA-compatible API) |
| MPS | `"mps"` | Apple Silicon (M1/M2/M3/M4) | Metal |

Note that ROCm uses the string `"cuda"` in PyTorch. This is intentional: PyTorch's ROCm
build translates CUDA calls to HIP at compile time, so user code does not need to change.

### Other frameworks (JAX, MLX)

The speaker mentions:

- **JAX**: Google's array library. Uses XLA (Accelerated Linear Algebra) as its backend.
  Popular in research, especially for TPUs. Less common for open-weight LLM inference.
- **MLX**: Apple's machine learning framework, optimized for Apple Silicon. Analogous to
  PyTorch for the Apple ecosystem. Ollama has MLX support for running models on Mac.

PyTorch remains by far the dominant framework for LLM work.

---

## Technical Background

### Why not pure Python?

Python is an interpreted language with a global interpreter lock (GIL). A single Python
thread executing a matrix multiplication loop would be orders of magnitude slower than a
native implementation. For a 7B parameter model, each forward pass requires roughly
14 trillion FLOPs (FP16). This is only feasible with hardware-accelerated kernels.

### CUDA kernels

A CUDA kernel is a C/C++ function that runs in parallel on GPU cores. For example, a
matrix multiplication kernel for a `[4096, 4096]` matmul might launch 65,536 thread
blocks, each processing a tile of the output matrix in parallel. PyTorch includes
pre-compiled CUDA kernels for common operations (matmul, softmax, attention, etc.).

### torch.compile

`torch.compile()` (introduced in PyTorch 2.0) uses TorchDynamo to trace the Python
computation graph and then Torch.inductor to compile it to optimized C++/CUDA code:

```python
model = torch.compile(model)
```

This can provide 10-40% speedup on many workloads without changing model code.

### Custom CUDA kernels

For production training at scale, teams write custom CUDA kernels for operations where
PyTorch's generic kernels are suboptimal. FlashAttention is the canonical example: a
custom CUDA kernel for attention that is 2-4x faster than the naive PyTorch
implementation by fusing operations and exploiting SRAM tiling.

---

## Code Walkthrough

No code file is provided in the chapter transcript. The concepts are illustrated
conceptually in the video.

Concrete illustration of the dispatch chain:

```python
import torch

# Tensor lives on CPU
a = torch.randn(1024, 1024, dtype=torch.float32)
b = torch.randn(1024, 1024, dtype=torch.float32)

# Python API call
c = a @ b
# -> dispatches to ATen -> calls OpenBLAS dgemm on CPU

# Move to CUDA
a_gpu = a.to("cuda")
b_gpu = b.to("cuda")
c_gpu = a_gpu @ b_gpu
# -> dispatches to cuBLAS SGEMM on GPU
```

Checking backend availability:

```python
import torch

print(torch.cuda.is_available())          # Nvidia GPU present
print(torch.backends.mps.is_available())  # Apple MPS available
print(torch.version.hip)                  # ROCm HIP version (None if not ROCm build)
```

Selecting device automatically:

```python
def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

device = get_device()
model = model.to(device)
```

---

## Implementation Details

### dtype considerations by backend

| dtype | CPU | CUDA | MPS | Notes |
|-------|-----|------|-----|-------|
| `float32` | Full support | Full support | Full support | Baseline |
| `float16` | Limited (no hardware FP16 math on most CPUs) | Full support | Full support | 2x memory savings |
| `bfloat16` | Supported on AVX-512 BF16 CPUs | Full support (Ampere+) | Limited | Better training stability than FP16 |
| `int8` | via torch.ao | via bitsandbytes | Limited | Quantization |

Loading a model in float16 for CUDA inference:

```python
model = MyLLM.from_pretrained("weights/").to(torch.float16).to("cuda")
```

### Memory implications

For a model with N parameters:
- float32: N × 4 bytes
- float16 / bfloat16: N × 2 bytes
- int8: N × 1 byte

A 7B parameter model in float16 requires approximately 14 GB of VRAM.

### Backend-specific failures

| Error | Cause | Fix |
|-------|-------|-----|
| `AssertionError: Torch not compiled with CUDA enabled` | Installed CPU-only PyTorch | Install `torch` with CUDA index |
| `RuntimeError: MPS backend out of memory` | Apple GPU ran out of memory | Reduce batch size, use quantization |
| `RuntimeError: "layernorm_cuda" not implemented for 'Float'` | Wrong dtype for CUDA op | Ensure model is in float16 or float32 |
| `torch.cuda.OutOfMemoryError` | VRAM exceeded | Reduce model size, use gradient checkpointing or 4-bit quantization |

---

## Mermaid Diagrams

### PyTorch dispatch chain

```mermaid
flowchart TD
    P[Python: a @ b] --> PT[PyTorch Python C Extension]
    PT --> D{Dispatch on device}
    D -->|device=cpu| ATen[ATen C++ - calls OpenBLAS / MKL]
    D -->|device=cuda - Nvidia| CUDA[CUDA Kernel - cuBLAS / custom kernel]
    D -->|device=cuda - AMD ROCm build| HIP[HIP Kernel - ROCm]
    D -->|device=mps| MPS[Metal Performance Shaders - Apple Silicon]
    ATen --> Result[Computed Tensor]
    CUDA --> Result
    HIP --> Result
    MPS --> Result
```

---

## Debugging Notes

**Problem:** Model runs on CPU but crashes on CUDA with shape errors.
- Some custom operations only have CPU implementations. Check `torch.cuda.is_available()`
  and isolate which operation fails.

**Problem:** `bfloat16` gives NaN on GPU.
- Older Nvidia GPUs (pre-Ampere, i.e., before RTX 30xx / A100) do not have native
  bfloat16 math units. The operation falls back to float32 emulation or silently
  produces wrong results. Use float16 on older GPUs.

**Problem:** MPS backend gives different numerical results than CUDA.
- MPS uses different precision internally. Expect small floating-point differences.
  This is usually acceptable for inference but can surface during layer-by-layer
  comparison debugging (see Chapter 07).

---

## Comparison With Hugging Face Transformers

`transformers` handles device placement automatically through the `device_map` argument:

```python
model = AutoModelForCausalLM.from_pretrained(
    "google/gemma-3-1b",
    torch_dtype=torch.float16,
    device_map="auto"   # splits across available GPUs automatically
)
```

A from-scratch implementation must handle device placement manually:
```python
model = MyModel().to(device)
```

`device_map="auto"` in transformers uses `accelerate` under the hood, which can split
a model across multiple GPUs or CPU+GPU based on available memory. A manual from-scratch
implementation lacks this and typically runs on a single device.

---

## Practical Takeaways

- "Python" in LLM work means PyTorch. PyTorch is the interface; C++/CUDA is the engine.
- The device string `"cuda"` works for both Nvidia (CUDA) and AMD (ROCm) GPUs.
- `torch.backends.mps.is_available()` is the check for Apple Silicon GPU.
- `torch.compile()` is the easiest performance win for PyTorch 2.x without rewriting kernels.
- dtype choice has major memory and compute implications. float16/bfloat16 for inference;
  float32 or bfloat16 for training stability.

---

## Further Work

- Profile a model forward pass using `torch.profiler` to see exactly which CUDA kernels
  are called.
- Install FlashAttention and benchmark attention throughput vs naive PyTorch attention.
- Try `torch.compile(model, mode="max-autotune")` and compare speed to eager mode.
- Run the same model on CPU and MPS and compare outputs numerically.
