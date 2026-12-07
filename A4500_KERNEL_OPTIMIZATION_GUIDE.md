# NVIDIA RTX A4500 (`sm_86`) Kernel Optimization Guide

A practical engineering reference for writing and tuning CUDA kernels and multi-GPU execution paths for **one or more NVIDIA RTX A4500 GPUs** (Ampere GA102, 20 GB GDDR6, PCIe Gen4 x16).

---

## 1. Hardware Quick Reference (GA102 `sm_86`)

Know these numbers before designing any tile size, precision path, or multi-GPU split:

| Spec | RTX A4500 (`sm_86`) | Why It Matters |
| :--- | :--- | :--- |
| **Architecture** | Ampere GA102 (`cc 8.6`) | No native FP8 (`sm_89`+), no TMA/WGMMA (`sm_90`+). |
| **SM Count** | **56 SMs** | Grid sizes that are multiples/divisors of 56 (e.g., 56 attention heads) load-balance cleanly. |
| **VRAM & Bandwidth** | **20 GB GDDR6** (19.59 GiB usable), **640 GB/s** (320-bit, 16 Gbps) | High compute-to-bandwidth ratio on INT8; elementwise/norm/warp ops are strongly memory-bound. |
| **L2 Cache** | **5.0 MiB** | Much smaller than Ada (48–72 MiB) or A100 (40 MiB). Tile carefully and access blocks in ascending order. |
| **Shared Memory / SM** | **100 KiB / SM** (99 KiB max opt-in / CTA) | **32 KiB / CTA** is the sweet spot (fits **3 CTAs/SM** with L1 room). |
| **Registers / SM** | **65,536 × 32-bit** (max 255/thread) | At 128 threads/CTA × 3 CTAs/SM = 384 threads, budget **≤ 168 regs/thread** (≤ 128 is safer for 4 CTAs). |
| **Max Threads / SM** | **1,536** (48 warps/SM) | **25% fewer warps/SM than A100 (`sm_80`)**, which has 2,048 threads (64 warps). |
| **Power Limit (TDP)** | **200 W** (boost up to 2100 MHz) | Sustained clocks dip under dense BF16 MMA; INT8 delivers much higher ops/watt. |
| **Interconnect (Multi-GPU)** | **PCIe Gen4 x16**, `PHB` topology (~25 GB/s pinned DMA) | No NVLink. Direct P2P can stall through the CPU root complex; use pinned host double-buffering. |

### Critical `sm_80` (A100) vs. `sm_86` (A4500) Traps

Most open-source Ampere kernels are tuned for A100 (`sm_80`) and leave major performance on the table—or fail occupancy—on A4500 (`sm_86`):

1. **FP16/BF16 Tensor Core Rate (FP32 Accumulate) is Half-Rate on GA102**:
   - On `sm_86`, `BF16/FP16 × FP16 -> FP32` MMA runs at **half** the rate of `FP16 × FP16 -> FP16` accumulate, and **one quarter** the rate of `INT8 × INT8 -> INT32`.
   - **Rule**: Whenever math tolerates quantization (attention QKᵀ/PV, quantized linear/conv), **`INT8` (`m16n8k32`) gives up to 4× the tensor-core throughput** of BF16-FP32-accum—plus 2× smaller SRAM/HBM/PCIe footprints.
2. **100 KiB vs. 164 KiB Shared Memory**:
   - An A100 kernel using 64–96 KiB smem/CTA gets 2 CTAs/SM on A100, but drops to **1 CTA/SM** on A4500, starving latency hiding.
   - **Rule**: Target **≤ 32 KiB smem/CTA** (3 CTAs/SM) or **≤ 48 KiB smem/CTA** (2 CTAs/SM).
3. **1,536 vs. 2,048 Max Threads/SM**:
   - A 256-thread CTA caps at 6 CTAs/SM (fine), while a 512-thread CTA caps at 3 CTAs/SM (often 2 due to smem/regs). Prefer **128-thread (4-warp)** or **256-thread (8-warp)** CTAs.

---

## 2. Triage Decision Tree (Where to Spend Effort)

Before writing CUDA, classify the bottleneck using CUDA event timers or `torch.profiler`:

```text
Is the op slow?
├── 1. Compute-bound (Attention, GEMM, 3D Conv)
│     ├── Can it use INT8 Tensor Cores (m16n8k32)?
│     │     └── YES: Fuse Hadamard/Smooth quantization + INT8 MMA + double-buffered cp.async
│     └── Must stay FP16/BF16?
│           └── Check if FP16-accum is numerically safe (2× rate on sm_86); keep smem ≤ 48 KiB
│
├── 2. Memory-bandwidth-bound (RMSNorm, AdaLN, gated residuals, warps, activations)
│     └── Fuse adjacent passes into 1 kernel with 128-bit (uint4) vectorized loads/stores
│         (Goal: eliminate every intermediate full-tensor HBM read/write)
│
├── 3. Launch / Python-overhead-bound (many tiny ops, CPU syncs, .item() in loops)
│     └── Fuse kernels, eliminate host syncs, keep structural metadata in plain Python ints
│
└── 4. Still slow on 1 GPU & have 2+ A4500s?
      └── Check PCIe Roofline (Section 4):
            Only split across GPUs if  T_compute_per_gpu >> T_pcie_transfer
```

---

## 3. Single-GPU `sm_86` Kernel Engineering

### 3.1 Precision & Tensor Core Selection

| Operation | Best `sm_86` Path | Notes |
| :--- | :--- | :--- |
| **Long-sequence Attention (D=128)** | **INT8 (`s8×s8→s32` QKᵀ, `u8×s8→s32` PV)** | Pair with **per-token/per-block Hadamard-128 rotation** + **Smooth-K** (subtract per-head K mean) to suppress outliers; achieves cosine similarity > 0.999 vs FP32 SDPA at ~3–4× speed. |
| **Quantized Linear / Conv** | Native `comfy-kitchen` / `comfy.quant_ops` (INT8 / NVFP4) | Always check existing optimized ops before writing custom kernels. |
| **Softmax / Norms / Accumulators** | **FP32** in registers (`exp2f`, `fmaf`, `rsqrtf`) | Scale Q by `scale * log2(e)` during prep so attention uses single-instruction `exp2f` instead of `expf`. |
| **Fast Probability Packing (`P → u8`)** | Magic-float trick (`fmaf(p, 255.0f, 12582912.0f)`) + `__byte_perm` | Converts 4 FP32 probabilities into packed `uint8x4` without int-conversion stalls. |

### 3.2 Shared Memory, Bank Conflicts & `cp.async`

- **Use `cp.async.cg.shared.global` (16-byte bypass-L1 async copies)** to double-buffer K/V tiles in shared memory so global memory loads overlap with Tensor Core MMA instructions.
- **Eliminate bank conflicts with XOR swizzling** matching `ldmatrix.sync.aligned.m8n8.x4.shared.b16`:
  - 128-byte rows (e.g., `K_i8[64, 128]`): `swizzle_128B(row, col16) = (row * 8 + (col16 ^ (row & 7))) * 16`
  - 64-byte rows (e.g., `V_i8[128, 64]`): `swizzle_64B(row, col16) = (row * 4 + (col16 ^ (row & 3))) * 16`
- **Sort sparse block LUTs in ascending block order**: With only 5 MiB of L2 cache, scanning `K`/`V` blocks monotonically dramatically improves L2 hit rate across warps/CTAs.
- **Zero register spills**: Always compile with `-Xptxas -v` and verify `0 bytes spill stores, 0 bytes spill loads`. On `sm_86`, even 8 bytes of local-memory spilling inside an MMA inner loop destroys throughput.

### 3.3 Memory-Bandwidth-Bound Kernel Fusion

At 640 GB/s, every unnecessary full-tensor round trip hurts directly. For example, in a DiT block with `[48339, 7168]` BF16 activations (~660 MB/tensor):
- Unfused `x = x + other * gate; h = rmsnorm(x) * (1 + scale) + shift` moves **~4.7 GB** across HBM.
- A **single fused kernel** updating `x` in-place while accumulating `sum_sq` in Pass 1 (keeping `x` hot in L1) and writing modulated `h` in Pass 2 cuts HBM traffic to **~2.1 GB** (**>2× speedup**).
- **Key rules for bandwidth kernels**:
  - Load/store **128 bits per thread (`uint4`)** = 8 × BF16/FP16 elements per instruction.
  - Eliminate scratch tensors completely (e.g., in optical-flow warping like FILMNet, compute normalized bilinear coordinates directly inside the kernel from `(image, flow)` instead of materializing an FP32 copy + `meshgrid` + `grid_sample` grid).
  - Avoid `torch.compile` on dynamic shapes if a small, clean 40-line CUDA kernel gives guaranteed zero-overhead fusion across all shapes.

### 3.4 Warp & Sub-Warp Safety Rules (Avoid Hard GPU Hangs!)

Ampere (`sm_86`) uses independent thread scheduling. A single divergent sync mask will **hard-deadlock the GPU**:

1. **Match `__shfl_*_sync` masks to the exact participating lanes**:
   - **Never** pass `0xffffffff` to a 16-lane sub-warp shuffle (`width=16`) inside a branch like `if (t < S)`! When `S` is **odd** (e.g. `S = 48339`), lanes `0..15` take the branch while lanes `16..31` skip it, causing an infinite hang.
   - Instead, compute the exact 16-lane sub-warp mask:
     ```cpp
     uint32_t sub_mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
     float o = __shfl_xor_sync(sub_mask, v, mask, 16);
     ```
2. **Never place `__syncthreads()` inside a non-uniform branch**: Every `continue`/`break`/`if` before `__syncthreads()` must depend *only* on CTA-uniform values (e.g., shared-memory flags or block-level dimensions).
3. **Clear the full padded stride of shared memory**, not just active rows/words (e.g., clear `M_TILE * MAX_WORDS`, not `M_TILE * n_words`).
4. **Always test odd & non-tile-multiple shapes** (e.g., `S = 4115`, `S % 64 = 19`, `M_BLOCKS % 16 = 1`) with a hard `timeout` wrapper before testing at full scale.

### 3.5 Compilation Flags

```python
extra_cuda_cflags = ["-O3", "-arch=sm_86", "--use_fast_math"]
```
- Pin `-arch=sm_86` directly so NVCC emits native GA102 SASS without PTX JIT startup cost.
- Check register usage and spills during development with `extra_cuda_cflags + ["-Xptxas", "-v"]`.

---

## 4. Multi-GPU Optimization (2+ A4500s over PCIe Gen4 `PHB`)

### 4.1 The PCIe Roofline Rule (When 2 GPUs Win vs. Lose)

Over PCIe Gen4 x16 (`PHB`), practical pinned bidirectional throughput is roughly **~22–25 GB/s** each way. Before parallelizing an op across 2 GPUs, compute:

$$T_{\text{xfer}} = \frac{\text{Bytes}_{\text{in}} + \text{Bytes}_{\text{out}}}{24\text{ GB/s}}$$

- **Rule of thumb**: Multi-GPU only wins if **$T_{\text{compute\_1gpu}} > 2.5 \times T_{\text{xfer}}$**, or if you can **compress the payload before transfer**.
- **Concrete example (`S=48339, H=56, D=128`)**:
  - Shipping raw **BF16** Q/K/V/O for 24 heads ≈ **1.14 GB** each way → transfer + Python overhead eats the gain (**flat / slower**).
  - Quantizing once on the primary GPU and shipping **INT8** Q/K/V (2× smaller) in **4-head chunks** overlaps DMA behind compute → **`371 ms → 220 ms` (`1.69×` faster)**, hitting ~99.9% of the theoretical Amdahl limit.

### 4.2 PCIe `PHB` Transfer Rules (Do Not Use Naive P2P!)

On desktop/workstation boards with `PHB` topology (GPUs connected through the CPU root complex):
- **Avoid direct `tensor.to(peer_dev)` / `cudaMemcpyPeer` for many small tensors**: Without optimal BAR/P2P support, direct GPU-to-GPU copies can stall at ~40–50 ms per tensor.
- **Stage through pinned host memory (`pin_memory=True`)** using a **2-slot ring buffer** and **5 dedicated CUDA streams**:
  1. `s0_d2h` (primary): `GPU_primary → pinned_host[slot]`
  2. `s1_h2d` (peer): `pinned_host[slot] → GPU_peer[slot]` (waits on `ev_d2h_done[slot]`)
  3. `s1_cmp` (peer): run kernel on `GPU_peer[slot]` (waits on `ev_h2d_done[slot]`)
  4. `s1_d2h` (peer): `GPU_peer_out[slot] → pinned_host_out[slot]` (waits on `ev_cmp_done[slot]`)
  5. `s0_h2d` (primary): `pinned_host_out[slot] → GPU_primary_out` (waits on `ev_d1_out_done[slot]`)
- **Use an asymmetric split (~55–57% primary, ~43–45% peer)**: The primary GPU starts computing immediately at `t = 0` while chunk 0 is in flight to the peer GPU, so both GPUs finish at the exact same instant.
- **Use small chunks (e.g., 4 heads/chunk)**: Minimizes first-chunk arrival latency (~10 ms) and caps peer staging VRAM to ~150 MB instead of gigabytes.

### 4.3 Multi-GPU Parallelism Hierarchy (Best → Worst on PCIe)

| Rank | Strategy | Typical Speedup (2× A4500) | Best Use Cases |
| :---: | :--- | :---: | :--- |
| **1** | **Independent Frame / Batch / Temporal Chunk Parallelism** | **1.7× – 1.95×** | Frame interpolation (FILMNet), VAE temporal chunk decoding, batched inference. Weights are tiny/cloned once; inputs/outputs are small RGB/latent slices. |
| **2** | **Pipelined Head-Parallel Quantized Attention** | **1.6× – 1.85×** | Long-sequence DiT self-attention (`S ≥ 16k`). Prep/quantize once on primary, stream INT8 chunks to peer. |
| **3** | **Pipeline Parallelism (Stage Split)** | **1.4× – 1.7×** | Only useful when batch/microbatch ≥ 2 (or CFG pos/neg split across GPUs); single-microbatch stalls one GPU. |
| **4** | **Tensor Parallelism (AllReduce per layer)** | **Usually < 1.1× or slower** | Avoid over PCIe `PHB` unless hidden dim & sequence length are huge; synchronization latency kills it. |

### 4.4 Working Safely with DynamicVRAM (`comfy-aimdo`) & Multi-Device Flags

When integrating multi-GPU code into ComfyUI (especially with `--default-device=1` or DynamicVRAM enabled):
1. **Never assume `cuda:0` is primary**: Always derive `primary = tensor.device` and dynamically pick `peer` as another `sm_86` (or compatible CUDA) GPU with sufficient free VRAM.
2. **Respect `torch.cuda.device(peer)` / `CUDAGuard`**: Always set device context before launching kernels or DLPack exports on non-default GPUs.
3. **Do not guard peer cloning with `all(p.device == device)`**: Under ComfyUI DynamicVRAM (`ModelPatcherDynamic` + `comfy-aimdo`), weights live on CPU / `TensorFileSlice` until each layer executes. Instead:
   - Check that no submodule has dynamic LoRA/weight patches (`weight_function` / `bias_function`) if cloning raw weights.
   - Materialize `_comfy_tensor_file_slice` directly onto the peer GPU, preserve `QuantizedTensor` subclasses (e.g. `int8_convrot`), stage CUDA→CUDA tensors via CPU, and strip DynamicVRAM hooks (`_v`, `_v_block`, `_prefetch`) on the temporary peer copy.
4. **Pause `comfy_aimdo`'s memory compiler (`malloc_graph`) around peer-GPU allocations & frees**:
   - Under ComfyUI's default `cudaMallocAsync` + `comfy-aimdo` memory compiler (`malloc_graph_scope(prim_dev)`), `cuMemAllocAsync` calls on the active thread are intercepted and served from `prim_dev`'s VMM graph context.
   - Allocating `peer_dev` tensors without `with comfy.model_prefetch.pause_malloc_graph():` hands back a `prim_dev` pointer to `peer_dev`, crashing `cuMemcpyHtoDAsync_v2` / `cuMemFreeAsync` with `CUDA_ERROR_INVALID_VALUE` (`Unable to access operand in the specified context`) and aborting inside `~TensorImpl()`.
   - Allocate the final primary-GPU output tensor *before* pausing, run all peer-GPU/pinned allocations, streams, and frees inside `with comfy.model_prefetch.pause_malloc_graph():`, and fall back to 1-GPU if `torch.cuda.is_current_stream_capturing()` is `True`.
5. **Release the GIL & set `CUDAGuard` in custom C++/pybind11 extensions, and avoid cross-thread writes to inference tensors**:
   - Always bind CUDA entry points with `py::call_guard<py::gil_scoped_release>()` and construct `c10::cuda::CUDAGuard device_guard(tensor.device());` inside every C++ launcher—otherwise two Python threads launching custom kernels under `cudaMallocAsync` + `comfy-aimdo` can deadlock on GIL vs. CUDA allocator/driver locks.
   - PyTorch's `torch.inference_mode()` is thread-local: if a worker thread writes in-place into an output tensor allocated on ComfyUI's main thread, PyTorch raises `Inplace update to inference tensor outside InferenceMode is not allowed`. Have the peer worker return/populate its own buffer and copy into the main output tensor on the main thread after `join()`.
6. **Leave `0.00 MB` resident on the peer GPU when done**: Destroy temporary peer model clones inside a `try ... finally` block and `torch.cuda.empty_cache()` (or reuse bounded scratch buffers cleanly) so VRAM stays available for other models and display output.

---

## 5. Measured Reference Wins (Dual RTX A4500, MiniMax-H3 Video Pipeline)

Real-world timings measured on 2× RTX A4500 (`cuda:1` primary, `cuda:0` peer, `480×832` video workflow):

| Component | Baseline (1× A4500) | Optimized (`sm_86` + 2× A4500) | Speedup | Key Technique |
| :--- | :---: | :---: | :---: | :--- |
| **Sparse Attention (`S=48339, H=56, D=128, topk=0.35, tail=True, token_aug=128`)** | `371.2 ms` (`comfy_kitchen`) | **`219.9 ms`** (`ops_sm86` 2-GPU) | **1.69×** | INT8 `m16n8k32` + Hadamard-128 + Smooth-K + native `token_aug` + 5-stream INT8 chunk pipeline |
| **Sparse Attention (`token_aug=0`)** | `~340 ms` | **`177.6 ms`** (`ops_sm86` 2-GPU) | **~1.9×** | Same INT8 pipeline without token-aug pass |
| **DiTBlock Norms & Gated Residuals (`[48339, 7168]`)** | Unfused PyTorch ops (~4.7 GB HBM) | Fused `uint4` CUDA kernels (~2.1 GB HBM) | **~2.2×** | In-place residual update + L1-hot RMSNorm + AdaLN modulation |
| **FILMNet Frame Interpolation (`480×832`, DynamicVRAM)** | `10.78 it/s` (1-GPU) | **`20.04 it/s`** (2-GPU + fused `film_warp`) | **1.85×** | Fused bilinear warp (no FP32/grid allocs) + DynamicVRAM-safe peer clone + frame-pair split |
| **MiniMax-H3 Video VAE (`int8_convrot`, DynamicVRAM)** | `3.13 s` (51f) | **`2.24 s`** (51f; ~1.7–1.8× on 241f) | **1.40–1.8×** | DynamicVRAM `TensorFileSlice` + `QuantizedTensor` peer clone + temporal-chunk split |

---

## 6. Pre-Flight Checklist for Any New `sm_86` Kernel

Before shipping a new kernel or multi-GPU path:

- [ ] **Spill check**: Compiled with `-arch=sm_86 -Xptxas -v` → **0 spill stores / 0 spill loads**.
- [ ] **Occupancy check**: Dynamic + static smem **≤ 32 KiB** (3 CTAs/SM) or **≤ 48 KiB** (2 CTAs/SM).
- [ ] **Warp safety**: Every `__shfl_*_sync` uses the exact active mask (especially 16-lane sub-warps); no `__syncthreads()` inside divergent branches.
- [ ] **Edge shapes**: Tested on **odd sequence lengths** (`S % 64 = 19`), non-multiple-of-16 block counts, small `S`, and full production `S` (under a hard timeout).
- [ ] **Device symmetry**: Tested with **both** `cuda:0` and `cuda:1` as primary device (`--default-device=1`).
- [ ] **DynamicVRAM check**: Tested with `ModelPatcherDynamic` + `comfy-aimdo` enabled (not just eager `.cuda()`).
- [ ] **Numerical accuracy**: Verified cosine similarity / max abs diff against FP32 reference (`max_diff == 0.0` for exact 1-GPU vs 2-GPU splits; `cos > 0.999` for INT8 attention).
- [ ] **Memory hygiene**: Confirmed `torch.cuda.memory_allocated(peer) == 0` after multi-GPU model helpers return.
- [ ] **Real-shape benchmark**: Measured wall-clock time on production shapes vs. the existing ComfyUI/PyTorch baseline (never assume a custom or 2-GPU path is faster without measuring!).
