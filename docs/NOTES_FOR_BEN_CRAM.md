# Notes for Ben (CRAM — arXiv:2611.17309): What to Borrow from TensorSAT

**To:** Benjamin Hoover (Prefrontal / CRAM)  
**From:** Nicholas Charles Mynhardt (Stratum Research Group — `TensorSAT` & `TensorSAT-Rust`)  
**Context:** Following our head-to-head CUDA benchmarks ([`benchmark_cram_vs_tensorsat.py`](../benchmark_cram_vs_tensorsat.py) and [`benchmark_reasoning_tasks.py`](../benchmark_reasoning_tasks.py)) comparing CRAM's Hopfield–Tank energy descent against looped Transformers (`TRM`/`HRM`) and `TensorSAT`.

---

## Why CRAM + TensorSAT Fit Together

CRAM's core insight—**learning an explicit energy function and using scalar energy as an adaptive stopping criterion**—is dramatically faster than unrolled BPTT on small fixed grids (`4×4`/`9×9` Sudoku, `15×15` `Maze-Unique`, `N=8` N-Queens, 12-node 3-COL).

Where dense pairwise Hopfield–Tank energies ($E(x) = \frac{1}{2} x^T W x$) hit a wall is **quadratic scaling** ($O(N^2)$ coupling matrix $W$) and **per-step kernel launch overhead** as problem size $N$ grows (`Maze-Hard` at `N=900`+, large graphs, or long-context symbolic reasoning). Below are the **6 concrete components from `TensorSAT`** you can borrow directly to speed up CRAM at scale.

---

## 6 Items to Borrow from TensorSAT

### 1. $\mathcal{O}(N)$ Global Coupling via Singlet-Swap Uncrossing (`tensorsat/attention.py`)
- **The bottleneck in CRAM:** A dense pairwise interaction matrix $W \in \mathbb{R}^{N \times N}$ costs $O(N^2)$ FLOPs and memory per descent step (already $729^2$ on `9×9` Sudoku and $900^2$ on `30×30` Maze-Hard).
- **What to borrow:** Replace dense all-to-all $W x$ with `SingletAttention`'s exact discrete singlet-swap factorization ($\text{SWAP} = I - 2|\Psi^-\rangle\langle\Psi^-|$), which contracts global interactions in **$\mathcal{O}(N)$ time** with $O(1)$ recursive state updates ($S_t = S_{t-1} + k_t^T v_t$).
- **Measured speedup (RTX 5060 Ti, 16 reasoning loops, `D=512, H=8`):**
  - `N = 900` (`Maze-Hard` length): **`1.38× faster`** than looped Softmax (`8.72 ms` vs `12.05 ms`).
  - `N = 4,096`: **`2.92× faster`** (`37.52 ms` vs `109.57 ms`).
  - `N = 65,536`: **`17.61× faster`** (`38.92 ms` vs `685.24 ms`).

### 2. Hybrid Local Stencil + Global Linear Energy (`tensorsat/hybrid.py`)
- **The bottleneck in CRAM:** `Maze-Unique` / `Maze-Hard` only needs a 18-parameter local `3×3` stencil for adjacency, whereas `Sudoku` and general CSPs mix **local constraints** (3×3 boxes / neighbors) with **global constraints** (full rows/columns/all-different).
- **What to borrow:** `HybridSingletAttention` blends an exact local window ($W=128$) with the $\mathcal{O}(N)$ global singlet accumulator via learned gating:
  $$\text{Update}(x) = g_{\text{local}} \cdot \text{LocalStencil}(x) + g_{\text{global}} \cdot \text{SingletGlobal}(x)$$
  This lets CRAM keep its tiny sparse local energy while scaling global constraints linearly.

### 3. Fused Triton JIT Kernel (`tensorsat/triton_kernel.py`)
- **The bottleneck in CRAM:** Running 50–250 short PyTorch descent steps per puzzle spends most of its wall time on CUDA kernel launch overhead rather than ALU math.
- **What to borrow:** Fuse the per-step accumulation, clamping, and energy-threshold check into a single **Triton JIT kernel** (following `tensorsat/triton_kernel.py`). Even on `N=900` (`Maze-Hard`), fusing the inner loop eliminates Python dispatch overhead across all 125+ descent steps.

### 4. Bounded-Spectral-Radius Stabilizers (`tensorsat/stabilizer.py`)
- **The bottleneck in CRAM:** Momentum descent on learned energies can oscillate or blow up on harder/deeper puzzles if step sizes aren't hand-tuned per task.
- **What to borrow:** `DecayStabilizer` ($S_t = \gamma^C S_{t-1} + K_s^T V$) and `StateRMSNorm` keep iterative state norms strictly bounded across arbitrary loop depths without hand-tuned per-task LR schedules.

### 5. Exact `#SAT` Solution-Count & Uniqueness Gate (`tensorsat/uncrossing.py`)
- **The bottleneck in CRAM:** On `Maze-Hard` with cycles or under-constrained puzzles, local dead-end pruning or energy descent can stall on cycles or fail to distinguish unique vs. multiple solutions.
- **What to borrow:** `eval_slice_A` performs exact, lossless discrete contraction using $\{-1, 0, 1\}$ phase factors (**`0` drift in FP64**), giving you an exact `#SAT` verifier for dataset curation (`Maze-Unique`, unique-solution `Sudoku-Extreme`) and a ground-truth check against local minima.

### 6. Single-Core CPU / Edge Execution (`TensorSAT-Rust`)
- **The bottleneck in CRAM:** CRAM's quickstart currently requires an NVIDIA GPU.
- **What to borrow:** `TensorSAT-Rust` implements the exact same $\mathcal{O}(1)$-per-step singlet recurrence in native Rust, sustaining **`75,000+` tokens/s on a single CPU core** (`0.013 ms/step`), making energy-gated iterative reasoning viable on CPU-only edge hardware.

---

## Reproducing Our Head-to-Head Benchmarks

```bash
# 4x4 & 9x9 Sudoku (CRAM energy descent) + TensorSAT exact #SAT & SingletAttention
.venv/bin/python benchmark_cram_vs_tensorsat.py

# Maze-Unique (15x15), Maze-Hard (31x31), N-Queens (N=8), Graph 3-COL, 9x9 Sudoku,
# and side-by-side CRAM vs Looped-TRM (Softmax) vs Looped-TensorSAT
.venv/bin/python benchmark_reasoning_tasks.py
```
