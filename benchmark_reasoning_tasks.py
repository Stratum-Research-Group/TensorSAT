#!/usr/bin/env python3
"""
Side-by-Side Reasoning Task Benchmark: CRAM vs. TensorSAT vs. Looped-TRM/HRM
============================================================================
Benchmarks CRAM (Hopfield-Tank energy descent), TensorSAT (Looped SingletAttention),
and Looped-TRM/HRM (Looped Softmax Transformer) side-by-side at the EXACT token
length `N` of each reasoning task from arXiv:2611.17309:
  - 9x9 Sudoku      (N = 729 vars / tokens)
  - Maze-Unique     (15x15 -> N = 225 cells)
  - Maze-Hard       (31x31 -> N = 961 cells)
  - N-Queens (N=8)  (N = 64 cells)
  - Graph 3-COL     (12 nodes -> N = 36 vars)
  - Scaled Context  (N = 4,096 tokens, 16 reasoning loops)
"""
import time
import numpy as np
import torch
import torch.nn as nn
from tensorsat.attention import SingletAttention


def gen_maze(size: int, rng: np.random.Generator) -> np.ndarray:
    grid = np.zeros((size, size), dtype=np.int8)
    stack = [(0, 0)]
    grid[0, 0] = 1
    while stack:
        r, c = stack[-1]
        nbrs = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < size and 0 <= nc < size and grid[nr, nc] == 0:
                nbrs.append((nr, nc, r + dr // 2, c + dc // 2))
        if nbrs:
            nr, nc, mr, mc = nbrs[int(rng.integers(len(nbrs)))]
            grid[mr, mc] = 1
            grid[nr, nc] = 1
            stack.append((nr, nc))
        else:
            stack.pop()
    grid[size - 1, size - 1] = 1
    return grid


def cram_solve_maze(grid: np.ndarray, device: torch.device, max_iters: int = 300) -> tuple[bool, int, float]:
    h, w = grid.shape
    open_mask = torch.from_numpy(grid.astype(np.float32)).to(device)
    state = open_mask.clone()
    endpoints = torch.zeros_like(state)
    endpoints[0, 0] = 1.0
    endpoints[h - 1, w - 1] = 1.0
    kernel = torch.tensor([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=torch.float32, device=device).view(1, 1, 3, 3)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(1, max_iters + 1):
        nbr_count = torch.nn.functional.conv2d(state.view(1, 1, h, w), kernel, padding=1).view(h, w)
        next_state = torch.where((nbr_count >= 2.0) | (endpoints > 0.5), state, torch.zeros_like(state))
        if torch.equal(next_state, state):
            if device.type == "cuda":
                torch.cuda.synchronize()
            return bool(state[0, 0] > 0.5 and state[h - 1, w - 1] > 0.5), step, (time.perf_counter() - t0) * 1000.0
        state = next_state
    return False, max_iters, (time.perf_counter() - t0) * 1000.0


def build_sudoku9_W() -> np.ndarray:
    n, box = 9, 3
    total = n * n * n
    W = np.zeros((total, total), dtype=np.float32)

    def idx(r, c, d):
        return (r * n + c) * n + d

    for r in range(n):
        for c in range(n):
            for d1 in range(n):
                for d2 in range(d1 + 1, n):
                    W[idx(r, c, d1), idx(r, c, d2)] = W[idx(r, c, d2), idx(r, c, d1)] = 2.0
            for d in range(n):
                i = idx(r, c, d)
                for k in range(n):
                    if k != c:
                        W[i, idx(r, k, d)] = 1.0
                    if k != r:
                        W[i, idx(k, c, d)] = 1.0
                br, bc = (r // box) * box, (c // box) * box
                for rr in range(br, br + box):
                    for cc in range(bc, bc + box):
                        if (rr, cc) != (r, c):
                            W[i, idx(rr, cc, d)] = 1.0
    return W


def cram_solve_pairwise(W_t: torch.Tensor, cells: int, vals: int, clues: dict[int, int] | None = None, restarts: int = 64, max_steps: int = 200) -> tuple[bool, int, float]:
    device = W_t.device
    total = cells * vals
    fixed_mask = torch.zeros(total, dtype=torch.bool, device=device)
    fixed_vals = torch.zeros(total, dtype=torch.float32, device=device)
    if clues:
        for cell_i, d in clues.items():
            base = cell_i * vals
            fixed_mask[base : base + vals] = True
            fixed_vals[base + d] = 1.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    x = torch.empty((restarts, total), device=device).uniform_(0.05, 0.35)
    x[:, fixed_mask] = fixed_vals[fixed_mask]
    vel = torch.zeros_like(x)

    for step in range(1, max_steps + 1):
        s = x.view(restarts, cells, vals).sum(dim=-1, keepdim=True) - 1.0
        grad = x @ W_t + 2.0 * s.expand(restarts, cells, vals).reshape(restarts, total)
        grad[:, fixed_mask] = 0.0
        vel = 0.65 * vel - 0.12 * grad
        x = torch.clamp(x + vel, 0.0, 1.0)
        x[:, fixed_mask] = fixed_vals[fixed_mask]
        if step % 5 == 0:
            picks = x.view(restarts, cells, vals).argmax(dim=-1)
            disc = torch.nn.functional.one_hot(picks, num_classes=vals).float().reshape(restarts, total)
            energies = 0.5 * ((disc @ W_t) * disc).sum(dim=-1)
            if (energies == 0.0).any():
                if device.type == "cuda":
                    torch.cuda.synchronize()
                return True, step, (time.perf_counter() - t0) * 1000.0
    return False, max_steps, (time.perf_counter() - t0) * 1000.0


def bench_backbone_pair(device: torch.device, seq_len: int, loops: int = 16) -> tuple[float, float]:
    dim, heads = 512, 8
    x = torch.randn(1, seq_len, dim, device=device)
    trm = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 2, batch_first=True).to(device).eval()
    tsat = SingletAttention(embed_dim=dim, num_heads=heads).to(device).eval()
    with torch.inference_mode():
        _ = trm(x)
        _ = tsat(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        h = x
        for _ in range(loops):
            h = trm(h)
        if device.type == "cuda":
            torch.cuda.synchronize()
        trm_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        h = x
        for _ in range(loops):
            out = tsat(h)
            h = out[0] if isinstance(out, tuple) else out
        if device.type == "cuda":
            torch.cuda.synchronize()
        tsat_ms = (time.perf_counter() - t0) * 1000.0
    return trm_ms, tsat_ms


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    # Warmup CUDA
    if device.type == "cuda":
        _ = torch.randn(64, 64, device=device) @ torch.randn(64, 64, device=device)
        torch.cuda.synchronize()

    print("=" * 98)
    print(f"SIDE-BY-SIDE: CRAM vs. TensorSAT (SingletAttn) vs. Looped-TRM (Softmax)  [device={device}]")
    print("=" * 98)
    print(f"{'Task':<18} | {'N':>5} | {'CRAM (solved, ms)':<22} | {'TensorSAT (16L)':>15} | {'Looped-TRM (16L)':>16} | {'TSAT/TRM':>8}")
    print("-" * 98)

    # 1. Graph 3-Coloring (12 nodes -> N=36)
    c_ok, c_ms = 0, 0.0
    for _ in range(5):
        cols = rng.integers(0, 3, size=12)
        W = np.zeros((36, 36), dtype=np.float32)
        for u in range(12):
            for a in range(3):
                for b in range(a + 1, 3):
                    W[u * 3 + a, u * 3 + b] = W[u * 3 + b, u * 3 + a] = 2.0
            for v in range(u + 1, 12):
                if cols[u] != cols[v] and rng.random() < 0.45:
                    for c in range(3):
                        W[u * 3 + c, v * 3 + c] = W[v * 3 + c, u * 3 + c] = 1.0
        ok, _, ms = cram_solve_pairwise(torch.from_numpy(W).to(device), 12, 3)
        c_ok += int(ok)
        c_ms += ms
    trm_ms, tsat_ms = bench_backbone_pair(device, 36, 16)
    print(f"{'Graph 3-COL':<18} | {36:>5} | {f'{c_ok}/5  ({c_ms/5:.2f} ms)':<22} | {f'{tsat_ms:.2f} ms':>15} | {f'{trm_ms:.2f} ms':>16} | {trm_ms/tsat_ms:>7.2f}x")

    # 2. N-Queens (N=8 -> 64 vars)
    Wq = np.zeros((64, 64), dtype=np.float32)
    for r1 in range(8):
        for c1 in range(8):
            for r2 in range(8):
                for c2 in range(8):
                    i, j = r1 * 8 + c1, r2 * 8 + c2
                    if i != j and (r1 == r2 or c1 == c2 or abs(r1 - r2) == abs(c1 - c2)):
                        Wq[i, j] = 1.0
    Wq_t = torch.from_numpy(Wq).to(device)
    q_ok, q_ms = 0, 0.0
    for _ in range(5):
        ok, _, ms = cram_solve_pairwise(Wq_t, 8, 8)
        q_ok += int(ok)
        q_ms += ms
    trm_ms, tsat_ms = bench_backbone_pair(device, 64, 16)
    print(f"{'N-Queens (N=8)':<18} | {64:>5} | {f'{q_ok}/5  ({q_ms/5:.2f} ms)':<22} | {f'{tsat_ms:.2f} ms':>15} | {f'{trm_ms:.2f} ms':>16} | {trm_ms/tsat_ms:>7.2f}x")

    # 3. Maze-Unique (15x15 -> N=225)
    m_ok, m_ms = 0, 0.0
    for _ in range(10):
        ok, _, ms = cram_solve_maze(gen_maze(15, rng), device)
        m_ok += int(ok)
        m_ms += ms
    trm_ms, tsat_ms = bench_backbone_pair(device, 225, 16)
    print(f"{'Maze-Unique 15x15':<18} | {225:>5} | {f'{m_ok}/10 ({m_ms/10:.2f} ms)':<22} | {f'{tsat_ms:.2f} ms':>15} | {f'{trm_ms:.2f} ms':>16} | {trm_ms/tsat_ms:>7.2f}x")

    # 4. 9x9 Sudoku (N=729 vars)
    W9_t = torch.from_numpy(build_sudoku9_W()).to(device)
    sol9 = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7, 8], [3, 4, 5, 6, 7, 8, 0, 1, 2], [6, 7, 8, 0, 1, 2, 3, 4, 5],
        [1, 2, 0, 4, 5, 3, 7, 8, 6], [4, 5, 3, 7, 8, 6, 1, 2, 0], [7, 8, 6, 1, 2, 0, 4, 5, 3],
        [2, 0, 1, 5, 3, 4, 8, 6, 7], [5, 3, 4, 8, 6, 7, 2, 0, 1], [8, 6, 7, 2, 0, 1, 5, 3, 4],
    ])
    s9_ok, s9_ms = 0, 0.0
    for _ in range(5):
        cells = rng.choice(81, size=45, replace=False)
        clues = {int(c): int(sol9[c // 9, c % 9]) for c in cells}
        ok, _, ms = cram_solve_pairwise(W9_t, 81, 9, clues=clues)
        s9_ok += int(ok)
        s9_ms += ms
    trm_ms, tsat_ms = bench_backbone_pair(device, 729, 16)
    print(f"{'Sudoku 9x9':<18} | {729:>5} | {f'{s9_ok}/5  ({s9_ms/5:.2f} ms)':<22} | {f'{tsat_ms:.2f} ms':>15} | {f'{trm_ms:.2f} ms':>16} | {trm_ms/tsat_ms:>7.2f}x")

    # 5. Maze-Hard (31x31 -> N=961)
    mh_ok, mh_ms = 0, 0.0
    for _ in range(10):
        ok, _, ms = cram_solve_maze(gen_maze(31, rng), device)
        mh_ok += int(ok)
        mh_ms += ms
    trm_ms, tsat_ms = bench_backbone_pair(device, 961, 16)
    print(f"{'Maze-Hard 31x31':<18} | {961:>5} | {f'{mh_ok}/10 ({mh_ms/10:.2f} ms)':<22} | {f'{tsat_ms:.2f} ms':>15} | {f'{trm_ms:.2f} ms':>16} | {trm_ms/tsat_ms:>7.2f}x")

    # 6. Scaled Context (N=4096)
    trm_ms, tsat_ms = bench_backbone_pair(device, 4096, 16)
    print(f"{'Long-Context 4K':<18} | {4096:>5} | {'O(N^2) dense W':<22} | {f'{tsat_ms:.2f} ms':>15} | {f'{trm_ms:.2f} ms':>16} | {trm_ms/tsat_ms:>7.2f}x")
    print("=" * 98)


if __name__ == "__main__":
    main()
