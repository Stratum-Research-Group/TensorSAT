#!/usr/bin/env python3
"""
CRAM (Hopfield-Tank Energy Descent, arXiv:2611.17309) vs. TensorSAT
===================================================================
Head-to-head benchmark on structured CSPs & sequence attention:
1. CRAM-style Energy-Based Solver (4x4 & 9x9 Sudoku, PyTorch GPU/CPU):
   minimizes pairwise constraint energy E(x) = 0.5 x^T W x via momentum descent
   with energy-gated early stopping.
2. TensorSAT Exact Singlet-Uncrossing Contraction (`eval_slice_A`, 0 drift)
   and `SingletAttention` linear O(N) forward benchmark.
"""
import time
import numpy as np
import torch
from tensorsat.uncrossing import eval_slice_A
from tensorsat.attention import SingletAttention


def build_sudoku_energy_matrix(box: int) -> np.ndarray:
    """Pairwise penalty matrix W for (box^2 x box^2) Sudoku."""
    n = box * box
    total = n * n * n
    W = np.zeros((total, total), dtype=np.float32)

    def idx(r: int, c: int, d: int) -> int:
        return (r * n + c) * n + d

    for r in range(n):
        for c in range(n):
            for d1 in range(n):
                for d2 in range(d1 + 1, n):
                    i, j = idx(r, c, d1), idx(r, c, d2)
                    W[i, j] = W[j, i] = 2.0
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


def cram_solve_sudoku_torch(
    clues: dict[tuple[int, int], int],
    W_t: torch.Tensor,
    box: int,
    restarts: int = 32,
    max_steps: int = 200,
) -> tuple[bool, int, float]:
    """Batched CRAM-style Hopfield-Tank descent across `restarts` parallel trajectories."""
    device = W_t.device
    n = box * box
    cells = n * n
    total = cells * n

    fixed_mask = torch.zeros(total, dtype=torch.bool, device=device)
    fixed_vals = torch.zeros(total, dtype=torch.float32, device=device)
    for (r, c), d in clues.items():
        base = (r * n + c) * n
        fixed_mask[base : base + n] = True
        fixed_vals[base + d] = 1.0

    t0 = time.perf_counter()
    x = torch.empty((restarts, total), device=device).uniform_(0.05, 0.35)
    x[:, fixed_mask] = fixed_vals[fixed_mask]
    vel = torch.zeros_like(x)

    for step in range(1, max_steps + 1):
        cell_sums = x.view(restarts, cells, n).sum(dim=-1, keepdim=True) - 1.0
        grad = x @ W_t + 2.0 * cell_sums.expand(restarts, cells, n).reshape(restarts, total)
        grad[:, fixed_mask] = 0.0
        vel = 0.65 * vel - 0.12 * grad
        x = torch.clamp(x + vel, 0.0, 1.0)
        x[:, fixed_mask] = fixed_vals[fixed_mask]

        if step % 5 == 0 or step == 1:
            picks = x.view(restarts, cells, n).argmax(dim=-1)
            disc = torch.nn.functional.one_hot(picks, num_classes=n).float().reshape(restarts, total)
            energies = 0.5 * ((disc @ W_t) * disc).sum(dim=-1)
            if (energies == 0.0).any():
                if device.type == "cuda":
                    torch.cuda.synchronize()
                return True, step, (time.perf_counter() - t0) * 1000.0

    if device.type == "cuda":
        torch.cuda.synchronize()
    return False, max_steps, (time.perf_counter() - t0) * 1000.0


def tensorsat_exact_crossing_count(lam: int = 2) -> tuple[int, int, float]:
    dim = 1 << lam
    W1 = np.array([[1 if x != y else 0 for y in range(dim)] for x in range(dim)], dtype=np.int64)
    W2 = np.array([[1 if (u ^ v) != 0 else 0 for v in range(dim)] for u in range(dim)], dtype=np.int64)
    z_direct = int(sum(W1[x, y] * W2[y, x] for x in range(dim) for y in range(dim)))

    t0 = time.perf_counter()
    z_singlet = 0
    for i in range(lam + 1):
        for x in range(dim):
            for y in range(dim):
                if W1[x, y] == 0:
                    continue
                for u in range(dim):
                    for v in range(dim):
                        if W2[u, v] == 0:
                            continue
                        coeff = eval_slice_A(lam, i, x, y, u, v)
                        if coeff != 0:
                            z_singlet += int(W1[x, y]) * coeff * int(W2[u, v])
    return z_direct, z_singlet, (time.perf_counter() - t0) * 1000.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)

    print("=" * 74)
    print(f"CRAM (Hopfield-Tank Energy Descent) vs. TensorSAT  [device={device}]")
    print("=" * 74)

    # 1. CRAM 4x4 Sudoku (10 puzzles)
    W4 = torch.from_numpy(build_sudoku_energy_matrix(2)).to(device)
    sol4 = np.array([[0, 1, 2, 3], [2, 3, 0, 1], [1, 0, 3, 2], [3, 2, 1, 0]])
    s4, st4, ms4 = 0, 0, 0.0
    for _ in range(10):
        cells = rng.choice(16, size=6, replace=False)
        clues = {(int(c // 4), int(c % 4)): int(sol4[c // 4, c % 4]) for c in cells}
        ok, steps, ms = cram_solve_sudoku_torch(clues, W4, box=2, restarts=16, max_steps=100)
        s4 += int(ok)
        st4 += steps
        ms4 += ms
    print(f"[CRAM Energy Descent]   4x4 Sudoku (64 vars):  solved={s4}/10, avg_steps={st4/10:.1f}, avg_time={ms4/10:.2f} ms")

    # 2. CRAM 9x9 Sudoku (5 puzzles, 45 clues -> 36 blanks, 729 vars)
    W9 = torch.from_numpy(build_sudoku_energy_matrix(3)).to(device)
    sol9 = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7, 8],
        [3, 4, 5, 6, 7, 8, 0, 1, 2],
        [6, 7, 8, 0, 1, 2, 3, 4, 5],
        [1, 2, 0, 4, 5, 3, 7, 8, 6],
        [4, 5, 3, 7, 8, 6, 1, 2, 0],
        [7, 8, 6, 1, 2, 0, 4, 5, 3],
        [2, 0, 1, 5, 3, 4, 8, 6, 7],
        [5, 3, 4, 8, 6, 7, 2, 0, 1],
        [8, 6, 7, 2, 0, 1, 5, 3, 4],
    ])
    s9, st9, ms9 = 0, 0, 0.0
    for _ in range(5):
        cells = rng.choice(81, size=45, replace=False)
        clues = {(int(c // 9), int(c % 9)): int(sol9[c // 9, c % 9]) for c in cells}
        ok, steps, ms = cram_solve_sudoku_torch(clues, W9, box=3, restarts=64, max_steps=250)
        s9 += int(ok)
        st9 += steps
        ms9 += ms
    print(f"[CRAM Energy Descent]   9x9 Sudoku (729 vars): solved={s9}/5, avg_steps={st9/5:.1f}, avg_time={ms9/5:.2f} ms")

    # 3. TensorSAT Exact Singlet-Uncrossing #SAT
    for lam in (1, 2, 3):
        z_dir, z_sing, ms = tensorsat_exact_crossing_count(lam=lam)
        assert z_dir == z_sing
        print(f"[TensorSAT Exact #SAT]  lambda={lam} (dim={1<<lam}): Z={z_sing}, drift=0 ({ms:.3f} ms)")

    # 4. TensorSAT SingletAttention O(N) forward pass (N=4096, D=512, H=8)
    with torch.inference_mode():
        attn = SingletAttention(embed_dim=512, num_heads=8).to(device)
        x_seq = torch.randn(1, 4096, 512, device=device)
        _ = attn(x_seq)  # warmup
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = attn(x_seq)
        if isinstance(out, tuple):
            out = out[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        attn_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[TensorSAT Attention]   N=4096, H=8, D=512: shape={tuple(out.shape)}, time={attn_ms:.2f} ms")


if __name__ == "__main__":
    main()
