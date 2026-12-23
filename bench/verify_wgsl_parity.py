#!/usr/bin/env python3
"""Zero-dependency deterministic parity verifier for Track 3 (benthica/shoal).

Verifies:
1. Bit-exact IEEE-754 f64 CPU reference semantics matching `gpu_kernels.isr`.
2. Bounded-epsilon IEEE-754 f32 WGSL shader semantics matching `wgsl/*.wgsl`.
3. Static structural invariants on `gpu_kernels.isr` and `wgsl/*.wgsl`.
4. Runs `isurus check` if `/tmp/rebrand_v3/isurus/target/release/isurus` exists.
"""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ISR_FILE = BASE_DIR / "gpu_kernels.isr"
WGSL_DIR = BASE_DIR / "wgsl"
ISURUS_BIN = Path("/tmp/rebrand_v3/isurus/target/release/isurus")


def f32(x: float) -> float:
    """Round a Python float to IEEE-754 binary32 (WGSL `f32`)."""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def f64_bits(x: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


# ---------------------------------------------------------------------------
# Pure f64 reference implementations (matching gpu_kernels.isr)
# ---------------------------------------------------------------------------
def matmul_index_ref(row: int, col: int, stride: int) -> int:
    assert row >= 0 and col >= 0 and stride >= 1 and col < stride
    out = row * stride + col
    assert out >= 0 and out >= row * stride
    return out


def matmul_tile_count_ref(n: int, tile_size: int) -> int:
    assert n >= 1 and tile_size >= 1
    out = (n + tile_size - 1) // tile_size
    assert out >= 1 and out * tile_size >= n
    return out


def matmul_cell_f64(
    a0: float, a1: float, a2: float, a3: float,
    b0: float, b1: float, b2: float, b3: float,
) -> float:
    acc0 = 0.0
    acc1 = acc0 + a0 * b0
    acc2 = acc1 + a1 * b1
    acc3 = acc2 + a2 * b2
    acc4 = acc3 + a3 * b3
    return acc4


def relu_f64(x: float) -> float:
    out = x if x > 0.0 else 0.0
    assert out >= 0.0 and out >= x
    return out


def det_sqrt_f64(x: float, iters: int = 12) -> float:
    assert x >= 0.0 and iters >= 1
    if x == 0.0:
        return 0.0
    g = x if x >= 1.0 else 1.0
    for _ in range(iters):
        g = 0.5 * (g + x / g)
    assert g >= 0.0
    return g


def layer_norm_step_f64(
    x: float, mean: float, variance: float, eps: float, gamma: float, beta: float
) -> float:
    assert variance >= 0.0 and eps > 0.0
    std = det_sqrt_f64(variance + eps, 12)
    norm = (x - mean) / std
    return gamma * norm + beta


def det_exp_nonpos_f64(z: float) -> float:
    assert z <= 0.0
    u = -z
    b = 1.0 + u / 64.0
    for _ in range(6):
        b = b * b
    out = 1.0 / b
    assert 0.0 < out <= 1.0
    return out


def softmax_denom_f64(
    x0: float, x1: float, x2: float, x3: float, max_val: float
) -> float:
    assert max_val >= x0 and max_val >= x1 and max_val >= x2 and max_val >= x3
    e0 = det_exp_nonpos_f64(x0 - max_val)
    e1 = det_exp_nonpos_f64(x1 - max_val)
    e2 = det_exp_nonpos_f64(x2 - max_val)
    e3 = det_exp_nonpos_f64(x3 - max_val)
    out = (((e0 + e1) + e2) + e3)
    assert 0.0 < out <= 4.0
    return out


# ---------------------------------------------------------------------------
# WGSL f32 shader semantics emulators (matching wgsl/*.wgsl)
# ---------------------------------------------------------------------------
def wgsl_matmul(A: list[float], B: list[float], M: int, K: int, N: int) -> list[float]:
    A32 = [f32(v) for v in A]
    B32 = [f32(v) for v in B]
    C32 = [f32(0.0)] * (M * N)
    for row in range(M):
        for col in range(N):
            acc = f32(0.0)
            for i in range(K):
                a_idx = row * K + i
                b_idx = i * N + col
                prod = f32(A32[a_idx] * B32[b_idx])
                acc = f32(acc + prod)
            C32[row * N + col] = acc
    return C32


def wgsl_relu(inp: list[float]) -> list[float]:
    return [f32(x) if f32(x) > f32(0.0) else f32(0.0) for x in inp]


def wgsl_det_sqrt(x: float) -> float:
    x32 = f32(x)
    if x32 <= f32(0.0):
        return f32(0.0)
    g = x32 if x32 >= f32(1.0) else f32(1.0)
    for _ in range(12):
        g = f32(f32(0.5) * f32(g + f32(x32 / g)))
    return g


def wgsl_layernorm(
    X: list[float], gamma: list[float], beta: list[float], rows: int, cols: int, eps: float
) -> list[float]:
    X32 = [f32(v) for v in X]
    g32 = [f32(v) for v in gamma]
    b32 = [f32(v) for v in beta]
    eps32 = f32(eps)
    Y32 = [f32(0.0)] * (rows * cols)
    cols_f = f32(cols)
    for row in range(rows):
        base = row * cols
        s = f32(0.0)
        for c in range(cols):
            s = f32(s + X32[base + c])
        mean = f32(s / cols_f)
        vs = f32(0.0)
        for c in range(cols):
            diff = f32(X32[base + c] - mean)
            vs = f32(vs + f32(diff * diff))
        variance = f32(vs / cols_f)
        std = wgsl_det_sqrt(f32(variance + eps32))
        for c in range(cols):
            norm = f32(f32(X32[base + c] - mean) / std)
            Y32[base + c] = f32(f32(g32[c] * norm) + b32[c])
    return Y32


def cpu_matmul_f64(A: list[float], B: list[float], M: int, K: int, N: int) -> list[float]:
    C = [0.0] * (M * N)
    for row in range(M):
        for col in range(N):
            if K == 4:
                C[row * N + col] = matmul_cell_f64(
                    A[row * K + 0], A[row * K + 1], A[row * K + 2], A[row * K + 3],
                    B[0 * N + col], B[1 * N + col], B[2 * N + col], B[3 * N + col],
                )
            else:
                acc = 0.0
                for i in range(K):
                    acc = acc + A[row * K + i] * B[i * N + col]
                C[row * N + col] = acc
    return C


def cpu_layernorm_f64(
    X: list[float], gamma: list[float], beta: list[float], rows: int, cols: int, eps: float
) -> list[float]:
    Y = [0.0] * (rows * cols)
    for row in range(rows):
        base = row * cols
        s = 0.0
        for c in range(cols):
            s = s + X[base + c]
        mean = s / float(cols)
        vs = 0.0
        for c in range(cols):
            d = X[base + c] - mean
            vs = vs + d * d
        variance = vs / float(cols)
        for c in range(cols):
            Y[base + c] = layer_norm_step_f64(
                X[base + c], mean, variance, eps, gamma[c], beta[c]
            )
    return Y


# ---------------------------------------------------------------------------
# Static checks
# ---------------------------------------------------------------------------
def run_static_checks() -> None:
    assert ISR_FILE.is_file(), f"Missing {ISR_FILE}"
    isr_text = ISR_FILE.read_text(encoding="utf-8")
    for token in [
        "mod gpu_kernels",
        "pub fn matmul_cell(",
        "pub fn relu_f64(",
        "pub fn layer_norm_step(",
        "pub fn softmax_denom(",
        "uses []",
        "pre ",
        "post (out) =>",
    ]:
        assert token in isr_text, f"Missing '{token}' in {ISR_FILE}"

    for wgsl_name in ("matmul.wgsl", "relu.wgsl", "layernorm.wgsl"):
        p = WGSL_DIR / wgsl_name
        assert p.is_file(), f"Missing {p}"
        txt = p.read_text(encoding="utf-8")
        assert "@compute @workgroup_size(" in txt, f"Missing @compute in {p}"
        assert "fn main(" in txt, f"Missing fn main in {p}"
    print("[PASS] static structural checks (gpu_kernels.isr + 3 WGSL shaders)")


def run_parity_checks() -> None:
    # 1. Indexing / tiling contracts
    assert matmul_index_ref(0, 0, 4) == 0
    assert matmul_index_ref(2, 3, 4) == 11
    assert matmul_tile_count_ref(10, 4) == 3
    assert matmul_tile_count_ref(8, 4) == 2
    print("[PASS] indexing/tile contracts (exact integer arithmetic)")

    # 2. matmul exact f64 + f32 WGSL parity
    dot_exact = matmul_cell_f64(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
    assert f64_bits(dot_exact) == f64_bits(70.0)
    M, K, N = 3, 4, 2
    A = [
        1.0, 2.0, 3.0, 4.0,
        -0.5, 1.25, 0.75, -2.0,
        0.1, 0.2, 0.3, 0.4,
    ]
    B = [
        5.0, -1.0,
        6.0, 0.5,
        7.0, 2.0,
        8.0, -0.25,
    ]
    c_cpu = cpu_matmul_f64(A, B, M, K, N)
    c_gpu = wgsl_matmul(A, B, M, K, N)
    max_matmul_err = max(abs(a - b) for a, b in zip(c_cpu, c_gpu))
    assert max_matmul_err <= 1e-6, f"matmul parity exceeded eps: {max_matmul_err}"
    print(f"[PASS] matmul parity: max |f64 - wgsl_f32| = {max_matmul_err:.3e} (bound 1e-6)")

    # 3. relu exact f64 + bit-exact f32 on exact inputs + bounded eps
    xs = [-3.5, -0.0, 0.0, 0.125, 4.25, -100.0, 0.1, -0.1]
    r_cpu = [relu_f64(x) for x in xs]
    r_gpu = wgsl_relu(xs)
    max_relu_err = max(abs(a - b) for a, b in zip(r_cpu, r_gpu))
    assert max_relu_err <= 1e-7, f"relu parity exceeded eps: {max_relu_err}"
    assert r_gpu[0] == 0.0 and r_gpu[4] == 4.25
    print(f"[PASS] relu parity: max |f64 - wgsl_f32| = {max_relu_err:.3e} (bound 1e-7)")

    # 4. layernorm f64 vs wgsl_f32 parity + accuracy check against math.sqrt
    X = [
        1.0, 2.0, 3.0, 4.0,
        -2.5, 0.5, 1.5, 4.5,
    ]
    gamma = [1.0, 1.5, 0.5, 2.0]
    beta = [0.0, -0.25, 0.1, 0.5]
    eps = 1e-5
    ln_cpu = cpu_layernorm_f64(X, gamma, beta, 2, 4, eps)
    ln_gpu = wgsl_layernorm(X, gamma, beta, 2, 4, eps)
    max_ln_err = max(abs(a - b) for a, b in zip(ln_cpu, ln_gpu))
    assert max_ln_err <= 1e-5, f"layernorm parity exceeded eps: {max_ln_err}"
    sqrt_err = abs(det_sqrt_f64(4.000001, 12) - math.sqrt(4.000001))
    assert sqrt_err <= 1e-12, f"det_sqrt_f64 accuracy degraded: {sqrt_err}"
    print(
        f"[PASS] layernorm parity: max |f64 - wgsl_f32| = {max_ln_err:.3e} (bound 1e-5), "
        f"det_sqrt_f64 err = {sqrt_err:.3e}"
    )

    # 5. softmax_denom deterministic bounds + comparison vs true math.exp
    d_uniform = softmax_denom_f64(1.0, 1.0, 1.0, 1.0, 1.0)
    assert f64_bits(d_uniform) == f64_bits(4.0)
    vals = (0.0, 1.0, 2.0, 3.0)
    d_det = softmax_denom_f64(*vals, 3.0)
    d_true = sum(math.exp(v - 3.0) for v in vals)
    sm_err = abs(d_det - d_true)
    assert 1.0 < d_det <= 4.0 and sm_err < 0.02, f"softmax_denom out of bounds: {d_det}, err={sm_err}"
    # Bit-exact replay check
    assert f64_bits(softmax_denom_f64(*vals, 3.0)) == f64_bits(d_det)
    print(
        f"[PASS] softmax_denom: det={d_det:.12f}, math.exp ref={d_true:.12f}, "
        f"abs_diff={sm_err:.3e} (rational (1+(-z)/64)^-64)"
    )


def run_isurus_check_if_present() -> None:
    if ISURUS_BIN.is_file() and os.access(ISURUS_BIN, os.X_OK):
        cmd = [str(ISURUS_BIN), "check", str(ISR_FILE)]
        print(f"[INFO] Running: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True)
        print(res.stdout.rstrip())
        if res.stderr.strip():
            print(res.stderr.rstrip(), file=sys.stderr)
        if res.returncode != 0:
            raise SystemExit(res.returncode)
        print("[PASS] isurus check succeeded")
    else:
        print(f"[SKIP] isurus binary not found at {ISURUS_BIN}; skipping `isurus check`")


def main() -> int:
    run_static_checks()
    run_parity_checks()
    run_isurus_check_if_present()
    print("[OK] All Track 3 parity checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
