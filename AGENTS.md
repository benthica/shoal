# AGENTS.md — Working Guide for AI Agents on `kala`

`kala` is a deterministic, verifiable machine learning framework written in **[Yant](https://github.com/yantna/yant)** with pure `uses []` math kernels, contract-checked SGD updates (`pre`/`post`), and RFC 7693 BLAKE2b-256 tamper-proof checkpoints compiled to C99 `-O3`.

## Core Invariants (Never Violate)

1. **Pure deterministic math core**: Keep `src/kala.yant` strictly pure (`uses []`) — never touch `Clock`, `Crypto.Rng`, `Net.*`, `FS.*`, or `Proc` so training stays bit-identical across Linux, macOS, and Windows.
2. **Respect `yant.toml` policy boundaries**:
   - `allow = ["IO", "Clock"]`
   - `deny = ["Net.Http", "Net.Https", "Proc", "FFI", "FS.Write"]`
   - Fuzz baseline: `[fuzz] iters = 200`.
3. **Contract-checked training & tamper-proof checkpoints**:
   - Preserve `pre`/`post` contracts on SGD steps (learning-rate bounds, step progression, non-negative loss).
   - Verify checkpoints with RFC 7693 BLAKE2b-256 and constant-time comparison (`ct_eq`).
4. **Preserve visual assets**: Keep `assets/kala_banner.jpg` as the `README.md` hero banner (21:9, Capability Keystone blueprint) and retain `assets/kala_logo.jpg` for square icon usage.

## Module Map

| File | Responsibility |
| --- | --- |
| `src/kala.yant` | Pure deterministic ML core, contract-checked SGD, BLAKE2b-256 checkpoints |
| `src/xor_mlp.yant` | Deterministic XOR MLP example/model |
| `src/main.yant` | Verifiable proof demo entrypoint |
| `bench/` | CPU benchmark scripts (`bench_linear.py`) |

## Verification Commands

```bash
yant check --manifest yant.toml
yant audit src/kala.yant
yant test
yant fuzz src/kala.yant
yant fmt --check src/*.yant
```

## Git & Pull Request Workflow

- Always work on a branch (`feat/...`, `fix/...`, `docs/...`), open a Pull Request against `main`, and squash-merge once verified.
