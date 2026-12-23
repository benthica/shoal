# AGENTS.md — Working Guide for AI Agents on `shoal`

`shoal` is a deterministic, verifiable machine learning framework written in **[Isurus](https://github.com/__ORG_ISURUSNA__/isurus)** with pure `uses []` math kernels, contract-checked SGD updates (`pre`/`post`), and RFC 7693 BLAKE2b-256 tamper-proof checkpoints compiled to C99 `-O3`.

## Core Invariants (Never Violate)

1. **Pure deterministic math core**: Keep `src/shoal.isr` strictly pure (`uses []`) — never touch `Clock`, `Crypto.Rng`, `Net.*`, `FS.*`, or `Proc` so training stays bit-identical across Linux, macOS, and Windows.
2. **Respect `isurus.toml` policy boundaries**:
   - `allow = ["IO", "Clock"]`
   - `deny = ["Net.Http", "Net.Https", "Proc", "FFI", "FS.Write"]`
   - Fuzz baseline: `[fuzz] iters = 200`.
3. **Contract-checked training & tamper-proof checkpoints**:
   - Preserve `pre`/`post` contracts on SGD steps (learning-rate bounds, step progression, non-negative loss).
   - Verify checkpoints with RFC 7693 BLAKE2b-256 and constant-time comparison (`ct_eq`).
4. **Preserve visual assets**: Keep `assets/shoal_banner.jpg` as the `README.md` hero banner (21:9, Capability Keystone blueprint) and retain `assets/shoal_logo.jpg` for square icon usage.

## Module Map

| File | Responsibility |
| --- | --- |
| `src/shoal.isr` | Pure deterministic ML core, contract-checked SGD, BLAKE2b-256 checkpoints |
| `src/xor_mlp.isr` | Deterministic XOR MLP example/model |
| `src/main.isr` | Verifiable proof demo entrypoint |
| `bench/` | CPU benchmark scripts (`bench_linear.py`) |

## Verification Commands

```bash
isurus check --manifest isurus.toml
isurus audit src/shoal.isr
isurus test
isurus fuzz src/shoal.isr
isurus fmt --check src/*.isr
```

## Git & Pull Request Workflow

- Always work on a branch (`feat/...`, `fix/...`, `docs/...`), open a Pull Request against `main`, and squash-merge once verified.
