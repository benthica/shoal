---
name: shoal
description: Build, verify, tamper-check, and benchmark deterministic ML training loops using Shoal (github.com/__ORG_ISURUSNA__/shoal) written in Isurus.
---

# Shoal AI Agent Skill

**Shoal** (`github.com/__ORG_ISURUSNA__/shoal`) is a deterministic, verifiable machine learning framework written in **Isurus** (`github.com/__ORG_ISURUSNA__/isurus`).

## Quick Commands

```sh
# 1. Verify types, pure math contracts, and zero-network/zero-shell policy
isurus check --manifest isurus.toml

# 2. Inspect 10% human audit (confirms pure math kernels have uses [])
isurus audit src/shoal.isr

# 3. Run built-in convergence, tamper-detection, and replay unit tests
isurus test --ai src/shoal.isr

# 4. Run the verifiable linear proof example
isurus run --manifest isurus.toml

# 5. Build an optimized native C99 -O3 binary
isurus build --release --manifest isurus.toml -o shoal_linear
```

## Core Guarantees

- **Pure Deterministic Training (`uses []`)**: Training kernels cannot call `Clock`, `Crypto.Rng`, `Net.*`, `FS.*`, or `Proc` — guaranteed by the Isurus compiler.
- **Contract-Checked Updates**: `pre` / `post` contracts enforce learning-rate bounds, step increments, and non-negative loss at every SGD step.
- **Tamper-Proof Checkpoints**: `checkpoint_seal` computes an RFC 7693 BLAKE2b-256 digest over serialized weights and metadata; `checkpoint_verify` uses constant-time `ct_eq` to reject any single-character or single-bit edit.
