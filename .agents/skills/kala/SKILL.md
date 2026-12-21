---
name: kala
description: Build, verify, tamper-check, and benchmark deterministic ML training loops using Kala (github.com/yantna/kala) written in Yant.
---

# Kala AI Agent Skill

**Kala** (`github.com/yantna/kala`) is a deterministic, verifiable machine learning framework written in **Yant** (`github.com/yantna/yant`).

## Quick Commands

```sh
# 1. Verify types, pure math contracts, and zero-network/zero-shell policy
yant check --manifest yant.toml

# 2. Inspect 10% human audit (confirms pure math kernels have uses [])
yant audit src/kala.yant

# 3. Run built-in convergence, tamper-detection, and replay unit tests
yant test --ai src/kala.yant

# 4. Run the verifiable linear proof example
yant run --manifest yant.toml

# 5. Build an optimized native C99 -O3 binary
yant build --release --manifest yant.toml -o kala_linear
```

## Core Guarantees

- **Pure Deterministic Training (`uses []`)**: Training kernels cannot call `Clock`, `Crypto.Rng`, `Net.*`, `FS.*`, or `Proc` — guaranteed by the Yant compiler.
- **Contract-Checked Updates**: `pre` / `post` contracts enforce learning-rate bounds, step increments, and non-negative loss at every SGD step.
- **Tamper-Proof Checkpoints**: `checkpoint_seal` computes an RFC 7693 BLAKE2b-256 digest over serialized weights and metadata; `checkpoint_verify` uses constant-time `ct_eq` to reject any single-character or single-bit edit.
