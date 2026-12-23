<p align="center">
  <img src="assets/shoal_banner.jpg" width="100%" alt="Shoal — Deterministic, Verifiable ML in Isurus">
</p>

<h1 align="center">Shoal</h1>

<p align="center">
  <strong>Deterministic, verifiable machine learning in <a href="https://github.com/__ORG_ISURUSNA__/isurus">Isurus</a> — with contract-checked SGD updates and BLAKE2b-256 tamper-proof checkpoints.</strong>
</p>

<p align="center">
  <a href="src/shoal.isr">Core Engine</a> ·
  <a href="src/main.isr">Verifiable Proof Demo</a> ·
  <a href="bench/bench_linear.py">CPU Benchmark</a> ·
  <a href=".agents/skills/shoal/SKILL.md">AI Agent Skill</a> ·
  <a href="https://github.com/__ORG_ISURUSNA__/isurus">Isurus Compiler</a>
</p>

---

## Why Shoal?

- **Pure Deterministic Math Core (`uses []`):** `isurus audit src/shoal.isr` proves `capabilities: [none — pure module]`. Training loops cannot touch `Clock`, `Crypto.Rng`, `Net.*`, `FS.*`, or `Proc` — guaranteeing bit-identical replay across Linux, macOS, and Windows.
- **Contract-Checked Training Steps (`pre` / `post`):** Every SGD update enforces learning-rate bounds, exact step progression, and non-negative loss (`pre lr > 0.0 && lr <= 0.5`, `post (out) => out.step == m.step + 1 && out.loss >= 0.0`).
- **Tamper-Proof Checkpoints (RFC 7693 BLAKE2b-256 + Constant-Time `ct_eq`):** Seal trained weights into a verifiable checkpoint; changing even a single character or bit is rejected immediately.
- **Compiled C99 `-O3` Speed:** Zero Python interpreter overhead inside the training loop.

---

## Live Output

### 1. Verifiable Linear Regression (`y = 2x + 1`, `src/main.isr`)

```text
=== Shoal Verifiable ML Proof (y = 2x + 1) ===
initial_loss:   10
final_loss:     0.00263363453573006
weight_w:       1.86564525045196
bias_b:         1.08303580045776
blake2b_256:    f54d2e27bfe505672c04b154d160176da0c7914ca4bc77fb0c82fe0d7f651849
verified:       true
replay_match:   true
tamper_pass:    false
100k_x20_ms:    63
```

### 2. 2-Layer Neural Network (`XOR`, `src/xor_mlp.isr`)
Pure deterministic `2 -> 2 -> 1` MLP using rational softsign activation (`z / (1 + |z|)` — zero transcendental `exp()` cross-OS rounding drift):

```text
=== Shoal 2-Layer Neural Network (XOR, Pure Deterministic Isurus) ===
final_loss:   1.49103236570078e-19
XOR(0,0) ->   1.93164706452364e-10
XOR(0,1) ->   0.999999999889934
XOR(1,0) ->   0.999999999815366
XOR(1,1) ->   1.0298206731818e-10
blake2b_256:  cb6537645ab684ded7a5a14294f4ebfb1146ae6a522aae96c7948eeadac2d326
200x600_ms:   11
```

**55 microseconds** for a full 600-epoch Neural Network training run in compiled C99 `-O3` with runtime `pre`/`post` contracts enabled!

## CPU Benchmark (20 Linear SGD Steps, Median)

| Engine | Median Time / 20-Step Run | Relative Speed |
| :--- | :---: | :---: |
| **Shoal (`isurus build --release`, C99 `-O3` + contracts)** | **0.50 µs** | **7.4x faster** |
| Pure Python 3 | 3.71 µs | 1.0x |

Reproduce locally:
```sh
isurus build --release --manifest isurus.toml -o shoal_linear
python3 bench/bench_linear.py ./shoal_linear
```

---

## Quick Start

Requires [`isurus`](https://github.com/__ORG_ISURUSNA__/isurus/releases/latest) (`v2.5.1+`) and a C99 compiler (`cc`, `clang`, `gcc`, or `zig cc`).

```sh
# 1. Verify types, contracts, and zero-network/zero-shell policy (isurus.toml)
isurus check --manifest isurus.toml

# 2. 10% human audit — confirm src/shoal.isr is 100% pure
isurus audit src/shoal.isr

# 3. Run built-in convergence, tamper-detection, and deterministic replay tests
isurus test --ai src/shoal.isr

# 4. Formally emit SMT-LIB2 proof obligations for pure integer contracts (`clamp_epoch`)
isurus prove --emit-smt2 src/shoal.isr

# 5. Run the full verifiable linear proof demo (optionally record/replay capability trace)
isurus run --record shoal.ytrace --manifest isurus.toml
isurus replay shoal.ytrace --manifest isurus.toml
```

### Use with an AI Coding Agent

Point your coding agent at [`.agents/skills/shoal/SKILL.md`](.agents/skills/shoal/SKILL.md):
> Use the Shoal skill from `https://github.com/__ORG_ISURUSNA__/shoal` to train a deterministic linear model, verify its BLAKE2b checkpoint, and demonstrate tamper rejection.

## __ORG_ISURUSNA_CAP__ Ecosystem

<p align="center">
  <a href="https://github.com/__ORG_ISURUSNA__">
    <img src="https://raw.githubusercontent.com/__ORG_ISURUSNA__/.github/main/profile/assets/ecosystem_map.svg" alt="__ORG_ISURUSNA_CAP__ Ecosystem Architecture" width="100%">
  </a>
</p>

| Repository | Role |
| :--- | :--- |
| **[`__ORG_ISURUSNA__/isurus`](https://github.com/__ORG_ISURUSNA__/isurus)** | Core AI-native (90/10) systems language — zero-dep Rust, ISO C99 + Cranelift JIT, closures/traits, `uses [...]`, PQC, `isurus prove`, 12-tool MCP |
| **[`__ORG_ISURUSNA__/shoal`](https://github.com/__ORG_ISURUSNA__/shoal)** | Deterministic, verifiable ML engine (`uses []` kernels, `pre`/`post` SGD contracts, BLAKE2b-256 checkpoints) |
| **[`__ORG_ISURUSNA__/sonar`](https://github.com/__ORG_ISURUSNA__/sonar)** | Private evolving acoustic dialect (`X-Wing` + `ML-DSA-65` envelopes, Honey Encryption decoys, forward-secrecy ratchet) |
| **[`__ORG_ISURUSNA__/seabox`](https://github.com/__ORG_ISURUSNA__/seabox)** | Living autonomous ML ecosystem (Scout/Healer/Guardian, Dream Mode, Multi-Pod Ocean, Live Aquarium WS) |
| **[`__ORG_ISURUSNA__/glassbox`](https://github.com/__ORG_ISURUSNA__/glassbox)** | AI Prompt Firewall & Honey Deception Lab (`untrusted[str]` taint gates, `secret[str]` canary, `linear AuditReceipt`, Honey Tarpit, X-Ray SVG) |
| **[`__ORG_ISURUSNA__/veil`](https://github.com/__ORG_ISURUSNA__/veil)** | Zero-Oracle Secrets & Lease Broker replacing `.env` (`HardwareKey` sealing, time-bounded `linear` leases, Honey Encryption decoys) |
| **[`__ORG_ISURUSNA__/terrarium`](https://github.com/__ORG_ISURUSNA__/terrarium)** | Living Ecosystem & Conservation Arena (`linear EnergyPacket` conservation, `trait CreatureBrain`, pure capturing closures) |
| **[`__ORG_ISURUSNA__/mycelium`](https://github.com/__ORG_ISURUSNA__/mycelium)** | Zero-Trust Capability-Market Agent Swarm (least-privilege `AgentNode` isolation, `linear TaskToken`, quorum closures) |
| **[`__ORG_ISURUSNA__/amber`](https://github.com/__ORG_ISURUSNA__/amber)** | Deterministic Time-Travel Replay Engine (BLAKE2b `AmberBlock` + `ct_eq`, `linear ReplayTicket`, What-If replay, SVG diff) |

## License

MIT
