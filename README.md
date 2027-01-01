# vexil-evo

> **Status (Alpha / Empirical Companion):** `vexil-evo` is an early-stage, solo-authored Python companion plugin for [**Vexil (`.vxl`)**](https://github.com/l4rp7/vexil). It performs **empirical hypothesis search and active falsification**—it is **not** a formal theorem prover. All surrogate predictions exported to Vexil are explicitly tagged as `"opaque_axiom": ["vexil-evo-surrogate"]` with `formal: "none"`.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) [![Vexil Companion](https://img.shields.io/badge/Companion-l4rp7%2Fvexil-blue.svg)](https://github.com/l4rp7/vexil)

**Disagreement-aware evolutionary discovery and live literature delta feeds for noisy biology, chemistry, and black-box optimization—built to plug directly into Vexil MCP.**

Where `l4rp7/vexil` certifies exact math, interval enclosures, `@[blind]` holdouts, and tamper-evident preprints, `vexil-evo` handles the **empirical search side** when the ground truth is a noisy wet-lab assay, peptide/molecule benchmark, or expensive approximate simulation.

---

## Architecture

1. **K-Oracle Epistemic Committee (`core.py`)**: Ensemble of $K$ surrogate MLPs with **Randomized Prior Networks** (Osband et al.) producing mean utility $\mu(x)$ and epistemic disagreement $\sigma_{\text{ep}}(x)$ (PyTorch when installed, pure NumPy fallback with gradient clipping and finite-input validation).
2. **Dual-Track Routing (`core.py`)**:
   - *In-silico evolution:* maximizes $J_{\text{safe}}(x) = \mu(x) - \beta \sigma_{\text{ep}}(x)$ to block simulator reward-hacking.
   - *Active falsification:* ranks high-disagreement candidates by $J_{\text{lab}}(x) = \mu(x) + \gamma \sigma_{\text{ep}}(x)$ (with cosine-annealed $\gamma$) for expensive DFT or wet-lab testing.
3. **Federated Scientific Delta Mesh (`connectors.py`, `mcp_server.py`)**: Deduplicated event bus ingesting `CONFIRMED`, `NULL_RESULT`, and `REFUTED` records from **bioRxiv**, **arXiv**, and **OpenAlex**, weighting refutations `1.75x` during recalibration.
4. **Contradiction-Triggered Axiom Inversion (`axiom_inverter.py`)**: When an empirical observation refutes a surrogate prediction, diagnoses the violated domain assumption and proposes structurally distinct mutations (optional Gemini REST API or deterministic biophysical fallback).
5. **Biophysical Peptide Testbed (`peptide_domain.py`, `benchmarks/run_peptide_benchmark.py`)**: 20-amino-acid *de novo* amphipathic peptide optimization benchmark (Kyte–Doolittle hydropathy, Eisenberg helical hydrophobic moment $\mu_H$, pH 7.4 net charge, Boman index) with a hemolytic aggregation trap.

---

## Quickstart

```bash
pip install -e .
python3 -m unittest discover -s tests -v
python3 benchmarks/run_peptide_benchmark.py
```

---

## Plugging into Vexil (Dual MCP Setup)

Pair `vexil mcp` (verification, `@[blind]` holdouts, stats, and `vexil preprint`) with `vexil-evo-mcp` (empirical hypothesis search & literature contradiction feeds) in Claude Code or Cursor (see `examples/mcp_config.json`):

```json
{
  "mcpServers": {
    "vexil": {
      "command": "vexil",
      "args": ["mcp"]
    },
    "vexil-evo": {
      "command": "vexil-evo-mcp",
      "args": []
    }
  }
}
```

`vexil-evo-mcp` supports both `Content-Length` framed and newline-delimited JSON-RPC 2.0 (`2025-06-18` / `2025-03-26` / `2024-11-05`) and exposes 7 tools:
- `ingest_delta` — record a `CONFIRMED`, `NULL_RESULT`, or `REFUTED` observation
- `score_candidates` — score feature vectors with the K-Oracle committee ($\mu$, $\sigma_{\text{ep}}$, $J_{\text{safe}}$, $J_{\text{lab}}$)
- `recalibrate_oracles` — recalibrate oracles on the Delta Mesh (`NULL_RESULT`/`REFUTED` weighted `1.75x`)
- `poll_live_feeds` — poll live arXiv, bioRxiv, or OpenAlex APIs
- `query_contradictions` — inspect empirical records that refuted surrogate predictions
- `pull_recalibration_batch` — pull prioritized deltas for recalibration
- `export_vexil_evidence` — emit a SHA-256 tamper-evident `vexil.empirical_evidence.v1` receipt honestly tagged `formal: "none"` and `opaque_axiom: ["vexil-evo-surrogate"]`

## OpenEvolve / ShinkaEvolve Hook

```python
from vexil_evo.openevolve_hook import evaluate
metrics = evaluate("path/to/candidate_program.py")
```

## Limitations & Honest Scope
- **Alpha software:** APIs and MCP schemas may change across minor versions.
- **Not a formal verifier:** Surrogate scores are statistical estimates, not proofs. Always tag downstream claims as empirical/opaque when exporting to `vexil preprint`.
- **Synthetic peptide oracle:** The bundled `biophysical_ground_truth` is a fast analytical biophysical testbed for benchmarking active-falsification loops, not a replacement for wet-lab assays or full molecular dynamics.
- **Live feed heuristics:** Literature connectors infer `NULL_RESULT` via keyword matching on titles/abstracts and project text into low-dimensional embeddings; verify critical literature claims directly.

## License
MIT ([`LICENSE`](LICENSE))

---

## Vexil Ecosystem

`vexil-evo` is the empirical discovery companion to the **Vexil (`.vxl`)** scientific & systems programming language:

| Project | Role | Links |
| :--- | :--- | :--- |
| **[Vexil (`.vxl`)](https://github.com/l4rp7/vexil)** (`v4.4.3`) | Core zero-dependency Rust programming language, C11/WASI compiler, formal verification kernel (`vexil-kernel-1.2`), and `vexil mcp` server | [GitHub](https://github.com/l4rp7/vexil) · [Docs](https://l4rp7.github.io/vexil/) · [crates.io](https://crates.io/crates/vexil_cli) |
| **[Verified Science Proofs](https://github.com/l4rp7/verified-science-proofs)** | Machine-checked Lean 4 + Vexil proof bundles and tamper-evident preprints across 9 scientific domains | [GitHub](https://github.com/l4rp7/verified-science-proofs) |
