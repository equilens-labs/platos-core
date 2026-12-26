# Plato's Core

**Causal Representational Convergence Across Architectures and Scale**

Canonical public repository accompanying *Plato's Core: Causal Representational Convergence Across Architectures and Scale* by **Jordi Arranz-Garcia** (Equilens Research; ORCID [`0009-0000-6772-1046`](https://orcid.org/0009-0000-6772-1046)).

**Preprint (SSRN / DOI):** [`10.2139/ssrn.7825258`](https://doi.org/10.2139/ssrn.7825258) · **Illustrated summary:** [`equilens.io/research/platos-core/`](https://equilens.io/research/platos-core/)

This repository provides the closed-form rigid-alignment mathematics (`platos_core`), SHA-256 manifest verification utilities, experiment scripts, entity-disjoint split manifests, raw evaluation summaries, and the full LaTeX paper source spanning **19 independently trained open-weight models** across **8 families**, **7 neural architectures**, and a **~66× parameter span (`0.49B → 32.5B`)**, plus an **anonymous, zero-text Wikidata5M knowledge graph** — evaluated with zero gradient descent at alignment time.

## Scope

- **19 open-weight checkpoints across 8 families:** Qwen2.5/3 (`0.5B`–`32B`, `30B-A3B`), Llama-3.1/3.2 (including `DeepSeek-R1-Distill-Llama-8B`), Mistral (`7B-v0.3`), Gemma-2 (`9B`), Falcon-Mamba (`7B`), xLSTM (`7B`), RWKV-7 (`7.2B`), and LLaDA (`8B-Base`).
- **7 neural architectures:** dense GQA Transformers, soft-capped GeGLU (`Gemma-2-9B`), 128-expert Sparse Mixture-of-Experts (`Qwen3-30B-A3B-Base`), three attention-free recurrent families (`Falcon-Mamba-7B` SSM, `xLSTM-7B`, `RWKV7-G1j-7.2B`), and a bidirectional masked diffusion model (`LLaDA-8B-Base`), alongside anonymous zero-text **Wikidata5M** graph embeddings.
- **~66× parameter span:** `0.49B → 32.5B` parameters (`d = 896 → 5,120`).
- **Experimental discipline:** pre-declared evaluation gates, strictly subject-disjoint splits (`CounterFact` and `Wikidata5M`), and mandatory scale-matched negative controls (Haar-random orthogonal rotations, shuffled donors, Layer-0 embedding baselines, and surface-similarity layer controls).

## Headline Results

1. **Zero-text symbolic injection (`SPPMI-SVD → SSM / Transformer`).** Requiring neither language pretraining nor text on the donor side, a per-recipient rigid `O(256)` rotation maps an anonymous transductive Wikidata5M graph — even via zero-gradient matrix factorisation (`SPPMI-SVD`) — directly into Transformers and an attention-free State-Space Model, causally rewriting held-out factual completions (**22.6%** vs. **3.8%** stratified null in `Falcon-Mamba-7B`; RotatE **24.2%**, **76%** of the neural-to-neural reference, with **0.0%–0.4%** generation collapse).
2. **Entity discrimination beyond shared answers (matched-pair double-switch).** On identical host prompts whose two donors share identical donor relation and answer (e.g., *Jaws* vs. *Jurassic Park*, both directed by Steven Spielberg), a strictly zero-shot CounterFact-fitted rigid map from pure-SSM `Falcon-Mamba-7B (L20)` into `Llama-3.1-8B (L7)` achieves **15/60 (25.0%)** true double-switches (`1975` vs. `1993`) versus **0/60** across Layer-0 embedding alignment, crossed same-answer siblings, and five Haar seeds (donor-clustered per-arm *p* ≤ 10⁻⁴; unclustered pair-level Holm *p* = 1.22 × 10⁻⁴; secondary re-centred **19/60 = 31.7%**). Reverse `Llama → Mamba` transfer is weaker (`6.8%`, n.s.) and `k=256` truncation halves double-switching (`11.7%`).
3. **Zero-cost hub coordination across 7 architectures and ~66× scale.** Closed-form orthogonal partial isometries transfer facts bidirectionally across dense/GeGLU Transformers, three attention-free recurrent paradigms (`Falcon-Mamba-7B` **35.8%–55.2%**, `xLSTM-7B` **18.8%–52.2%**, `RWKV-7-7.2B` **30.0%–56.6%**), 128-expert Sparse MoE (`Qwen3-30B-A3B` **29.9%–46.0%**), and `0.5B → 32B` dense scale (`65×` weak-to-strong **32.5%**, `67.2%` of self-swap). Holding dimensionality (`k=256`) and layer sites fixed, routing through a single shared coordinate hub imposes virtually zero average penalty over direct pairwise 256-D maps (**35.45%** vs. **35.72%** on the Transformer triad; **33.13%** vs. **33.09%** across 15 matched-layer scale pairs) and routes unseen `Gemma-2 ↔ Falcon-Mamba` bidirectionally through a frozen three-Transformer hub with zero refit (**44.4% / 43.8%**).
4. **Sharp empirical boundaries and methodological catches.** Bidirectional masked diffusion (`LLaDA-8B-Base`) drops to Layer-0 levels when downstream prompt context is removed (`44.1% → 11.3%` on `LLaDA → Qwen2.5-7B`); seven massive-activation attention-sink outliers in BOS-less `Qwen2.5-7B` (norm up to `15,808`) collapse unfiltered Procrustes to `2.4%–7.4%` unless filtered strictly on training splits; passive observational `mKNN` peaks past mid-depth causal closure (`1.8%` vs. `44.8%` on `Mistral → Llama`); unseen-digit Python procedural arithmetic fails (`0/4`); early-mid `Core_256` latent ensembling (`24.65%–24.84%`) trails blind output ensembling (`27.13%`); and uncalibrated norm-matched random rotations recover `8.2%–23.7%` in same-entity dark-memory tests (only `Llama → Qwen` decisive).

## Quickstart (Two-Tier Reproducibility)

### Tier 1 — CPU Verification & Figure Regeneration (no GPU required)

Install the package with test and plotting dependencies and run the full CPU unit test suite:

```bash
pip install -e ".[dev]"
pytest
```

Regenerate all **12/12** manuscript vector figures directly from the archived evaluation summaries in `summaries/`:

```bash
python paper/figures/render_fig0_mechanism.py
python paper/figures/render_all_paper_figures.py --summaries-dir summaries
python paper/figures/render_appendix_figures.py --summaries-dir summaries
```

### Core Math API

```python
import numpy as np
from platos_core import (
    filter_norm_outliers,
    fit_generalized_procrustes,
    fit_procrustes,
)

# Train-only massive-activation sink filter (never touch val/test splits)
mask = filter_norm_outliers(X_train_a, X_train_b, max_med_ratio=5.0)

# Closed-form spread-matched orthogonal Procrustes in IEEE-754 float64
rigid_map = fit_procrustes(X_train_a[mask], X_train_b[mask], use_gpu=False)
z_hat_b = rigid_map.transform(z_test_a)

# Multi-way 256-D canonical consensus hub (Generalised Orthogonal Procrustes)
hub = fit_generalized_procrustes(
    {"llama": X_llama, "mistral": X_mistral, "qwen": X_qwen},
    k=256,
    use_gpu=False,
)
```

### Tier 2 — Full End-to-End GPU Reproduction (single 24 GiB GPU)

All live activation extraction, alignment sweeps, and causal patching forward passes run sequentially in `bfloat16` (with IEEE-754 `float64` alignment linear algebra) on a single 24 GiB GPU, using exact block/layer streaming for `14B`–`32B` checkpoints.

Install the base GPU stack (or the recorded CUDA 12.8 reference stack in [`requirements-gpu-reference.txt`](requirements-gpu-reference.txt)):

```bash
# Reference CUDA 12.8 stack (exact verified pins: torch==2.11.0+cu128, transformers==5.25.0, numpy==2.5.5)
pip install -r requirements-gpu-reference.txt
pip install --no-deps -e .

# Or install against an existing CUDA PyTorch environment
pip install -e ".[gpu]"
```

The base `[gpu]` stack covers all dense/GeGLU/Sparse-MoE Transformers, `LLaDA-8B-Base`, and `Falcon-Mamba-7B` (on the reference `use_kernels=False` pure-PyTorch path). Full seven-architecture reproduction across custom CUDA/Triton kernel families requires installing the optional architecture-specific extras per backend:

```bash
pip install -e ".[ssm]"    # optional fused CUDA kernels for Falcon-Mamba-7B (mamba-ssm, causal-conv1d)
pip install -e ".[xlstm]"  # xLSTM-7B backend (add mlstm_kernels + Triton for --xlstm-kernels triton)
pip install -e ".[rwkv]"   # RWKV-7-7.2B backend (flash-linear-attention + Triton; see experiments/README.md for source install)
```

Fetch upstream checkpoints at the exact pinned `repo@commit` revisions listed in [`NOTICE`](NOTICE), prepare splits against the hashes in `manifests/`, and follow the CUDA/backend notes and per-phase commands in [`experiments/README.md`](experiments/README.md).

## Repository Layout

```text
platos-core/
├── src/platos_core/                 # Float64 Procrustes, GPA hub, stats & SHA-256 manifest verifier
├── paper/                           # Flagship LaTeX source, vector figures & compiled main.pdf
├── experiments/                     # End-to-end GPU experiment scripts & reproducibility contract
├── manifests/                       # Entity-disjoint split manifests & pinned revision metadata
├── summaries/                       # Archived raw evaluation JSON summaries backing paper figures/tables
├── tests/                           # CPU unit & numerical-precision test suite (pytest)
├── NOTICE                           # All 19 pinned model & 2 dataset attributions (zero weights/text)
├── CITATION.cff                     # Machine-readable citation metadata
├── pyproject.toml                   # Package configuration & optional extras ([dev], [gpu], [ssm], [xlstm], [rwkv])
├── requirements-gpu-reference.txt   # Verified CUDA 12.8 GPU reference environment & backend notes
└── LICENSE                          # MIT (code); paper, figures & documentation CC-BY-4.0
```

## Licensing & Safety

- **Code (`src/`, `experiments/`, `tests/`):** MIT ([`LICENSE`](LICENSE)).
- **Paper, figures, and documentation (`paper/`, `README.md`):** CC-BY-4.0.
- **Zero model weights and zero benchmark text are redistributed.** Every upstream model and dataset is referenced strictly by pinned `repo@commit` and split SHA-256 hash ([`NOTICE`](NOTICE)).
- The harmful-topic probe suite uses abstract, non-actionable category descriptions and is strictly **read-only** (hard-excluded from all steering and generation pathways).

## Citation

See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@misc{arranzgarcia2026platoscore,
  title        = {Plato's Core: Causal Representational Convergence Across Architectures and Scale},
  author       = {Arranz-Garcia, Jordi},
  year         = {2026},
  month        = dec,
  doi          = {10.2139/ssrn.7825258},
  url          = {https://doi.org/10.2139/ssrn.7825258},
  howpublished = {SSRN Preprint 7825258, Equilens Research}
}
```
