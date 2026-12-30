# Plato's Core

**Causal Representational Convergence Across Architectures and Scale**

Canonical public repository accompanying *Plato's Core: Causal Representational Convergence Across Architectures and Scale* by **Jordi Arranz-Garcia** (Equilens Research; ORCID [`0009-0000-6772-1046`](https://orcid.org/0009-0000-6772-1046)).

**Preprint (SSRN / DOI):** [`10.2139/ssrn.7825258`](https://doi.org/10.2139/ssrn.7825258) · **Illustrated summary:** [`equilens.io/research/platos-core/`](https://equilens.io/research/platos-core/)

This repository provides the closed-form rigid-alignment mathematics (`platos_core`), SHA-256 manifest verification utilities, experiment scripts, entity-disjoint split manifests, raw evaluation summaries, and the full LaTeX paper source spanning **19 open-weight checkpoints** (17 evaluated in archived live factual swaps and 2 instruction-tuned variants in factual-map behavioural probes and steering) across **8 families**, **7 neural architectures**, and a **~66× parameter span (`0.49B → 32.5B`)**, plus an **anonymous, zero-text Wikidata5M knowledge graph** — evaluated with zero gradient descent at alignment time and all recipient weights held fixed.

## Scope

- **19 open-weight checkpoints across 8 families:** Qwen2.5/3 (`0.5B`–`32B`, `30B-A3B`), Llama-3.1/3.2 (including `DeepSeek-R1-Distill-Llama-8B`), Mistral (`7B-v0.3`), Gemma-2 (`9B`), Falcon-Mamba (`7B`), xLSTM (`7B`), RWKV-7 (`7.2B`), and LLaDA (`8B-Base`). Of these 19 checkpoints, 17 appear in archived live factual swaps; `Qwen2.5-7B-Instruct` and `Mistral-7B-Instruct-v0.3` appear in Phase 5 factual-map behavioural probes and steering.
- **7 neural architectures:** dense GQA Transformers, soft-capped GeGLU (`Gemma-2-9B`), 128-expert Sparse Mixture-of-Experts (`Qwen3-30B-A3B-Base`), three attention-free recurrent families (`Falcon-Mamba-7B` SSM, `xLSTM-7B`, `RWKV7-G1j-7.2B`), and a bidirectional masked diffusion model (`LLaDA-8B-Base`), alongside anonymous zero-text **Wikidata5M** graph embeddings.
- **~66× parameter span:** `0.49B → 32.5B` parameters (`d = 896 → 5,120`).
- **Experimental discipline:** predeclared evaluation gates, strictly subject-disjoint splits (`CounterFact` and `Wikidata5M`), and mandatory scale-matched negative controls (Haar-random orthogonal rotations, shuffled donors, input-embedding (`Emb`) baselines, and surface-similarity layer controls).

## Headline Results

1. **Zero-text symbolic injection (`SPPMI-SVD → SSM / Transformer`).** Requiring neither language pretraining nor text on the donor side, per-recipient rigid `O(256)` rotations map an anonymous transductive Wikidata5M graph (test entities present in the graph, excluded from alignment fitting) — including parameter-free, zero-gradient matrix factorisation (`SPPMI-SVD`, alongside trained `RotatE`) — directly into Transformers and a post-hoc attention-free State-Space Model, causally altering held-out factual completions (**22.6%** vs. **3.8%** against a shared permuted-`RotatE` stratified null in `Falcon-Mamba-7B`; `RotatE` **24.2%**, **75.6%** of the neural-to-neural reference, with **0.0%–0.4%** generation collapse; validation scale `α` selected on `RotatE` and reused for `SVD`). Live causal Regime B relation-deletion patching was evaluated for `RotatE` only (`SVD` Regime B is retrieval-only); in the predeclared 3-Transformer gate tree, Llama and Mistral reached `4.19×` over the stratified null (missing the literal `>5×` ratio clause, while Qwen reached `9.63×` and post-hoc Falcon-Mamba reached `6.37×` / `5.95×`).
2. **Entity discrimination beyond shared answers (matched-pair double-switch).** On identical host prompts whose two donors share identical donor relation and answer (e.g., *Jaws* vs. *Jurassic Park*, both directed by Steven Spielberg), a strictly zero-shot CounterFact-fitted untruncated rigid map (rank `≤ 2,399` from `N = 2,400` anchors) from pure-SSM `Falcon-Mamba-7B (L20)` into `Llama-3.1-8B (L7)` achieves **15/60 (25.0%)** true double-switches (`1975` vs. `1993`) versus **0/60** double-switches across input-embedding (`Emb`) alignment (not independently calibrated for retrieval fidelity), crossed same-answer siblings, and five Haar seeds (individual control arms could still hit on a single arm: `8.3%` on `Emb`, `5.0%` on crossed siblings; donor-clustered per-arm *p* ≤ 10⁻⁴; unclustered pair-level Holm *p* = 1.22 × 10⁻⁴; secondary re-centred **19/60 = 31.7%**). Reverse `Llama → Mamba` double-switching is weaker (`4/59 = 6.8%`, n.s.), and `k=256` truncation lowers both per-arm transfer (`55/120 → 29/120`) and double-switching (`7/60 = 11.7%`, reported descriptively).
3. **Near-zero hub coordination penalty across 7 architectures and ~66× scale.** Holding recipient weights fixed, closed-form orthogonal partial isometries alter held-out completions bidirectionally across dense/GeGLU Transformers, three attention-free recurrent paradigms (`Falcon-Mamba-7B` **35.8%–55.2%**, `xLSTM-7B` **18.8%–52.2%**, `RWKV-7-7.2B` **30.0%–56.6%**, **0%** collapse across all `20/20` attention-free directions, including two partial passes on `xLSTM → Mistral` and `Llama → RWKV-7`), 128-expert Sparse MoE (`Qwen3-30B-A3B` **29.9%–46.0%**, main rigid collapse `≤ 0.67%` across all 31 scale pairs and `≤ 2.5%` on the 40-prompt 8-token coherence check), and `0.49B → 32.5B` dense scale (`~66×` weak-to-strong **32.5%**, `67.2%` of self-swap, `0/265` collapse). Holding dimensionality (`k=256`) and layer sites fixed, two separately fitted 7B/8B 256-D consensus hubs match direct pairwise 256-D maps on average (**35.45%** vs. **35.72%** from rounded Table 3 [**35.44%** vs. **35.70%** unrounded] on the Transformer triad; **33.13%** vs. **33.09%** across 15 matched-layer scale pairs). While direct pairwise maps informed validation-layer selection, attaching newly fitted encoders for unseen `Gemma-2` and `Falcon-Mamba` to the frozen three-Transformer hub without refitting the hub routes `Gemma-2 ↔ Falcon-Mamba` bidirectionally at **44.4% / 43.8%**.
4. **Sharp empirical boundaries and methodological catches.** Stripping downstream prompt context and refitting maps at fixed donor layers reduces deep bidirectional masked-diffusion (`LLaDA-8B-Base`) transfer by **-32.8 pp** into `Qwen2.5-7B` (`152/345 = 44.1% → 39/345 = 11.3%`), **-18.2 pp** into `Mistral-7B` (`102/373 = 27.4% → 34/373 = 9.1%`), and **-4.5 pp** into `Llama-3.1-8B` (`111/375 = 29.6% → 94/375 = 25.1%`, matching its shared-vocabulary `Emb` baseline at `25.3%`); seven massive-activation attention-sink outliers in BOS-less `Qwen2.5-7B` (norm up to `15,808`) collapse unfiltered Procrustes to `2.4%–7.4%` unless filtered strictly on training splits; passive observational `mKNN` peaks past mid-depth causal closure (`1.8%` vs. `44.8%` on `Mistral → Llama`); unseen-digit Python procedural arithmetic fails (`0/4`); early-mid `Core_256` latent ensembling (`24.65%–24.84%`) trails blind output ensembling (`27.13%`); and uncalibrated norm-matched random rotations recover `8.2%–23.7%` in same-entity direct-prompt-miss tests (only `Llama → Qwen` decisive).

## Quickstart (Two-Tier Reproducibility)

### Tier 1 — CPU Verification & Figure Regeneration (no GPU required)

Install the package with test and plotting dependencies and run the full CPU unit test suite:

```bash
pip install -e ".[dev]"
pytest
```

Regenerate all **12/12** manuscript vector figures (`render_fig0_mechanism.py` draws the mechanism schematic; `render_all_paper_figures.py` loads primary evaluation arrays directly from `summaries/` and verifies archived point metrics against `summaries/` at runtime; `render_appendix_figures.py` reads archived summary data directly from `summaries/`):

```bash
python paper/figures/render_fig0_mechanism.py
python paper/figures/render_all_paper_figures.py --summaries-dir summaries
python paper/figures/render_appendix_figures.py --summaries-dir summaries
```

### Core Math API (Runnable Synthetic Example)

```python
import numpy as np
from platos_core import (
    filter_norm_outliers,
    filter_norm_outliers_multi,
    fit_generalized_procrustes,
    fit_procrustes,
)

# Synthetic 3-model activation clouds sharing a rotated 16-D subspace (N=300)
rng = np.random.default_rng(42)
Z_true = rng.standard_normal((300, 16))
Q_a, _ = np.linalg.qr(rng.standard_normal((64, 16)))
Q_b, _ = np.linalg.qr(rng.standard_normal((48, 16)))
Q_c, _ = np.linalg.qr(rng.standard_normal((56, 16)))
X_a = Z_true @ Q_a.T + 0.05 * rng.standard_normal((300, 64))
X_b = 1.4 * (Z_true @ Q_b.T) + 0.05 * rng.standard_normal((300, 48))
X_c = 0.8 * (Z_true @ Q_c.T) + 0.05 * rng.standard_normal((300, 56))
X_b[0] *= 250.0  # Inject a BOS-less massive-activation sink outlier in train

# 1. Pairwise train-only outlier filtering + closed-form IEEE-754 float64 Procrustes
mask_ab = filter_norm_outliers(X_a[:240], X_b[:240], max_med_ratio=5.0)
rigid_map = fit_procrustes(X_a[:240][mask_ab], X_b[:240][mask_ab], use_gpu=False)
Z_hat_b = rigid_map.transform(X_a[240:])
print(f"Pairwise test cosine: {np.mean(np.sum(Z_hat_b * X_b[240:], axis=1) / (np.linalg.norm(Z_hat_b, axis=1) * np.linalg.norm(X_b[240:], axis=1))):.4f}")

# 2. Multi-way canonical consensus hub (Generalised Orthogonal Procrustes)
train_clouds = {"llama": X_a[:240], "mistral": X_b[:240], "qwen": X_c[:240]}
mask_multi = filter_norm_outliers_multi(train_clouds, max_med_ratio=5.0)
hub = fit_generalized_procrustes(
    {k: v[mask_multi] for k, v in train_clouds.items()},
    k=16,
    use_gpu=False,
)
Z_hub_c = hub.translate("llama", "qwen", X_a[240:])
print(f"Hub translate test shape: {Z_hub_c.shape}")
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

Fetch upstream checkpoints at the exact pinned `repo@commit` revisions listed in [`manifests/pinned_models.json`](manifests/pinned_models.json) (full 40-character hashes; abbreviated 12-character pins in [`NOTICE`](NOTICE)), prepare splits against the hashes in `manifests/`, and follow the CUDA/backend notes and per-phase commands in [`experiments/README.md`](experiments/README.md).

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
