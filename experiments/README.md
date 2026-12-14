# Paper 1 Reproducibility Guide & Experiment Scripts

This directory contains the experiment scripts, shared evaluation utilities (`eval_common.py`), and figure plotters for reproducing the quantitative results in ***Plato's Core: Causal Representational Convergence Across Architectures and Scale***.

No upstream model weights and no third-party dataset text are redistributed here. All external assets are fetched directly from upstream hubs at the pinned revisions recorded in [`../NOTICE`](../NOTICE).

---

## Workspace Layout & Environment Variables

All scripts default to relative paths under `PLATOS_DATA_ROOT` (default: `.`):

```bash
export PLATOS_DATA_ROOT="./workspace"     # models/, datasets/, activations*/, reports*/
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export HF_HUB_OFFLINE=1                   # optional once weights are cached locally
```

Expected layout under `$PLATOS_DATA_ROOT`:

- `$PLATOS_DATA_ROOT/models/<model-key>/` — local Hugging Face snapshots for each evaluated model
- `$PLATOS_DATA_ROOT/datasets/counterfact_prepared.jsonl` — subject-disjoint CounterFact splits
- `$PLATOS_DATA_ROOT/datasets/wikidata5m/` — Wikidata5M transductive KG archive (for `PC-17`)
- `$PLATOS_DATA_ROOT/activations*/` — cached FP16 residual-stream activations
- `$PLATOS_DATA_ROOT/reports*/` — JSON reports and per-pair audit artifacts

---

## Tier 1 — Fast CPU Verification (< 15 seconds, zero model weights)

Verify the IEEE-754 `float64` alignment mathematics, artifact manifest verifier, pure-logic experiment gates, and figure plotters on any CPU:

```bash
pip install -e ".[dev]"
pytest -v
```

Verify every SHA-256 digest in the shipped `manifests/` and `summaries/` directories:

```bash
python -c "from platos_core import verify_manifest; print('manifests:', len(verify_manifest('manifests')['files']), '| summaries:', len(verify_manifest('summaries')['files']))"
```

---

## Tier 2 — Full GPU Reproduction (single 24 GiB GPU)

- **Compute precision:** `bfloat16` for neural forward passes; IEEE-754 `float64` for all Procrustes, Generalised Orthogonal Procrustes (GPA), Ridge-Affine, RMT, and Sheaf Connection Laplacian linear algebra.
- **Reference GPU environment:** Recorded on Python `3.12.3` with `torch==2.11.0+cu128`, `transformers==5.25.0`, `numpy==2.5.5`, and core numeric/ML dependencies (`scipy>=1.10`, `accelerate>=1.0`, `safetensors>=0.4`, `pyarrow>=14.0`). See [`../requirements-gpu-reference.txt`](../requirements-gpu-reference.txt) for exact verified pins versus lower-bounded dependencies.
- **Base GPU install (Transformers, MoE, LLaDA-8B, and pure-PyTorch Falcon-Mamba-7B):**

  ```bash
  # Option A: match the recorded CUDA 12.8 reference stack
  pip install -r requirements-gpu-reference.txt
  pip install --no-deps -e .

  # Option B: standard CUDA PyTorch environment
  pip install -e ".[gpu]"
  ```

- **Architecture-specific optional backends (`PC-06` / `PC-16`):** Full seven-architecture reproduction spans custom CUDA/Triton kernel ecosystems and is therefore installed per backend family rather than as a single monolithic wheel set:
  - **Falcon-Mamba-7B (`[ssm]`, optional):** Reference `PC-06`/`PC-06b`/`PC-17b` runs used the pure-PyTorch path (`use_kernels=False`), which works with the base `[gpu]` install alone. Optional fused CUDA kernels can be added with `pip install -e ".[ssm]"` (`mamba-ssm>=2.2`, `causal-conv1d>=1.4`).
  - **xLSTM-7B (`[xlstm]`):** Install `pip install -e ".[xlstm]"` (`xlstm>=2.0`). The recorded `PC-16` run used `--xlstm-kernels triton` (requiring `mlstm_kernels` and `triton==3.6.0`); use `--xlstm-kernels native` for pure-PyTorch execution without Triton kernels.
  - **RWKV-7-7.2B (`[rwkv]`):** Install `pip install -e ".[rwkv]"` (`flash-linear-attention>=0.1`, providing `fla`; recorded with `triton==3.6.0`). On toolchains where PyPI wheels lag `torch 2.11+cu128`, install from source without overwriting PyTorch: `pip install einops ninja && pip install --no-deps git+https://github.com/fla-org/flash-linear-attention`.
- **Shared utilities:** [`eval_common.py`](eval_common.py) provides the unified greedy generation path (`unified_greedy_generate`), CounterFact subject tokenization (`tokenize_cf_rows`), patched swap evaluation (`run_patched_swap_eval`), bit-packed hit-vector serialization (`pack_bools`), and audited shuffled-donor derangement (`build_deranged_donors_audited`).

### Step 0 — CounterFact Split Reconstruction (zero third-party text hosted)

Fetch `NeelNanda/counterfact-tracing` pinned at commit `c945b082ca08d0a8f3ba227fb78404a09614c36e` and prepare the strictly subject-disjoint train/val/test split (`seed=20261202`; 21,179 rows across 33 relations; 14,239 train / 3,051 val / 3,052 test subjects):

```bash
python experiments/wf24_platos_key_phase1.py prepare-data \
  --parquet "$PLATOS_DATA_ROOT/datasets/counterfact_raw.parquet" \
  --out-dir "$PLATOS_DATA_ROOT/datasets" \
  --seed 20261202
```

Verify the prepared JSONL matches:

```text
sha256 = 928ac91d13a3a129c8352bd8f84bd8a7e0363b8b276b4f43559abe12f22880c4
```

---

## Paper 1 Section-to-Script Reproduction Map

| Paper section | Suite ID | Script(s) | Seed | Key methodological guard |
|---|---|---|---:|---|
| **Sec. 3, 4.1 & App. C** | `PC-01` | `wf24_platos_key_phase1.py` | `20261202` | Train-only `5×` median-norm filter (Eq. 1); val/test untouched; BOS-less sink check |
| **Sec. 4.1** | `PC-01b` | `pc01b_canonical_core.py` | `20261205` | Frozen 3-way `Core_256` GPA hub & Ridge-Affine comparator across 6 Transformer pairs |
| **Sec. 4.2** | `PC-06` | `pc06_alien_architectures.py` | `20261206` | Soft-capped GeGLU (`Gemma-2-9B`) & pure 64L SSM (`Falcon-Mamba-7B`); **exact uncached decode (`use_cache=False`) required for SSMs** |
| **Sec. 4.2 & App. M** | `PC-16` | `pc16_ultra_alien_architectures.py`, `pc16_plot_visuals.py` | `20261209` | Non-autoregressive masked diffusion (`LLaDA-8B`), recurrent `xLSTM-7B`, and `RWKV-7-7.2B`; zero-leakage masked-suffix preflight |
| **Sec. 4.3, 5.3 & App. H** | `PC-05`, `PC-09` | `pc05_scale_and_portable_probes.py`, `pc09_large_scale_and_moe.py`, `pc09_plot_visuals.py` | `20261206`–`20261209` | `0.5B → 32B` dense scale + 128-expert Sparse MoE (`Qwen3-30B-A3B-Base`); bit-exact layer streaming (`≤ 1.93 GiB` VRAM) & uncensored `k ≤ 2,048` sweep |
| **Sec. 5.1 & App. I** | `PC-06b` | `pc06b_entity_key_mechanism.py`, `pc06b_plot_visuals.py` | `20261208` | Zero-shot entity-key matched-pair double-switch (`Falcon-Mamba-7B L20 ↔ Llama-3.1-8B L7`, Slices A–D); CounterFact-fitted rotation only |
| **Sec. 5.2 & 6.1** | `PC-01` | `wf24_platos_key_phase1.py` | `20261202` | `mKNN` depth grids & matched same-entity Haar-random dark-memory baseline |
| **Sec. 6.2 & App. K** | `PC-04` | `pc04_latent_ensembling.py` | `20261206` | Subspace-preserving early-mid `Core_256` latent vs. blind cross-tokeniser output ensembling |
| **Sec. 6.2 & App. J** | `PC-02`, `PC-02c`, `PC-03` | `pc02_behavioral_steering.py`, `pc02_b12_fix.py`, `pc02c_kinship_ruler.py`, `pc02c_b3_diagnostic.py`, `pc03_python_state.py`, `pc03_twohop_bridge.py`, `pc03_3b1b_rfacts_all4.py` | `20261203`–`20261206` | Norm-matched steering, kinship family ruler, 2-hop factual bridge vs. 5-fold unseen-digit Python CV, read-only probe null audit |
| **Sec. 4.4 & App. L** | `PC-17`, `PC-17b` | `pc17_symbolic_kg_node.py`, `pc17b_addendum.py`, `pc17_plot_visuals.py` | `20261209` | Zero-text Wikidata5M symbolic KG (`S_RotatE`, `S_Spec`) aligned into `Core_256` & causal patching into Transformers + pure SSM (`Falcon-Mamba-7B`) |
| **App. G & App. L** | Math & Sheaf | `pc_math_theory_diagnostics.py`, `pc_sheaf_holonomy_diagnostic.py`, `pc_sheaf_reviewer_traps.py` | `20261207`–`20261209` | Lemma 1 out-of-span identifiability, RMT `k_RMT`, Li's polar bound, Energy Distance / MMD², discrete `O(k)` cycle holonomy, Connection Laplacian `L_F`, and CSLS/causal `Core_128` checks |

---

## Example Reproduction Commands

### Core 3-Way Replication & Frozen `Core_256` Hub (`PC-01` & `PC-01b`)

```bash
for m in qwen25-7b llama31-8b mistral-7b-v03; do
  python experiments/wf24_platos_key_phase1.py extract --model "$m"
done
python experiments/wf24_platos_key_phase1.py eval-pair --donor llama31-8b --recipient qwen25-7b
python experiments/pc01b_canonical_core.py
```

### Behavioural Steering, Kinship, Procedural State & Ensembling (`PC-02`–`PC-04`)

```bash
python experiments/pc02_behavioral_steering.py
python experiments/pc02_b12_fix.py
python experiments/pc02c_kinship_ruler.py extract-kinship --model llama31-8b-instruct --model-dir "$PLATOS_DATA_ROOT/models/llama31-8b-instruct"
python experiments/pc02c_kinship_ruler.py eval-kinship
python experiments/pc02c_b3_diagnostic.py
python experiments/pc03_python_state.py --mode full
python experiments/pc03_twohop_bridge.py
python experiments/pc03_3b1b_rfacts_all4.py
python experiments/pc04_latent_ensembling.py
```

### Scale Ladder, Sparse MoE, Alien & Ultra-Alien Architectures (`PC-05`, `PC-06`, `PC-06b`, `PC-09`, `PC-16`)

```bash
# Scale & portable probes (0.5B -> 3B; repeat extract/eval-scale/eval-steer per scale model)
python experiments/pc05_scale_and_portable_probes.py --stage extract --model qwen25-05b
python experiments/pc05_scale_and_portable_probes.py --stage eval-scale --model qwen25-05b
python experiments/pc05_scale_and_portable_probes.py --stage eval-probes
python experiments/pc05_scale_and_portable_probes.py --stage eval-steer --model qwen25-05b
python experiments/pc05_scale_and_portable_probes.py --stage finalize

# Alien architectures (Gemma-2-9B, Falcon-Mamba-7B)
python experiments/pc06_alien_architectures.py --stage preflight --model falcon-mamba-7b --model-dir "$PLATOS_DATA_ROOT/models/falcon-mamba-7b"
python experiments/pc06_alien_architectures.py --stage extract --model falcon-mamba-7b --model-dir "$PLATOS_DATA_ROOT/models/falcon-mamba-7b"
python experiments/pc06_alien_architectures.py --stage eval-recipient --model falcon-mamba-7b --model-dir "$PLATOS_DATA_ROOT/models/falcon-mamba-7b"
python experiments/pc06_alien_architectures.py --stage finalize

# Factual entity-key mechanism (Llama-3.1-8B L7 <-> Falcon-Mamba-7B L20)
for stage in extract eval finalize; do
  python experiments/pc06b_entity_key_mechanism.py --stage "$stage" \
    --out-dir "$PLATOS_DATA_ROOT/reports/pc06b" \
    --counterfact-prepared "$PLATOS_DATA_ROOT/datasets/counterfact_prepared.jsonl" \
    --pc06-dir "$PLATOS_DATA_ROOT/reports/pc06" \
    --llama31-8b-dir "$PLATOS_DATA_ROOT/models/llama31-8b" \
    --falcon-mamba-7b-dir "$PLATOS_DATA_ROOT/models/falcon-mamba-7b" \
    --llama-activations "$PLATOS_DATA_ROOT/activations/llama31-8b" \
    --falcon-activations-pc06 "$PLATOS_DATA_ROOT/activations_pc06/falcon-mamba-7b"
done

# Large-scale dense (14B, 32B) & 128-expert Sparse MoE (30B-A3B)
python experiments/pc09_large_scale_and_moe.py --stage extract --model qwen3-30b-a3b-base --model-dir "$PLATOS_DATA_ROOT/models/qwen3-30b-a3b-base"
python experiments/pc09_large_scale_and_moe.py --stage depth-sweep --model qwen3-30b-a3b-base --model-dir "$PLATOS_DATA_ROOT/models/qwen3-30b-a3b-base"
python experiments/pc09_large_scale_and_moe.py --stage eval-recipient --model qwen3-30b-a3b-base --model-dir "$PLATOS_DATA_ROOT/models/qwen3-30b-a3b-base"
python experiments/pc09_large_scale_and_moe.py --stage finalize

# Ultra-alien architectures (LLaDA-8B, xLSTM-7B, RWKV-7-7.2B)
python experiments/pc16_ultra_alien_architectures.py --stage preflight --model llada-8b --model-dir "$PLATOS_DATA_ROOT/models/llada-8b"
python experiments/pc16_ultra_alien_architectures.py --stage extract --model llada-8b --model-dir "$PLATOS_DATA_ROOT/models/llada-8b"
python experiments/pc16_ultra_alien_architectures.py --stage eval-recipient --model llada-8b --model-dir "$PLATOS_DATA_ROOT/models/llada-8b"
python experiments/pc16_ultra_alien_architectures.py --stage finalize
```

### Zero-Text Symbolic KG Node & Sheaf / Theory Diagnostics (`PC-17`, `PC-17b`, Diagnostics)

```bash
# Zero-text Wikidata5M symbolic KG node -> Neural Core_256
python experiments/pc17_symbolic_kg_node.py --stage build-kg
python experiments/pc17_symbolic_kg_node.py --stage train-kge
python experiments/pc17_symbolic_kg_node.py --stage sheaf-diag
python experiments/pc17_symbolic_kg_node.py --stage eval-causal --model llama31-8b
python experiments/pc17_symbolic_kg_node.py --stage finalize
python experiments/pc17b_addendum.py

# Mathematical theory & discrete orthogonal sheaf diagnostics
python experiments/pc_math_theory_diagnostics.py
python experiments/pc_sheaf_holonomy_diagnostic.py
python experiments/pc_sheaf_reviewer_traps.py
```

All 19 pinned `repo@commit` model identifiers are listed in [`../NOTICE`](../NOTICE).
