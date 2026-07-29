# SpeedLiteGate

**Gated multi-expert Context Reader Transformer — replace the heavy GPT-2 MLP with a pool of lightweight experts and a per-token router.**

SpeedLiteGate is a GPT-2 variant that swaps the standard dense feed-forward block (`E → 4E → E`, ~`4E²` params) for a **pool of small experts** selected per token by a learned gate. Soft routing trains smoothly; hard top-k routing computes only the chosen expert(s) at inference, so you get a much lighter MLP without a proportional hit to perplexity.

> Formerly named **SpeedyGate**. Renamed to emphasize the *smaller-MLP* design.

---

## Why

In GPT-style Transformers the MLP block is the largest and slowest component, and it scales as `O(4E²)` in parameters and FLOPs. But not every token needs that full capacity. SpeedLiteGate replaces the one big MLP with several cheap experts and lets a gate decide, per token, which to run:

- **Efficiency** — hard routing (top-k=1) runs only the selected expert, cutting MLP-op cost substantially.
- **Scalability** — add more experts without increasing per-token inference cost.
- **Specialization** — tokens naturally route to experts that suit them; router entropy falls as training proceeds.
- **Simplicity** — a pool of small experts is easier to fit than one large dense block.

Instead of scaling by making embeddings ever wider (GPT-2 → GPT-3 → …), SpeedLiteGate scales by **adding experts and routing smartly**, keeping inference speed roughly flat.

---

## Architecture

Each Transformer block keeps GPT-2 style attention and replaces the MLP with a **`MultiMLP` layer**: a set of experts plus a gating network.

### Experts (implemented)

| Kind (`expert_kinds`) | Class | Shape | Notes |
|---|---|---|---|
| `mlp2e` / `double` / `wide2e` | `DoubleMLP` | `E → 2E → E`, GELU | Compact version of the GPT-2 MLP (half the usual inner width) |
| `mlpe` / `single` / `e2e` | `SingleMLP` | `E → E`, GELU | Single-layer compact MLP |
| `perc2` / `rank2` / `geluperc2` | `ExpertC_Rank2` | rank-2 GELU perceptron | `y = biasvec + Σᵢ αᵢ·vᵢ·GELU(⟨wᵢ,x⟩ + bᵢ)`, very low cost `O(N·E)` |

You choose the pool by passing a list, e.g. `expert_kinds=["mlp2e", "mlpe", "perc2", "perc2"]`.

### Gating and routing

- **`GatingMLP`** produces logits over experts per token (`[B, S, M]`), with an optional `force_uniform` mode for warmup.
- **Soft routing** — softmax-weighted mixture over experts (optionally masked to top-k); smooth gradients for training.
- **Hard routing** — top-k selection with `compute_only_selected=True` so only the chosen experts are actually run at inference.
- **Temperature (`tau`)** sharpens or softens the gate distribution.
- **Exclusive subsets** — mark certain experts as non-mixable so the layer routes to a single winner within that subset while still mixing the rest.
- **Per-layer stats** — usage counts, selection counts, and gate entropy are tracked for monitoring specialization.

---

## Install

```bash
git clone https://github.com/<your-username>/SpeedLiteGate.git
cd SpeedLiteGate
pip install torch transformers
```

Download WikiText-103 and point the dataset at the directory containing `wiki.train.txt`, `wiki.valid.txt`, `wiki.test.txt`.

---

## Quick start

Create a model:

```python
from context_readers_model import MultiMLPGPT2Model

model, config = MultiMLPGPT2Model.create_multi_lp_model(
    config_name="gpt2",
    num_mlps=4,
    expert_kinds=["mlp2e", "mlpe", "perc2", "perc2"],
)
```

Train (see `context_readers_training.py` for the full loop):

```bash
# Soft routing (default) — smooth training
python context_readers_training.py --soft_routing=true  --tau=1.0 --top_k=2 --compute_only_selected=false

# Hard routing — fast inference, only compute selected experts
python context_readers_training.py --soft_routing=false --tau=0.3 --top_k=1 --compute_only_selected=true

# Custom learning rates for backbone / gate / heads
python context_readers_training.py --lr=5e-5 --gate_lr=1e-4 --head_lr=1e-4

# Resume
python context_readers_training.py --resume=path/to/checkpoint.pt --soft_routing=false
```

---

## Dataset

`dataset.py` provides `WikiTextDataset`, a WikiText-103 loader that:

- cleans mojibake and undoes Moses/PTB tokenization artifacts (`@-@`, `-LRB-`, etc.),
- drops heading-only lines,
- chunks text to ~600 characters,
- builds `input_ids`, a boolean `attention_mask`, and a `window_size`-length `target`,
- supports a random-start offset for varied epoch ordering.

---

## Early results

These are **early-training observations on WikiText-103**, not final benchmarks — treat them as directional. Reproducible benchmark scripts are on the roadmap.

| Metric | GPT-2 baseline | SpeedLiteGate (multi-expert) |
|---|---|---|
| Inference speed (MLP ops) | 1× | ~3–4× faster with hard routing, top-k=1 |
| Perplexity | — | Dropped fast in early training (≈1844 → ~190 in the first few thousand steps) |
| Router entropy | — | Fell steadily (~1.9 → <1.0), indicating specialization |

Observed routing behavior: usage spread across experts while the router explores, but *selection* concentrated — some layers picked a single expert most of the time. In practice inference often uses only 1–2 lightweight experts per token instead of a full dense MLP.

---

## Roadmap

- Additional expert kinds described in the design notes but not yet in this repo: FiLM modulation, ReGLU (`reglu1d`), and higher-rank perceptrons (`perc4`, `perc8`, `perc16`).
- SVD-based initialization of experts from a pretrained GPT-2 MLP (`init_*_from_hf` helpers are included as a starting point).
- Reproducible benchmark + evaluation scripts and final perplexity numbers.

---

## License

MIT © 2025 Songnian Qian

---

## Citation

If you use this work, please cite:

```bibtex
@software{qian_speedlitegate_2025,
  author = {Qian, Songnian},
  title  = {SpeedLiteGate: Gated Multi-Expert Context Reader Transformer},
  year   = {2025},
  url    = {https://github.com/<your-username>/SpeedLiteGate}
}
```

Open to collaboration with research labs and teams interested in testing the approach at scale.
