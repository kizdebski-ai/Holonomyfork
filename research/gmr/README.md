# GMR-v0.2 pilot: typed adjacent-layer OV path geometry

This directory contains the first checkpoint-only empirical test of **GMR-v0.2**.
It does not run a language model. It loads attention weights, builds
architecture-typed linear paths, and asks whether trained checkpoints contain
relational structure beyond a matched structured null.

## Question tested

For two adjacent Transformer layers, let an effective value/output head be

\[
B_{\ell,h}=W^O_{\ell,h}W^V_{\ell,h}.
\]

The architecture permits an adjacent-layer linear value path

\[
P_{j,i}=B_{\ell+1,j}B_{\ell,i}.
\]

For all such paths in a selected layer window, the pilot estimates the Gram
matrix

\[
M_{\pi,\rho}=\frac{1}{d}\operatorname{tr}(P_\pi^\top P_\rho).
\]

Its kernel contains exact linear relations among paths; its lower eigenspaces
contain the best approximate relations. The implementation estimates this
matrix with isotropic right probes without materialising any `d x d` effective
operator.

The real path geometry is compared with an **orbit-null**. Each effective head
is conjugated independently,

\[
B_h\mapsto Q_h B_h Q_h^\top,
\]

which preserves that head's local orthogonal-conjugacy invariants while
randomising its orientation relative to other heads. For GQA, query heads that
share one KV head receive a common conjugation by default; this conservatively
preserves architecture-imposed KV sharing.

The system solves

\[
M c=\lambda R c,
\]

where `R` is the mean null Gram. Small generalized eigenvalues indicate path
relations stronger than expected from the matched null; large values indicate
relative amplification. This is a structural statistic, **not** a predefined
quality, reasoning, or intelligence score.

## Why adjacent-layer paths

Same-layer heads operate in parallel, so arbitrary products of heads in one
layer are not literal computation paths. Products across adjacent layers are a
valid linear skeleton of value-channel composition through the residual
stream. This pilot deliberately starts there.

## Supported checkpoint layouts

- Llama/Qwen/Mistral/Gemma/OLMo-style separate `v_proj` and `o_proj` weights,
  including GQA;
- GPT-NeoX/Pythia fused per-head QKV layout;
- OPT-style separate `v_proj` and `out_proj` weights.

Only `config.json` and safetensor files are downloaded. The model class and
Tokenizer are never instantiated.

## Run

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r research/gmr/requirements.txt

PYTHONPATH=. python -m research.gmr.run \
  --model Qwen/Qwen2.5-0.5B \
  --output artifacts/qwen2.5-0.5b \
  --windows 5 \
  --sketch-dim 16 \
  --null-draws 6 \
  --reflections 12
```

Outputs:

- `metadata.json`: architecture and experimental settings;
- `windows.jsonl`: one full record per adjacent-layer window;
- `summary.json`: complete records plus model-level aggregates;
- `matrices.pt`: real/null Gram matrices, generalized spectra, and leading
  relation vectors.

## Cross-model panel

`panel.py` joins many `summary.json` files with a wide benchmark CSV and reports
exploratory Pearson and Spearman associations. It intentionally does not label
any GMR coordinate as capability in advance.

```bash
PYTHONPATH=. python -m research.gmr.panel artifacts/ \
  --benchmarks research/gmr/benchmarks_phase1.csv \
  --output artifacts/panel.json
```

At least three models are required for a correlation; a scientifically useful
panel needs substantially more and must control architecture, size, training
stage, and benchmark protocol.

## Tests

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=. pytest -q research/gmr/tests
```

The synthetic tests check:

- positive-semidefiniteness and exact relation recovery;
- detection of a planted relation against the orbit-null;
- invariance of the generalized spectrum under an invertible change of path
  coordinates;
- preservation of local spectra and singular values by orbit conjugation;
- correct Qwen/GQA and GPT-NeoX/Pythia head extraction.

## Explicit limitations

1. A finite product of random Householder reflections is a structured
   orthogonal approximation, not an exact Haar draw. Sensitivity to reflection
   count must be tested.
2. The random-probe Gram is unbiased but noisy. Results must be checked across
   sketch dimensions and seeds.
3. OV paths are only one linear subsystem of a Transformer. QK, nonlinear MLP
   paths, normalization, and input-dependent attention are absent.
4. A small generalized eigenvalue can still be architecture-forced. Null
   calibration and cross-architecture replication are mandatory.
5. Correlation with benchmarks would not establish causality. A later
   controlled weight intervention is required.
