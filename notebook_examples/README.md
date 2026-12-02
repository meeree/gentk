# Notebook examples

This directory is for clean, presentation-facing notebooks. The default path
must run on CPU with no downloaded dataset or model. Optional LLM notebooks
must put downloads and GPU-heavy cells behind explicit flags and identify a
small saved-results path.

Historical notebooks with deleted pre-implicit imports or saved execution
errors are preserved under their paper lineage in `research/papers/`; they are
not advertised here.

Recommended order:

1. `implicit_rnn_quickstart.ipynb`
2. `rnn_factorization.ipynb`
3. `randomized_trace_metrics.ipynb`
4. `layerwise_green_quickstart.ipynb`
5. `pythia_ntk_effective_rank.ipynb` — the strongest employer-facing LLM
   analysis demo; it uses compact saved result tables and requires no model
   download.

See `docs/LLM_DEMO.md` for the notebook triage and the original high-quality
figure locations that were deliberately not duplicated here.
