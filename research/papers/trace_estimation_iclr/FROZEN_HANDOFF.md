# September frozen handoff

Canonical external root:

`/home/ws3/Desktop/james/old_ver_kpflow/kpflow/send_to_j_helena/`

This handoff is the authoritative record for the expanded sequential-MNIST
rank campaign: hyperparameters, estimator semantics, provenance, checksums, and
the exact paper-figure subset. It is indexed rather than copied because its
`ntk8` package carries standalone operator and estimator implementations that
would duplicate the maintained GeNTK core.

Identity of the top-level handoff records:

| File | Bytes | SHA-256 |
|---|---:|---|
| `README.md` | 20,072 | `31f4a61d8fc5b24c92cd9591516028a75be622f20e7ad05cd67be09c2523f460` |
| `MANIFEST.sha256` | 7,262 | `f66bef96cf266497084160dc07d2ab15c762c9a3b5dcac6bc18ae931a4d59868` |
| `requirements_helena.txt` | 229 | `f321537927bc6e9aa19ab7ca6036fa5542f587d1e702d2b0913dfc16c8cb4bc5` |
| `environment/pixi_reference.toml` | 4,975 | `7715a1b2ffebbb1000cc550327c4b7b8bfb9dc91e0b2e13b877952df948a410f` |

Key source/result locations inside that root:

- `examples/tbtt/ntk8/{operators,estimators,metrics,tests}.py`: mature
  standalone RNLA reference, about 32 KB total;
- `examples/tbtt/smnist8/helena_rank/`: campaign driver and plotting source;
- `paper_figure_subset.csv`: 228,237 bytes;
- `run_settings.csv`: 540,737 bytes;
- `provenance/`: frozen command/environment records.

The 64 MB MNIST cache, roughly 18 MB full campaign data, redundant experiment
variants, and model outputs are held out. The public
`examples/randomized_trace/` demo exercises the shared core implementation;
future paper reproduction should adapt the campaign driver to that API rather
than importing `ntk8` as a second operator library.
