# Credit assignment research

The TBTT/Duhamel experiments remain active, non-paper research. Their original
source and generated runs are preserved outside this clean integration repo:

- upstream snapshot: `examples/tbtt` at GeNTK commit
  `64649b0705bf5b842ad4bc25c6fbf2769ee8b8e9`;
- untouched source files under `/home/ws3/Desktop/james/gentk/examples/tbtt/`:
  `dbptt_compare_operators_fastbase.py`, `implicit_parity_gated.py`,
  `memory_pro_split_rnn.py`, and `split_role_linear_rnn_longrun.py`;
- later working descendants under
  `/home/ws3/Desktop/james/kpflow/examples/tbtt/send1/`;
- generated run trees under `/home/ws3/Desktop/james/kpflow/outputs/tbtt/`.

The former `legacy_tbtt/` copy was deliberately removed from this branch. It
contained 135 files, including 105 checkpoints and 24 rendered PNGs, and its
Python scripts duplicated the external working lineage. Nothing was deleted
from the original trees. A maintained experiment can return here once it has
one current-API entrypoint and writes all generated artifacts to an ignored
output directory.

Duplicate monkey/RNN-Learning-Theory copies are likewise not imported.
