# Published figure map

The authoritative manuscript is arXiv:2609.40292v1. Its TeX source references
exactly the three assets below. Each gallery PDF is a byte-identical copy of
the corresponding official arXiv-source file.

| Figure | Canonical gallery asset | Size | SHA-256 | Numerical/editorial lineage |
| --- | --- | ---: | --- | --- |
| 1, routing toy | `figures/greens_operator/figure_01_routing_toy.pdf` | 69,296 B | `624252b4e3a88efc40f3797ca384d78c21e6809b1eb7a23f3c665c6ab287c5ba` | Final Inkscape composition. The official source also contains a raw Matplotlib PDF, but no generating script or editable compositor was recovered. |
| 2, task reuse | `figures/greens_operator/figure_02_task_reuse.pdf` | 3,295,863 B | `39b7f8ece221a871db0039cf1d26cb2fcbc4dc0c4f8cffa8f0cae10a9e6ef45b` | Inkscape composition of the Schmidt script, notebook reductions, and an editorial schematic. |
| 3, temporal routing | `figures/greens_operator/figure_03_temporal_routing.pdf` | 73,139 B | `28765d10807e390343d59027d8436a42788e9ad0d102ff9bb51a12a6d600e1d4` | Inkscape composition of the notebook's before/after maps plus an editorial operator schematic. |

## Figure 1: routing is not determined by activity or local spectrum

The published toy compares two stable triangular linear systems with the same
chosen unperturbed trajectory and eigenvalues, but with different
`y -> x` routing. The final PDF was exported by Inkscape on 12 August 2026.

The arXiv source contains `greens_routing_toy.pdf`, a raw Matplotlib asset
(40,875 B, SHA-256
`cd6633da0a650d21f77290245f5343189c84dc1bc9399841517b2159eed43235`),
but neither local trees nor the official source contain its generating code.
The file
`/home/ws3/Desktop/james/greens_op_paper/linear_2d_toy/2d_toy.py` is a
different Memory/React rotation toy and is not provenance for Figure 1. No
replacement generator has been invented here.

## Figure 2: task-level computational reuse

| Panel | Source |
| --- | --- |
| A | Hand-authored task/time/unit reduction schematic; editable source not recovered. |
| B, motif use | Epoch-normalized run of `paper_sources/analyze_green_schmidt_tasks.py`; the source output is `green_schmidt_task_fingerprints`. |
| C, task organization | Notebook cell headed “Matrix-free P Schmidt decomposition followed by a task-ID partial contraction”; variable `p_task_similarity`. |
| D, inferred sub-task dependencies | Notebook graph cell; threshold `abs(similarity) >= 0.60`; source outputs `green_task_reuse_graph.dot/.svg`. |
| E, embedded tasks | Epoch-normalized Schmidt dashboard/embedding from `analyze_green_schmidt_tasks.py`. |
| F, Green vs covariance | Notebook “Compact 1 x 1 panel” cell; source output `green_vs_covariance_takeaway.pdf`. |

The exact epoch-normalized metadata was: 15 tasks, checkpoint 680,000,
batch size 16, rank 10, oversampling 4, one power iteration, basis chunk 256,
three points per semantic epoch, six energy probes, and seed 8021. The signed
task matrix/graph notebook route uses four trials, ten modes, two points per
epoch, no power iterations, basis chunk 64, and seed 2718.

The final multi-panel layout is editorial. Re-running the sources should
validate the scientific panels, not overwrite the canonical PDF.

## Figure 3: temporal pathways emerge during training

The notebook cell beginning “All 15 temporal uniform-direction response maps
over training” computes the historical reduction with panel batch 4 and seed
2026. The paper-summary cell selects:

- steps 0 and 680,000;
- ReactPro (`reactgo`), MemoryPro (`delaygo`), DMS (`dmsgo`), and
  ContMemDecision2 (`contextdelaydm2`);
- a 72 by 72 bilinear time grid;
- an `RdBu_r` scale set by the 0.995 absolute-value quantile.

The raw notebook PDF has three columns: before, after, and learned change. The
published Inkscape figure retains before/after, adds the operator schematic,
and preserves the notebook colors. Therefore the canonical final PDF is the
right gallery asset; the older local notebook PDF is only a precursor.
