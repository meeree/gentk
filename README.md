# GeNTK

GeNTK is a matrix-free operator library for the **Global empirical Neural
Tangent Kernel**. It represents recurrent and depth-causal learning systems as
implicit constraints, then exposes their state Jacobian, parameter Jacobian,
Green operator, and resulting kernel without materializing the full matrices.

This branch is the clean migration line based on upstream `implicitform`.
Consolidated paper runners and provenance maps live under `research/`; copied
legacy trees and bulk generated artifacts remain external or recoverable from
Git. A curated set of exact publication assets and verified results is kept
under `figures/`.
The root `examples/` and `notebook_examples/` directories are reserved for
small maintained demos.
See [the migration record](docs/MIGRATION.md) for the exact base commit and
scope.

## Install

```bash
python -m pip install -e .[examples]
```

New code should import `gentk`. The historical `kpflow` namespace remains
available so paper-reproduction code can be migrated incrementally.

```python
import torch
from gentk import BasicRNNCell

torch.manual_seed(0)
cell = BasicRNNCell(n_in=2, n=4, dt=0.5)
x = torch.randn(3, 6, 2)
h = cell.rollout(x)

F = cell.to_implicit(x, h=h, jacobians="analytic")
DhF = F.state_jac()
DthetaF = F.param_jac()
P = F.greens()
K = F.ntk()

drive = torch.randn_like(h)
torch.testing.assert_close(DhF(P(drive)), drive)
```

The sign convention is important: `DthetaF` differentiates the residual
`F = h - f(h, theta, x)`. The explicit rollout Jacobian is therefore
`-(P @ DthetaF)`; its Gram is unchanged by that sign.

## Repository map

- `src/gentk/`: canonical public namespace.
- `src/kpflow/`: one-file compatibility namespace; it contains no second
  implementation.
- `examples/`: deterministic CPU demos of supported APIs.
- `notebook_examples/`: presentation-oriented, bounded notebooks.
- [`figures/`](figures/README.md): an 18.88 MiB curated gallery containing 24
  exact published assets plus three explicitly labeled trace/Pythia results.
- `research/papers/`: publication-linked reproduction code and source maps.
- `research/language_models/`: optional Pythia/LLM analysis with explicit
  resource tiers.
- `research/bifurcation_gentk/`: active bifurcation and fissure research.
- `research/credit_assignment/`: TBTT/Duhamel provenance and holdout status.
- `docs/provenance/`: import sources, exclusions, and size decisions.

Research projects may require optional dependencies, pretrained model
downloads, GPUs, or external artifacts. They are not imported by the core
package and are excluded from the fast test gate.

## Validation

```bash
python -m pytest -q
```

The fast gate covers operator algebra, PyTree parameter spaces, exact and
stochastic partial traces, implicit RNN Jacobians, causal Green inverses,
packaging, and maintained examples. Expensive pretrained-model and paper
campaigns are separately labeled in their research READMEs.

## Papers

- [Global empirical Neural Tangent Kernel / TMLR](https://openreview.net/forum?id=tPjNd8S8eb)
- [Operator perspective on recurrent learning](https://arxiv.org/abs/2507.06381)
- [Randomized numerical linear algebra for NTK metrics](https://arxiv.org/abs/2511.10796)
- [Center-manifold reduction of learning at bifurcations](https://arxiv.org/abs/2605.12763)
- [Disentangling computation with the Green's operator](https://arxiv.org/abs/2609.40292)

Compact frozen paper-source bundles are retained as provenance when they are
needed to explain a published result. Maintained code remains consolidated on
the implicit API; historical sources are not imported as alternate library
implementations.
