# Holonomy Atlas v1

Isolated transport/holonomy workstream derived from Core Atlas.

## Scope

This branch treats holonomy as a native diagnostic on typed Core Atlas fibres, not as an additional concatenated score.

Implemented locally and validated on the Qwen3-14B-Base Core Atlas:

- Bures/optimal-transport holonomy of weighted SwiGLU atom measures over `depth × amplitude-temperature`;
- Levi-Civita spherical holonomy of canonical aggregate block responses over `depth × branch interpolation`;
- conditioning audit for proposed QK/OV Procrustes transports;
- corrected H1/H2/H3 definitions;
- gauge and flat-null controls.

## Main result

The field `kappa_MLP(layer, tau)` separates two regimes:

- low `tau`: collective sparsity and early MLP formation;
- high `tau`: rare dominant-atom organisation around the 6/19/38 transition zones.

Direct QK↔OV subspace transport is rejected for the present atlas because the edge overlap is too small to define a stable connection.

## Epistemic status

This is one base model on semantic-free instruments. It is not yet a capability metric or a model-editing target. Multidirectional jet and recurrent/thinking-state holonomy are explicitly deferred, not rejected.

The full reproducible code, report, data tables and figures are distributed as the `Holonomy_Atlas_Qwen3_14B_v1` research artifact. Code/docs will be mirrored into this directory in the next repository sync.
