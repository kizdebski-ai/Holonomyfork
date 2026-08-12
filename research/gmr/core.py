"""Core mathematics for the GMR-v0.2 pilot.

The pilot studies typed adjacent-layer OV paths.  A path is represented only by
its action on a fixed random probe matrix, so no d x d effective operator is
materialised.  The resulting path Gram matrix is compared with a structured
orbit-null that preserves each head's local orthogonal-conjugacy class while
randomising its orientation relative to other heads.

This module intentionally contains no Hugging Face or architecture-specific
code.  It can therefore be tested entirely on synthetic operators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


Tensor = torch.Tensor


@dataclass(frozen=True)
class HeadFactor:
    """Low-rank factorisation B = O @ V of one effective OV head.

    Attributes:
        o: Tensor with shape [d_model, rank].
        v: Tensor with shape [rank, d_model].
        label: Stable human-readable head identifier.
    """

    o: Tensor
    v: Tensor
    label: str
    group: str | None = None

    def validate(self) -> None:
        if self.o.ndim != 2 or self.v.ndim != 2:
            raise ValueError("Head factors must be matrices")
        if self.o.shape[1] != self.v.shape[0]:
            raise ValueError(
                f"Rank mismatch for {self.label}: O={tuple(self.o.shape)} "
                f"V={tuple(self.v.shape)}"
            )
        if self.o.shape[0] != self.v.shape[1]:
            raise ValueError(
                f"Residual dimension mismatch for {self.label}: "
                f"O={tuple(self.o.shape)} V={tuple(self.v.shape)}"
            )

    @property
    def d_model(self) -> int:
        return int(self.o.shape[0])

    @property
    def rank(self) -> int:
        return int(self.o.shape[1])

    def apply(self, x: Tensor) -> Tensor:
        """Apply B = O @ V without materialising B."""
        return self.o @ (self.v @ x)


@dataclass
class PathSketch:
    """Sketched actions and their labels for one adjacent-layer window."""

    actions: Tensor  # [n_paths, d_model, sketch_dim]
    labels: list[str]

    def validate(self) -> None:
        if self.actions.ndim != 3:
            raise ValueError("Path actions must have shape [n_paths, d, s]")
        if self.actions.shape[0] != len(self.labels):
            raise ValueError("Number of labels does not match number of paths")


@dataclass
class GeneralizedSpectrum:
    """Generalised eigen-analysis of a real Gram matrix against a null Gram."""

    eigenvalues: Tensor
    relation_vectors: Tensor  # columns in original path-coordinate space
    null_support_rank: int
    null_threshold: float
    regularization: float


@dataclass
class SpectrumSummary:
    """Dimensionless summary features for cross-model comparison."""

    n_values: int
    min_lambda: float
    q01_lambda: float
    q05_lambda: float
    q10_lambda: float
    median_lambda: float
    q90_lambda: float
    max_lambda: float
    lower_log_mass: float
    upper_log_mass: float
    frac_below_050: float
    frac_below_025: float
    frac_below_010: float
    frac_above_200: float
    log_mean: float
    log_std: float


def make_probe(
    d_model: int,
    sketch_dim: int,
    *,
    seed: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Create a Gaussian right-probe with E[G G^T / s] = I.

    The normalisation is handled in :func:`gram_from_actions`, so entries here
    are standard normal rather than 1/sqrt(s)-scaled.
    """

    if d_model <= 0 or sketch_dim <= 0:
        raise ValueError("d_model and sketch_dim must be positive")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    probe = torch.randn(d_model, sketch_dim, generator=generator, dtype=dtype)
    return probe.to(device=device)


def build_adjacent_path_sketch(
    first_layer: Sequence[HeadFactor],
    second_layer: Sequence[HeadFactor],
    probe: Tensor,
    *,
    include_residual: bool = False,
) -> PathSketch:
    """Evaluate all architecture-typed two-layer OV paths on ``probe``.

    For head-only paths the family is

        P[j, i] = B_second[j] @ B_first[i].

    Heads within one supported architecture share their factor ranks, allowing
    the H^2 path family to be evaluated with two batched contractions rather
    than hundreds of tiny Python-level matrix multiplications.
    """

    if not first_layer or not second_layer:
        raise ValueError("Both adjacent layers must contain at least one head")
    for head in [*first_layer, *second_layer]:
        head.validate()

    d_model = first_layer[0].d_model
    if probe.ndim != 2 or probe.shape[0] != d_model:
        raise ValueError(
            f"Probe must have shape [{d_model}, s], got {tuple(probe.shape)}"
        )
    if any(h.d_model != d_model for h in [*first_layer, *second_layer]):
        raise ValueError("All heads in a window must share one residual dimension")
    first_rank = first_layer[0].rank
    second_rank = second_layer[0].rank
    if any(h.rank != first_rank for h in first_layer):
        raise ValueError("First-layer head ranks must match for batched paths")
    if any(h.rank != second_rank for h in second_layer):
        raise ValueError("Second-layer head ranks must match for batched paths")

    o_first = torch.stack([head.o for head in first_layer], dim=0)   # [i,d,r1]
    v_first = torch.stack([head.v for head in first_layer], dim=0)   # [i,r1,d]
    o_second = torch.stack([head.o for head in second_layer], dim=0) # [j,d,r2]
    v_second = torch.stack([head.v for head in second_layer], dim=0) # [j,r2,d]

    first_latent = torch.einsum("ird,ds->irs", v_first, probe)
    first_actions = torch.einsum("idr,irs->ids", o_first, first_latent)

    # core[j,i] = V_second[j] @ (B_first[i] @ G)
    core = torch.einsum("jrd,ids->jirs", v_second, first_actions)
    # composed[j,i] = O_second[j] @ core[j,i]
    composed = torch.einsum("jdr,jirs->jids", o_second, core)
    # Canonical path ordering keeps first-layer head outermost.
    head_actions = composed.permute(1, 0, 2, 3).reshape(
        len(first_layer) * len(second_layer), d_model, probe.shape[1]
    )
    head_labels = [
        f"{first.label}->{second.label}"
        for first in first_layer
        for second in second_layer
    ]

    if not include_residual:
        result = PathSketch(actions=head_actions, labels=head_labels)
        result.validate()
        return result

    second_latent = torch.einsum("jrd,ds->jrs", v_second, probe)
    second_actions = torch.einsum("jdr,jrs->jds", o_second, second_latent)
    residual_actions = torch.cat(
        [probe.unsqueeze(0), first_actions, second_actions, head_actions], dim=0
    )
    residual_labels = ["residual->residual"]
    residual_labels.extend(f"{head.label}->residual" for head in first_layer)
    residual_labels.extend(f"residual->{head.label}" for head in second_layer)
    residual_labels.extend(head_labels)

    result = PathSketch(actions=residual_actions, labels=residual_labels)
    result.validate()
    return result


def gram_from_actions(actions: Tensor) -> Tensor:
    """Return the unbiased random-probe estimate of the path Gram matrix.

    If ``actions[p] = P_p G`` and entries of G are iid N(0,1), then

        E[ <P_p G, P_q G>_F / (d*s) ]
          = tr(P_p^T P_q) / d.
    """

    if actions.ndim != 3:
        raise ValueError("actions must have shape [n_paths, d_model, sketch_dim]")
    n_paths, d_model, sketch_dim = actions.shape
    flat = actions.reshape(n_paths, d_model * sketch_dim)
    gram = flat @ flat.transpose(0, 1)
    gram = gram / float(d_model * sketch_dim)
    return symmetrize(gram)


def symmetrize(matrix: Tensor) -> Tensor:
    return (matrix + matrix.transpose(-2, -1)) * 0.5


def apply_householder_sequence(
    matrix: Tensor,
    *,
    seed: int,
    n_reflections: int,
) -> Tensor:
    """Left-multiply a matrix by a deterministic product of Householders.

    This is a structured orthogonal draw.  A finite number of reflections is
    *not* claimed to be Haar distributed; the pilot explicitly measures
    sensitivity to ``n_reflections``.
    """

    if matrix.ndim != 2:
        raise ValueError("matrix must be two-dimensional")
    if n_reflections < 0:
        raise ValueError("n_reflections must be non-negative")
    if n_reflections == 0:
        return matrix.clone()

    result = matrix.clone()
    d_model = result.shape[0]
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    for _ in range(n_reflections):
        u = torch.randn(d_model, generator=generator, dtype=result.dtype)
        u = u.to(device=result.device)
        norm_sq = torch.dot(u, u).clamp_min(torch.finfo(result.dtype).eps)
        projection = u @ result  # [columns]
        result = result - (2.0 / norm_sq) * u[:, None] * projection[None, :]
    return result


def orbit_conjugate_head(
    head: HeadFactor,
    *,
    seed: int,
    n_reflections: int,
) -> HeadFactor:
    """Return B' = Q B Q^T while retaining a low-rank factorisation.

    The same orthogonal Q is applied to O and V^T:

        O' = Q O,
        V' = V Q^T = (Q V^T)^T.
    """

    head.validate()
    joined = torch.cat([head.o, head.v.transpose(0, 1)], dim=1)
    transformed = apply_householder_sequence(
        joined, seed=seed, n_reflections=n_reflections
    )
    rank = head.rank
    o_new = transformed[:, :rank].contiguous()
    v_new = transformed[:, rank:].transpose(0, 1).contiguous()
    return HeadFactor(o=o_new, v=v_new, label=head.label, group=head.group)


def orbit_conjugate_layer(
    heads: Sequence[HeadFactor],
    *,
    seed: int,
    n_reflections: int,
    share_by_group: bool = False,
) -> list[HeadFactor]:
    """Conjugate heads with reproducible structured orthogonal draws.

    With ``share_by_group=False`` every effective head receives an independent
    conjugation.  With ``share_by_group=True`` heads carrying the same non-null
    ``HeadFactor.group`` receive one common Q.  The latter is the conservative
    default for GQA because it preserves architecture-imposed KV sharing rather
    than allowing the null to erase it.
    """

    if not share_by_group:
        result: list[HeadFactor] = []
        for index, head in enumerate(heads):
            sub_seed = int(seed + 1_000_003 * (index + 1))
            result.append(
                orbit_conjugate_head(
                    head, seed=sub_seed, n_reflections=n_reflections
                )
            )
        return result

    grouped: dict[str, list[tuple[int, HeadFactor]]] = {}
    for index, head in enumerate(heads):
        key = head.group if head.group is not None else f"__head_{index}"
        grouped.setdefault(key, []).append((index, head))

    output: list[HeadFactor | None] = [None] * len(heads)
    for group_index, (_, members) in enumerate(sorted(grouped.items())):
        columns: list[Tensor] = []
        widths: list[tuple[int, int]] = []
        for _, head in members:
            head.validate()
            joined = torch.cat([head.o, head.v.transpose(0, 1)], dim=1)
            columns.append(joined)
            widths.append((head.rank, joined.shape[1]))
        merged = torch.cat(columns, dim=1)
        transformed = apply_householder_sequence(
            merged,
            seed=int(seed + 1_000_003 * (group_index + 1)),
            n_reflections=n_reflections,
        )
        offset = 0
        for (original_index, head), (rank, width) in zip(
            members, widths, strict=True
        ):
            block = transformed[:, offset : offset + width]
            offset += width
            output[original_index] = HeadFactor(
                o=block[:, :rank].contiguous(),
                v=block[:, rank:].transpose(0, 1).contiguous(),
                label=head.label,
                group=head.group,
            )

    return [head for head in output if head is not None]


def generalized_spectrum(
    real_gram: Tensor,
    null_gram: Tensor,
    *,
    support_tol: float = 1e-7,
    regularization: float = 1e-6,
) -> GeneralizedSpectrum:
    """Solve M c = lambda R c on the numerical support of R.

    ``regularization`` is relative to the largest retained null eigenvalue.
    Relation vectors are returned in the original path basis and are normalised
    to unit R-norm.
    """

    if real_gram.shape != null_gram.shape or real_gram.ndim != 2:
        raise ValueError("real_gram and null_gram must be same-size matrices")

    m = symmetrize(real_gram.to(dtype=torch.float64))
    r = symmetrize(null_gram.to(dtype=torch.float64))

    r_values, r_vectors = torch.linalg.eigh(r)
    largest = float(r_values.max().item()) if r_values.numel() else 0.0
    if largest <= 0.0:
        raise ValueError("Null Gram matrix has no positive numerical support")

    threshold = max(float(support_tol) * largest, torch.finfo(r.dtype).eps)
    keep = r_values > threshold
    if not bool(keep.any()):
        raise ValueError("Null Gram support is empty at the requested tolerance")

    values = r_values[keep]
    vectors = r_vectors[:, keep]
    ridge = float(regularization) * largest
    inverse_sqrt = torch.rsqrt(values + ridge)

    whitened = (
        inverse_sqrt[:, None]
        * (vectors.transpose(0, 1) @ m @ vectors)
        * inverse_sqrt[None, :]
    )
    whitened = symmetrize(whitened)

    lambdas, whitened_vectors = torch.linalg.eigh(whitened)
    order = torch.argsort(lambdas)
    lambdas = lambdas[order]
    whitened_vectors = whitened_vectors[:, order]

    relation_vectors = vectors @ (inverse_sqrt[:, None] * whitened_vectors)

    # Explicitly R-normalise to absorb finite-precision and ridge effects.
    r_norm_sq = torch.sum(relation_vectors * (r @ relation_vectors), dim=0)
    r_norm = torch.sqrt(torch.clamp(r_norm_sq, min=torch.finfo(r.dtype).eps))
    relation_vectors = relation_vectors / r_norm[None, :]

    return GeneralizedSpectrum(
        eigenvalues=lambdas.to(dtype=torch.float64),
        relation_vectors=relation_vectors.to(dtype=torch.float64),
        null_support_rank=int(keep.sum().item()),
        null_threshold=threshold,
        regularization=ridge,
    )


def summarize_spectrum(eigenvalues: Tensor, *, eps: float = 1e-12) -> SpectrumSummary:
    """Create size-independent lower/upper-tail summaries."""

    values = eigenvalues.detach().to(dtype=torch.float64).cpu()
    values = values[torch.isfinite(values)]
    if values.numel() == 0:
        raise ValueError("No finite generalized eigenvalues")
    values = torch.clamp(values, min=eps)
    logs = torch.log(values)

    def quantile(q: float) -> float:
        return float(torch.quantile(values, q).item())

    lower = torch.relu(-logs)
    upper = torch.relu(logs)

    return SpectrumSummary(
        n_values=int(values.numel()),
        min_lambda=float(values.min().item()),
        q01_lambda=quantile(0.01),
        q05_lambda=quantile(0.05),
        q10_lambda=quantile(0.10),
        median_lambda=quantile(0.50),
        q90_lambda=quantile(0.90),
        max_lambda=float(values.max().item()),
        lower_log_mass=float(lower.mean().item()),
        upper_log_mass=float(upper.mean().item()),
        frac_below_050=float((values < 0.50).double().mean().item()),
        frac_below_025=float((values < 0.25).double().mean().item()),
        frac_below_010=float((values < 0.10).double().mean().item()),
        frac_above_200=float((values > 2.00).double().mean().item()),
        log_mean=float(logs.mean().item()),
        log_std=float(logs.std(unbiased=False).item()),
    )


def average_grams(grams: Iterable[Tensor]) -> Tensor:
    """Average Gram matrices without retaining a second full stack."""

    total: Tensor | None = None
    count = 0
    for gram in grams:
        current = gram.to(dtype=torch.float64)
        total = current.clone() if total is None else total + current
        count += 1
    if total is None or count == 0:
        raise ValueError("At least one Gram matrix is required")
    return symmetrize(total / float(count))


def top_relation_terms(
    vector: Tensor,
    labels: Sequence[str],
    *,
    top_k: int = 12,
) -> list[tuple[str, float]]:
    """Return the largest-magnitude coefficients of one relation vector."""

    if vector.ndim != 1 or vector.numel() != len(labels):
        raise ValueError("Relation vector and labels are incompatible")
    k = min(int(top_k), len(labels))
    indices = torch.topk(vector.abs(), k=k).indices.tolist()
    return [(labels[i], float(vector[i].item())) for i in indices]
