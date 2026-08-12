from __future__ import annotations

import torch

from research.gmr.core import (
    HeadFactor,
    average_grams,
    build_adjacent_path_sketch,
    generalized_spectrum,
    gram_from_actions,
    make_probe,
    orbit_conjugate_head,
)


def factor(matrix: torch.Tensor, label: str) -> HeadFactor:
    d = matrix.shape[0]
    return HeadFactor(o=matrix, v=torch.eye(d, dtype=matrix.dtype), label=label)


def test_path_gram_is_psd_and_recovers_exact_relation() -> None:
    torch.manual_seed(1)
    d = 12
    a = torch.randn(d, d, dtype=torch.float64)
    b = torch.randn(d, d, dtype=torch.float64) + 2.0 * torch.eye(d, dtype=torch.float64)
    c = torch.randn(d, d, dtype=torch.float64)
    d_matrix = c @ a @ torch.linalg.inv(b)

    first = [factor(a, "A"), factor(b, "B")]
    second = [factor(c, "C"), factor(d_matrix, "D")]
    probe = make_probe(d, d, seed=7, dtype=torch.float64)
    sketch = build_adjacent_path_sketch(first, second, probe)
    gram = gram_from_actions(sketch.actions).double()

    eigenvalues = torch.linalg.eigvalsh(gram)
    assert float(eigenvalues.min()) > -1e-8
    assert float(eigenvalues[0].abs()) < 1e-7

    coefficients = torch.tensor([1.0, 0.0, 0.0, -1.0], dtype=torch.float64)
    residual = coefficients @ gram @ coefficients
    assert float(residual.abs()) < 1e-7


def test_relative_spectrum_detects_relation_against_orbit_null() -> None:
    torch.manual_seed(2)
    d = 10
    a = torch.randn(d, d)
    b = torch.randn(d, d) + 1.5 * torch.eye(d)
    c = torch.randn(d, d)
    d_matrix = c @ a @ torch.linalg.inv(b)
    first = [factor(a, "A"), factor(b, "B")]
    second = [factor(c, "C"), factor(d_matrix, "D")]
    probe = make_probe(d, 24, seed=11)

    real = gram_from_actions(build_adjacent_path_sketch(first, second, probe).actions)
    nulls = []
    for draw in range(5):
        f_null = [
            orbit_conjugate_head(h, seed=1000 + 10 * draw + i, n_reflections=8)
            for i, h in enumerate(first)
        ]
        s_null = [
            orbit_conjugate_head(h, seed=2000 + 10 * draw + i, n_reflections=8)
            for i, h in enumerate(second)
        ]
        nulls.append(
            gram_from_actions(build_adjacent_path_sketch(f_null, s_null, probe).actions)
        )
    reference = average_grams(nulls)
    spectrum = generalized_spectrum(real, reference, regularization=1e-8)
    assert float(spectrum.eigenvalues[0]) < 1e-6


def test_generalized_eigenvalues_are_path_basis_invariant() -> None:
    torch.manual_seed(3)
    n = 9
    x = torch.randn(20, n, dtype=torch.float64)
    y = torch.randn(25, n, dtype=torch.float64)
    m = x.T @ x
    r = y.T @ y + 0.2 * torch.eye(n, dtype=torch.float64)

    original = generalized_spectrum(m, r, regularization=0.0).eigenvalues

    s = torch.randn(n, n, dtype=torch.float64) + 2.0 * torch.eye(
        n, dtype=torch.float64
    )
    m_changed = s.T @ m @ s
    r_changed = s.T @ r @ s
    changed = generalized_spectrum(m_changed, r_changed, regularization=0.0).eigenvalues

    assert torch.allclose(original, changed, rtol=1e-7, atol=1e-8)


def test_orbit_conjugation_preserves_local_spectrum_and_singular_values() -> None:
    torch.manual_seed(4)
    d, rank = 16, 5
    head = HeadFactor(
        o=torch.randn(d, rank),
        v=torch.randn(rank, d),
        label="head",
    )
    transformed = orbit_conjugate_head(head, seed=123, n_reflections=12)
    b = head.o @ head.v
    b_new = transformed.o @ transformed.v

    eig = torch.linalg.eigvals(b)
    eig_new = torch.linalg.eigvals(b_new)
    for power in (1, 2, 3):
        assert torch.allclose(
            torch.trace(torch.linalg.matrix_power(b, power)),
            torch.trace(torch.linalg.matrix_power(b_new, power)),
            rtol=1e-5,
            atol=1e-5,
        )
    assert torch.allclose(
        torch.linalg.svdvals(b),
        torch.linalg.svdvals(b_new),
        rtol=1e-5,
        atol=1e-5,
    )
    assert torch.allclose(
        torch.sort(eig.abs()).values,
        torch.sort(eig_new.abs()).values,
        rtol=1e-4,
        atol=1e-4,
    )
