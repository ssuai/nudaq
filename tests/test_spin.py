"""Tests for nudaq.spin and SpinOperator, checked against plain numpy matrices."""
import numpy as np
import pytest

import nudaq
from nudaq import spin

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)


def kron(*ms):
    out = np.array([[1.0 + 0j]])
    for m in ms:
        out = np.kron(out, m)
    return out


# ---------------------------------------------------------------- construction
def test_plus_minus():
    assert np.allclose(spin.plus(0).to_matrix(), [[0, 1], [0, 0]])   # |0><1|
    assert np.allclose(spin.minus(0).to_matrix(), [[0, 0], [1, 0]])  # |1><0|
    assert spin.plus(0) * spin.minus(0) + spin.minus(0) * spin.plus(0) == spin.i(0)


def test_empty_and_identity():
    assert spin.empty().term_count == 0
    assert str(spin.empty()) == "0"
    assert spin.identity().degrees == []
    assert spin.identity(2).degrees == [2]
    assert spin.i(3).degrees == [3] and spin.i(3).qubit_count == 1
    assert np.allclose(spin.identity().to_matrix(), [[1]])


def test_from_word():
    op = nudaq.SpinOperator.from_word("XIZ")
    assert op.degrees == [0, 1, 2]
    assert op.get_pauli_word() == "XIZ"
    assert op == spin.x(0) * spin.i(1) * spin.z(2)
    with pytest.raises(ValueError):
        spin.from_word("XQ")


# ---------------------------------------------------------------- algebra
def test_pauli_products():
    assert spin.x(0) * spin.y(0) == 1j * spin.z(0)
    assert spin.y(0) * spin.x(0) == -1j * spin.z(0)
    assert spin.x(0) * spin.x(0) == spin.i(0)
    assert (spin.x(0) * spin.x(0)).degrees == [0]          # the identity keeps its qubit
    assert (spin.x(0) * spin.x(0)).canonicalize().degrees == []


def test_counts_and_degrees():
    h = 2 * spin.x(0) * spin.y(1) - 3 * spin.z(0) * spin.z(3) + 0.5
    assert h.term_count == 3
    assert h.degrees == [0, 1, 3]
    assert h.qubit_count == 3
    assert (h.min_degree, h.max_degree) == (0, 3)
    assert len(list(h)) == 3


def test_term_accessors():
    t = -3 * spin.z(0) * spin.x(2)
    assert t.evaluate_coefficient() == -3
    assert t.ops_count == 2
    assert t.get_pauli_word() == "ZIX"
    assert t.get_pauli_word(5) == "ZIXII"
    assert not t.is_identity() and spin.i(1).is_identity()
    with pytest.raises(ValueError):
        (spin.x(0) + spin.z(0)).get_pauli_word()


def test_trim_copy_canonicalize_distribute():
    h = spin.x(0) + 1e-12 * spin.z(1) + spin.z(0) - spin.z(0)
    assert h.trim(1e-9) == spin.x(0)
    c = h.copy()
    assert c == h and c is not h
    padded = spin.x(0).canonicalize({0, 2})
    assert padded.degrees == [0, 2] and padded.get_pauli_word() == "XII"
    parts = (spin.x(0) + spin.y(0) + spin.z(0)).distribute_terms(2)
    assert [p.term_count for p in parts] == [2, 1]
    assert sum(parts, spin.empty()) == spin.x(0) + spin.y(0) + spin.z(0)


# ---------------------------------------------------------------- matrices
def test_to_matrix_order():
    # CUDA-Q order: the first degree is the least significant bit, i.e. kron(q1, q0).
    op = spin.x(0) * spin.z(1)
    assert np.allclose(op.to_matrix(), kron(Z, X))
    assert np.allclose(op.to_matrix(invert_order=True), kron(X, Z))
    h = 0.5 * spin.x(0) + 2 * spin.y(2)                       # degrees [0, 2]
    assert np.allclose(h.to_matrix(), 0.5 * kron(I2, X) + 2 * kron(Y, I2))


def test_to_matrix_matches_get_state():
    @nudaq.kernel
    def k():
        q = nudaq.qvector(2)
        ry(0.7, q[0])
        rx(1.3, q[1])
        x.ctrl(q[0], q[1])

    h = spin.x(0) * spin.z(1) + 0.3 * spin.y(1)
    psi = np.array(nudaq.get_state(k))
    exp = np.vdot(psi, h.to_matrix() @ psi).real
    assert np.isclose(nudaq.observe(k, h).expectation(), exp)


def test_to_sparse_matrix():
    op = spin.x(0) * spin.z(1)
    vals, rows, cols = op.to_sparse_matrix()
    dense = np.zeros((4, 4), dtype=complex)
    dense[rows, cols] = vals
    assert np.allclose(dense, op.to_matrix())


# ---------------------------------------------------------------- observe
def test_observe_sub_terms_and_lists():
    @nudaq.kernel
    def bell():
        q = nudaq.qvector(2)
        h(q[0])
        x.ctrl(q[0], q[1])

    zz, xx, z0 = spin.z(0) * spin.z(1), spin.x(0) * spin.x(1), spin.z(0)
    res = nudaq.observe(bell, 2 * zz + 3 * xx + z0)
    assert np.isclose(res.expectation(), 5.0)
    assert np.isclose(res.expectation(zz), 1.0)       # without its coefficient
    assert np.isclose(res.expectation(xx), 1.0)
    assert np.isclose(res.expectation(z0), 0.0)
    assert res.get_spin() == 2 * zz + 3 * xx + z0
    with pytest.raises(ValueError):
        res.expectation(spin.y(0))
    many = nudaq.observe(bell, [zz, z0])
    assert [round(r.expectation(), 9) for r in many] == [1.0, 0.0]
