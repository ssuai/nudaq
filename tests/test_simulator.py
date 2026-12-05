"""Simulator tests for nudaq.

nudaq is checked against an independent reference simulator built here from
explicit Kronecker products (qubit 0 = most significant, the textbook order),
and against the CUDA-Q conventions it must copy (bitstring/state ordering,
gate matrices, spin-operator algebra). The lint tests check that kernel code
the real CUDA-Q compiler would reject is rejected here too.

The kernels are written exactly as for CUDA-Q (`import cudaq`, `@cudaq.kernel`);
nudaq.install() makes `cudaq` resolve to nudaq.
"""
import math
import os

import numpy as np
import pytest

import nudaq

cudaq = nudaq.install()

# ---------------------------------------------------------------- reference
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
P0 = np.diag([1.0, 0.0]).astype(complex)
P1 = np.diag([0.0, 1.0]).astype(complex)


def RX(t):
    return math.cos(t / 2) * I2 - 1j * math.sin(t / 2) * X


def RY(t):
    return math.cos(t / 2) * I2 - 1j * math.sin(t / 2) * Y


def RZ(t):
    return math.cos(t / 2) * I2 - 1j * math.sin(t / 2) * Z


def R1(t):
    return np.diag([1, np.exp(1j * t)])


def U3(th, ph, lam):
    return np.array([[math.cos(th / 2), -np.exp(1j * lam) * math.sin(th / 2)],
                     [np.exp(1j * ph) * math.sin(th / 2), np.exp(1j * (ph + lam)) * math.cos(th / 2)]])


def op_on(U, q, n):
    """Single-qubit U on qubit q of n (qubit 0 most significant)."""
    m = np.array([[1]], dtype=complex)
    for k in range(n):
        m = np.kron(m, U if k == q else I2)
    return m


def ctrl_op(U, c, t, n):
    """Controlled-U, control c, target t."""
    return op_on(P0, c, n) + op_on(P1, c, n) @ op_on(U, t, n)


def basis(label):
    v = np.zeros(2 ** len(label), dtype=complex)
    v[int(label, 2)] = 1
    return v


def textbook_state(kernel, *args):
    v = np.array(cudaq.get_state(kernel, *args))
    n = int(round(np.log2(v.size)))
    return v.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)


# ---------------------------------------------------------------- kernels
@cudaq.kernel
def single_gate(g: int, prep1: bool, theta: float):
    q = cudaq.qvector(1)
    if prep1:
        x(q[0])
    if g == 0:
        h(q[0])
    if g == 1:
        x(q[0])
    if g == 2:
        y(q[0])
    if g == 3:
        z(q[0])
    if g == 4:
        s(q[0])
    if g == 5:
        t(q[0])
    if g == 6:
        sdg(q[0])
    if g == 7:
        tdg(q[0])
    if g == 8:
        rx(theta, q[0])
    if g == 9:
        ry(theta, q[0])
    if g == 10:
        rz(theta, q[0])
    if g == 11:
        r1(theta, q[0])
    if g == 12:
        u3(theta, 0.3, -0.7, q[0])
    if g == 13:
        s.adj(q[0])
    if g == 14:
        rx.adj(theta, q[0])


@cudaq.kernel
def flip_first(n: int):
    q = cudaq.qvector(n)
    x(q[0])


@cudaq.kernel
def from_amplitudes(a: list[complex]):
    q = cudaq.qvector(a)


@cudaq.kernel
def basis_prep(bits: list[int]):
    q = cudaq.qvector(len(bits))
    for i in range(len(bits)):
        if bits[i] == 1:
            x(q[i])


@cudaq.kernel
def toffoli(bits: list[int]):
    q = cudaq.qvector(3)
    for i in range(3):
        if bits[i] == 1:
            x(q[i])
    x.ctrl(q[0], q[1], q[2])


@cudaq.kernel
def toffoli_view(bits: list[int]):
    q = cudaq.qvector(3)
    for i in range(3):
        if bits[i] == 1:
            x(q[i])
    x.ctrl(q.front(2), q[2])


@cudaq.kernel
def negated_cnot(b: int):
    q = cudaq.qvector(2)
    if b == 1:
        x(q[0])
    x.ctrl(~q[0], q[1])


@cudaq.kernel
def fredkin(bits: list[int]):
    q = cudaq.qvector(3)
    for i in range(3):
        if bits[i] == 1:
            x(q[i])
    swap.ctrl(q[0], q[1], q[2])


@cudaq.kernel
def named_controlled(theta: float):
    q = cudaq.qvector(2)
    h(q)
    cx(q[0], q[1])
    cry(theta, q[1], q[0])
    crz(0.4, q[0], q[1])
    cr1(1.1, q[1], q[0])
    cz(q[0], q[1])
    ch(q[1], q[0])


@cudaq.kernel
def layer(qs: cudaq.qview, thetas: list[float]):
    for i in range(qs.size()):
        ry(thetas[i], qs[i])
    for i in range(qs.size() - 1):
        x.ctrl(qs[i], qs[i + 1])
    rz(thetas[0], qs[0])


@cudaq.kernel
def layer_then_inverse(thetas: list[float]):
    q = cudaq.qvector(3)
    h(q)
    layer(q, thetas)
    cudaq.adjoint(layer, q, thetas)


@cudaq.kernel
def controlled_layer(c: int, thetas: list[float]):
    q = cudaq.qvector(4)
    if c == 1:
        x(q[0])
    cudaq.control(layer, q[0], q[1:4], thetas)


@cudaq.kernel
def bell_measure_one():
    q = cudaq.qvector(3)
    x(q[2])
    h(q[0])
    x.ctrl(q[0], q[1])
    mz(q[2])
    mz(q[0])


@cudaq.kernel
def biased(theta: float):
    q = cudaq.qvector(1)
    ry(theta, q[0])
    mz(q)


@cudaq.kernel
def random_circuit(params: list[float], gates: list[int], targets: list[int], controls: list[int]):
    q = cudaq.qvector(3)
    for k in range(len(gates)):
        g = gates[k]
        a = targets[k]
        b = controls[k]
        if g == 0:
            h(q[a])
        if g == 1:
            rx(params[k], q[a])
        if g == 2:
            ry(params[k], q[a])
        if g == 3:
            rz(params[k], q[a])
        if g == 4:
            x.ctrl(q[b], q[a])
        if g == 5:
            ry.ctrl(params[k], q[b], q[a])


@cudaq.kernel
def custom_gate_kernel():
    q = cudaq.qvector(2)
    flip_msb(q[0], q[1])


@cudaq.kernel
def ry_state(theta: float):
    q = cudaq.qvector(2)
    ry(theta, q[0])
    x.ctrl(q[0], q[1])


@cudaq.kernel
def measured_state():
    q = cudaq.qvector(1)
    mz(q)


# ---------------------------------------------------------------- tests: gates
GATE_REF = {0: lambda t: H, 1: lambda t: X, 2: lambda t: Y, 3: lambda t: Z, 4: lambda t: np.diag([1, 1j]),
            5: lambda t: np.diag([1, np.exp(1j * math.pi / 4)]), 6: lambda t: np.diag([1, -1j]),
            7: lambda t: np.diag([1, np.exp(-1j * math.pi / 4)]), 8: RX, 9: RY, 10: RZ, 11: R1,
            12: lambda t: U3(t, 0.3, -0.7), 13: lambda t: np.diag([1, -1j]), 14: lambda t: RX(t).conj().T}


@pytest.mark.parametrize("g", sorted(GATE_REF))
@pytest.mark.parametrize("prep1", [False, True])
def test_single_qubit_gate_matrices(g, prep1):
    theta = 0.731
    got = textbook_state(single_gate, g, prep1, theta)
    want = GATE_REF[g](theta) @ basis("1" if prep1 else "0")
    assert np.allclose(got, want)


def test_ry_convention():
    th = 1.234
    got = textbook_state(single_gate, 9, False, th)
    assert np.allclose(got, [math.cos(th / 2), math.sin(th / 2)])


# ---------------------------------------------------------------- tests: ordering
def test_state_vector_is_little_endian():
    v = np.array(cudaq.get_state(flip_first, 3))
    assert np.isclose(abs(v[1]), 1)  # qubit 0 is the least significant bit


def test_amplitude_label_has_qubit0_leftmost():
    st = cudaq.get_state(flip_first, 3)
    assert np.isclose(st.amplitude("100"), 1)
    assert np.isclose(st.amplitude([1, 0, 0]), 1)
    assert np.allclose(st.amplitudes(["100", "001"]), [1, 0])


def test_sample_bitstring_has_qubit0_leftmost():
    counts = cudaq.sample(flip_first, 3, shots_count=50)
    assert dict(counts) == {"100": 50}


def test_qvector_from_amplitudes_little_endian_roundtrip():
    rng = np.random.default_rng(1)
    a = rng.normal(size=8) + 1j * rng.normal(size=8)
    a /= np.linalg.norm(a)
    v = np.array(cudaq.get_state(from_amplitudes, a.tolist()))
    assert np.allclose(v, a)


def test_qvector_rejects_unnormalised():
    with pytest.raises(ValueError):
        cudaq.get_state(from_amplitudes, [1.0, 1.0])


@pytest.mark.parametrize("bits", [[0, 0, 1], [1, 0, 1], [0, 1, 1, 0]])
def test_basis_prep_textbook_order(bits):
    label = "".join(map(str, bits))
    assert np.allclose(textbook_state(basis_prep, bits), basis(label))


# ---------------------------------------------------------------- tests: multi-qubit gates
@pytest.mark.parametrize("kern", [toffoli, toffoli_view])
@pytest.mark.parametrize("bits", [[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
def test_toffoli_truth_table(kern, bits):
    out = list(bits)
    out[2] ^= bits[0] & bits[1]
    assert np.allclose(textbook_state(kern, bits), basis("".join(map(str, out))))


@pytest.mark.parametrize("b", [0, 1])
def test_negated_control(b):
    want = "01" if b == 0 else "10"
    assert np.allclose(textbook_state(negated_cnot, b), basis(want))


@pytest.mark.parametrize("bits", [[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])
def test_fredkin(bits):
    out = list(bits)
    if bits[0] == 1:
        out[1], out[2] = bits[2], bits[1]
    assert np.allclose(textbook_state(fredkin, bits), basis("".join(map(str, out))))


def test_named_controlled_gates_match_reference():
    th, n = 0.9, 2
    psi = basis("00")
    psi = np.kron(H, H) @ psi
    psi = ctrl_op(X, 0, 1, n) @ psi
    psi = ctrl_op(RY(th), 1, 0, n) @ psi
    psi = ctrl_op(RZ(0.4), 0, 1, n) @ psi
    psi = ctrl_op(R1(1.1), 1, 0, n) @ psi
    psi = ctrl_op(Z, 0, 1, n) @ psi
    psi = ctrl_op(H, 1, 0, n) @ psi
    assert np.allclose(textbook_state(named_controlled, th), psi)


def test_random_circuits_against_reference():
    rng = np.random.default_rng(7)
    n = 3
    for _ in range(25):
        m = 12
        gates = rng.integers(0, 6, m).tolist()
        targets = rng.integers(0, n, m).tolist()
        controls = [int((t + rng.integers(1, n)) % n) for t in targets]
        params = rng.uniform(-math.pi, math.pi, m).tolist()
        psi = basis("000")
        for g, a, b, p in zip(gates, targets, controls, params):
            U = {0: op_on(H, a, n), 1: op_on(RX(p), a, n), 2: op_on(RY(p), a, n), 3: op_on(RZ(p), a, n),
                 4: ctrl_op(X, b, a, n), 5: ctrl_op(RY(p), b, a, n)}[g]
            psi = U @ psi
        assert np.allclose(textbook_state(random_circuit, params, gates, targets, controls), psi)


def test_register_operation_uses_msb_order():
    cudaq.register_operation("flip_msb", np.kron(X, I2))
    assert np.allclose(textbook_state(custom_gate_kernel), basis("10"))


def test_register_operation_rejects_non_unitary():
    with pytest.raises(ValueError):
        cudaq.register_operation("not_unitary", np.array([[1, 1], [0, 1]]))


# ---------------------------------------------------------------- tests: adjoint / control
def test_adjoint_undoes_subkernel():
    th = [0.3, -1.2, 2.0]
    want = np.full(8, 1 / math.sqrt(8))
    assert np.allclose(textbook_state(layer_then_inverse, th), want)


def test_control_of_subkernel():
    th = [0.3, -1.2, 2.0]
    off = textbook_state(controlled_layer, 0, th)
    assert np.allclose(off, basis("0000"))
    on = textbook_state(controlled_layer, 1, th)
    # reference: apply layer on qubits 1..3 of a 4-qubit register with q0 = 1
    n = 4
    psi = basis("1000")
    for i in range(3):
        psi = op_on(RY(th[i]), i + 1, n) @ psi
    for i in range(2):
        psi = ctrl_op(X, i + 1, i + 2, n) @ psi
    psi = op_on(RZ(th[0]), 1, n) @ psi
    assert np.allclose(on, psi)


# ---------------------------------------------------------------- tests: sample / observe
def test_sample_measures_only_listed_qubits_in_order():
    counts = cudaq.sample(bell_measure_one, shots_count=2000)
    assert set(counts) <= {"10", "11"}  # q2 (always 1) first, then q0
    assert abs(counts.probability("10") - 0.5) < 0.05


def test_sample_statistics():
    th = 2 * math.asin(math.sqrt(0.3))
    counts = cudaq.sample(biased, th, shots_count=20000)
    assert counts.get_total_shots() == 20000
    assert abs(counts.probability("1") - 0.3) < 0.015
    assert counts.most_probable() == "0"


def test_seed_makes_sampling_reproducible():
    cudaq.set_random_seed(11)
    a = dict(cudaq.sample(biased, 1.0, shots_count=500))
    cudaq.set_random_seed(11)
    b = dict(cudaq.sample(biased, 1.0, shots_count=500))
    assert a == b


def test_observe_matches_reference():
    th = 0.77
    psi = ctrl_op(X, 0, 1, 2) @ np.kron(RY(th), I2) @ basis("00")
    Hop = 0.5 * cudaq.spin.z(0) * cudaq.spin.z(1) - 1.3 * cudaq.spin.x(0) + 0.2 * cudaq.spin.y(1) + 0.4
    Hmat = 0.5 * np.kron(Z, Z) - 1.3 * np.kron(X, I2) + 0.2 * np.kron(I2, Y) + 0.4 * np.eye(4)
    want = np.vdot(psi, Hmat @ psi).real
    assert np.isclose(cudaq.observe(ry_state, Hop, th).expectation(), want)


def test_spin_algebra():
    sx, sy, sz = cudaq.spin.x(0), cudaq.spin.y(0), cudaq.spin.z(0)
    assert np.allclose((sx * sy)._matrix(1), 1j * Z)
    assert np.allclose((sz * sz)._matrix(1), np.eye(2))
    assert np.allclose((sx - sx)._matrix(1), 0)


def test_observe_rejects_measured_kernel():
    with pytest.raises(RuntimeError):
        cudaq.observe(measured_state, cudaq.spin.z(0))


def test_get_state_rejects_measured_kernel():
    with pytest.raises(RuntimeError):
        cudaq.get_state(measured_state)


def test_draw_returns_text():
    txt = cudaq.draw(toffoli, [1, 1, 0])
    assert isinstance(txt, str) and "x" in txt


def test_numpy_array_argument_rejected():
    with pytest.raises(TypeError):
        cudaq.get_state(basis_prep, np.array([1, 0]))


# ---------------------------------------------------------------- tests: lint
SCALE = 3.0


def _lint_error(src, ns=None):
    """Define a kernel from source in a fresh module namespace and return the lint error (or None)."""
    import importlib.util
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write("import cudaq\nimport numpy as np\n" + (ns or "") + "\n@cudaq.kernel\n" + src)
        path = f.name
    spec = importlib.util.spec_from_file_location("lintmod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    try:
        cudaq.get_state(mod.k, *getattr(mod, "ARGS", ()))
    except SyntaxError as e:
        return str(e)
    finally:
        os.unlink(path)
    return None


def test_lint_accepts_valid_kernel():
    assert _lint_error("def k(a: float, n: int):\n    q = cudaq.qvector(n)\n    ry(np.pi * a, q[0])\n",
                       "ARGS = (0.5, 2)") is None


@pytest.mark.parametrize("src,ns,msg", [
    ("def k():\n    q = cudaq.qvector(1)\n    rx(SCALE, q[0])\n", "SCALE = 3.0", "captured global"),
    ("def k(a):\n    q = cudaq.qvector(1)\n", "ARGS = (1.0,)", "no type annotation"),
    ("def k(a: dict):\n    q = cudaq.qvector(1)\n", "ARGS = ({},)", "unsupported annotation"),
    ("def k():\n    q = cudaq.qvector(1)\n    print(1)\n", "", "captured global"),
    ("def k(a: list[float]):\n    q = cudaq.qvector(2)\n    b = [v for v in a]\n", "ARGS = ([1.0],)",
     "unsupported syntax"),
    ("def k():\n    q = cudaq.qvector(1)\n    rx(np.linalg.norm(1.0), q[0])\n", "", "not supported"),
    ("def k():\n    q = cudaq.qvector(1)\n    z(q[0])\n", "z = 1", "shadows the gate"),
    ("def k(a: float = 1.0):\n    q = cudaq.qvector(1)\n", "", "defaults"),
])
def test_lint_rejects(src, ns, msg):
    err = _lint_error(src, ns)
    assert err is not None and msg in err, err
