"""Core of nudaq: an eager numpy state-vector simulator with a CUDA-Q style Python API.

Kernels run eagerly as Python. A static lint rejects constructs the real CUDA-Q
kernel compiler would not accept (captured globals, unannotated arguments,
unsupported syntax), so code that passes here is likely to compile in CUDA-Q.

Conventions copied from CUDA-Q:
- sample() bitstrings: qubit 0 is the left-most character.
- get_state(): np.array(state) is little-endian (qubit 0 = least-significant bit
  of the index); state.amplitude("01") takes a label with qubit 0 left-most.
- register_operation(): matrix in MSB order (first target = most significant).
"""
import ast
import inspect
import math
import textwrap
import types
from collections import Counter

import numpy as np

_rng = np.random.default_rng()


def set_random_seed(seed):
    global _rng
    _rng = np.random.default_rng(seed)


class _Target:
    name = "nudaq-numpy"
    simulator = "numpy"

    def num_qpus(self):
        return 1


def set_target(name, **kw):
    pass


def get_target(*a):
    return _Target()


# --------------------------------------------------------------------------
# run context
# --------------------------------------------------------------------------
class _Ctx:
    def __init__(self):
        self.n = 0
        self.state = np.ones((), dtype=complex)  # tensor of shape [2]*n, axis i = qubit i
        self.record = None  # list when recording ops for adjoint/control
        self.measured = []
        self.ops = []  # for draw

    def alloc(self, k, amps=None):
        if self.record is not None:
            raise RuntimeError("nudaq: qubit allocation inside cudaq.adjoint/cudaq.control sub-kernel")
        if amps is None:
            new = np.zeros([2] * k, dtype=complex)
            new[(0,) * k] = 1.0
        else:
            a = np.asarray(amps, dtype=complex)
            if a.size != 2 ** k:
                raise ValueError("nudaq: amplitude vector length must be a power of 2")
            if abs(np.linalg.norm(a) - 1) > 1e-6:
                raise ValueError("nudaq: cudaq.qvector(amplitudes) needs a normalised vector")
            # CUDA-Q state-vector order is little-endian (qubit 0 = LSB)
            new = a.reshape([2] * k).transpose(list(range(k))[::-1])
        self.state = np.multiply.outer(self.state, new) if self.n else new.copy()
        idx = list(range(self.n, self.n + k))
        self.n += k
        return idx

    def apply(self, U, targets, controls=(), neg=()):
        if self.record is not None:
            self.record.append((U, tuple(targets), tuple(controls), tuple(neg)))
            return
        self._apply(U, targets, controls, neg)

    def _apply(self, U, targets, controls=(), neg=()):
        targets = list(targets)
        controls = list(controls)
        if len(set(targets + controls)) != len(targets) + len(controls):
            raise RuntimeError("nudaq: a qubit is used twice in one gate")
        st = self.state
        n = self.n
        idx = [slice(None)] * n
        for c in controls:
            idx[c] = 0 if c in neg else 1
        idx = tuple(idx)
        sub = st[idx]
        rem = [q for q in range(n) if q not in controls]
        tpos = [rem.index(t) for t in targets]
        k = len(targets)
        Ut = np.asarray(U, dtype=complex).reshape([2] * (2 * k))
        new = np.tensordot(Ut, sub, axes=(list(range(k, 2 * k)), tpos))
        new = np.moveaxis(new, list(range(k)), tpos)
        st[idx] = new


_ctx = None


def _need_ctx():
    if _ctx is None:
        raise RuntimeError("nudaq: quantum operation called outside a kernel run")
    return _ctx


# --------------------------------------------------------------------------
# qubits
# --------------------------------------------------------------------------
class _Neg:
    def __init__(self, q):
        self.q = q


class qubit:
    def __init__(self, _i=None):
        if _i is None:
            _i = _need_ctx().alloc(1)[0]
        self.i = _i

    def __invert__(self):
        return _Neg(self)

    def __repr__(self):
        return f"qubit({self.i})"


class qview:
    def __init__(self, idx):
        self.idx = list(idx)

    def size(self):
        return len(self.idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        if isinstance(k, slice):
            return qview(self.idx[k])
        if not isinstance(k, (int, np.integer)):
            raise TypeError("nudaq: qubit index must be int")
        return qubit(self.idx[k])

    def __iter__(self):
        return (qubit(i) for i in self.idx)

    def front(self, k=None):
        return qubit(self.idx[0]) if k is None else qview(self.idx[:k])

    def back(self, k=None):
        return qubit(self.idx[-1]) if k is None else qview(self.idx[-k:])

    def slice(self, start, size):
        return qview(self.idx[start:start + size])


class qvector(qview):
    def __init__(self, arg):
        ctx = _need_ctx()
        if isinstance(arg, (int, np.integer)):
            super().__init__(ctx.alloc(int(arg)))
        else:
            a = list(arg)
            k = int(round(math.log2(len(a))))
            super().__init__(ctx.alloc(k, a))


def _flatten_qubits(args):
    out, neg = [], []
    for a in args:
        if isinstance(a, _Neg):
            out.append(a.q.i)
            neg.append(a.q.i)
        elif isinstance(a, qubit):
            out.append(a.i)
        elif isinstance(a, qview):
            out.extend(a.idx)
        elif isinstance(a, (list, tuple)):
            o, n = _flatten_qubits(a)
            out += o
            neg += n
        else:
            raise TypeError(f"nudaq: expected qubit(s), got {type(a).__name__}")
    return out, neg


# --------------------------------------------------------------------------
# gates
# --------------------------------------------------------------------------
_I2 = np.eye(2, dtype=complex)


def _mat_rx(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]])


def _mat_ry(t):
    c, s = math.cos(t / 2), math.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _mat_rz(t):
    return np.diag([np.exp(-0.5j * t), np.exp(0.5j * t)])


def _mat_r1(t):
    return np.diag([1, np.exp(1j * t)])


def _mat_u3(th, ph, lam):
    c, s = math.cos(th / 2), math.sin(th / 2)
    return np.array([[c, -np.exp(1j * lam) * s], [np.exp(1j * ph) * s, np.exp(1j * (ph + lam)) * c]])


_FIXED = {
    "h": np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2),
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]]),
    "z": np.diag([1, -1]).astype(complex),
    "s": np.diag([1, 1j]),
    "t": np.diag([1, np.exp(1j * math.pi / 4)]),
    "sdg": np.diag([1, -1j]),
    "tdg": np.diag([1, np.exp(-1j * math.pi / 4)]),
}
_PARAM = {"rx": (_mat_rx, 1), "ry": (_mat_ry, 1), "rz": (_mat_rz, 1), "r1": (_mat_r1, 1), "u3": (_mat_u3, 3)}
_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


class _Gate:
    def __init__(self, name, matfn, nparams, ntargets, broadcast):
        self.name, self.matfn, self.np, self.nt, self.bc = name, matfn, nparams, ntargets, broadcast

    def _params(self, args):
        ps = args[: self.np]
        for p in ps:
            if not isinstance(p, (int, float, np.floating, np.integer)) or isinstance(p, bool):
                raise TypeError(f"nudaq: {self.name} parameter must be a number, got {type(p).__name__}")
        return [float(p) for p in ps], args[self.np:]

    def __call__(self, *args):
        ctx = _need_ctx()
        ps, qs = self._params(args)
        U = self.matfn(*ps)
        qi, neg = _flatten_qubits(qs)
        if neg:
            raise TypeError("nudaq: ~q only allowed as a control")
        ctx.ops.append((self.name, ps, [], qi))
        if self.nt == 1 and self.bc:
            for q in qi:
                ctx.apply(U, [q])
        else:
            if len(qi) != self.nt:
                raise TypeError(f"nudaq: {self.name} expects {self.nt} target qubit(s), got {len(qi)}")
            ctx.apply(U, qi)

    def ctrl(self, *args):
        ctx = _need_ctx()
        ps, qs = self._params(args)
        U = self.matfn(*ps)
        if len(qs) < 2:
            raise TypeError(f"nudaq: {self.name}.ctrl needs controls and target(s)")
        if self.nt > 1:
            tq, tneg = _flatten_qubits(qs[-self.nt:])
            cq, cneg = _flatten_qubits(qs[:-self.nt])
        else:
            tq, tneg = _flatten_qubits([qs[-1]])
            cq, cneg = _flatten_qubits(qs[:-1])
        if len(tq) != self.nt or tneg:
            raise TypeError(f"nudaq: {self.name}.ctrl: last argument(s) must be {self.nt} target qubit(s)")
        ctx.ops.append((self.name, ps, cq, tq))
        ctx.apply(U, tq, cq, cneg)

    def adj(self, *args):
        ctx = _need_ctx()
        ps, qs = self._params(args)
        U = self.matfn(*ps).conj().T
        qi, _ = _flatten_qubits(qs)
        ctx.ops.append(_adjoint_op((self.name, ps, [], qi)))
        if self.nt == 1 and self.bc:
            for q in qi:
                ctx.apply(U, [q])
        else:
            ctx.apply(U, qi)


_GATES = {}
for _n, _m in _FIXED.items():
    _GATES[_n] = _Gate(_n, (lambda m: (lambda: m))(_m), 0, 1, True)
for _n, (_f, _k) in _PARAM.items():
    _GATES[_n] = _Gate(_n, _f, _k, 1, True)
_GATES["swap"] = _Gate("swap", lambda: _SWAP, 0, 2, False)


class _CGate:
    """cx, cy, cz, ch, cs, ct, crx, cry, crz, cr1: control(s) first, target last."""

    def __init__(self, base):
        self.base = base
        self.name = "c" + base.name

    def __call__(self, *args):
        self.base.ctrl(*args)


for _n in ["h", "x", "y", "z", "s", "t", "rx", "ry", "rz", "r1"]:
    _GATES["c" + _n] = _CGate(_GATES[_n])

_registered = {}


def register_operation(name, unitary):
    m = np.asarray(unitary, dtype=complex).flatten()
    d = int(round(math.sqrt(m.size)))
    k = int(round(math.log2(d)))
    M = m.reshape(d, d)
    if not np.allclose(M.conj().T @ M, np.eye(d), atol=1e-8):
        raise ValueError("nudaq: registered operation is not unitary")
    _registered[name] = _Gate(name, lambda M=M: M, 0, k, k == 1)


def _measure(name):
    def m(*qs):
        ctx = _need_ctx()
        qi, _ = _flatten_qubits(qs)
        if ctx.record is not None:
            raise RuntimeError("nudaq: measurement inside adjoint/control sub-kernel")
        ctx.ops.append((name, [], [], qi))
        for q in qi:
            ctx.measured.append((q, name))
        return False  # value-dependent feed-forward is not supported by nudaq

    return m


def reset(*qs):
    raise RuntimeError("nudaq: reset is not supported")


_MEASURES = {n: _measure(n) for n in ("mz", "mx", "my")}


def _kernel_names():
    """Names a kernel body can use without importing them (the CUDA-Q compiler knows them natively)."""
    ns = dict(_GATES)
    ns.update(_MEASURES)
    ns["reset"] = reset
    ns.update(_registered)
    return ns


# --------------------------------------------------------------------------
# kernel decorator + lint
# --------------------------------------------------------------------------
_GATE_NAMES = set(_GATES) | {"mz", "mx", "my", "reset", "exp_pauli"}
_ALLOWED_ANN = {"int", "float", "bool", "complex", "list[int]", "list[float]", "list[bool]", "list[complex]",
                "cudaq.qvector", "cudaq.qview", "cudaq.qubit", "nudaq.qvector", "nudaq.qview", "nudaq.qubit",
                "qvector", "qview", "qubit"}
_MATH_ATTRS = {"pi", "e", "sin", "cos", "tan", "asin", "acos", "atan", "arcsin", "arccos", "arctan", "sqrt",
               "exp", "log", "ceil", "floor"}
_CUDAQ_ATTRS = {"qvector", "qview", "qubit", "control", "adjoint"}
_OK_NODES = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Expr, ast.Call, ast.Name, ast.Attribute,
             ast.Constant, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.While, ast.If, ast.Compare,
             ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Subscript, ast.Slice, ast.List, ast.Return, ast.Load,
             ast.Store, ast.operator, ast.unaryop, ast.cmpop, ast.boolop, ast.Pass, ast.Break, ast.Continue,
             ast.IfExp, ast.Tuple, ast.keyword)
_BUILTIN_OK = {"range", "len", "int", "float", "bool", "abs", "min", "max", "complex", "enumerate", "list"}


def _ann_str(a):
    return ast.unparse(a).replace(" ", "")


def _lint(fn):
    src = textwrap.dedent(inspect.getsource(fn))
    tree = ast.parse(src)
    fdef = tree.body[0]
    errs = []
    params = set()
    for a in fdef.args.args:
        params.add(a.arg)
        if a.annotation is None:
            errs.append(f"argument '{a.arg}' has no type annotation")
        elif _ann_str(a.annotation) not in _ALLOWED_ANN:
            errs.append(f"argument '{a.arg}': unsupported annotation {_ann_str(a.annotation)}")
    if fdef.args.vararg or fdef.args.kwarg or fdef.args.kwonlyargs or fdef.args.defaults:
        errs.append("no *args/**kwargs/defaults allowed in kernel signature")
    local = set(params)
    allnodes = [n for st in fdef.body for n in ast.walk(st)] + list(ast.walk(fdef.args))
    if fdef.returns is not None:
        allnodes += list(ast.walk(fdef.returns))
    for node in allnodes:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            local.add(node.id)
    for node in allnodes:
        if not isinstance(node, _OK_NODES):
            errs.append(f"line {getattr(node, 'lineno', '?')}: unsupported syntax {type(node).__name__}")
            continue
        if isinstance(node, ast.FunctionDef):
            errs.append("nested function definitions are not allowed")
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            base = node.value.id
            if base in ("np", "numpy", "math") and node.attr not in _MATH_ATTRS:
                errs.append(f"line {node.lineno}: {base}.{node.attr} is not supported inside kernels")
            if base in ("cudaq", "nudaq") and node.attr not in _CUDAQ_ATTRS:
                errs.append(f"line {node.lineno}: {base}.{node.attr} is not supported inside kernels")
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            nm = node.id
            if nm in local or nm in _GATE_NAMES or nm in _registered or nm in _BUILTIN_OK:
                continue
            if nm in ("np", "numpy", "math", "cudaq", "nudaq", "True", "False"):
                continue
            g = fn.__globals__.get(nm, None)
            if isinstance(g, _Kernel):
                continue
            errs.append(f"line {node.lineno}: name '{nm}' is a captured global (pass it as an argument)")
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            errs.append(f"line {node.lineno}: string constants are not allowed in kernels")
    # gate names shadowed by module-level variables
    for nm in _GATE_NAMES | set(_registered):
        if nm in fn.__globals__ and not isinstance(fn.__globals__[nm], (_Gate, _CGate)) and nm not in local:
            used = any(isinstance(n, ast.Name) and n.id == nm for n in allnodes)
            if used:
                errs.append(f"global variable '{nm}' shadows the gate {nm}() - rename the variable")
    if errs:
        raise SyntaxError(f"nudaq kernel lint failed for '{fn.__name__}':\n  " + "\n  ".join(sorted(set(errs))))


class _Kernel:
    def __init__(self, fn):
        self.fn = fn
        self.__name__ = fn.__name__
        self._linted = False

    def _check_args(self, args):
        sig = inspect.signature(self.fn)
        if len(args) != len(sig.parameters):
            raise TypeError(f"nudaq: kernel '{self.__name__}' expects {len(sig.parameters)} args, got {len(args)}")
        for a in args:
            if isinstance(a, np.ndarray):
                raise TypeError(f"nudaq: pass Python lists (e.g. arr.tolist()) to kernel '{self.__name__}', not numpy arrays")

    def __call__(self, *args):
        if not self._linted:
            _lint(self.fn)
            self._linted = True
        if _ctx is None:
            raise RuntimeError("nudaq: call kernels through sample/get_state/observe/draw")
        return self._bound()(*args)

    def _bound(self):
        """The kernel function with gate names visible, without touching Python's builtins."""
        g = dict(self.fn.__globals__)
        g.update(_kernel_names())
        return types.FunctionType(self.fn.__code__, g, self.fn.__name__, self.fn.__defaults__,
                                  self.fn.__closure__)

    def _run(self, args):
        global _ctx
        if not self._linted:
            _lint(self.fn)
            self._linted = True
        self._check_args(args)
        prev = _ctx
        _ctx = _Ctx()
        try:
            self(*args)
            return _ctx
        finally:
            _ctx = prev


def kernel(fn=None, **kw):
    if fn is None:
        return lambda f: _Kernel(f)
    return _Kernel(fn)


def _sub(kernel_, args):
    """Run a sub-kernel without applying it: returns its gates and its entries for draw (which are
    taken out of ctx.ops, so that the caller can add them back transformed)."""
    ctx = _need_ctx()
    old = ctx.record
    start = len(ctx.ops)
    ctx.record = []
    try:
        kernel_(*args)
        ops = ctx.record
    finally:
        ctx.record = old
    drawn = ctx.ops[start:]
    del ctx.ops[start:]
    return ops, drawn


_SELF_ADJOINT = {"x", "y", "z", "h", "swap"}
_ROTATIONS = {"rx", "ry", "rz", "r1"}


def _adjoint_op(entry):
    """The draw entry of the inverse of a gate: rotations get the negated angle, u3(θ, φ, λ) becomes
    u3(-θ, -λ, -φ), other gates get a dagger (or lose it)."""
    name, ps, cs, ts = entry
    if name in _SELF_ADJOINT:
        return entry
    if name in _ROTATIONS:
        return name, [-p for p in ps], cs, ts
    if name == "u3":
        return name, [-ps[0], -ps[2], -ps[1]], cs, ts
    return (name[:-1] if name.endswith("†") else name + "†"), ps, cs, ts


def adjoint(kernel_, *args):
    ctx = _need_ctx()
    ops, drawn = _sub(kernel_, args)
    for U, t, c, neg in reversed(ops):
        ctx.apply(np.asarray(U).conj().T, t, c, neg)
    ctx.ops.extend(_adjoint_op(e) for e in reversed(drawn))


def control(kernel_, ctrl, *args):
    ctx = _need_ctx()
    cq, cneg = _flatten_qubits([ctrl])
    ops, drawn = _sub(kernel_, args)
    for U, t, c, neg in ops:
        ctx.apply(U, t, tuple(c) + tuple(cq), tuple(neg) + tuple(cneg))
    ctx.ops.extend((name, ps, list(cs) + list(cq), ts) for name, ps, cs, ts in drawn)


# --------------------------------------------------------------------------
# results
# --------------------------------------------------------------------------
class State:
    def __init__(self, tensor, n):
        self._t = tensor
        self.n = n

    def __array__(self, dtype=None, copy=None):
        v = self._t.transpose(list(range(self.n))[::-1]).reshape(-1)  # little-endian
        return v.astype(dtype) if dtype else v.copy()

    def num_qubits(self):
        return self.n

    def amplitude(self, bits):
        if isinstance(bits, str):
            bits = [int(b) for b in bits]
        if len(bits) != self.n:
            raise ValueError("nudaq: amplitude label length != number of qubits")
        return complex(self._t[tuple(bits)])

    def amplitudes(self, labels):
        return [self.amplitude(b) for b in labels]

    def overlap(self, other):
        return complex(np.vdot(self._t.reshape(-1), other._t.reshape(-1)))

    def __str__(self):
        return "\n".join(f"{c.real:+.6f}{c.imag:+.6f}j" for c in np.array(self))


def get_state(kernel_, *args):
    ctx = kernel_._run(args)
    if ctx.measured:
        raise RuntimeError("nudaq: do not measure inside kernels passed to get_state")
    return State(ctx.state.copy(), ctx.n)


class SampleResult(dict):
    def most_probable(self):
        return max(self, key=self.get)

    def probability(self, b):
        return self.get(b, 0) / sum(self.values())

    def count(self, b):
        return self.get(b, 0)

    def dump(self):
        print(dict(self))

    def get_total_shots(self):
        return sum(self.values())


def sample(kernel_, *args, shots_count=1000):
    ctx = kernel_._run(args)
    n = ctx.n
    probs = np.abs(ctx.state) ** 2
    if ctx.measured:
        qs = []
        for q, basis in ctx.measured:
            if basis != "mz":
                raise RuntimeError("nudaq: only mz supported for sampling")
            if q not in qs:
                qs.append(q)
    else:
        qs = list(range(n))
    keep = [q for q in range(n) if q not in qs]
    marg = probs.sum(axis=tuple(keep)) if keep else probs
    order = sorted(qs)
    marg = np.transpose(marg, [order.index(q) for q in qs])
    flat = marg.reshape(-1)
    flat = flat / flat.sum()
    draws = _rng.choice(flat.size, size=shots_count, p=flat)
    k = len(qs)
    res = SampleResult()
    for idx, c in Counter(draws.tolist()).items():
        res[format(idx, f"0{k}b")] = c
    return SampleResult(sorted(res.items()))


# spin operators -------------------------------------------------------------
# A SpinOperator is a sum of Pauli products: {term key: coefficient}, where a term key is a sorted
# tuple of (qubit, "I"|"X"|"Y"|"Z"). Identities that were written explicitly (spin.i(q), or X*X)
# stay in the key, as in CUDA-Q; canonicalize() removes them. A single product is a SpinOperator
# with one term (CUDA-Q has a separate SpinOperatorTerm class with the same methods).
_P = {"I": _I2, "X": _FIXED["x"], "Y": _FIXED["y"], "Z": _FIXED["z"]}
_PAULI_PRODUCT = {  # (a, b) -> (phase, a*b)
    (a, b): next((ph, n) for n, M in _P.items() for ph in (1, -1, 1j, -1j) if np.allclose(_P[a] @ _P[b], ph * M))
    for a in _P for b in _P
}


class SpinOperator:
    def __init__(self, terms=None):
        self.terms = dict(terms or {})  # key: tuple(sorted((q, P))) -> coeff

    # -- construction ---------------------------------------------------------
    @staticmethod
    def empty():
        """The operator 0 (no terms)."""
        return SpinOperator()

    @staticmethod
    def identity(*targets):
        """The identity: on no qubit (scalar 1), or on the given qubit(s)."""
        if len(targets) == 1 and not isinstance(targets[0], int):
            targets = tuple(targets[0])
        return SpinOperator({tuple(sorted((int(q), "I") for q in set(targets))): 1.0})

    @staticmethod
    def from_word(word):
        """Pauli product from a word such as "XZIY"; letter k acts on qubit k."""
        word = str(word).upper()
        if not word or set(word) - set("IXYZ"):
            raise ValueError(f"nudaq: invalid Pauli word {word!r}")
        return SpinOperator({tuple((q, p) for q, p in enumerate(word)): 1.0})

    # -- algebra --------------------------------------------------------------
    @staticmethod
    def _mul_term(a, b):
        d = dict(a)
        ph = 1
        for q, p in b:
            if q in d:
                f, d[q] = _PAULI_PRODUCT[d[q], p]
                ph *= f
            else:
                d[q] = p
        return tuple(sorted(d.items())), ph

    def __add__(self, o):
        o = _as_op(o)
        t = dict(self.terms)
        for k, v in o.terms.items():
            t[k] = t.get(k, 0) + v
        return SpinOperator(t)

    __radd__ = __add__

    def __neg__(self):
        return SpinOperator({k: -v for k, v in self.terms.items()})

    def __sub__(self, o):
        return self + (-_as_op(o))

    def __rsub__(self, o):
        return _as_op(o) + (-self)

    def __mul__(self, o):
        o = _as_op(o)
        t = {}
        for k1, v1 in self.terms.items():
            for k2, v2 in o.terms.items():
                k, ph = self._mul_term(k1, k2)
                t[k] = t.get(k, 0) + v1 * v2 * ph
        return SpinOperator(t)

    def __rmul__(self, o):
        return _as_op(o) * self

    def __truediv__(self, c):
        return self * (1 / c)

    def __eq__(self, o):
        if not isinstance(o, SpinOperator):
            return NotImplemented
        a, b = self.canonicalize().trim(), o.canonicalize().trim()
        return a.terms.keys() == b.terms.keys() and all(np.isclose(a.terms[k], b.terms[k]) for k in a.terms)

    __hash__ = None

    def __iter__(self):
        """The terms (Pauli products with their coefficients), each as a one-term operator."""
        return iter([SpinOperator({k: v}) for k, v in self.terms.items()])

    def __len__(self):
        return len(self.terms)

    def copy(self):
        return SpinOperator(self.terms)

    def canonicalize(self, degrees=None):
        """Drop identity factors (no argument), or pad every term with identities to `degrees`."""
        if degrees is None:
            t = {}
            for k, v in self.terms.items():
                k2 = tuple((q, p) for q, p in k if p != "I")
                t[k2] = t.get(k2, 0) + v
            return SpinOperator(t)
        degrees = set(degrees) or set(self.degrees)
        t = {}
        for k, v in self.terms.items():
            d = dict(k)
            if set(d) - degrees:
                raise RuntimeError("nudaq: canonicalize: a term acts on a qubit outside the given degrees")
            k2 = tuple(sorted({**{q: "I" for q in degrees}, **d}.items()))
            t[k2] = t.get(k2, 0) + v
        return SpinOperator(t)

    def trim(self, tol=0.0):
        """Remove terms whose |coefficient| is not above `tol` (exact zeros with the default)."""
        return SpinOperator({k: v for k, v in self.terms.items() if abs(v) > tol})

    def distribute_terms(self, chunks):
        """Split the terms into `chunks` sums (as evenly as possible)."""
        items = list(self.terms.items())
        n = max(1, int(chunks))
        size = -(-len(items) // n) if items else 0
        return [SpinOperator(dict(items[i * size:(i + 1) * size])) for i in range(n)]

    # -- properties -----------------------------------------------------------
    @property
    def degrees(self):
        """Sorted qubit indices the operator acts on."""
        return sorted({q for k in self.terms for q, _ in k})

    @property
    def min_degree(self):
        d = self.degrees
        if not d:
            raise RuntimeError("nudaq: operator acts on no qubit")
        return d[0]

    @property
    def max_degree(self):
        d = self.degrees
        if not d:
            raise RuntimeError("nudaq: operator acts on no qubit")
        return d[-1]

    @property
    def qubit_count(self):
        return len(self.degrees)

    @property
    def term_count(self):
        return len(self.terms)

    @property
    def parameters(self):
        return {}

    # -- single-term accessors (CUDA-Q: SpinOperatorTerm) ----------------------
    def _single(self, what):
        if len(self.terms) != 1:
            raise ValueError(f"nudaq: {what} needs a single Pauli product, this operator has {len(self.terms)} terms")
        return next(iter(self.terms.items()))

    @property
    def coefficient(self):
        return self._single("coefficient")[1]

    def evaluate_coefficient(self, parameters=None):
        return complex(self._single("evaluate_coefficient")[1])

    @property
    def ops_count(self):
        return len(self._single("ops_count")[0])

    @property
    def term_id(self):
        return "".join(f"{p}{q}" for q, p in self._single("term_id")[0])

    def is_identity(self):
        return all(p == "I" for q, p in self._single("is_identity")[0])

    def get_pauli_word(self, pad_identities=0):
        """Pauli letters for qubits 0, 1, ..., max degree (I where nothing acts), padded with I to
        `pad_identities` letters. Qubit 0 is the left-most letter."""
        d = dict(self._single("get_pauli_word")[0])
        n = max([q + 1 for q in d] + [int(pad_identities)])
        return "".join(d.get(q, "I") for q in range(n))

    # -- matrices -------------------------------------------------------------
    def _matrix(self, n):
        """MSB-first matrix on qubits 0..n-1 (qubit 0 most significant), matching the tensor layout."""
        M = np.zeros((2 ** n, 2 ** n), dtype=complex)
        for key, c in self.terms.items():
            d = dict(key)
            m = np.array([[1]], dtype=complex)
            for q in range(n):
                m = np.kron(m, _P[d.get(q, "I")])
            M += c * m
        return M

    def to_matrix(self, dimensions=None, parameters=None, invert_order=False, **kwargs):
        """Dense matrix over `degrees`, in CUDA-Q's order: the first degree is the least significant
        bit of the row/column index (as in get_state). invert_order=True makes it the most significant."""
        if dimensions and any(v != 2 for v in dict(dimensions).values()):
            raise ValueError("nudaq: spin operators have dimension 2")
        degs = self.degrees
        M = np.zeros((2 ** len(degs), 2 ** len(degs)), dtype=complex)
        for key, c in self.terms.items():
            d = dict(key)
            m = np.array([[1]], dtype=complex)
            for q in (degs if invert_order else degs[::-1]):
                m = np.kron(m, _P[d.get(q, "I")])
            M += c * m
        return M

    def to_sparse_matrix(self, dimensions=None, parameters=None, invert_order=False, **kwargs):
        """(values, rows, columns) of the nonzero entries of to_matrix(), e.g. for scipy.sparse.csr_array."""
        M = self.to_matrix(dimensions, parameters, invert_order)
        r, c = np.nonzero(M)
        return [complex(v) for v in M[r, c]], [int(x) for x in r], [int(x) for x in c]

    # -- text -----------------------------------------------------------------
    def __str__(self):
        if not self.terms:
            return "0"
        parts = []
        for k, v in self.terms.items():
            v = complex(v)
            coef = f"({v.real:g}{v.imag:+g}i)"
            parts.append(coef + ("".join(f" {p}{q}" for q, p in k) or ""))
        return " + ".join(parts)

    __repr__ = __str__

    def to_string(self):
        return str(self)

    def dump(self):
        print(self)


def _as_op(o):
    if isinstance(o, SpinOperator):
        return o
    return SpinOperator({(): complex(o)})


class _SpinNS:
    """Mirror of the `cudaq.spin` module."""
    SpinOperator = SpinOperator

    @staticmethod
    def x(target):
        return SpinOperator({((int(target), "X"),): 1.0})

    @staticmethod
    def y(target):
        return SpinOperator({((int(target), "Y"),): 1.0})

    @staticmethod
    def z(target):
        return SpinOperator({((int(target), "Z"),): 1.0})

    @staticmethod
    def i(target=None):
        """Identity on `target` (it counts as a degree), or the scalar identity without a target."""
        return SpinOperator.identity() if target is None else SpinOperator.identity(target)

    @staticmethod
    def plus(target):
        """sigma^+ = (X + iY)/2 = |0><1| on `target`."""
        return 0.5 * _SpinNS.x(target) + 0.5j * _SpinNS.y(target)

    @staticmethod
    def minus(target):
        """sigma^- = (X - iY)/2 = |1><0| on `target`."""
        return 0.5 * _SpinNS.x(target) - 0.5j * _SpinNS.y(target)

    empty = staticmethod(SpinOperator.empty)
    identity = staticmethod(SpinOperator.identity)
    from_word = staticmethod(SpinOperator.from_word)


spin = _SpinNS()


class ObserveResult:
    def __init__(self, e, op=None, psi=None, n=0, shots=-1):
        self._e = e
        self._op, self._psi, self._n, self._shots = op, psi, n, shots

    def expectation(self, sub_term=None):
        """Expectation of the whole operator, or of one of its terms (without its coefficient)."""
        if sub_term is None:
            return self._e
        sub_term = _as_op(sub_term)
        key, _ = sub_term._single("expectation(sub_term)")
        if not any(SpinOperator({k: 1}).canonicalize().terms.keys() ==
                   SpinOperator({key: 1}).canonicalize().terms.keys() for k in self._op.terms):
            raise ValueError("nudaq: expectation(sub_term): the term is not part of the observed operator")
        return _expect(SpinOperator({key: 1.0}), self._psi, self._n, self._shots)

    def get_spin(self):
        return self._op

    def counts(self, sub_term=None):
        raise NotImplementedError("nudaq: ObserveResult.counts is not supported")


def _expect(op, psi, n, shots):
    e = np.vdot(psi, op._matrix(n) @ psi)
    if abs(e.imag) > 1e-9:
        raise ValueError("nudaq: non-Hermitian observable")
    e = float(e.real)
    if shots and shots > 0:
        e = e + _rng.normal(0, 1 / math.sqrt(shots))  # crude shot noise
    return e


def observe(kernel_, op, *args, shots_count=-1):
    """<psi|H|psi> for the state the kernel prepares. A list of operators gives a list of results."""
    if isinstance(op, (list, tuple)):
        return [observe(kernel_, o, *args, shots_count=shots_count) for o in op]
    op = _as_op(op)
    ctx = kernel_._run(args)
    if ctx.measured:
        raise RuntimeError("nudaq: do not measure inside kernels passed to observe")
    n = ctx.n
    if op.degrees and op.max_degree >= n:
        raise ValueError("nudaq: spin operator acts on more qubits than the kernel allocates")
    psi = ctx.state.reshape(-1)
    return ObserveResult(_expect(op, psi, n, shots_count), op, psi, n, shots_count)


def get_unitary(kernel_, *args):
    raise NotImplementedError("nudaq: get_unitary is not supported")


def draw(kernel_, *args):
    ctx = kernel_._run(args)
    lines = []
    for name, ps, cs, ts in ctx.ops:
        p = "(" + ", ".join(f"{v:.3f}" for v in ps) + ")" if ps else ""
        c = f" ctrl={cs}" if cs else ""
        lines.append(f"{name}{p} q{ts}{c}")
    return f"[nudaq circuit, {ctx.n} qubits]\n" + "\n".join(lines)

