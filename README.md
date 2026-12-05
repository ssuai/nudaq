# nudaq

A small **numpy** state-vector simulator that copies a subset of the
[CUDA-Q](https://nvidia.github.io/cuda-quantum/) Python API. Use it to run and test CUDA-Q style code
where CUDA-Q cannot be installed: Intel Macs, Windows without WSL, lightweight CI runners, or a
course's test suite.

> nudaq is **not** CUDA-Q, and is not affiliated with or endorsed by NVIDIA. It reproduces only the API
> surface listed below, simulates at most a few dozen qubits (state vector in memory), and gives no
> performance or exact-behaviour guarantees. Before you rely on results, run your code once on the real
> CUDA-Q.

## Install

```bash
pip install nudaq
```

The only dependency is numpy. Python ≥ 3.10.

## Three ways to use it

**1. Write against nudaq directly**

```python
import nudaq as cudaq

@cudaq.kernel
def bell():
    q = cudaq.qvector(2)
    h(q[0])
    x.ctrl(q[0], q[1])
    mz(q)

print(cudaq.sample(bell, shots_count=1000))   # {'00': ~500, '11': ~500}
```

**2. Make `import cudaq` return nudaq in the current process** (a test `conftest.py`, the first cell of
a notebook):

```python
import nudaq
nudaq.install()          # refuses if a real cudaq is already imported
import cudaq           # -> nudaq
```

**3. Run unchanged code that does `import cudaq`** (scripts, Jupyter kernels, test subprocesses):

```bash
PYTHONPATH="$(python -m nudaq path)" python my_cudaq_script.py
PYTHONPATH="$(python -m nudaq path)" jupyter nbconvert --execute --to notebook my.ipynb
```

`python -m nudaq path` (or the `nudaq path` command) prints a directory that holds a tiny `cudaq` package
forwarding to nudaq. `nudaq.alias_path()` returns the same directory from Python.

## Supported API (CUDA-Q 0.17 semantics)

**Kernels** (`@cudaq.kernel`):
- Allocation: `cudaq.qvector(n)`, `cudaq.qvector(amplitudes)` (normalised list, little-endian
  order), `cudaq.qubit()`.
- Indexing: `q[i]`, slices `q[a:b]`, `q.size()`, `q.front()`, `q.back()`, `q.front(k)`, `q.back(k)`,
  `for qb in q`.
- Gates: `h x y z s t sdg tdg rx ry rz r1 u3 swap`, and the controlled forms `cx cy cz ch crx cry crz cr1`.
  One-qubit gates broadcast over a register (`h(q)`).
- `.ctrl(...)` with one or several controls, a register as control, and negated controls `~q[0]`.
  `.adj(...)` for adjoints.
- Sub-kernels with `cudaq.qview` arguments; `cudaq.control(kernel, ctrl, ...)` and
  `cudaq.adjoint(kernel, ...)`.
- Custom gates with `cudaq.register_operation(name, unitary)`.
- Measurement with `mz`, as the final operations of a kernel.

**Host functions:**
- `sample(kernel, *args, shots_count=...)` returns a dict-like result with `most_probable`,
  `probability`, `count` and `get_total_shots`.
- `get_state(...)` returns a state usable as `np.array(state)`, with `amplitude`, `amplitudes` and
  `overlap`.
- `observe(kernel, H, *args)`, also with a list of operators. The result has `expectation()`,
  `expectation(term)` for one term of `H` (without its coefficient), and `get_spin()`.
- Spin operators (`cudaq.spin`):
  - `x y z i plus minus empty identity from_word`, with `+ - *`, scalar coefficients and `/`.
  - `term_count`, `qubit_count`, `degrees`, `min_degree`, `max_degree`, iteration over terms,
    `==`, `copy`, `canonicalize`, `trim`, `distribute_terms`, `dump`.
  - On a single term: `evaluate_coefficient`, `get_pauli_word(pad_identities)`, `ops_count`,
    `term_id`, `is_identity`.
  - `to_matrix(invert_order=False)` and `to_sparse_matrix()`, in CUDA-Q's order: the first of
    `degrees` is the least significant bit of the index, as in `get_state`.
  - A product is a one-term `SpinOperator`; CUDA-Q has a separate `SpinOperatorTerm` class with the
    same methods. Coefficients are numbers (no parameterised coefficients).
- Also `draw` (plain text list of gates), `set_random_seed`, `get_target`, and `set_target` (accepted,
  ignored).

**Conventions copied from CUDA-Q:**
- `sample` bitstrings and `state.amplitude("01")` labels put qubit 0 on the **left**.
- `np.array(state)` is **little-endian**: qubit 0 is the least significant bit of the index.
  `cudaq.qvector(amplitudes)` takes the same order.
- `register_operation` matrices are in **MSB order**: the first target is the most significant.
- Gate matrices:
  - `ry(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩`
  - `rx(θ) = e^{-iθX/2}`
  - `rz(θ) = diag(e^{-iθ/2}, e^{iθ/2})`
  - `r1(λ) = diag(1, e^{iλ})`

**Kernel lint.** Kernels run eagerly as Python, so nudaq first checks each kernel body and rejects what
the CUDA-Q kernel compiler rejects:
- captured globals (pass values as arguments);
- missing or unsupported argument annotations;
- default arguments;
- list comprehensions, strings, nested functions, try/with;
- numpy calls other than scalar math (`sin cos tan arcsin arccos arctan sqrt exp log`, `pi`);
- module-level variables that shadow gate names;
- numpy arrays passed as kernel arguments (pass `arr.tolist()`).

Passing the lint makes it likely, not certain, that CUDA-Q compiles the kernel.

Allowed argument types: `int float bool complex list[int] list[float] list[bool] list[complex]
cudaq.qview cudaq.qvector cudaq.qubit`.

**Not supported:** `get_unitary`, `exp_pauli`, `reset`, mid-circuit measurement with classical
feed-forward, `ObserveResult.counts`, noise models, `cudaq.run`, `cudaq.vqe`/optimizers, the builder API (`make_kernel`), GPU
targets, multi-QPU execution. `cudaq.draw` prints a gate list, not CUDA-Q's ASCII circuit.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
python -m pytest
```

The tests check nudaq against an independent Kronecker-product reference simulator, the CUDA-Q ordering
conventions, the lint rules, and the three ways of importing it.

## Release

1. Update `__version__` in `src/nudaq/__init__.py` and `CHANGELOG.md`.
2. `python -m build && python -m twine check dist/*`.
3. Publish: `python -m twine upload dist/*`, or publish a GitHub release. `.github/workflows/publish.yml`
   then uploads it through PyPI trusted publishing.

## License

MIT. "CUDA-Q" and "NVIDIA" are trademarks of NVIDIA Corporation; they are used here only to describe
API compatibility.
