# Changelog

## 0.2.0 (unreleased)

- Spin operators follow more of `cudaq.spin`: `plus`, `minus`, `empty`, `identity`, `from_word`;
  `term_count`, `qubit_count`, `degrees`, `min_degree`, `max_degree`, iteration, `==`, `copy`,
  `canonicalize`, `trim`, `distribute_terms`, `to_matrix`, `to_sparse_matrix`, `dump`; and on single
  terms `evaluate_coefficient`, `get_pauli_word`, `ops_count`, `term_id`, `is_identity`.
- `spin.i(q)` and products such as `X*X` keep their qubit as an identity factor, as in CUDA-Q.
- `observe` accepts a list of operators; `ObserveResult.expectation(term)` and `get_spin()`.

## 0.1.0

First release, split out of a course repository where it checked CUDA-Q notebooks on machines
without CUDA-Q.

- Eager numpy state-vector simulator following the CUDA-Q 0.17 Python API subset listed in the README.
- Kernel lint that rejects code the CUDA-Q kernel compiler would reject.
- `nudaq.install()`, `nudaq.alias_path()` and `python -m nudaq path` to run unchanged `import cudaq` code.
- Gate names are provided inside kernel bodies only; importing nudaq does not modify `builtins`.
