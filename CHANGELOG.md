# Changelog

## 0.1.0 (unreleased)

First release, split out of a course repository where it checked CUDA-Q notebooks on machines
without CUDA-Q.

- Eager numpy state-vector simulator following the CUDA-Q 0.17 Python API subset listed in the README.
- Kernel lint that rejects code the CUDA-Q kernel compiler would reject.
- `nudaq.install()`, `nudaq.alias_path()` and `python -m nudaq path` to run unchanged `import cudaq` code.
- Gate names are provided inside kernel bodies only; importing nudaq does not modify `builtins`.
