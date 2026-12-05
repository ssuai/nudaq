"""nudaq: a small numpy simulator that copies a subset of the CUDA-Q Python API.

Use it to run and test CUDA-Q style code where CUDA-Q cannot be installed
(for example Intel Macs or plain CI runners). nudaq is not CUDA-Q and is not
affiliated with NVIDIA.

Three ways to use it:

    import nudaq as cudaq            # in your own code

    import nudaq; nudaq.install()    # make a later `import cudaq` return nudaq (this process only)

    PYTHONPATH="$(python -m nudaq path)" python script.py   # unchanged code that does `import cudaq`
"""
import os
import sys

from ._core import (  # noqa: F401
    ObserveResult,
    SampleResult,
    SpinOperator,
    State,
    adjoint,
    control,
    draw,
    get_state,
    get_target,
    get_unitary,
    kernel,
    observe,
    qubit,
    qview,
    qvector,
    register_operation,
    reset,
    sample,
    set_random_seed,
    set_target,
    spin,
)

__version__ = "0.1.0"

#: The CUDA-Q release whose Python API nudaq follows.
CUDAQ_API_VERSION = "0.17"

__all__ = [
    "CUDAQ_API_VERSION", "ObserveResult", "SampleResult", "SpinOperator", "State", "adjoint", "alias_path",
    "control", "draw", "get_state", "get_target", "get_unitary", "install", "kernel", "observe", "qubit",
    "qview", "qvector", "register_operation", "reset", "sample", "set_random_seed", "set_target", "spin",
]


def install():
    """Register nudaq as the module ``cudaq`` in this interpreter.

    After ``nudaq.install()``, ``import cudaq`` returns nudaq. Raises RuntimeError if a different
    ``cudaq`` module (for example the real CUDA-Q) is already imported.
    """
    mod = sys.modules[__name__]
    old = sys.modules.get("cudaq")
    if old is not None and old is not mod:
        raise RuntimeError("nudaq.install(): another 'cudaq' module is already imported")
    sys.modules["cudaq"] = mod
    return mod


def alias_path():
    """Directory holding a ``cudaq`` package that forwards to nudaq.

    Put it first on PYTHONPATH (or sys.path) to run unchanged code that does ``import cudaq``,
    for example a Jupyter kernel or a test suite run in a subprocess.
    """
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "_alias")
