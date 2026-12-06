"""Packaging-level behaviour: import routes to `cudaq`, no side effects, CLI, nudaq-style kernels."""
import builtins
import os
import subprocess
import sys

import numpy as np
import pytest

import nudaq


def test_version_and_api_version():
    assert isinstance(nudaq.__version__, str) and nudaq.__version__[0].isdigit()
    assert nudaq.CUDAQ_API_VERSION == "0.17"


def test_import_has_no_builtins_side_effects():
    for name in ("h", "x", "ry", "mz", "cx", "swap", "reset"):
        assert not hasattr(builtins, name), name


def test_kernel_written_against_nudaq_namespace():
    @nudaq.kernel
    def bell():
        q = nudaq.qvector(2)
        h(q[0])  # noqa: F821  (gate names are provided inside kernels)
        x.ctrl(q[0], q[1])  # noqa: F821

    v = np.array(nudaq.get_state(bell))
    assert np.allclose(v, [2 ** -0.5, 0, 0, 2 ** -0.5])


def test_install_makes_import_cudaq_return_nudaq():
    code = "import nudaq; nudaq.install(); import cudaq; assert cudaq is nudaq; print('ok')"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


def test_install_refuses_when_another_cudaq_is_loaded():
    code = ("import sys, types; sys.modules['cudaq'] = types.ModuleType('cudaq')\n"
            "import nudaq\n"
            "try:\n    nudaq.install()\nexcept RuntimeError:\n    print('refused')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "refused", out.stderr


def test_alias_path_runs_unchanged_cudaq_code(tmp_path):
    script = tmp_path / "bell.py"
    script.write_text(
        "import cudaq\n"
        "@cudaq.kernel\n"
        "def bell():\n"
        "    q = cudaq.qvector(2)\n"
        "    h(q[0])\n"
        "    x.ctrl(q[0], q[1])\n"
        "    mz(q)\n"
        "cudaq.set_random_seed(1)\n"
        "r = cudaq.sample(bell, shots_count=1000)\n"
        "assert set(r) <= {'00', '11'}, r\n"
        "import nudaq; assert cudaq is nudaq\n"
        "print('ok')\n")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([nudaq.alias_path()] + sys.path))
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


def test_cli_path_and_version():
    out = subprocess.run([sys.executable, "-m", "nudaq", "path"], capture_output=True, text=True)
    assert out.returncode == 0 and os.path.isdir(out.stdout.strip())
    assert os.path.isfile(os.path.join(out.stdout.strip(), "cudaq", "__init__.py"))
    out = subprocess.run([sys.executable, "-m", "nudaq", "version"], capture_output=True, text=True)
    assert out.returncode == 0 and nudaq.__version__ in out.stdout


def test_cli_unknown_command_fails():
    out = subprocess.run([sys.executable, "-m", "nudaq", "nope"], capture_output=True, text=True)
    assert out.returncode == 2


@nudaq.kernel
def _uses_reset():
    q = nudaq.qvector(1)
    reset(q[0])  # noqa: F821


@nudaq.kernel
def _one_qubit():
    q = nudaq.qvector(1)


def test_unsupported_api_raises_clearly():
    with pytest.raises(NotImplementedError, match="get_unitary"):
        nudaq.get_unitary(_one_qubit)
    with pytest.raises(RuntimeError, match="reset"):
        nudaq.get_state(_uses_reset)


@nudaq.kernel
def _draw_enc(q: nudaq.qview, a: float):
    ry(a, q[0])
    s(q[0])


@nudaq.kernel
def _draw_main(a: float):
    q = nudaq.qvector(2)
    _draw_enc(q, a)
    nudaq.adjoint(_draw_enc, q, a)
    nudaq.control(_draw_enc, q[1], q, a)


def test_draw_shows_adjoint_and_control_sub_kernels():
    lines = nudaq.draw(_draw_main, 0.25).splitlines()[1:]
    assert lines == ["ry(0.250) q[0]", "s q[0]",              # enc
                     "s† q[0]", "ry(-0.250) q[0]",            # adjoint: reversed and inverted
                     "ry(0.250) q[0] ctrl=[1]", "s q[0] ctrl=[1]"]  # control: extra control
