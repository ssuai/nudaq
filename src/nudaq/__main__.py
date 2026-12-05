"""Command line: ``python -m nudaq path`` prints the directory to put on PYTHONPATH so that
``import cudaq`` loads nudaq; ``python -m nudaq version`` prints the versions."""
import sys

import nudaq


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "help"
    if cmd == "path":
        print(nudaq.alias_path())
    elif cmd == "version":
        print(f"nudaq {nudaq.__version__} (CUDA-Q API {nudaq.CUDAQ_API_VERSION})")
    else:
        print(__doc__.strip())
        return 0 if cmd in ("help", "-h", "--help") else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
