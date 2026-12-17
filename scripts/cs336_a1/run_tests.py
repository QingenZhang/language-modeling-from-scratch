"""Run the CS336 Assignment 1 test suite against this repository's modules.

The suite lives in the ``third_party/cs336-assignment1-basics`` submodule (MIT
licensed, Stanford). It is never edited: each run copies its ``tests/`` folder into a
temporary directory, swaps in ``scripts/cs336_a1/adapters.py`` and runs pytest there.
Tests whose adapter is not connected yet are skipped.

Usage, from the repository root::

    git submodule update --init third_party/cs336-assignment1-basics
    uv run --locked --with einops --with jaxtyping --with psutil --with tiktoken \
        python scripts/cs336_a1/run_tests.py [pytest args, e.g. -k rmsnorm]
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A1_TESTS = ROOT / "third_party" / "cs336-assignment1-basics" / "tests"


def main(pytest_args: list[str]) -> int:
    if not (A1_TESTS / "adapters.py").is_file():
        print(
            "The A1 submodule is not checked out. Run:\n"
            "  git submodule update --init third_party/cs336-assignment1-basics",
            file=sys.stderr,
        )
        return 2
    with tempfile.TemporaryDirectory(prefix="cs336-a1-") as tmp:
        tests = Path(tmp) / "tests"
        shutil.copytree(A1_TESTS, tests)
        (tests / "adapters.py").rename(tests / "_a1_adapters.py")
        shutil.copy(HERE / "adapters.py", tests / "adapters.py")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), env.get("PYTHONPATH")]))
        # A1's snapshot fixtures use paths relative to the folder that holds tests/.
        cmd = [sys.executable, "-m", "pytest", "tests", "-p", "skip_not_implemented", "-rs"]
        return subprocess.call(cmd + pytest_args, cwd=tmp, env=env)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
