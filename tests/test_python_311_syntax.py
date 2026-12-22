"""pyproject declares requires-python >= 3.10, but the development interpreter is newer. PEP 701 (3.12) allows nested same-quote f-strings and backslashes inside f-string expressions: both are SyntaxErrors on 3.10/3.11.
Two such lines were introduced by earlier edits and went unnoticed. When a 3.10 or 3.11 interpreter is on the PATH, parse every source file with it; otherwise the test is skipped (it never claims a pass it did not run)."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD = next((p for p in (shutil.which("python3.10"), shutil.which("python3.11")) if p), None)

SCRIPT = (
    "import ast, glob, sys\n"
    "bad = []\n"
    "for pat in ('src/**/*.py', 'scripts/*.py', 'tests/*.py'):\n"
    "    for f in glob.glob(pat, recursive=True):\n"
    "        try:\n"
    "            ast.parse(open(f, encoding='utf-8').read(), f)\n"
    "        except SyntaxError as e:\n"
    "            bad.append(f'{f}:{e.lineno}: {e.msg}')\n"
    "print('\\n'.join(bad))\n"
    "sys.exit(1 if bad else 0)\n"
)


@pytest.mark.skipif(OLD is None, reason="no python3.10/3.11 on PATH: the syntax floor was not checked")
def test_every_source_file_parses_on_the_oldest_supported_interpreter():
    out = subprocess.run([OLD, "-S", "-c", SCRIPT], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, "syntax newer than requires-python (>=3.10):\n" + out.stdout
