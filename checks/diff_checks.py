"""Mechanical checks of a branch's diff against a base commit.

1. Comments: every line the diff adds, in any file type except Markdown, that
   carries a ``#`` comment other than an SPDX header or a tool directive
   (``# noqa``, ``# type:``, ``# pragma``, ``# fmt:``, ``# ruff:``, ``# mypy:``, a shebang).
   Python files are tokenized, so ``#`` inside strings does not count.
2. Docstrings: every class and function (including nested and private ones)
   whose ``def``/``class`` line the diff adds or whose body the diff touches,
   in production code (``vllm_omni/``) and, reported separately, in tests.

Usage: python diff_checks.py <repo> <base> [<head>]   (head defaults to HEAD)
Exit status 1 when a comment or a production docstring is missing.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import sys
import tokenize

repo, base = sys.argv[1], sys.argv[2]
head = sys.argv[3] if len(sys.argv) > 3 else "HEAD"
EXEMPT = re.compile(r"#\s*(SPDX-|noqa|type:|pragma|fmt:|ruff:|mypy:|!)")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout


def added_lines() -> dict[str, set[int]]:
    """New-side line numbers of every added line, per file."""
    result: dict[str, set[int]] = {}
    path = None
    for line in git("diff", "-U0", "--no-color", f"{base}...{head}").splitlines():
        if line.startswith("+++ "):
            path = None if line == "+++ /dev/null" else line[6:]
        elif line.startswith("@@") and path is not None:
            start, _, count = re.search(r"\+(\d+)(,(\d+))?", line).groups()
            numbers = range(int(start), int(start) + (1 if count is None else int(count)))
            result.setdefault(path, set()).update(numbers)
    return result


added = added_lines()
comment_hits, missing_production, missing_tests = [], [], []
for path, numbers in sorted(added.items()):
    if path.endswith(".md") or not numbers:
        continue
    source = git("show", f"{head}:{path}")
    lines = source.splitlines()
    if path.endswith(".py"):
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT and token.start[0] in numbers and not EXEMPT.match(token.string):
                comment_hits.append(f"{path}:{token.start[0]}: {token.string}")
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            touched = any(node.lineno <= number <= node.end_lineno for number in numbers)
            own = {n for child in ast.walk(node) if child is not node and isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in range(child.lineno, child.end_lineno + 1)}
            touched_directly = any(node.lineno <= number <= node.end_lineno and number not in own for number in numbers)
            if touched and touched_directly and ast.get_docstring(node) is None:
                target = missing_tests if path.startswith("tests/") else missing_production
                target.append(f"{path}:{node.lineno}: {type(node).__name__} {node.name}")
    else:
        for number in sorted(numbers):
            text = lines[number - 1] if number <= len(lines) else ""
            if "#" in text and not EXEMPT.search(text):
                comment_hits.append(f"{path}:{number}: {text.strip()}")

print(f"base {git('rev-parse', base).strip()}  head {git('rev-parse', head).strip()}")
print(f"files with added lines: {len(added)} ({sum(len(v) for v in added.values())} added lines)")
print(f"added comment lines (non-Markdown, excluding SPDX headers and tool directives): {len(comment_hits)}")
for hit in comment_hits:
    print("  " + hit)
print(f"added or changed production classes/functions without a docstring: {len(missing_production)}")
for hit in missing_production:
    print("  " + hit)
print(f"added or changed test classes/functions without a docstring: {len(missing_tests)}")
for hit in missing_tests:
    print("  " + hit)
sys.exit(1 if comment_hits or missing_production else 0)
