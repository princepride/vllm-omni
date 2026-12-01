"""List every comment the diff BASE...HEAD (or BASE..worktree with --worktree) adds outside Markdown.

Exempt: the license header (the block of comment lines at the top of a file, which holds the SPDX lines and, in the
SAM-licensed files, the "Derived from ... / Distributed under the SAM License" provenance) and tool directives
(fmt, noqa, type, pragma). Python files are tokenized, so a "#" inside a string is not a comment.

Usage: python check_added_comments.py <repo> <base> [--worktree]
Exit status 1 when a comment is found.
"""
import io
import subprocess
import sys
import tokenize

DIRECTIVES = ("# fmt:", "# noqa", "# type:", "# pragma")


def added_lines(repo, base, worktree):
    spec = [base] if worktree else [f"{base}...HEAD"]
    diff = subprocess.run(["git", "-C", repo, "diff", "-U0", "--no-color", *spec], capture_output=True, text=True, check=True).stdout
    files, path, line = {}, None, 0
    for row in diff.splitlines():
        if row.startswith("+++ "):
            path = None if row[4:] == "/dev/null" else row[6:]
        elif row.startswith("@@"):
            line = int(row.split("+")[1].split(",")[0].split(" ")[0])
        elif row.startswith("+") and path is not None:
            files.setdefault(path, {})[line] = row[1:]
            line += 1
    return files


def header_end(lines):
    end = 0
    for index, text in enumerate(lines, start=1):
        if text.startswith("#"):
            end = index
        else:
            break
    return end


def comments(path, text):
    lines = text.splitlines()
    if path.endswith(".py"):
        found = {}
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.COMMENT:
                found[token.start[0]] = token.string
    else:
        found = {index: line[line.index("#"):] for index, line in enumerate(lines, start=1)
                 if "#" in line and line.split("#")[0].count('"') % 2 == 0 and line.split("#")[0].count("'") % 2 == 0}
    end = header_end(lines)
    return {n: c for n, c in found.items() if n > end and not c.startswith(DIRECTIVES)}


def main():
    repo, base = sys.argv[1], sys.argv[2]
    worktree = "--worktree" in sys.argv
    hits = 0
    checked = 0
    for path, added in sorted(added_lines(repo, base, worktree).items()):
        if path.endswith(".md") or path.endswith(("LICENSE", "NOTICE")):
            continue
        checked += 1
        if worktree:
            text = open(f"{repo}/{path}", encoding="utf-8").read()
        else:
            text = subprocess.run(["git", "-C", repo, "show", f"HEAD:{path}"], capture_output=True, text=True, check=True).stdout
        for number, comment in sorted(comments(path, text).items()):
            if number in added:
                hits += 1
                print(f"{path}:{number}: {comment}")
    print(f"{hits} added comment line(s) in {checked} non-Markdown file(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
