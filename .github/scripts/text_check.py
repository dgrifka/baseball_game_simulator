#!/usr/bin/env python3
"""Check the text of each change against six rules.

    python3 .github/scripts/text_check.py --range A..B --require-commits
    python3 .github/scripts/text_check.py --tree REV
    python3 .github/scripts/text_check.py --text draft.md --pr-json pr.json

Each finding prints `FAIL <rule> <place>`, and never the text that matched.
The last line counts what was read, because a run that read nothing also finds
nothing. Exit codes: 0 clean, 1 findings, 2 could not check.

Standard library only: the CI job runs it with the runner's own python3.
"""
import argparse
import json
import os
import re
import subprocess
import sys

# Rule id to regex. Plain literals, so they can be read without running this file.
PATTERNS = {
    # /home/ counts only where a path starts, so "wins/home/away/" passes.
    "home-path": (
        r"/Users/\w[\w.-]*"
        r"|(?<![\w.])/home/(?!runner/)\w[\w.-]*/"
        r"|[A-Za-z]:\\+[Uu]sers\\+\w[\w.-]*"
        r"|(?<![\w/~])~/[\w.][\w./-]*"
    ),
    "storage-address": (
        r"(?i)\b(?:s3|gs)://|\bamazonaws\.com|\bstorage\.googleapis\.com|\barn:aws[\w-]*:"
    ),
    # The first half starts with a letter or digit, and not with the "n" of an escaped
    # newline, so a decorator passes in a diff and inside a string. Its length is
    # capped to keep long unbroken lines fast.
    "email": r"(?<!\\)[A-Za-z0-9][\w.%+-]{0,63}@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}",
    # Read against a commit's author and committer addresses, not against text.
    "commit-email": r"^(?!.+@users\.noreply\.github\.com$)",
    "confirmed-by": r"(?i:\bconfirmed\s+by)[\W_]+[A-Z][a-z]+\b",
    # HOLDER becomes the words of the name on the copyright line of LICENSE.
    "holder-name": r"(?i)(?<![A-Za-z0-9])(?:HOLDER)(?![A-Za-z0-9])",
}

# A leading "@" allows every address at that domain.
EMAIL_ALLOW = (
    "@users.noreply.github.com",
    "noreply@github.com",
    "noreply@anthropic.com",
    "support@github.com",
)

MERGE_COMMITTER = "noreply@github.com"  # GitHub's own, on a merge made on the site
NAME_EXEMPT = ("LICENSE", "README.md")
LINE_RULES = ("home-path", "storage-address", "confirmed-by")
WITHHELD = "(file name withheld)"


class CannotCheck(Exception):
    """Something could not be read. This is red too: exit code 2."""


def lines_of(text):
    lines = text.split("\n")  # not splitlines(), which also splits on form feeds
    return lines[:-1] if lines[-1] == "" else lines


def email_allowed(address):
    address = address.lower()
    return any(address.endswith(a) if a.startswith("@") else address == a
               for a in EMAIL_ALLOW)


class Check:
    def __init__(self, repo):
        self.repo = repo
        self.findings = self.commits = self.lines = self.texts = 0
        self._holders = {}

    # Reading git ----------------------------------------------------------

    def git(self, *args):
        done = subprocess.run(
            ["git", "-C", self.repo, "-c", "core.quotePath=false", *args],
            capture_output=True)
        if done.returncode:
            raise CannotCheck(f"git {args[0]} failed (exit {done.returncode})")
        return done.stdout

    def sha(self, rev):
        return self.git("rev-parse", "--verify", "--quiet", "--end-of-options",
                        rev + "^{commit}").decode().strip()

    def holder(self, sha):
        """The holder-name rule, with the words of the name in LICENSE at `sha`."""
        if sha not in self._holders:
            text = self.git("show", f"{sha}:LICENSE").decode("utf-8", "replace")
            names = [line for line in lines_of(text) if line.startswith("Copyright (c)")]
            words = re.findall(r"[^\W\d_]{2,}", names[0][len("Copyright (c)"):]) if names else []
            if not words:
                raise CannotCheck("LICENSE has no readable copyright line")
            self._holders[sha] = re.compile(
                PATTERNS["holder-name"].replace("HOLDER", "|".join(words)))
        return self._holders[sha]

    # Matching -------------------------------------------------------------

    def rules_hit(self, text, holder, path=None):
        hit = [rule for rule in LINE_RULES if re.search(PATTERNS[rule], text)]
        if "@" in text and not all(
                email_allowed(m.group()) for m in re.finditer(PATTERNS["email"], text)):
            hit.append("email")
        if path not in NAME_EXEMPT and holder.search(text):
            hit.append("holder-name")
        return hit

    def fail(self, rule, where):
        self.findings += 1
        print(f"FAIL {rule} {where}")

    def read(self, text, holder, where, path=None):
        for rule in self.rules_hit(text, holder, path):
            self.fail(rule, where)

    def read_lines(self, text, holder, where, path=None):
        for number, line in enumerate(lines_of(text), 1):
            self.lines += 1
            self.read(line, holder, f"{where}{number}", path)

    def shown(self, path, holder):
        """The path as printed: withheld when the path itself trips a rule."""
        if self.rules_hit(path, holder):
            return WITHHELD
        return "".join(c if c.isprintable() else "?" for c in path)

    # The four modes -------------------------------------------------------

    def check_range(self, text):
        parts = re.fullmatch(r"(.+?)\.\.([^.].*)", text)
        if not parts:
            raise CannotCheck("--range takes A..B")
        start, end = self.sha(parts[1]), self.sha(parts[2])
        holder = self.holder(end)
        for sha in self.git("rev-list", f"{start}..{end}").decode().split():
            self.check_commit(sha, holder)
        return end

    def check_commit(self, sha, holder):
        self.commits += 1
        at = f"commit {sha[:7]}"
        author, committer, parents, message = self.git(
            "show", "-s", "--no-show-signature", "--encoding=UTF-8",
            "--format=%ae%n%ce%n%P%n%B", sha).decode("utf-8", "replace").split("\n", 3)
        for role, address in (("author", author), ("committer", committer)):
            from_github = role == "committer" and address == MERGE_COMMITTER
            if not from_github and re.search(PATTERNS["commit-email"], address):
                self.fail("commit-email", f"{at} {role}")
        self.read_lines(message.rstrip("\n"), holder, f"{at} message line ")

        # --cc shows a merge as the lines that differ from every parent.
        show = ("show", "--format=", "--cc", "-M", "--no-show-signature")
        for path in new_paths(self.git(*show, "-z", "--name-status", sha)):
            self.read(path, holder, f"{at} {self.shown(path, holder)}", path)
        diff = self.git(*show, "-U0", "--no-color", "--no-ext-diff", "--no-textconv",
                        "--src-prefix=a/", "--dst-prefix=b/", sha)
        for path, number, line in added_lines(diff, max(1, len(parents.split()))):
            self.lines += 1
            self.read(line, holder, f"{at} {self.shown(path, holder)}:{number}", path)

    def check_tree(self, rev):
        sha = self.sha(rev)
        holder = self.holder(sha)
        for entry in self.git("ls-tree", "-r", "-z", sha).split(b"\0")[:-1]:
            meta, _, raw_path = entry.partition(b"\t")
            _, kind, blob = meta.decode().split()
            path = raw_path.decode("utf-8", "replace")
            self.read(path, holder, self.shown(path, holder), path)
            if kind != "blob":
                continue
            content = self.git("cat-file", "blob", blob)
            if b"\0" not in content[:8000]:  # git's own test for a binary file
                self.read_lines(content.decode("utf-8", "replace"), holder,
                                f"{self.shown(path, holder)}:", path)
        return sha

    def check_text(self, file, holder):
        if file == "-":
            text = sys.stdin.read()
        else:
            with open(file, encoding="utf-8", errors="replace") as handle:
                text = handle.read()
        self.texts += 1
        name = self.shown(file, holder)
        if name == WITHHELD:  # often the folder's fault, not the file's
            name = self.shown(os.path.basename(file), holder)
        self.read_lines(text, holder, f"{name}:")

    def check_pr_json(self, file, holder):
        with open(file, encoding="utf-8") as handle:
            loaded = json.load(handle)
        for pr in loaded if isinstance(loaded, list) else [loaded]:
            if not isinstance(pr, dict) or not {"title", "body", "headRefName"} <= set(pr):
                raise CannotCheck("--pr-json needs title, body and headRefName")
            self.texts += 1
            at = f"pr-{pr['number']} " if "number" in pr else ""
            self.read(pr["title"], holder, f"{at}title")
            self.read(pr["headRefName"], holder, f"{at}branch")
            self.read_lines(pr["body"] or "", holder, f"{at}body line ")
            for number, comment in enumerate(pr.get("comments") or [], 1):
                self.read_lines(comment["body"], holder, f"{at}comment {number} line ")


def new_paths(listing):
    """The paths a commit adds or renames, from `--name-status -z` output."""
    fields = iter(listing.decode("utf-8", "replace").split("\0"))
    for status in fields:
        if not status:
            continue
        path = next(fields)
        if status[0] in "RC" and status[1:].isdigit():
            yield next(fields)  # the old path came first
        elif set(status) == {"A"}:  # "A", or "AA" on a merge
            yield path


def added_lines(diff, parents):
    """(path, line number, text) for each added line. A merge has one +/- column
    per parent, and a line it added itself has a plus in every one."""
    path, number, in_hunk = "", 0, False
    for line in diff.decode("utf-8", "replace").split("\n"):
        if line.startswith("@@"):
            number, in_hunk = int(re.search(r"\+(\d+)", line)[1]), True
        elif in_hunk and line[:1] in ("", " ", "+", "-", "\\"):
            signs = line[:parents]
            if signs == "+" * parents:
                yield path, number, line[parents:]
            if "-" not in signs and not signs.startswith("\\"):
                number += 1
        else:
            in_hunk = False
            if line.startswith("+++ "):
                path = line[4:].rstrip("\t").strip('"')[2:]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check the text of each change.")
    parser.add_argument("--repo", default=".", help="the git repo to read")
    parser.add_argument("--range", action="append", default=[], metavar="A..B", dest="ranges")
    parser.add_argument("--require-commits", action="store_true",
                        help="exit 2 if the ranges hold no commit")
    parser.add_argument("--tree", action="append", default=[], metavar="REV")
    parser.add_argument("--text", action="append", default=[], metavar="FILE")
    parser.add_argument("--pr-json", action="append", default=[], metavar="FILE")
    args = parser.parse_args(argv)
    if not (args.ranges or args.tree or args.text or args.pr_json):
        parser.error("nothing to check")

    check = Check(args.repo)
    try:
        read_at = None
        for text in args.ranges:
            read_at = check.check_range(text)
        for rev in args.tree:
            read_at = check.check_tree(rev)
        if args.text or args.pr_json:
            holder = check.holder(read_at or check.sha("HEAD"))
            for file in args.text:
                check.check_text(file, holder)
            for file in args.pr_json:
                check.check_pr_json(file, holder)
        if args.require_commits and not check.commits:
            raise CannotCheck("the ranges hold no commit")
        code = 1 if check.findings else 0
    except (CannotCheck, OSError, ValueError, TypeError, KeyError) as problem:
        reason = problem if isinstance(problem, CannotCheck) else type(problem).__name__
        print(f"could not check: {reason}")
        code = 2
    print(f"text-check: {check.findings} findings; {check.commits} commits, "
          f"{check.lines} lines, {check.texts} texts read")
    return code


if __name__ == "__main__":
    sys.exit(main())
