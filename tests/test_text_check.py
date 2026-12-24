"""
Tests for .github/scripts/text_check.py, the check on the text of each change.

Every planted value is made up and is joined from pieces at run time, so this
file passes the check it tests. Everything runs on throwaway git repos.
"""
import ast
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / ".github" / "scripts" / "text_check.py"

spec = importlib.util.spec_from_file_location("text_check", SCRIPT)
text_check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(text_check)

# The made-up copyright holder of every throwaway repo below.
LICENSE = "MIT License\n\nCopyright (c) 2026 Pat Quill\n"
AUTHOR = "1+someone@users.noreply.github.com"
OUTSIDE = "person@" + "example.com"
STORED = "s3:" + "//example-bucket/key"

FLAGGED = [
    ("home-path", "/Users" + "/someone/notes.txt"),
    ("home-path", "/Users" + "/someone"),
    ("home-path", "/home" + "/someone/notes.txt"),
    ("home-path", "C:" + "\\Users\\someone"),
    ("home-path", "~" + "/notes.txt"),
    ("storage-address", STORED),
    ("storage-address", "gs:" + "//example-bucket/key"),
    ("storage-address", "https://example-bucket.s3." + "amazonaws" + ".com/key"),
    ("storage-address", "https://storage." + "googleapis" + ".com/example-bucket"),
    ("storage-address", "arn:" + "aws:iam::1:role/example"),
    ("email", OUTSIDE),
    ("email", "x" + "noreply@" + "github.com"),
    ("confirmed-by", "confirmed " + "by Someone"),
    ("confirmed-by", "Confirmed " + "By **Someone**"),
    ("holder-name", "PAT"),
    ("holder-name", "quill"),
]

PASSES = [
    "/home/runner/work/x", "/usr/local/bin", "wins/home/away/total",
    "/Users/ and /home/ are folders", "/Users/<name>/", "https://example.org/a~/b",
    "about ~5 runs", "storage for one bucket", "logs://x",
    "@pytest.fixture", r"\n@pytest.mark.parametrize", "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
    "pkg@1.2.3", "https://medium.com/@handle", AUTHOR,
    "Co-Authored-By: A Tool <noreply@anthropic.com>", "noreply@github.com",
    "support@github.com", "confirmed 2026-12-24", "confirmed by the test",
    "confirmed by CI", "https://github.com/pquill/x", "patrol",
]


@pytest.fixture(autouse=True, scope="module")
def _plain_git():
    """No git setting from outside reaches these tests."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
        patch.setenv("GIT_CONFIG_NOSYSTEM", "1")
        # Never guess an identity from the machine: some machines cannot.
        patch.setenv("GIT_CONFIG_COUNT", "1")
        patch.setenv("GIT_CONFIG_KEY_0", "user.useConfigOnly")
        patch.setenv("GIT_CONFIG_VALUE_0", "true")
        for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
            patch.delenv(name, raising=False)
        yield


class Repo:
    def __init__(self, path):
        self.path = path
        path.mkdir()
        self.git("init", "-q", "-b", "main")
        self.commit("first", {"LICENSE": LICENSE, "notes.txt": "one\ntwo\n"})

    def git(self, *args, author=AUTHOR, committer=None, check=True):
        ident = ["-c", "user.name=someone", "-c", f"user.email={committer or author}"]
        return subprocess.run(
            ["git", "-C", str(self.path), *ident, *args],
            check=check, capture_output=True, text=True,
        ).stdout.strip()

    def commit(self, message, files=None, author=AUTHOR, committer=None):
        for name, content in (files or {}).items():
            target = self.path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content)
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message,
                 "--author", f"someone <{author}>", committer=committer or author)
        return self.git("rev-parse", "HEAD")


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path / "repo")


@pytest.fixture(scope="module")
def shared_repo(tmp_path_factory):
    """One repo for the tests that never commit to it."""
    return Repo(tmp_path_factory.mktemp("shared") / "repo")


def checker(repo, capsys):
    def run(*args):
        code = text_check.main(["--repo", str(repo.path), *map(str, args)])
        out = capsys.readouterr().out
        assert re.fullmatch(
            r"text-check: \d+ findings; \d+ commits, \d+ lines, \d+ texts read",
            out.splitlines()[-1])
        return code, out
    return run


@pytest.fixture
def check(repo, capsys):
    return checker(repo, capsys)


@pytest.fixture
def check_text(shared_repo, capsys):
    return checker(shared_repo, capsys)


def fails(out):
    return [line for line in out.splitlines() if line.startswith("FAIL ")]


# The six rules -------------------------------------------------------------

@pytest.mark.parametrize("rule, planted", FLAGGED)
def test_planted_text_is_flagged_and_not_repeated(check_text, tmp_path, rule, planted):
    draft = tmp_path / "draft.txt"
    draft.write_text(f"fine\nsee {planted} here\n")
    code, out = check_text("--text", draft)
    assert code == 1
    assert [line.split()[1] for line in fails(out)] == [rule]
    assert fails(out)[0].endswith("draft.txt:2")
    assert planted not in out


@pytest.mark.parametrize("near_miss", PASSES)
def test_near_miss_passes(check_text, tmp_path, near_miss):
    draft = tmp_path / "draft.txt"
    draft.write_text(f"see {near_miss} here\n{near_miss}\n")
    assert check_text("--text", draft) == (
        0, "text-check: 0 findings; 0 commits, 2 lines, 1 texts read\n")


def test_a_draft_in_a_flagged_folder_is_shown_by_its_file_name(check_text, tmp_path):
    draft = tmp_path / "pat" / "draft.txt"
    draft.parent.mkdir()
    draft.write_text(OUTSIDE)
    assert fails(check_text("--text", draft)[1]) == ["FAIL email draft.txt:1"]


@pytest.mark.parametrize("author, committer, places", [
    (AUTHOR, AUTHOR, []),
    (AUTHOR, "noreply@github.com", []),
    ("49699333+dependabot[bot]@users.noreply.github.com", "noreply@github.com", []),
    (OUTSIDE, AUTHOR, ["author"]),
    (AUTHOR, OUTSIDE, ["committer"]),
    ("noreply@github.com", AUTHOR, ["author"]),
])
def test_commit_addresses(repo, check, author, committer, places):
    sha = repo.commit("clean", author=author, committer=committer)
    code, out = check("--range", "HEAD^..HEAD")
    assert fails(out) == [f"FAIL commit-email commit {sha[:7]} {p}" for p in places]
    assert code == (1 if places else 0)
    assert OUTSIDE not in out


# --range -------------------------------------------------------------------

def test_range_reads_message_added_lines_and_file_names(repo, check):
    named = "docs/" + "confirmed " + "by Someone.txt"
    sha = repo.commit(f"subject\n\nsee {STORED}", {
        "notes.txt": f"one\ntwo\nthree\n{OUTSIDE}\n",
        named: "fine\n",
    })
    code, out = check("--range", "HEAD^..HEAD")
    assert code == 1
    assert sorted(fails(out)) == [
        f"FAIL confirmed-by commit {sha[:7]} (file name withheld)",
        f"FAIL email commit {sha[:7]} notes.txt:4",
        f"FAIL storage-address commit {sha[:7]} message line 3",
    ]


def test_range_reads_a_renamed_path_and_an_empty_new_file(repo, check):
    repo.git("mv", "notes.txt", "quill.txt")
    (repo.path / "pat.txt").touch()
    repo.commit("move")
    code, out = check("--range", "HEAD^..HEAD")
    assert code == 1
    assert [line.split()[1] for line in fails(out)] == ["holder-name", "holder-name"]


def test_range_skips_removed_lines_binary_files_and_older_commits(repo, check):
    repo.commit("old", {"notes.txt": f"one\n{OUTSIDE}\n"})
    repo.commit("new", {"notes.txt": "one\n", "a.bin": b"\0" + OUTSIDE.encode()})
    code, out = check("--range", "HEAD^..HEAD")
    assert (code, fails(out)) == (0, [])


def test_range_is_not_fooled_by_lines_that_look_like_a_diff(repo, check):
    """An added line `++ b/x` prints as `+++ b/x`, the shape of a file header."""
    sha = repo.commit("odd", {"notes.txt": f"++ b/x\n@@ -1 +1 @@\n{OUTSIDE}\n"})
    _, out = check("--range", "HEAD^..HEAD")
    assert fails(out) == [f"FAIL email commit {sha[:7]} notes.txt:3"]


def test_a_plus_sign_is_not_part_of_an_address(repo, check):
    repo.commit("a test", {"notes.txt": "@pytest.fixture\n@pytest.mark.parametrize\n"})
    assert check("--range", "HEAD^..HEAD")[0] == 0


def test_merge_reads_only_what_settling_a_conflict_added(repo, check):
    repo.git("checkout", "-q", "-b", "side")
    repo.commit("side", {"notes.txt": "one\nside\n"})
    repo.git("checkout", "-q", "main")
    repo.commit("main, already there", {"notes.txt": f"one\n{OUTSIDE}\n"})
    repo.git("checkout", "-q", "side")
    repo.git("merge", "-q", "main", check=False)  # stops at the conflict
    assert (repo.path / ".git" / "MERGE_HEAD").exists()
    merge = repo.commit("merge", {"notes.txt": f"one\n{OUTSIDE}\nside\n{STORED}\n"})
    code, out = check("--range", "main..side")
    assert code == 1
    assert fails(out) == [f"FAIL storage-address commit {merge[:7]} notes.txt:4"]
    assert "; 2 commits," in out


# --tree, --pr-json ---------------------------------------------------------

def test_tree_reads_every_text_file_and_path(repo, check):
    repo.commit("files", {
        "README.md": "by Pat Quill\n", "a.bin": b"\0" + OUTSIDE.encode(),
        "deep/a b.txt": f"fine\n{OUTSIDE}\n", "pat/x.txt": "fine\n",
    })
    code, out = check("--tree", "HEAD")
    assert code == 1
    assert sorted(fails(out)) == [
        "FAIL email deep/a b.txt:2", "FAIL holder-name (file name withheld)"]


def test_license_and_readme_are_exempt_from_the_name_rule_only(repo, check):
    repo.commit("readme", {"README.md": f"Pat Quill\n{OUTSIDE}\n"})
    assert fails(check("--tree", "HEAD")[1]) == ["FAIL email README.md:2"]


def test_pr_json_reads_title_body_branch_and_comments(check_text, tmp_path):
    bad = {"title": f"see {OUTSIDE}", "body": "fine\r\nconfirmed " + "by Someone",
           "headRefName": "pat/fix", "comments": [{"body": f"\n{STORED}"}]}
    good = {"number": 7, "title": "fine", "body": None, "headRefName": "fix/x"}
    file = tmp_path / "pr.json"

    file.write_text(json.dumps(bad))
    code, out = check_text("--pr-json", file)
    assert code == 1
    assert fails(out) == [
        "FAIL email title", "FAIL holder-name branch",
        "FAIL confirmed-by body line 2", "FAIL storage-address comment 1 line 2"]
    assert "1 texts read" in out

    file.write_text(json.dumps([good, dict(bad, number=8, comments=[], body="")]))
    code, out = check_text("--pr-json", file)
    assert fails(out) == ["FAIL email pr-8 title", "FAIL holder-name pr-8 branch"]
    assert "2 texts read" in out


# Could not check is red ----------------------------------------------------

@pytest.mark.parametrize("args", [
    ["--range", "HEAD..HEAD", "--require-commits"],
    ["--range", "HEAD"],
    ["--range", "nowhere..HEAD"],
    ["--tree", "nowhere"],
    ["--text", "no-such-file.txt"],
])
def test_could_not_check_exits_2(check_text, args):
    code, out = check_text(*args)
    assert code == 2
    assert "could not check" in out


@pytest.mark.parametrize("content", [
    "not json", "{}", '{"title": "x"}', "[3]",
    '{"title": null, "body": "", "headRefName": "x"}',
    '{"title": "x", "body": "", "headRefName": "x", "comments": [{}]}',
])
def test_unreadable_pr_json_exits_2(check_text, tmp_path, content):
    file = tmp_path / "pr.json"
    file.write_text(content)
    assert check_text("--pr-json", file)[0] == 2


def test_no_readable_license_exits_2(repo, check, tmp_path):
    draft = tmp_path / "draft.txt"
    draft.write_text("fine\n")
    repo.commit("no holder line", {"LICENSE": "MIT License\n"})
    assert check("--text", draft)[0] == 2
    repo.git("rm", "-q", "LICENSE")
    repo.commit("no file")
    assert check("--tree", "HEAD")[0] == 2


def test_nothing_to_check_exits_2():
    with pytest.raises(SystemExit) as stopped:
        text_check.main([])
    assert stopped.value.code == 2


# The script itself ---------------------------------------------------------

def test_the_script_and_this_file_pass(capsys):
    code = text_check.main(
        ["--repo", str(REPO), "--text", str(SCRIPT), "--text", __file__])
    assert code == 0, capsys.readouterr().out


def test_patterns_and_allow_list_are_plain_literals():
    """Both can be read with `ast`, without running the script."""
    found = {}
    for node in ast.parse(SCRIPT.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id in ("PATTERNS", "EMAIL_ALLOW"):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    assert found == {"PATTERNS": text_check.PATTERNS, "EMAIL_ALLOW": text_check.EMAIL_ALLOW}
    assert set(found["PATTERNS"]) == {
        "home-path", "storage-address", "email", "commit-email", "confirmed-by", "holder-name"}
