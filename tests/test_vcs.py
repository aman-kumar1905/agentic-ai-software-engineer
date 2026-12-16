import subprocess

import pytest

from backend.vcs.models import GitDiffSummary, ApprovalDecision
from backend.vcs.git_manager import GitWorkspaceManager, build_github_auth_header
from backend.vcs import git_manager as git_manager_module
from backend.developer.models import FilePatch
from backend.graph.state import AgentState
from backend.graph.nodes import (
    approval_node,
    route_after_approval,
    qa_router,
)
from backend.schemas.qa import QAResult
from backend.schemas.developer import DeveloperResult


# ============================================================================
# 1. GIT DIFF MODEL TESTS
# ============================================================================

class TestGitDiffModels:
    def test_git_diff_summary_instantiation(self):
        diff = GitDiffSummary(
            branch_name="agent/task-abc12345",
            files_changed=["src/main.py", "src/utils.py"],
            lines_added=25,
            lines_deleted=10,
            unified_diff="--- a/src/main.py\n+++ b/src/main.py\n@@ -1 +1 @@\n-old\n+new",
            risk_score="LOW",
            risk_reasons=["Standard code change with low risk profile."],
        )
        assert diff.branch_name == "agent/task-abc12345"
        assert len(diff.files_changed) == 2
        assert diff.lines_added == 25
        assert diff.lines_deleted == 10
        assert diff.risk_score == "LOW"
        assert "--- a/src/main.py" in diff.unified_diff

    def test_git_diff_summary_defaults(self):
        diff = GitDiffSummary(branch_name="agent/task-x")
        assert diff.files_changed == []
        assert diff.lines_added == 0
        assert diff.lines_deleted == 0
        assert diff.unified_diff == ""
        assert diff.risk_score == "LOW"
        assert diff.risk_reasons == []

    def test_git_diff_summary_serialization(self):
        diff = GitDiffSummary(
            branch_name="agent/task-test1234",
            files_changed=["app.py"],
            lines_added=5,
            lines_deleted=2,
            unified_diff="+new line",
            risk_score="MEDIUM",
            risk_reasons=["Large changeset: 6 files modified"],
        )
        json_data = diff.model_dump_json()
        restored = GitDiffSummary.model_validate_json(json_data)
        assert restored.branch_name == "agent/task-test1234"
        assert restored.risk_score == "MEDIUM"
        assert restored.risk_reasons == ["Large changeset: 6 files modified"]

    def test_approval_decision_approved(self):
        decision = ApprovalDecision(approved=True, reviewer="alice")
        assert decision.approved is True
        assert decision.reviewer == "alice"
        assert decision.rejection_reason is None

    def test_approval_decision_rejected(self):
        decision = ApprovalDecision(
            approved=False,
            reviewer="bob",
            rejection_reason="Changes introduce a security vulnerability.",
        )
        assert decision.approved is False
        assert decision.rejection_reason == "Changes introduce a security vulnerability."

    def test_approval_decision_serialization(self):
        decision = ApprovalDecision(approved=True, reviewer="ci-bot")
        json_data = decision.model_dump_json()
        restored = ApprovalDecision.model_validate_json(json_data)
        assert restored.approved is True
        assert restored.reviewer == "ci-bot"


# ============================================================================
# 2. DIFF CALCULATION TESTS
# ============================================================================

class TestDiffCalculation:
    def test_single_file_diff_line_counts(self):
        file_changes = {
            "src/app.py": (
                "def hello():\n    return 'world'\n",
                "def hello():\n    return 'universe'\n    # updated\n",
            ),
        }
        unified_diff, added, deleted = GitWorkspaceManager.compute_diff(file_changes)

        assert added >= 1  # At least the new line
        assert deleted >= 1  # The replaced line
        assert "--- a/src/app.py" in unified_diff
        assert "+++ b/src/app.py" in unified_diff
        assert "+    return 'universe'" in unified_diff
        assert "-    return 'world'" in unified_diff

    def test_multi_file_diff(self):
        file_changes = {
            "a.py": ("line1\nline2\n", "line1\nline2\nline3\n"),
            "b.py": ("old\n", "new\n"),
        }
        unified_diff, added, deleted = GitWorkspaceManager.compute_diff(file_changes)
        assert added >= 2  # line3 in a.py + new in b.py
        assert deleted >= 1  # old in b.py
        assert "a/a.py" in unified_diff
        assert "a/b.py" in unified_diff

    def test_new_file_diff(self):
        file_changes = {
            "new_module.py": ("", "print('hello')\n"),
        }
        unified_diff, added, deleted = GitWorkspaceManager.compute_diff(file_changes)
        assert added >= 1
        assert deleted == 0
        assert "+print('hello')" in unified_diff

    def test_empty_diff_when_no_changes(self):
        file_changes = {
            "same.py": ("content\n", "content\n"),
        }
        unified_diff, added, deleted = GitWorkspaceManager.compute_diff(file_changes)
        assert added == 0
        assert deleted == 0
        assert unified_diff == ""


# ============================================================================
# 3. RISK EVALUATION TESTS
# ============================================================================

class TestRiskEvaluation:
    def test_low_risk_single_file_edit(self):
        score, reasons = GitWorkspaceManager.evaluate_risk(
            files_changed=["src/utils.py"],
            lines_added=5,
            lines_deleted=2,
            unified_diff="",
        )
        assert score == "LOW"
        assert len(reasons) >= 1

    def test_high_risk_config_file_yml(self):
        score, reasons = GitWorkspaceManager.evaluate_risk(
            files_changed=["config/settings.yml"],
            lines_added=1,
            lines_deleted=1,
            unified_diff="",
        )
        assert score == "HIGH"
        assert any("config" in r.lower() or "settings.yml" in r.lower() for r in reasons)

    def test_high_risk_env_file(self):
        score, reasons = GitWorkspaceManager.evaluate_risk(
            files_changed=[".env"],
            lines_added=1,
            lines_deleted=0,
            unified_diff="",
        )
        assert score == "HIGH"

    def test_high_risk_alembic_migration(self):
        score, reasons = GitWorkspaceManager.evaluate_risk(
            files_changed=["alembic/versions/001_init.py"],
            lines_added=20,
            lines_deleted=0,
            unified_diff="",
        )
        assert score == "HIGH"
        assert any("alembic" in r.lower() for r in reasons)

    def test_high_risk_requirements_txt(self):
        score, reasons = GitWorkspaceManager.evaluate_risk(
            files_changed=["requirements.txt"],
            lines_added=2,
            lines_deleted=1,
            unified_diff="",
        )
        assert score == "HIGH"

    def test_high_risk_deletion_ratio(self):
        score, reasons = GitWorkspaceManager.evaluate_risk(
            files_changed=["src/module.py"],
            lines_added=2,
            lines_deleted=10,
            unified_diff="",
        )
        assert score == "HIGH"
        assert any("deletion ratio" in r.lower() for r in reasons)

    def test_medium_risk_many_files(self):
        files = [f"src/module_{i}.py" for i in range(7)]
        score, reasons = GitWorkspaceManager.evaluate_risk(
            files_changed=files,
            lines_added=20,
            lines_deleted=5,
            unified_diff="",
        )
        assert score in ("MEDIUM", "HIGH")
        assert any("files" in r.lower() for r in reasons)


# ============================================================================
# 4. BRANCH NAMING TESTS
# ============================================================================

class TestBranchNaming:
    def test_standard_branch_name(self):
        name = GitWorkspaceManager.generate_branch_name("abc12345")
        assert name.startswith("agent/task-abc12345-")
        suffix = name.rsplit("-", 1)[-1]
        assert len(suffix) == 8
        assert all(c in "0123456789abcdef" for c in suffix)

    def test_long_task_id_truncated(self):
        name = GitWorkspaceManager.generate_branch_name("abcdefghijklmnop")
        assert name.startswith("agent/task-abcdefgh-")

    def test_short_task_id(self):
        name = GitWorkspaceManager.generate_branch_name("xy")
        assert name.startswith("agent/task-xy-")

    def test_special_chars_sanitized(self):
        name = GitWorkspaceManager.generate_branch_name("task 123!@")
        assert name.startswith("agent/task-")
        assert " " not in name
        assert "!" not in name
        assert "@" not in name

    def test_same_task_id_produces_unique_branch_names(self):
        # Regression test for the real collision: two runs sharing the
        # same 8-char task_id/project_id prefix used to generate the exact
        # same branch name and silently clobber each other's PR.
        first = GitWorkspaceManager.generate_branch_name("sandbox-ai-demo")
        second = GitWorkspaceManager.generate_branch_name("sandbox-ai-demo-v2")
        assert first != second

    def test_repeated_calls_with_identical_task_id_are_unique(self):
        names = {GitWorkspaceManager.generate_branch_name("same-project") for _ in range(20)}
        assert len(names) == 20


# ============================================================================
# 5. PATCH APPLICATION TESTS (tmp_path isolated)
# ============================================================================

class TestPatchApplication:
    def test_apply_patch_creates_and_writes_file(self, tmp_path):
        # Create a source file in the isolated workspace
        src_file = tmp_path / "src" / "app.py"
        src_file.parent.mkdir(parents=True)
        src_file.write_text("def greet():\n    return 'hello'\n", encoding="utf-8")

        patch = FilePatch(
            file_path="src/app.py",
            original_code_snippet="return 'hello'",
            updated_code_snippet="return 'hi there'",
            explanation="Update greeting",
        )

        results = GitWorkspaceManager.apply_patches(str(tmp_path), [patch])

        assert "src/app.py" in results
        original, patched = results["src/app.py"]
        assert "hello" in original
        assert "hi there" in patched

        # Verify file on disk was updated
        content = src_file.read_text(encoding="utf-8")
        assert "hi there" in content

    def test_apply_patch_new_file(self, tmp_path):
        patch = FilePatch(
            file_path="new_file.py",
            original_code_snippet="",
            updated_code_snippet="print('new')\n",
            explanation="Create new file",
        )
        results = GitWorkspaceManager.apply_patches(str(tmp_path), [patch])

        assert "new_file.py" in results
        new_file = tmp_path / "new_file.py"
        assert new_file.exists()
        assert "print('new')" in new_file.read_text(encoding="utf-8")

    def test_apply_patch_validation_failure_raises(self, tmp_path):
        src_file = tmp_path / "broken.py"
        src_file.write_text("x = 1\n", encoding="utf-8")

        patch = FilePatch(
            file_path="broken.py",
            original_code_snippet="x = 1",
            updated_code_snippet="def bad(:\n",
            explanation="Introduce syntax error",
        )

        with pytest.raises(ValueError, match="Patch validation failed"):
            GitWorkspaceManager.apply_patches(str(tmp_path), [patch])

    def test_apply_multiple_patches(self, tmp_path):
        (tmp_path / "a.py").write_text("a = 1\n", encoding="utf-8")
        (tmp_path / "b.py").write_text("b = 2\n", encoding="utf-8")

        patches = [
            FilePatch(
                file_path="a.py",
                original_code_snippet="a = 1",
                updated_code_snippet="a = 10",
                explanation="Update a",
            ),
            FilePatch(
                file_path="b.py",
                original_code_snippet="b = 2",
                updated_code_snippet="b = 20",
                explanation="Update b",
            ),
        ]
        results = GitWorkspaceManager.apply_patches(str(tmp_path), [patches[0], patches[1]])
        assert len(results) == 2
        assert "a = 10" in (tmp_path / "a.py").read_text(encoding="utf-8")
        assert "b = 20" in (tmp_path / "b.py").read_text(encoding="utf-8")


# ============================================================================
# 6. GIT OPERATIONS IN ISOLATED TMP REPO
# ============================================================================

class TestGitOperationsIsolated:
    @pytest.fixture
    def git_repo(self, tmp_path):
        """Creates a real git repo in tmp_path for isolated testing."""
        subprocess.run(
            ["git", "init"], cwd=str(tmp_path),
            capture_output=True, text=True, check=True,
        )
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=str(tmp_path), capture_output=True, text=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"],
            cwd=str(tmp_path), capture_output=True, text=True,
        )
        # Create initial commit on main
        readme = tmp_path / "README.md"
        readme.write_text("# Test\n", encoding="utf-8")
        subprocess.run(
            ["git", "add", "."], cwd=str(tmp_path),
            capture_output=True, text=True, check=True,
        )
        subprocess.run(
            ["git", "commit", "-m", "initial commit"],
            cwd=str(tmp_path), capture_output=True, text=True, check=True,
        )
        # Rename default branch to 'main' if not already
        subprocess.run(
            ["git", "branch", "-M", "main"],
            cwd=str(tmp_path), capture_output=True, text=True,
        )
        return tmp_path

    def test_create_feature_branch(self, git_repo):
        success = GitWorkspaceManager.create_feature_branch(
            str(git_repo), "agent/task-test1234"
        )
        assert success is True

        # Verify we are on the new branch
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=str(git_repo), capture_output=True, text=True,
        )
        assert "agent/task-test1234" in result.stdout.strip()

    def test_stage_and_commit(self, git_repo):
        # Create feature branch and modify a file
        GitWorkspaceManager.create_feature_branch(str(git_repo), "agent/task-commit")
        (git_repo / "new_file.py").write_text("x = 42\n", encoding="utf-8")

        success = GitWorkspaceManager.stage_and_commit(
            str(git_repo), "agent: add new_file.py"
        )
        assert success is True

        # Verify commit exists
        log = subprocess.run(
            ["git", "log", "--oneline", "-1"],
            cwd=str(git_repo), capture_output=True, text=True,
        )
        assert "agent: add new_file.py" in log.stdout

    def test_cleanup_branch(self, git_repo):
        GitWorkspaceManager.create_feature_branch(str(git_repo), "agent/task-cleanup")
        (git_repo / "temp.py").write_text("pass\n", encoding="utf-8")
        GitWorkspaceManager.stage_and_commit(str(git_repo), "temp commit")

        success = GitWorkspaceManager.cleanup_branch(str(git_repo), "agent/task-cleanup")
        assert success is True

        # Verify we're back on main
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=str(git_repo), capture_output=True, text=True,
        )
        assert result.stdout.strip() == "main"

        # Verify feature branch is deleted
        branches = subprocess.run(
            ["git", "branch"],
            cwd=str(git_repo), capture_output=True, text=True,
        )
        assert "agent/task-cleanup" not in branches.stdout

    def test_cleanup_branch_discards_uncommitted_changes_on_rejection(self, git_repo):
        """A rejected run: developer_node wrote patch content directly to
        disk (tracked-file edit + a new untracked file) before HITL
        approval, but the human rejected it. No commit was ever made and
        no feature branch was ever created (git_commit_node is the only
        place that creates one). cleanup_branch must still leave the
        workspace exactly as it was pre-run."""
        original_readme = (git_repo / "README.md").read_text(encoding="utf-8")

        (git_repo / "README.md").write_text("# Test\ntampered by rejected run\n", encoding="utf-8")
        (git_repo / "leftover_patch.py").write_text("x = 1\n", encoding="utf-8")

        success = GitWorkspaceManager.cleanup_branch(str(git_repo), "agent/task-never-created")
        assert success is True

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(git_repo), capture_output=True, text=True,
        )
        assert status.stdout.strip() == "", "workspace must be clean after a rejected run"
        assert (git_repo / "README.md").read_text(encoding="utf-8") == original_readme
        assert not (git_repo / "leftover_patch.py").exists()

    def test_cleanup_branch_discards_uncommitted_changes_on_policy_block(self, git_repo):
        """A policy-blocked run: route_after_policy sends BLOCK decisions
        straight to cleanup, before any branch or commit exists - same
        uncommitted-patch-on-disk shape as a rejection, exercised here with
        a different mix (deleted-then-modified tracked content) to confirm
        cleanup isn't just resetting a single known diff shape."""
        (git_repo / "README.md").unlink()
        (git_repo / "README.md").write_text("# Test\nrewritten by policy-blocked run\n", encoding="utf-8")
        (git_repo / "another_leftover.py").write_text("y = 2\n", encoding="utf-8")

        success = GitWorkspaceManager.cleanup_branch(str(git_repo), "agent/task-policy-blocked")
        assert success is True

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(git_repo), capture_output=True, text=True,
        )
        assert status.stdout.strip() == "", "workspace must be clean after a policy-blocked run"
        assert (git_repo / "README.md").read_text(encoding="utf-8") == "# Test\n"
        assert not (git_repo / "another_leftover.py").exists()

    def test_cleanup_branch_preserves_committed_history(self, git_repo):
        """Real prior work committed to main must survive cleanup - only
        the uncommitted leftovers from the rejected/blocked run are
        discarded, never anything already committed."""
        (git_repo / "shipped_feature.py").write_text("def shipped():\n    return True\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(git_repo), capture_output=True, text=True, check=True)
        subprocess.run(
            ["git", "commit", "-m", "ship real feature"],
            cwd=str(git_repo), capture_output=True, text=True, check=True,
        )
        committed_log = subprocess.run(
            ["git", "log", "--oneline"], cwd=str(git_repo), capture_output=True, text=True,
        ).stdout

        # A later run's uncommitted, rejected patch attempt.
        (git_repo / "shipped_feature.py").write_text("def shipped():\n    return False  # tampered\n", encoding="utf-8")
        (git_repo / "rejected_new_file.py").write_text("z = 3\n", encoding="utf-8")

        success = GitWorkspaceManager.cleanup_branch(str(git_repo), "agent/task-after-commit")
        assert success is True

        # The earlier commit is untouched.
        log_after = subprocess.run(
            ["git", "log", "--oneline"], cwd=str(git_repo), capture_output=True, text=True,
        ).stdout
        assert log_after == committed_log
        assert "ship real feature" in log_after
        assert (git_repo / "shipped_feature.py").read_text(encoding="utf-8") == "def shipped():\n    return True\n"
        assert not (git_repo / "rejected_new_file.py").exists()

    def test_clone_repository_creates_workspace_from_source(self, git_repo, tmp_path):
        """A missing destination is cloned from the given URL (a plain
        local path works too - git treats it like any other clone source),
        materializing the source's tracked files."""
        dest = tmp_path / "cloned_workspace"
        result = GitWorkspaceManager.clone_repository(str(git_repo), str(dest))
        assert result is True
        assert dest.exists()
        assert (dest / "README.md").read_text(encoding="utf-8") == "# Test\n"

    def test_clone_repository_idempotent_when_destination_is_already_a_git_repo(self, tmp_path):
        """An already-existing destination that is ITSELF a valid git
        repository is left untouched - no clone is even attempted (proven
        by passing a source that would fail if actually used)."""
        dest = tmp_path / "already_there"
        dest.mkdir()
        subprocess.run(["git", "init"], cwd=str(dest), capture_output=True, text=True, check=True)
        (dest / "marker.txt").write_text("pre-existing content\n", encoding="utf-8")

        result = GitWorkspaceManager.clone_repository("/no/such/source", str(dest))

        assert result is True
        assert (dest / "marker.txt").read_text(encoding="utf-8") == "pre-existing content\n"

    def test_clone_repository_does_not_treat_plain_existing_directory_as_cloned(self, tmp_path):
        """run_26511e289d84 root cause: a destination that merely EXISTS
        as a plain directory (never actually git-cloned - a stale or
        manually created leftover) must NOT be silently treated as
        already-provisioned. Since git refuses to clone into a non-empty
        directory, this correctly attempts (and fails, False) rather than
        claiming success over unverified content."""
        dest = tmp_path / "stale_leftover"
        dest.mkdir()
        (dest / "marker.txt").write_text("never actually cloned\n", encoding="utf-8")

        result = GitWorkspaceManager.clone_repository("/no/such/source", str(dest))

        assert result is False
        assert not (dest / ".git").exists()
        # The stale content is never deleted or overwritten.
        assert (dest / "marker.txt").read_text(encoding="utf-8") == "never actually cloned\n"

    def test_clone_repository_returns_false_on_invalid_source(self, tmp_path):
        """A source that git can't clone from fails closed - False, no
        exception - so the caller can surface an explicit failure."""
        dest = tmp_path / "should_not_exist"
        result = GitWorkspaceManager.clone_repository("/no/such/source", str(dest))
        assert result is False

    # ------------------------------------------------------------------
    # Credential-aware clone/push: auth_header must never be persisted
    # ------------------------------------------------------------------

    def test_clone_repository_without_auth_header_produces_clean_remote(self, git_repo, tmp_path):
        """A. auth_header=None (the public-repo default): clone succeeds,
        no http.extraHeader is ever added, and remote.origin.url is
        exactly the plain clone source - the credential-free baseline
        every public-repo clone must keep working unchanged."""
        dest = tmp_path / "clean_clone"
        result = GitWorkspaceManager.clone_repository(str(git_repo), str(dest))
        assert result is True

        config_text = (dest / ".git" / "config").read_text(encoding="utf-8")
        assert "extraheader" not in config_text.lower()

        remote_url = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(dest), capture_output=True, text=True,
        ).stdout.strip()
        assert remote_url == str(git_repo)

    def test_clone_repository_with_auth_header_never_persists_it(self, git_repo, tmp_path):
        """B. A fake auth header (built the same way build_github_auth_header()
        does) authenticates the clone via a process-scoped `-c
        http.extraHeader=...` flag only - it must never end up written to
        .git/config or surfaced by `git remote -v`."""
        fake_token = "ghp_FAKE_TEST_TOKEN_1234567890abcdef"
        auth_header = build_github_auth_header(fake_token)
        dest = tmp_path / "authenticated_clone"

        result = GitWorkspaceManager.clone_repository(
            str(git_repo), str(dest), auth_header=auth_header
        )
        assert result is True

        config_text = (dest / ".git" / "config").read_text(encoding="utf-8")
        assert fake_token not in config_text
        assert auth_header not in config_text

        remote_v = subprocess.run(
            ["git", "remote", "-v"], cwd=str(dest), capture_output=True, text=True,
        ).stdout
        assert fake_token not in remote_v
        assert auth_header not in remote_v

    def test_clone_repository_failure_never_leaks_auth_header(self, tmp_path, capsys):
        """C. An intentionally-failing clone (bad source) with a fake auth
        header present must never leak the header/token via any raised
        exception or via stdout/stderr - clone_repository() swallows the
        underlying exception entirely and returns False."""
        fake_token = "ghp_FAKE_TEST_TOKEN_should_never_leak"
        auth_header = build_github_auth_header(fake_token)
        dest = tmp_path / "should_not_exist_2"

        result = GitWorkspaceManager.clone_repository(
            "/no/such/source", str(dest), auth_header=auth_header
        )
        assert result is False
        assert not dest.exists()

        captured = capsys.readouterr()
        assert fake_token not in captured.out
        assert fake_token not in captured.err
        assert auth_header not in captured.out
        assert auth_header not in captured.err

    def test_push_branch_supplies_auth_header_via_process_scoped_config(self, monkeypatch, tmp_path):
        """D. push_branch() must pass an http.extraHeader flag to git when
        auth_header is given, and the push must succeed using ONLY that
        header - the remote here is a plain, credential-free local bare
        repo, so a successful push proves push does not depend on any
        credential embedded in remote.origin.url."""
        bare = tmp_path / "bare_remote.git"
        subprocess.run(
            ["git", "init", "--bare", str(bare)], capture_output=True, text=True, check=True
        )

        src = tmp_path / "src_repo"
        src.mkdir()
        subprocess.run(["git", "init"], cwd=str(src), capture_output=True, text=True, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=str(src), capture_output=True, text=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"], cwd=str(src), capture_output=True, text=True
        )
        (src / "README.md").write_text("# Test\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(src), capture_output=True, text=True, check=True)
        subprocess.run(
            ["git", "commit", "-m", "initial"], cwd=str(src), capture_output=True, text=True, check=True
        )
        subprocess.run(["git", "branch", "-M", "main"], cwd=str(src), capture_output=True, text=True)
        subprocess.run(
            ["git", "remote", "add", "origin", str(bare)],
            cwd=str(src), capture_output=True, text=True, check=True,
        )
        subprocess.run(
            ["git", "push", "-u", "origin", "main"],
            cwd=str(src), capture_output=True, text=True, check=True,
        )

        GitWorkspaceManager.create_feature_branch(str(src), "agent/task-push-auth")
        (src / "new.txt").write_text("x\n", encoding="utf-8")
        GitWorkspaceManager.stage_and_commit(str(src), "add new.txt")

        fake_token = "ghp_FAKE_TEST_TOKEN_push"
        auth_header = build_github_auth_header(fake_token)

        captured_argv = {}
        original_run_git = git_manager_module._run_git

        def spy_run_git(args, repo_path, check=True, timeout=60):
            captured_argv["args"] = list(args)
            return original_run_git(args, repo_path, check=check, timeout=timeout)

        monkeypatch.setattr("backend.vcs.git_manager._run_git", spy_run_git)

        result = GitWorkspaceManager.push_branch(
            str(src), "agent/task-push-auth", auth_header=auth_header
        )

        assert result is True
        assert f"http.extraHeader={auth_header}" in captured_argv["args"]

        # The remote itself was never given any credential - a successful
        # push proves authentication came from the header alone.
        remote_url = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=str(src), capture_output=True, text=True,
        ).stdout.strip()
        assert remote_url == str(bare)
        assert fake_token not in remote_url

    def test_push_branch_failure_never_prints_auth_header(self, tmp_path, capsys):
        """E. A real push failure (no such remote configured) with a fake
        auth header present must never print the header/token to stdout."""
        src = tmp_path / "no_remote_repo"
        src.mkdir()
        subprocess.run(["git", "init"], cwd=str(src), capture_output=True, text=True, check=True)
        subprocess.run(
            ["git", "config", "user.email", "test@test.com"],
            cwd=str(src), capture_output=True, text=True,
        )
        subprocess.run(
            ["git", "config", "user.name", "Test"], cwd=str(src), capture_output=True, text=True
        )
        (src / "README.md").write_text("# Test\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(src), capture_output=True, text=True, check=True)
        subprocess.run(
            ["git", "commit", "-m", "initial"], cwd=str(src), capture_output=True, text=True, check=True
        )

        fake_token = "ghp_FAKE_TEST_TOKEN_push_fail"
        auth_header = build_github_auth_header(fake_token)

        result = GitWorkspaceManager.push_branch(str(src), "main", auth_header=auth_header)
        assert result is False

        captured = capsys.readouterr()
        assert fake_token not in captured.out
        assert auth_header not in captured.out

    def test_push_branch_redacts_auth_header_if_it_ever_appears_in_stderr(self, monkeypatch, tmp_path, capsys):
        """E (defense in depth). Even if some future git error message DID
        echo the auth_header verbatim in stderr, push_branch()'s own
        redaction must strip it before printing."""
        (tmp_path / ".git").mkdir()  # satisfies the repo-boundary guard; _run_git itself is mocked below

        fake_token = "ghp_FAKE_TEST_TOKEN_redact"
        auth_header_value = build_github_auth_header(fake_token)

        def fake_run_git(args, repo_path, check=True, timeout=60):
            raise subprocess.CalledProcessError(
                returncode=128,
                cmd=["git", "push"],
                stderr=f"fatal: unable to access: {auth_header_value}",
            )

        monkeypatch.setattr("backend.vcs.git_manager._run_git", fake_run_git)

        result = GitWorkspaceManager.push_branch(
            str(tmp_path), "main", auth_header=auth_header_value
        )
        assert result is False

        captured = capsys.readouterr()
        assert fake_token not in captured.out
        assert auth_header_value not in captured.out
        assert "[REDACTED]" in captured.out

    def test_prepare_diff_summary_end_to_end(self, git_repo):
        # Write source file
        src = git_repo / "app.py"
        src.write_text("def main():\n    pass\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(git_repo), capture_output=True)
        subprocess.run(
            ["git", "commit", "-m", "add app.py"],
            cwd=str(git_repo), capture_output=True,
        )

        patch = FilePatch(
            file_path="app.py",
            original_code_snippet="    pass",
            updated_code_snippet="    print('hello')",
            explanation="Implement main",
        )

        summary = GitWorkspaceManager.prepare_diff_summary(
            repo_path=str(git_repo),
            patches=[patch],
            task_id="e2e-test-id",
        )

        assert summary.branch_name.startswith("agent/task-e2e-test-")
        assert "app.py" in summary.files_changed
        assert summary.lines_added >= 1
        assert summary.lines_deleted >= 1
        assert summary.risk_score == "LOW"
        assert "print('hello')" in summary.unified_diff


# ============================================================================
# 7. APPROVAL NODE & ROUTING TESTS
# ============================================================================

class TestApprovalRouting:
    def test_route_after_approval_approved(self):
        state: AgentState = {
            "approval": ApprovalDecision(approved=True, reviewer="human"),
        }
        assert route_after_approval(state) == "git_commit"

    def test_route_after_approval_rejected(self):
        state: AgentState = {
            "approval": ApprovalDecision(
                approved=False,
                rejection_reason="Needs more tests",
            ),
        }
        assert route_after_approval(state) == "cleanup"

    def test_route_after_approval_missing_defaults_to_cleanup(self):
        state: AgentState = {}
        assert route_after_approval(state) == "cleanup"

    def test_approval_node_interrupt_payload_shape(self):
        """
        Verify the approval_node constructs the correct interrupt payload.
        We test by monkeypatching interrupt to capture the payload.
        """
        from backend.vcs.models import ApprovalDecision

        captured_payload = {}

        # P0-4: approval is fail-closed on a missing patch_hash, so the
        # mocked decision must submit the real one to reach APPROVED - this
        # test's actual point (interrupt payload shape) is unaffected.
        def mock_interrupt(payload):
            captured_payload.update(payload)
            return {"approved": True, "reviewer": "test-reviewer", "patch_hash": payload["patch_hash"]}

        import backend.graph.nodes as nodes_module
        original_interrupt = nodes_module.interrupt

        try:
            nodes_module.interrupt = mock_interrupt

            diff_text = "+new\n-old"
            diff = GitDiffSummary(
                branch_name="agent/task-test",
                files_changed=["app.py"],
                lines_added=3,
                lines_deleted=1,
                unified_diff=diff_text,
                risk_score="LOW",
                risk_reasons=["Standard change."],
                patch_hash=GitWorkspaceManager.compute_patch_hash(diff_text),
            )
            dev_result = DeveloperResult(
                summary="Fix bug",
                changes=[],
                requires_testing=True,
            )

            state: AgentState = {
                "user_message": "Fix the bug",
                "git_diff": diff,
                "developer_result": dev_result,
            }

            output = approval_node(state)

            # Verify payload shape
            assert captured_payload["task"] == "approval_required"
            assert captured_payload["diff"] is not None
            assert captured_payload["diff"]["branch_name"] == "agent/task-test"
            assert captured_payload["developer_result"] is not None
            assert "message" in captured_payload

            # Verify output
            assert output["approval"].approved is True
            assert output["approval"].reviewer == "test-reviewer"
            assert output["approval_status"] == "APPROVED"

        finally:
            nodes_module.interrupt = original_interrupt

    def test_approval_node_boolean_true_decision_fails_closed_without_a_hash(self):
        """
        A bare Python `True` returned from interrupt() (the simplest legacy
        decision shape) becomes ApprovalDecision(approved=True) with no
        patch_hash at all - by construction, it can never carry one. Under
        P0-4's fail-closed integrity check this can therefore never reach
        APPROVED, regardless of the diff; it must be rejected the same way
        any other approval missing a patch_hash is, not silently treated
        as approved (which is what this test previously asserted, and is
        exactly the gap P0-4 closes).
        """
        import backend.graph.nodes as nodes_module
        original_interrupt = nodes_module.interrupt
        try:
            nodes_module.interrupt = lambda payload: True

            diff_text = "+line 1"
            state: AgentState = {
                "user_message": "Test",
                "git_diff": GitDiffSummary(
                    branch_name="agent/task-t",
                    files_changed=["main.py"],
                    unified_diff=diff_text,
                    patch_hash=GitWorkspaceManager.compute_patch_hash(diff_text),
                ),
                "developer_result": DeveloperResult(
                    summary="Test", changes=[], requires_testing=False,
                ),
            }
            output = approval_node(state)
            assert output["approval_status"] == "MISSING_APPROVAL_PATCH_HASH"
            assert output["approval"].approved is False
        finally:
            nodes_module.interrupt = original_interrupt

    def test_approval_node_false_decision(self):
        """Test simple False decision produces REJECTED."""
        import backend.graph.nodes as nodes_module
        original_interrupt = nodes_module.interrupt
        try:
            nodes_module.interrupt = lambda payload: False

            state: AgentState = {
                "user_message": "Test",
                "git_diff": GitDiffSummary(branch_name="agent/task-t"),
                "developer_result": DeveloperResult(
                    summary="Test", changes=[], requires_testing=False,
                ),
            }
            output = approval_node(state)
            assert output["approval_status"] == "REJECTED"
            assert output["approval"].approved is False
        finally:
            nodes_module.interrupt = original_interrupt

    def test_qa_router_pass_routes_to_pass(self):
        """Verify qa_router still returns 'pass' for PASS status (graph maps this to git_prepare)."""
        state: AgentState = {
            "qa_result": QAResult(
                status="PASS",
                issues=[],
                test_cases=[],
                summary="All good.",
            ),
            "revision_count": 0,
        }
        assert qa_router(state) == "pass"


# ============================================================================
# 8. GRAPH COMPILATION TEST
# ============================================================================

class TestGraphCompilation:
    def test_graph_compiles_with_new_topology(self):
        """
        Verify the full LangGraph StateGraph compiles successfully
        with all new nodes and edges.
        """
        from langgraph.checkpoint.memory import MemorySaver
        from backend.graph.runner import _build_graph
        graph = _build_graph(MemorySaver())
        assert graph is not None

        # Verify all node names exist in the compiled graph
        node_names = set(graph.nodes.keys())
        expected_nodes = {
            "router", "planner", "knowledge", "developer", "qa",
            "revision", "git_prepare", "approval", "git_commit", "cleanup",
        }
        # LangGraph may add __start__ / __end__ meta nodes
        for expected in expected_nodes:
            assert expected in node_names, f"Missing node: {expected}"


# ============================================================================
# Cross-repository git leak (run_26511e289d84 investigation)
#
# Root cause: a project workspace that was never `git init`/cloned has no
# .git of its own. Running a bare `git` subprocess with cwd=that_directory
# doesn't fail on that account - git walks up to the nearest ANCESTOR
# repository (in production: this tool's own checkout, since project
# workspaces live under it) and silently operates there instead, exiting
# 0. Confirmed in production: _read_head_content's `git show HEAD:<path>`
# returned this tool's own unrelated 134-line top-level README.md instead
# of the real (much smaller) target file, producing a bogus ~79%
# "deletion" risk score that had nothing to do with what was actually
# written. The same pattern in create_feature_branch/stage_and_commit/
# push_branch would create branches and commits in that unrelated
# repository and could push them to its real remote.
#
# check_patch_scope (backend/qa/pipeline.py) is unaffected by this bug -
# it never shells out to git - and its PASS verdict for that run was very
# likely correct relative to the real (small) file content, which this bug
# had nothing to do with evaluating.
# ============================================================================

class TestGitRepositoryBoundaryLeak:
    def _outer_repo_with_poisoned_file(self, tmp_path):
        """A real git repo (simulating this tool's own checkout) with a
        substantial, unrelated README.md committed at its ROOT - matching
        production exactly: `git show HEAD:<path>` always resolves <path>
        relative to the repository ROOT, regardless of cwd, so a bare
        "README.md" patch.file_path leaks to the ancestor repo's TOP-LEVEL
        file, not anything nested. Also creates an empty "nested/"
        subdirectory (no README.md of its own) to stand in for the
        non-git project workspace."""
        outer = tmp_path / "outer_repo"
        outer.mkdir()
        subprocess.run(["git", "init"], cwd=str(outer), capture_output=True, text=True, check=True)
        subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(outer), capture_output=True, text=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(outer), capture_output=True, text=True)
        (outer / "README.md").write_text("\n".join(f"line {i}" for i in range(134)) + "\n", encoding="utf-8")
        (outer / "nested").mkdir()
        subprocess.run(["git", "add", "."], cwd=str(outer), capture_output=True, text=True, check=True)
        subprocess.run(["git", "commit", "-m", "outer repo content"], cwd=str(outer), capture_output=True, text=True, check=True)
        return outer

    def test_read_head_content_does_not_leak_to_ancestor_repo(self, tmp_path):
        """The exact production bug: a non-git project workspace nested
        inside a real repo must never return that ancestor repo's file."""
        outer = self._outer_repo_with_poisoned_file(tmp_path)
        nested_workspace = outer / "nested"  # has no .git of its own

        content = GitWorkspaceManager._read_head_content(str(nested_workspace), "README.md")
        assert content == ""  # fails closed, never the outer repo's 134-line file

    def test_read_head_content_works_normally_for_a_real_repo(self, tmp_path):
        """Regression guard: a project workspace that IS its own git repo
        must continue to have its HEAD content read normally."""
        repo = tmp_path / "real_repo"
        repo.mkdir()
        subprocess.run(["git", "init"], cwd=str(repo), capture_output=True, text=True, check=True)
        subprocess.run(["git", "config", "user.email", "t@t.com"], cwd=str(repo), capture_output=True, text=True)
        subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), capture_output=True, text=True)
        (repo / "README.md").write_text("real content\n", encoding="utf-8")
        subprocess.run(["git", "add", "."], cwd=str(repo), capture_output=True, text=True, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True, text=True, check=True)

        content = GitWorkspaceManager._read_head_content(str(repo), "README.md")
        assert content == "real content\n"

    def test_create_feature_branch_does_not_leak_to_ancestor_repo(self, tmp_path):
        outer = self._outer_repo_with_poisoned_file(tmp_path)
        original_branch = subprocess.run(
            ["git", "branch", "--show-current"], cwd=str(outer), capture_output=True, text=True, check=True
        ).stdout.strip()
        nested_workspace = outer / "nested"

        result = GitWorkspaceManager.create_feature_branch(str(nested_workspace), "agent/task-should-not-exist")
        assert result is False

        # The ancestor repo's own branch must be completely untouched.
        current_branch = subprocess.run(
            ["git", "branch", "--show-current"], cwd=str(outer), capture_output=True, text=True, check=True
        ).stdout.strip()
        assert current_branch == original_branch
        all_branches = subprocess.run(
            ["git", "branch", "-a"], cwd=str(outer), capture_output=True, text=True, check=True
        ).stdout
        assert "agent/task-should-not-exist" not in all_branches

    def test_stage_and_commit_does_not_leak_to_ancestor_repo(self, tmp_path):
        outer = self._outer_repo_with_poisoned_file(tmp_path)
        original_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(outer), capture_output=True, text=True, check=True
        ).stdout.strip()
        nested_workspace = outer / "nested"
        (nested_workspace / "new_untracked_file.txt").write_text("should never be committed\n", encoding="utf-8")

        result = GitWorkspaceManager.stage_and_commit(str(nested_workspace), "should never happen")
        assert result is False

        # The ancestor repo's HEAD must be completely untouched.
        current_head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=str(outer), capture_output=True, text=True, check=True
        ).stdout.strip()
        assert current_head == original_head

    def test_push_branch_does_not_leak_to_ancestor_repo(self, tmp_path):
        outer = self._outer_repo_with_poisoned_file(tmp_path)
        nested_workspace = outer / "nested"

        result = GitWorkspaceManager.push_branch(str(nested_workspace), "main")
        assert result is False  # fails closed before ever invoking git push

    def test_apply_patches_treats_non_git_workspace_as_new_file_not_ancestor_content(self, tmp_path):
        """End-to-end through apply_patches/prepare_diff_summary: a patch
        against a non-git project workspace must be diffed against ""
        (new file), never the ancestor repo's unrelated committed content -
        this is what previously produced the bogus ~79% deletion risk
        score for a file that was never actually that large."""
        outer = self._outer_repo_with_poisoned_file(tmp_path)
        nested_workspace = outer / "nested"

        patch = FilePatch(
            file_path="README.md",
            original_code_snippet="",
            updated_code_snippet="# New project\n\nGenerated content.\n",
            explanation="Add E2E Test section",
        )

        file_changes = GitWorkspaceManager.apply_patches(str(nested_workspace), [patch])
        original_content, patched_content = file_changes["README.md"]

        # Must NOT be the outer repo's 134-line poisoned content.
        assert original_content == ""
        assert len(original_content.splitlines()) == 0

        _, lines_added, lines_deleted = GitWorkspaceManager.compute_diff(file_changes)
        # A brand-new 3-line file: no deletions at all, not a ~118-line
        # deletion against unrelated ancestor content.
        assert lines_deleted == 0
        assert lines_added == 3
