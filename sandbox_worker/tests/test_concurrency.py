"""Test 34: concurrent requests do not share workspaces. Each request
gets its own worker-generated UUID and directory - fires several requests
in parallel threads and confirms no two runs ever see an overlapping
workspace path, and every run's own file content stays isolated to its
own request."""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from sandbox_worker.docker_exec import ContainerRunResult


def test_concurrent_requests_get_distinct_isolated_workspaces(client, auth_headers):
    seen_workspace_dirs = []
    seen_file_contents = []  # (marker_index_from_filename, content) pairs, appended in completion order

    def fake_run_in_container(workspace_dir, command, soft_timeout=None, hard_timeout=None):
        # list.append is atomic under the GIL, so concurrent threads
        # appending to these two module-level lists is safe without an
        # explicit lock.
        seen_workspace_dirs.append(str(workspace_dir))
        # Read back whatever THIS run's own file says - if two runs ever
        # shared a directory, this would occasionally read a different
        # request's content than the one that wrote it.
        marker_file = list(workspace_dir.glob("marker_*.py"))[0]
        marker_index = int(marker_file.stem.split("_")[1])
        seen_file_contents.append((marker_index, marker_file.read_text()))
        return ContainerRunResult(started=True, timed_out=False, exit_code=0, stdout="1 passed", stderr="", duration_seconds=0.01)

    def make_request(i: int):
        body = {
            "files": [{"path": f"marker_{i}.py", "content": f"RUN_MARKER = {i}\n"}],
            "command": "pytest",
        }
        res = client.post("/execute", json=body, headers=auth_headers)
        return i, res.json()

    # Patched once, outside the thread pool: unittest.mock.patch is not
    # itself safe to enter/exit concurrently from multiple threads on the
    # same target - the patch must be established a single time and then
    # only *read* (never re-entered) by the concurrent requests below.
    with patch("sandbox_worker.app.is_docker_available", return_value=(True, "healthy")), \
         patch("sandbox_worker.app.run_in_container", side_effect=fake_run_in_container):
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(make_request, range(8)))

    run_ids = [r[1]["run_id"] for r in results]
    assert len(set(run_ids)) == len(run_ids), "every request must get a distinct run_id"
    assert len(set(seen_workspace_dirs)) == len(seen_workspace_dirs), "no two runs may share a workspace directory"
    assert len(seen_file_contents) == 8
    for marker_index, content in seen_file_contents:
        assert content == f"RUN_MARKER = {marker_index}\n"
