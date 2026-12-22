import sys

from rollouts import launch


def test_each_worker_gets_its_own_shard_and_the_shared_arguments():
    cmds = launch.worker_commands(["--tasks", "0-3"], workers=2)
    assert [c[-1] for c in cmds] == ["0/2", "1/2"]
    assert all(c[:5] == [sys.executable, "-m", "rollouts.run_rollouts", "--tasks", "0-3"] for c in cmds)


def test_failed_workers_are_reported_after_the_others_finish(tmp_path):
    marker = tmp_path / "ok"
    cmds = [[sys.executable, "-c", "print('boom'); raise SystemExit(3)"],
            [sys.executable, "-c", f"open({str(marker)!r}, 'w').close()"]]
    failed = launch.run_all(cmds, tmp_path / "logs", stagger=0, poll=0.05)
    assert failed == [0]
    assert marker.exists()
    assert "boom" in (tmp_path / "logs" / "worker0.log").read_text()
