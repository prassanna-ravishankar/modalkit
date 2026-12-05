"""Default stderr behavior exercised in fresh processes, without shared logger state."""

import os
import re
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("controls", "colored"),
    [({}, False), ({"FORCE_COLOR": "1"}, True), ({"FORCE_COLOR": "1", "NO_COLOR": "1"}, False)],
    ids=["non-tty", "force-color", "no-color-wins"],
)
def test_default_stderr_timestamp_and_color(controls, colored, tmp_path, monkeypatch):
    # A developer IDE or CI runner must not change this deliberately non-TTY scenario.
    monkeypatch.setenv("CI", "true")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("PYCHARM_HOSTED", "1")
    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("LOGURU_") and key not in {"NO_COLOR", "FORCE_COLOR", "TERM", "CI", "PYCHARM_HOSTED"}
    }
    env.update(controls, TERM="dumb")
    result = subprocess.run(  # noqa: S603 - fixed script, current interpreter, no shell or external input.
        [sys.executable, "-I", "-c", 'from loguru import logger; logger.info("modalkit-default-probe")'],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    assert result.stdout == ""
    assert ("\x1b[" in result.stderr) is colored
    plain = re.sub(r"\x1b\[[0-9;]*m", "", result.stderr)
    # Assert shape and timezone presence, never the current time or local timezone value.
    assert re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} [+-]\d{2}:\d{2} \|", plain)
    assert "INFO" in plain
    assert plain.rstrip().endswith("modalkit-default-probe")
