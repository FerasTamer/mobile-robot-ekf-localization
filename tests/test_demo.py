import pybullet as p
import pytest

from amr.mission import LocalizationMode, MissionConfig
from demo import Visualizer, parse_args, run_demo

CONFIG = MissionConfig(laps=1, max_time=3.0)


def _closing_after(visualizer: Visualizer, steps: int, then):
    """on_step that behaves like a user closing the window after ``steps`` steps."""
    count = {"n": 0}

    def on_step(view):
        count["n"] += 1
        if count["n"] == steps:
            p.disconnect(view.world.client)
        then(view)

    return on_step


def test_closing_the_window_during_drawing_ends_the_demo_quietly():
    visualizer = Visualizer(CONFIG, "EKF", real_time_factor=1e6)
    on_step = _closing_after(visualizer, 5, visualizer.on_step)
    assert run_demo(CONFIG, LocalizationMode.EKF, 0, visualizer, gui=False, on_step=on_step) is None


def test_closing_the_window_before_a_physics_call_ends_the_demo_quietly():
    visualizer = Visualizer(CONFIG, "EKF", real_time_factor=1e6)

    def draw_then_close(view):
        visualizer.on_step(view)
        p.disconnect(view.world.client)  # the next physics step hits a closed server

    assert run_demo(CONFIG, LocalizationMode.EKF, 0, visualizer, gui=False, on_step=draw_then_close) is None


def test_demo_runs_to_the_end_when_the_window_stays_open():
    visualizer = Visualizer(CONFIG, "EKF", real_time_factor=1e6)
    result = run_demo(CONFIG, LocalizationMode.EKF, 0, visualizer, gui=False)
    assert result is not None and len(result.time) > 0


def test_unrelated_pybullet_errors_are_not_hidden():
    visualizer = Visualizer(CONFIG, "EKF", real_time_factor=1e6)

    def broken(view):
        visualizer.on_step(view)
        p.getJointInfo(view.world.robot, 999, physicsClientId=view.world.client)  # bad joint, window open

    with pytest.raises(p.error):
        run_demo(CONFIG, LocalizationMode.EKF, 0, visualizer, gui=False, on_step=broken)


def test_non_positive_speed_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(["--speed", "0"])
