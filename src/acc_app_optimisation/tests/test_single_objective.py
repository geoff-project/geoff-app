# SPDX-FileCopyrightText: 2020-2026 CERN
# SPDX-FileCopyrightText: 2023-2026 GSI Helmholtzzentrum für Schwerionenforschung
# SPDX-FileNotice: All rights not expressly granted are reserved.
#
# SPDX-License-Identifier: GPL-3.0-or-later OR EUPL-1.2+

# pylint: disable = missing-function-docstring
# pylint: disable = missing-class-docstring
# pylint: disable = redefined-outer-name

"""Tests for `acc_app_optimisation.utils.layouts`."""

from __future__ import annotations

import itertools
import logging
import typing as t
from unittest.mock import Mock

import cernml.coi
import gymnasium.envs.registration
import numpy as np
import pytest
from cernml.optimizers import make, registry
from PyQt5 import QtCore, QtWidgets
from scipy.optimize import LinearConstraint, NonlinearConstraint

from acc_app_optimisation.gui.plot_manager import PlotManager
from acc_app_optimisation.job_control.single_objective import (
    OptJobBuilder,
    SkeletonPoints,
)
from acc_app_optimisation.job_control.single_objective.jobs import (
    FunctionOptimizableJob,
    Signals,
    SingleOptimizableJob,
)
from acc_app_optimisation.utils.bounded import BoundedArray

if t.TYPE_CHECKING:
    from pytestqt.qtbot import QtBot


def make_mock_constraint(shape: tuple[int, ...]) -> NonlinearConstraint:
    rng = np.random.default_rng()
    return NonlinearConstraint(lambda _: rng.uniform(-1.0, 1.0, size=shape), 0.0, 1.0)


@pytest.fixture(scope="module")
def threadpool() -> QtCore.QThreadPool:
    return QtCore.QThreadPool.globalInstance()


@pytest.fixture
def optimizable() -> cernml.coi.SingleOptimizable:
    result = Mock(
        spec=cernml.coi.SingleOptimizable, autospec=cernml.coi.SingleOptimizable
    )
    result.unwrapped = result
    result.metadata = {"render_modes": []}
    result.constraints = [
        make_mock_constraint(shape=()),
        make_mock_constraint(shape=(3,)),
    ]
    result.compute_single_objective.side_effect = np.linalg.norm
    result.optimization_space = gymnasium.spaces.Box(-1.0, 1.0, shape=(3,))
    result.get_initial_params.return_value = result.optimization_space.sample()
    result.return_value = result
    result.objective_name = ""
    result.param_names = []
    result.constraint_names = []
    result.spec = Mock(
        id=f"MockEnv-{id(result)}-v0",
        entry_point=result,
        spec=gymnasium.envs.registration.EnvSpec,
    )
    result.spec.make.return_value = result
    return result


@pytest.mark.parametrize("opt_name", list(registry.keys()))
def test_runner(
    monkeypatch: pytest.MonkeyPatch,
    threadpool: QtCore.QThreadPool,
    optimizable: cernml.coi.SingleOptimizable,
    *,
    opt_name: str,
) -> None:
    assert optimizable.spec is not None
    # Given:
    coi_make = Mock(name="cernml.coi.make", return_value=optimizable)
    monkeypatch.setattr("cernml.coi.make", coi_make)
    coi_spec = Mock("cernml.coi.spec", return_value=optimizable.spec)
    monkeypatch.setattr("cernml.coi.spec", coi_spec)
    recv = Mock()
    job_builder = OptJobBuilder()
    job_builder.problem_id = optimizable.spec.id
    job_builder.optimizer = make(opt_name)
    # Ensure that ExtremumSeeking terminates.
    if hasattr(job_builder.optimizer, "max_calls"):
        t.cast(t.Any, job_builder.optimizer).max_calls = 10
    job_builder.signals.actors_updated.connect(recv.actors_updated)
    job_builder.signals.objective_updated.connect(recv.objective_updated)
    job_builder.signals.constraints_updated.connect(recv.constraints_updated)
    job_builder.signals.optimisation_finished.connect(recv.optimisation_finished)
    # When:
    threadpool.start(job_builder.build_job())
    threadpool.waitForDone()
    # Then:
    assert isinstance(optimizable, Mock)
    assert isinstance(optimizable.spec.make, Mock)
    coi_make.assert_not_called()
    coi_spec.assert_called_once_with(optimizable.spec.id)
    optimizable.spec.make.assert_called_once_with(order_enforce=False)
    optimizable.get_initial_params.assert_called_once_with()
    steps = optimizable.compute_single_objective.call_count
    assert steps >= 5


@pytest.mark.parametrize(
    ("param_names", "expected"),
    [
        ([], ("Actor 1", "Actor 2", "Actor 3")),
        (["a", "b", "c"], ("a", "b", "c")),
        (["a", "b"], ("Actor 1", "Actor 2", "Actor 3")),
        (["a", "b", "c", "d"], ("Actor 1", "Actor 2", "Actor 3")),
    ],
)
def test_param_names_match_param_count(
    optimizable: cernml.coi.SingleOptimizable,
    *,
    param_names: list[str],
    expected: tuple[str, ...],
) -> None:
    # Given:
    optimizable.param_names = param_names
    job = SingleOptimizableJob(
        token_source=cernml.coi.cancellation.TokenSource(),
        signals=Signals(),
        problem=optimizable,
        optimizer=make("COBYLA"),
    )
    # When:
    names = job.get_param_names()
    # Then:
    assert names == expected


POINTS = (100.0, 200.0, 300.0)


@pytest.fixture
def function_optimizable() -> cernml.coi.FunctionOptimizable:
    result = Mock(spec=cernml.coi.FunctionOptimizable)
    result.unwrapped = result
    result.metadata = {"render_modes": []}
    result.constraints = []
    space = gymnasium.spaces.Box(-1.0, 1.0, shape=(2,))
    result.get_optimization_space.return_value = space
    result.get_initial_params.side_effect = lambda _: space.sample()
    result.compute_function_objective.side_effect = lambda _, x: float(
        np.linalg.norm(x)
    )
    result.get_param_function_names.return_value = []
    result.get_objective_function_name.return_value = ""
    result.spec = Mock(
        id=f"MockFuncEnv-{id(result)}-v0", spec=gymnasium.envs.registration.EnvSpec
    )
    return result


def make_function_job(
    problem: Mock,
    events: list[tuple[t.Any, ...]],
    token_source: cernml.coi.cancellation.TokenSource,
) -> FunctionOptimizableJob:
    """Build a job that logs problem calls and signals into *events*."""
    get_x0 = problem.get_initial_params.side_effect
    evaluate = problem.compute_function_objective.side_effect

    def _get_x0(point: float) -> np.ndarray:
        events.append(("x0", point))
        return get_x0(point)

    def _evaluate(point: float, params: np.ndarray) -> float:
        events.append(("eval", point))
        return evaluate(point, params)

    problem.get_initial_params.side_effect = _get_x0
    problem.compute_function_objective.side_effect = _evaluate
    signals = Signals()
    signals.new_optimisation_started.connect(lambda _: events.append(("started",)))
    signals.new_skeleton_point_selected.connect(
        lambda point: events.append(("point", point))
    )
    signals.step_started.connect(lambda _: events.append(("step",)))
    optimizer = make("COBYLA")
    t.cast(t.Any, optimizer).maxfun = 5
    return FunctionOptimizableJob(
        token_source=token_source,
        signals=signals,
        problem=problem,
        optimizer=optimizer,
        skeleton_points=SkeletonPoints(POINTS),
    )


def test_function_job_fetches_x0_lazily(function_optimizable: Mock) -> None:
    # Given:
    events: list[tuple[t.Any, ...]] = []
    token_source = cernml.coi.cancellation.TokenSource()
    job = make_function_job(function_optimizable, events, token_source)
    # When:
    events_after_init = list(events)
    job.run()
    # Then:
    assert events_after_init == []
    calls = [e for e in events if e[0] in ("x0", "eval")]
    assert [key for key, _ in itertools.groupby(calls)] == [
        (kind, point) for point in POINTS for kind in ("x0", "eval")
    ]
    # Hosts that track the cycle time rely on the skeleton point being
    # selected after the optimization start and before the first step,
    # e.g. the LSA hooks of the CERN and GSI GUIs.
    started = events.index(("started",))
    first_step = events.index(("step",))
    assert ("point", POINTS[0]) in events[started:first_step]


def test_function_job_resets_only_reached_points(function_optimizable: Mock) -> None:
    # Given:
    events: list[tuple[t.Any, ...]] = []
    token_source = cernml.coi.cancellation.TokenSource()
    job = make_function_job(function_optimizable, events, token_source)
    evaluate = function_optimizable.compute_function_objective.side_effect

    def _evaluate_and_stop(point: float, params: np.ndarray) -> float:
        if point == POINTS[1] and not token_source.token.cancellation_requested:
            function_optimizable.compute_function_objective.side_effect = evaluate
            token_source.cancel()
        return evaluate(point, params)

    function_optimizable.compute_function_objective.side_effect = _evaluate_and_stop
    job.run()
    assert ("x0", POINTS[2]) not in events
    events.clear()
    # When:
    job.reset()
    # Then:
    assert [e for e in events if e[0] == "eval"] == [("eval", p) for p in POINTS[:2]]


def test_function_job_reset_without_reached_points(function_optimizable: Mock) -> None:
    # Given:
    bad_x0 = np.array([[1.0, 2.0]])
    function_optimizable.get_initial_params.side_effect = lambda _: bad_x0
    events: list[tuple[t.Any, ...]] = []
    token_source = cernml.coi.cancellation.TokenSource()
    job = make_function_job(function_optimizable, events, token_source)
    job.run()
    events.clear()
    # When:
    text = job.format_reset_point()
    job.reset()
    # Then:
    assert "nothing to reset" in text
    assert [e for e in events if e[0] == "eval"] == []


def test_function_job_rejects_changing_shape(function_optimizable: Mock) -> None:
    # Given:
    small = gymnasium.spaces.Box(-1.0, 1.0, shape=(2,))
    large = gymnasium.spaces.Box(-1.0, 1.0, shape=(3,))
    spaces = {POINTS[0]: small, POINTS[1]: large, POINTS[2]: small}
    function_optimizable.get_optimization_space.side_effect = spaces.__getitem__

    def _get_x0(point: float) -> np.ndarray:
        return spaces[point].sample()

    function_optimizable.get_initial_params.side_effect = _get_x0
    events: list[tuple[t.Any, ...]] = []
    token_source = cernml.coi.cancellation.TokenSource()
    job = make_function_job(function_optimizable, events, token_source)
    job._signals.optimisation_failed.connect(  # pylint: disable=protected-access
        lambda exc: events.append(("failed", str(exc)))
    )
    # When:
    job.run()
    # Then:
    assert ("eval", POINTS[1]) not in events
    [(_, message)] = [e for e in events if e[0] == "failed"]
    assert "t=200 ms" in message
    assert "same shape" in message
    # A reset must not write to the rejected point either.
    events.clear()
    job.reset()
    assert [e for e in events if e[0] == "eval"] == [("eval", POINTS[0])]


def test_function_job_rejects_changing_x0_shape(function_optimizable: Mock) -> None:
    # Given:
    get_x0 = function_optimizable.get_initial_params.side_effect

    def _get_x0(point: float) -> np.ndarray:
        # The optimization space keeps its shape, only x0 changes.
        return np.zeros(3) if point == POINTS[1] else get_x0(point)

    function_optimizable.get_initial_params.side_effect = _get_x0
    events: list[tuple[t.Any, ...]] = []
    token_source = cernml.coi.cancellation.TokenSource()
    job = make_function_job(function_optimizable, events, token_source)
    job._signals.optimisation_failed.connect(  # pylint: disable=protected-access
        lambda exc: events.append(("failed", str(exc)))
    )
    # When:
    job.run()
    # Then:
    assert ("eval", POINTS[1]) not in events
    [(_, message)] = [e for e in events if e[0] == "failed"]
    assert "x0 at t=200 ms" in message
    events.clear()
    job.reset()
    assert [e for e in events if e[0] == "eval"] == [("eval", POINTS[0])]


def test_function_job_rejects_shape_at_first_point(function_optimizable: Mock) -> None:
    # Given:
    function_optimizable.get_initial_params.side_effect = lambda _: np.zeros(3)
    events: list[tuple[t.Any, ...]] = []
    token_source = cernml.coi.cancellation.TokenSource()
    job = make_function_job(function_optimizable, events, token_source)
    # When:
    job.run()
    run_events = list(events)
    events.clear()
    text = job.format_reset_point()
    job.reset()
    # Then:
    assert not [e for e in run_events if e[0] == "eval"]
    assert "nothing to reset" in text
    assert not [e for e in events if e[0] == "eval"]


def make_constraint_job(
    optimizable: Mock, constraints: list[t.Any], names: list[str]
) -> tuple[SingleOptimizableJob, Mock]:
    """Build a job for *optimizable* that records its signals."""
    optimizable.constraints = constraints
    optimizable.constraint_names = names
    signals = Signals()
    recv = Mock()
    signals.constraint_names_updated.connect(recv.constraint_names_updated)
    signals.constraints_updated.connect(recv.constraints_updated)
    job = SingleOptimizableJob(
        token_source=cernml.coi.cancellation.TokenSource(),
        signals=signals,
        problem=optimizable,
        optimizer=make("COBYLA"),
    )
    return job, recv


LINEAR_2X3 = LinearConstraint(np.ones((2, 3)), 0.0, 1.0)
VECTOR_FUN_SCALAR_BOUNDS = NonlinearConstraint(lambda x: x, 0.0, 1.0)
VECTOR_FUN_ARRAY_BOUNDS = NonlinearConstraint(
    lambda x: x, [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]
)
SCALAR_FUN = NonlinearConstraint(lambda x: x[0], 0.0, 1.0)


@pytest.mark.parametrize(
    ("constraints", "names", "names_before", "names_after"),
    [
        pytest.param(
            [SCALAR_FUN, SCALAR_FUN],
            [],
            ("Constraint 1", "Constraint 2"),
            ("Constraint 1", "Constraint 2"),
            id="scalars",
        ),
        pytest.param(
            [LINEAR_2X3, SCALAR_FUN],
            [],
            ("Constraint 1[0]", "Constraint 1[1]", "Constraint 2"),
            ("Constraint 1[0]", "Constraint 1[1]", "Constraint 2"),
            id="linear",
        ),
        pytest.param(
            [VECTOR_FUN_ARRAY_BOUNDS],
            ["v"],
            ("v[0]", "v[1]", "v[2]"),
            ("v[0]", "v[1]", "v[2]"),
            id="array-bounds",
        ),
        pytest.param(
            [SCALAR_FUN, VECTOR_FUN_SCALAR_BOUNDS],
            ["s", "v"],
            ("s", "v"),
            ("s", "v[0]", "v[1]", "v[2]"),
            id="scalar-bounds",
        ),
        pytest.param(
            [SCALAR_FUN, VECTOR_FUN_SCALAR_BOUNDS],
            ["s", "v0", "v1", "v2"],
            ("Constraint 1", "Constraint 2"),
            ("s", "v0", "v1", "v2"),
            id="scalar-bounds-name-per-value",
        ),
    ],
)
def test_constraint_names_per_value(
    optimizable: Mock,
    caplog: pytest.LogCaptureFixture,
    *,
    constraints: list[t.Any],
    names: list[str],
    names_before: tuple[str, ...],
    names_after: tuple[str, ...],
) -> None:
    # Given:
    caplog.set_level(logging.WARNING)
    job, recv = make_constraint_job(optimizable, constraints, names)
    assert job.get_constraint_names() == names_before
    # When:
    job._env_callback(np.array([0.1, 0.2, 0.3]))
    # Then:
    assert job.get_constraint_names() == names_after
    if names_after == names_before:
        recv.constraint_names_updated.assert_not_called()
    else:
        recv.constraint_names_updated.assert_called_once_with(names_after)
    [(_, bounded)] = [c.args for c in recv.constraints_updated.call_args_list]
    assert bounded.values.shape == (1, len(names_after))
    assert bounded.lower.shape == bounded.upper.shape == (len(names_after),)
    # All names here are valid. Before the first step, the sizes are
    # only guessed, so names that only fit the measured sizes must
    # not cause a warning either.
    assert "constraint names" not in caplog.text


def test_constraint_bounds_broadcast_per_constraint(optimizable: Mock) -> None:
    # Given:
    job, recv = make_constraint_job(
        optimizable, [VECTOR_FUN_SCALAR_BOUNDS, VECTOR_FUN_ARRAY_BOUNDS], []
    )
    # When:
    job._env_callback(np.array([0.1, 0.2, 0.3]))
    # Then:
    [(_, bounded)] = [c.args for c in recv.constraints_updated.call_args_list]
    assert list(bounded.lower) == 6 * [0.0]
    assert list(bounded.upper) == [1.0, 1.0, 1.0, 1.0, 2.0, 3.0]


def test_bad_constraint_names_fall_back_to_defaults(
    optimizable: Mock, caplog: pytest.LogCaptureFixture
) -> None:
    # Given:
    job, _ = make_constraint_job(optimizable, [LINEAR_2X3], ["a", "b", "c"])
    # When:
    with caplog.at_level(logging.WARNING):
        names = job.get_constraint_names()
    # Then:
    assert names == ("Constraint 1[0]", "Constraint 1[1]")
    assert "got 3 constraint names for 1 constraints with 2 values" in caplog.text


def test_constraint_with_wrong_number_of_values_fails(optimizable: Mock) -> None:
    # Given:
    bad = NonlinearConstraint(lambda x: x, [0.0, 0.0], [1.0, 1.0])
    job, _ = make_constraint_job(optimizable, [bad], [])
    # Then:
    with pytest.raises(ValueError, match="constraint 1 returned 3 values"):
        job._env_callback(np.array([0.1, 0.2, 0.3]))
    # The check runs before logging, so the logs keep equal lengths.
    assert [
        len(job.objectives_log),
        len(job.actions_log),
        len(job.constraints_log),
    ] == [0, 0, 0]


def test_constraint_changing_number_of_values_fails(optimizable: Mock) -> None:
    # Given:
    sizes = iter([3, 2])
    shrinking = NonlinearConstraint(lambda x: x[: next(sizes)], 0.0, 1.0)
    job, _ = make_constraint_job(optimizable, [shrinking], [])
    job._env_callback(np.array([0.1, 0.2, 0.3]))
    # Then:
    with pytest.raises(ValueError, match=r"changed from \[3\] to \[2\]"):
        job._env_callback(np.array([0.1, 0.2, 0.3]))
    # Only the first step was logged.
    assert [
        len(job.objectives_log),
        len(job.actions_log),
        len(job.constraints_log),
    ] == [1, 1, 1]


def test_plot_manager_renames_constraints(qtbot: QtBot) -> None:
    # Given:
    mdi = QtWidgets.QMdiArea()
    qtbot.addWidget(mdi)
    plot_manager = PlotManager(mdi)
    plot_manager.reset_default_plots(
        objective_name="", actor_names=(), constraint_names=("old",)
    )
    data = BoundedArray(values=np.zeros((1, 1)), lower=np.zeros(1), upper=np.ones(1))
    plot_manager.set_constraints_curve_data(np.arange(1), data)
    # When:
    plot_manager.set_constraint_names(("new",))
    plot_manager.set_constraints_curve_data(np.arange(1), data)
    # Then:
    items = plot_manager._constraints_plot.getPlotItem().items
    assert [item.name() for item in items] == ["new", None, None]
