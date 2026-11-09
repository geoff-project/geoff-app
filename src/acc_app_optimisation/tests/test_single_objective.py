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

import typing as t
from unittest.mock import Mock

import cernml.coi
import gymnasium.envs.registration
import numpy as np
import pytest
from cernml.optimizers import make, registry
from PyQt5 import QtCore
from scipy.optimize import NonlinearConstraint

from acc_app_optimisation.job_control.single_objective import OptJobBuilder
from acc_app_optimisation.job_control.single_objective.jobs import (
    Signals,
    SingleOptimizableJob,
)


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
