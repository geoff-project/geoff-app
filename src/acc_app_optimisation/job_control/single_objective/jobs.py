# SPDX-FileCopyrightText: 2020-2026 CERN
# SPDX-FileCopyrightText: 2023-2026 GSI Helmholtzzentrum für Schwerionenforschung
# SPDX-FileNotice: All rights not expressly granted are reserved.
#
# SPDX-License-Identifier: GPL-3.0-or-later OR EUPL-1.2+

from __future__ import annotations

import traceback
import typing as t
from dataclasses import dataclass
from logging import getLogger

import cernml.optimizers as opt
import gymnasium as gym
import numpy as np
from cernml.coi import FunctionOptimizable, SingleOptimizable, cancellation
from cernml.mpl_utils import iter_matplotlib_figures
from PyQt5 import QtCore

from ...envs import Metadata
from ...utils.bounded import BoundedArray
from ...utils.typecheck import AnyOptimizable
from ..base import BenignCancelledError, Job, catching_exceptions
from . import constraints
from .skeleton_points import SkeletonPoints

if t.TYPE_CHECKING:
    from collections.abc import Iterable

LOG = getLogger(__name__)


class BadInitialPoint(Exception):
    """The initial point has not the correct shape or type."""


class BadResetPoint(Exception):
    """The reset point has not the correct shape or type."""


@dataclass(frozen=True)
class PreOptimizationMetadata:
    """Message object that provides information just before optimization.

    Attributes:
        problem_id: The registered name of the optimization problem that
            is being optimized.
        objective_name: The physical meaning of the objective function,
            e.g. a device name.
        param_names: The physical meaning of each parameter, e.g. a
            device name.
        constraint_names: The physical meaning of each constraint, e.g.
            a device name.
        max_function_evaluations: A parameter configured on the
            optimization algorithm that limits the number of function
            evaluations. `None` if there is no limit or no limit could
            be found (e.g. because GeOFF does not know the parameter's
            name).
    """

    problem_id: str
    objective_name: str
    param_names: tuple[str, ...]
    constraint_names: tuple[str, ...]
    max_function_evaluations: int | None


@dataclass(frozen=True)
class PreStepMetadata:
    """Message object that provides info right before a step happens.

    Attributes:
        action: The next action sent to the optimization problem.
        final_step: False during optimization. True for the final
            evaluation of :math:`f(x^*)` after optimization.
    """

    action: np.ndarray
    final_step: bool


class Signals(QtCore.QObject):
    """Signals emitted by `OptJob`.

    Attributes:
        new_optimisation_started:
            Emitted before optimization starts, but after *x₀* has been
            extracted via `AnyOptimizable.get_initial_params()`.
        step_started:
            Emitted right before evaluation of
            `SingleOptimizable.compute_single_objective()` and
            `FunctionOptimizable.compute_function_objective()`.
        new_skeleton_point_selected:
            Emitted whenever `FunctionOptimizableJob` switches to a new
            skeleton point. This happens while extracting *x₀*, during
            optimization and while resetting.
        actors_updated:
            Emitted at the end of an optimization step. First parameter
            is an array of shape :math:`(N,)` with all iteration indices
            as X coordinates, second parameter is a 2D array of shape
            :math:`(N, A)` with the history of all actions send to the
            optimization problem.
        constraints_updated:
            Emitted at the end of an optimization step, together with
            *actors_updated*, but only if the optimization problem
            defines any constraints. Contains the bounds and current
            values of all constraints in a similar format to
            *actors_updated*, but with a `BoundedArray` wrapping around
            the Y coordinates. There is one column per constraint
            *value*, so a constraint whose function returns an array
            contributes one column per element.
        constraint_names_updated:
            Emitted at most once per job, during the first step, if
            evaluating the constraints revealed a number of values that
            the names in *new_optimisation_started* could not account
            for. This happens for a `~scipy.optimize.NonlinearConstraint`
            with scalar bounds whose function returns an array. Carries
            the corrected names, one per column of
            *constraints_updated*, and arrives before the first
            *constraints_updated*.
        objective_updated:
            Emitted at the end of an optimization step, together with
            *actors_updated*. Contains the history of the objective
            function values. Similar format to *actors_updated*, but the
            second parameter is a 1D array of shape :math:`(N,)`.
        optimisation_finished:
            Emitted at the end of optimization. The Boolean argument is
            True if optimization ran until completion, False if it was
            cancelled by the user.
        optimisation_failed:
            Emitted after optimization ended irregularly through an
            exception *other than*
            `cernml.coi.cancellation.CancelledError`.
    """

    new_optimisation_started = QtCore.pyqtSignal(PreOptimizationMetadata)
    step_started = QtCore.pyqtSignal(PreStepMetadata)
    new_skeleton_point_selected = QtCore.pyqtSignal(float)
    objective_updated = QtCore.pyqtSignal(np.ndarray, np.ndarray)
    actors_updated = QtCore.pyqtSignal(np.ndarray, np.ndarray)
    constraints_updated = QtCore.pyqtSignal(np.ndarray, BoundedArray)
    constraint_names_updated = QtCore.pyqtSignal(tuple)
    optimisation_finished = QtCore.pyqtSignal(bool)
    optimisation_failed = QtCore.pyqtSignal(traceback.TracebackException)


class OptJob(Job):
    """Common logic of all optimizations.

    This is a code-sharing base class of `SingleOptimizableJob` and
    `FunctionOptimizableJob`.
    """

    wrapped_constraints: list[constraints.CachedNonlinearConstraint]
    problem: AnyOptimizable

    def __init__(
        self,
        *,
        token_source: cancellation.TokenSource,
        signals: Signals,
        problem: AnyOptimizable,
        optimizer: opt.Optimizer,
    ) -> None:
        super().__init__(token_source)
        self.optimizer = optimizer
        self.problem = problem
        self.wrapped_constraints = [
            constraints.CachedNonlinearConstraint.from_any_constraint(c)
            for c in problem.constraints
        ]
        # Number of values that each constraint contributes. Guessed
        # from the bounds here, measured in the first step.
        guesses = [
            _guess_constraint_size(self.problem_id, i, c)
            for i, c in enumerate(problem.constraints, 1)
        ]
        self._constraint_sizes = [size for size, _ in guesses]
        self._constraint_sizes_known = all(known for _, known in guesses)
        self._constraint_sizes_measured = False
        self._signals = signals
        self.objectives_log: list[float] = []
        self.actions_log: list[np.ndarray] = []
        self.constraints_log: list[np.ndarray] = []

    @property
    def optimizer_id(self) -> str:
        """The name of the optimization algorithm."""
        optimizer = self.optimizer
        spec: opt.OptimizerSpec | None = getattr(optimizer, "spec", None)
        if spec:
            return spec.name
        return _get_any_obj_repr(optimizer)

    @property
    def problem_id(self) -> str:
        """The name of the optimization problem."""
        problem = self.problem.unwrapped
        spec: gym.envs.registration.EnvSpec | None = getattr(problem, "spec", None)
        if spec:
            return spec.id
        return _get_any_obj_repr(problem)

    def get_optimization_space(self) -> gym.spaces.Box:
        """Extract the optimization space from the problem."""
        raise NotImplementedError

    def compute_loss(self, normalized_action: np.ndarray) -> float:
        """Extract the optimization space from the problem."""
        raise NotImplementedError

    def run_optimization(self) -> None:
        """The implementation of the optimization procedure."""
        raise NotImplementedError

    def reset(self) -> None:
        """Evaluate the problem at x_i for single optimizable and x_0 for function optimizable."""
        raise NotImplementedError

    def get_param_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    def get_constraint_names(self) -> tuple[str, ...]:
        """Read the problem's constraint names or supply defaults.

        The tuple returned by this function has one name per constraint
        *value*, i.e. per column of *constraints_updated*. A problem
        may give either one name per constraint (a constraint with
        several values then gets one name per element, e.g. ``name[0]``,
        ``name[1]``) or one name per value. Any other number of names
        is replaced with generic names and a warning.

        Before the first step, the number of values of a nonlinear
        constraint with scalar bounds is only a guess (one). See
        `Signals.constraint_names_updated`.
        """
        names = tuple(getattr(self.problem, "constraint_names", ()))
        sizes = self._constraint_sizes
        if len(names) == sum(sizes):
            return names
        if len(names) != len(sizes):
            # Before the first step, a mismatch may only mean that the
            # guessed sizes are wrong. Warn only once they are reliable.
            sizes_reliable = (
                self._constraint_sizes_known or self._constraint_sizes_measured
            )
            if names and sizes_reliable:
                LOG.warning(
                    "%s: got %d constraint names for %d constraints with %d "
                    "values, using generic names",
                    self.problem_id,
                    len(names),
                    len(sizes),
                    sum(sizes),
                )
            names = tuple(f"Constraint {i}" for i in range(1, 1 + len(sizes)))
        return tuple(
            name if size == 1 else f"{name}[{j}]"
            for name, size in zip(names, sizes, strict=True)
            for j in range(size)
        )

    def get_objective_name(self) -> str:
        raise NotImplementedError

    @QtCore.pyqtSlot()
    def run(self) -> None:
        """Implementation of `QRunnable.run()`."""
        with catching_exceptions(
            "optimization",
            LOG,
            token_source=self._token_source,
            on_success=lambda: self._signals.optimisation_finished.emit(True),
            on_cancel=lambda: self._signals.optimisation_finished.emit(False),
            on_exception=self._signals.optimisation_failed.emit,
        ):
            self.run_optimization()

    def _env_callback(self, action: np.ndarray, final_step: bool = False) -> float:
        """The callback function provided to BaseOptimizer.solve().

        Args:
            action: The next evaluation point suggested by the
                optimization algorithm.
            final_step: Usually False. Subclasses should pass True for
                the final evaluation :math:`f(x^*)`. This is used to
                emit the `~Signals.step_started` signal.
        """
        if self._token_source.token.cancellation_requested:
            raise BenignCancelledError
        # Yield at least once per optimization step. This releases
        # Python's Global Interpreter Lock (GIL) and gives the main
        # thread a chance to process GUI events.
        QtCore.QThread.yieldCurrentThread()
        # Clip parameters into the valid range – COBYLA might otherwise go
        # out-of-bounds.
        opt_space = self.get_optimization_space()
        action = np.clip(action, opt_space.low, opt_space.high)
        self._signals.step_started.emit(PreStepMetadata(action.copy(), final_step))
        # Calculate loss function.
        loss = self.compute_loss(action.copy())
        assert np.ndim(loss) == 0, "non-scalar loss"
        if self.wrapped_constraints:
            values_per_constraint = [
                np.ravel(np.asanyarray(constraint.fun(action)))
                for constraint in self.wrapped_constraints
            ]
            for constraint in self.wrapped_constraints:
                constraint.clear_cache()
            self._check_constraint_sizes([len(v) for v in values_per_constraint])
            constraints_values = all_into_flat_array(values_per_constraint)
        # Log inputs and outputs. Only adjust the logs after all user
        # functions have been called. Otherwise, we risk unequal lengths
        # between the log arrays.
        self.actions_log.append(action.flatten())
        self.objectives_log.append(loss)
        if self.wrapped_constraints:
            self.constraints_log.append(constraints_values)
        self._emit_all_signals()
        self._render_env()
        # Clear all constraint caches.
        return loss

    def _emit_all_signals(self) -> None:
        iterations = np.arange(len(self.objectives_log))
        self._signals.objective_updated.emit(iterations, np.array(self.objectives_log))
        self._signals.actors_updated.emit(iterations, np.array(self.actions_log))
        if self.wrapped_constraints:
            self._signals.constraints_updated.emit(
                iterations,
                BoundedArray(
                    values=np.array(self.constraints_log),
                    lower=self._flat_constraint_bounds("lb"),
                    upper=self._flat_constraint_bounds("ub"),
                ),
            )

    def _check_constraint_sizes(self, sizes: list[int]) -> None:
        """Compare the number of values of each constraint with the guess.

        The first call replaces the guess from the bounds with *sizes*.
        If that changes the constraint names, it also emits
        `~Signals.constraint_names_updated`. Later calls only check
        that no constraint changed its number of values.

        Raises:
            ValueError: if a constraint returned a different number of
                values than it has bounds, or than in an earlier step.
        """
        expected = self._constraint_sizes
        if self._constraint_sizes_measured:
            if sizes != expected:
                raise ValueError(
                    f"{self.problem_id}: number of values per constraint "
                    f"changed from {expected} to {sizes}"
                )
            return
        for i, (constraint, guess, size) in enumerate(
            zip(self.wrapped_constraints, expected, sizes, strict=False), 1
        ):
            bounds_size = np.broadcast(constraint.lb, constraint.ub).size
            if size != guess and bounds_size != 1:
                raise ValueError(
                    f"{self.problem_id}: constraint {i} returned {size} "
                    f"values, but has {guess} bounds"
                )
        if sizes == expected:
            self._constraint_sizes_measured = True
            return
        names_before = self.get_constraint_names()
        self._constraint_sizes = list(sizes)
        self._constraint_sizes_measured = True
        names_after = self.get_constraint_names()
        if names_after != names_before:
            self._signals.constraint_names_updated.emit(names_after)

    def _flat_constraint_bounds(self, which: t.Literal["lb", "ub"]) -> np.ndarray:
        """One bound per constraint value, scalar bounds broadcast."""
        return all_into_flat_array(
            np.broadcast_to(np.ravel(getattr(constraint, which)), (size,))
            for constraint, size in zip(
                self.wrapped_constraints, self._constraint_sizes, strict=True
            )
        )

    def _render_env(self) -> None:
        if "matplotlib_figures" not in Metadata(self.problem).render_modes:
            return
        figures = self.problem.render()
        # `draw()` refreshes the figures immediately on this thread. Do
        # not use `draw_idle()`: it postpones drawing until the next
        # time the (main thread) event loop runs. This leads to a race
        # condition between the main thread drawing the figures and this
        # thread modifying them.
        for _, figure in iter_matplotlib_figures(figures):
            QtCore.QThread.yieldCurrentThread()
            figure.canvas.draw()


class SingleOptimizableJob(OptJob):
    """Job that optimizes `SingleOptimizable` problems."""

    problem: SingleOptimizable

    def __init__(
        self,
        *,
        token_source: cancellation.TokenSource,
        signals: Signals,
        problem: SingleOptimizable,
        optimizer: opt.Optimizer,
    ) -> None:
        super().__init__(
            token_source=token_source,
            signals=signals,
            problem=problem,
            optimizer=optimizer,
        )
        unvalidated_xi = self.problem.get_initial_params()
        try:
            self.x_i = validate_xi(unvalidated_xi)
        except BadResetPoint:
            LOG.warning("xi=%r", unvalidated_xi)

    def reset(self) -> None:
        with catching_exceptions(
            "reset",
            LOG,
            token_source=self._token_source,
            on_success=lambda: self._signals.optimisation_finished.emit(True),
            on_cancel=lambda: self._signals.optimisation_finished.emit(False),
            on_exception=self._signals.optimisation_failed.emit,
        ):
            LOG.info("start reset of %s using %s", self.problem_id, self.optimizer_id)
            self._env_callback(self.x_i)

    def format_reset_point(self, choice: int) -> str:
        values = self.actions_log[choice]
        return "\n".join(map("{}:\t{}".format, self.get_param_names(), values))

    def set_reset_point(self, choice: int) -> None:
        try:
            self.unvalidated_xi = self.actions_log[choice]
        except IndexError:
            LOG.warning("choice=%r", choice)
            raise
        try:
            self.x_i = validate_xi(self.unvalidated_xi)
            self.reset_points = self.format_reset_point(choice)
            print(
                f"Paramter x_i changed to {self.reset_points} with choice integer {choice}"
            )
            LOG.debug(
                "reset point changed to iteration: %s, with actor parameters: %s",
                choice,
                self.reset_points,
            )
        except (BadResetPoint, IndexError):
            LOG.warning("xi=%r", self.unvalidated_xi)
            raise

    def get_optimization_space(self) -> gym.spaces.Box:
        return self.problem.optimization_space

    def compute_loss(self, normalized_action: np.ndarray) -> float:
        return self.problem.compute_single_objective(normalized_action)

    def run_optimization(self) -> None:
        LOG.info(
            "start optimization of %s using %s", self.problem_id, self.optimizer_id
        )
        self._signals.new_optimisation_started.emit(
            PreOptimizationMetadata(
                problem_id=self.problem_id,
                objective_name=self.get_objective_name(),
                param_names=self.get_param_names(),
                constraint_names=self.get_constraint_names(),
                max_function_evaluations=_guess_maxfevs(self.optimizer),
            )
        )
        opt_space = self.problem.optimization_space
        solve = self.optimizer.make_solve_func(
            (opt_space.low, opt_space.high), self.wrapped_constraints
        )
        optimum = solve(self._env_callback, self.x_i.copy())
        self._env_callback(optimum.x, final_step=True)

    def get_param_names(self) -> tuple[str, ...]:
        """Read the problem's parameter names or supply defaults.

        Whereas ``problem.param_names`` may be an empty sequence, the
        tuple returned by this function will always have as many
        elements as the first result of` `get_initial_params()``.
        """
        return _param_names_or_defaults(
            self.problem_id, self.problem.param_names, len(self.x_i)
        )

    def get_objective_name(self) -> str:
        return str(self.problem.objective_name) or "Objective function"


class FunctionOptimizableJob(OptJob):
    """Job that optimizes `FunctionOptimizable` problems."""

    problem: FunctionOptimizable

    def __init__(
        self,
        *,
        token_source: cancellation.TokenSource,
        signals: Signals,
        problem: FunctionOptimizable,
        optimizer: opt.Optimizer,
        skeleton_points: SkeletonPoints,
    ) -> None:
        super().__init__(
            token_source=token_source,
            signals=signals,
            problem=problem,
            optimizer=optimizer,
        )
        self.skeleton_points = skeleton_points
        # Filled by `run_optimization()`, one entry per skeleton point
        # that has been reached. `reset()` relies on this.
        self.all_x_0: list[np.ndarray] = []
        self._current_point: float | None = None

    def reset(self) -> None:
        with catching_exceptions(
            "reset",
            LOG,
            token_source=self._token_source,
            on_success=lambda: self._signals.optimisation_finished.emit(True),
            on_cancel=lambda: self._signals.optimisation_finished.emit(False),
            on_exception=self._signals.optimisation_failed.emit,
        ):
            LOG.info("start reset of %s using %s", self.problem_id, self.optimizer_id)
            # `all_x_0` only has entries for the skeleton points that
            # the optimization reached, including the one where it was
            # interrupted. Points after that must not be reset.
            token = self._token_source.token
            for point, x_0 in zip(self.skeleton_points, self.all_x_0, strict=False):
                if token.cancellation_requested:
                    token.complete_cancellation()
                    raise BenignCancelledError
                LOG.info("next skeleton point: %g", point)
                LOG.info("x0 = %s", x_0)
                self._signals.new_skeleton_point_selected.emit(point)
                self._current_point = point
                self._env_callback(x_0)

    def _fetch_x0(self, point: float) -> np.ndarray:
        """Read and validate x₀ at *point* and append it to `all_x_0`."""
        self._signals.new_skeleton_point_selected.emit(point)
        unvalidated_x0 = self.problem.get_initial_params(point)
        try:
            x_0 = validate_x0(unvalidated_x0)
        except BadInitialPoint:
            LOG.warning("t=%g ms, x0=%r", point, unvalidated_x0)
            raise
        self.all_x_0.append(x_0)
        return x_0

    def _check_shapes(
        self, point: float, op_space: gym.spaces.Box, x_0: np.ndarray
    ) -> None:
        """Raise ValueError unless the shapes match the first point.

        This runs before anything is optimized at *point*, so a problem
        that breaks the rule stops with a clear error instead of an
        unrelated one in the middle of the run.
        """
        expected = self.all_x_0[0].shape
        if op_space.shape != expected:
            raise ValueError(
                f"{self.problem_id}: optimization space at t={point:g} ms has "
                f"shape {op_space.shape}, but x0 at the first skeleton point "
                f"has shape {expected}; COI requires the same shape at all "
                f"skeleton points"
            )
        if x_0.shape != expected:
            raise ValueError(
                f"{self.problem_id}: x0 at t={point:g} ms has shape "
                f"{x_0.shape}, but the optimization space has shape {expected}"
            )

    def format_reset_point(self) -> str:
        if not self.all_x_0:
            # The run failed before x₀ of the first skeleton point was
            # read, so `reset()` has nothing to write back.
            return "No skeleton point was reached, there is nothing to reset."
        param_names = self.get_param_names()
        hline = 40 * "-"

        def _format_single_point(skeleton_point: float, x_0: np.ndarray) -> str:
            lines = [hline, f"At t={skeleton_point}", hline]
            lines.extend(map("{}:\t{}".format, param_names, x_0))
            return "\n".join(lines)

        return "\n\n".join(
            map(_format_single_point, self.skeleton_points, self.all_x_0)
        )

    def get_optimization_space(self) -> gym.spaces.Box:
        assert self._current_point is not None
        return self.problem.get_optimization_space(self._current_point)

    def compute_loss(self, normalized_action: np.ndarray) -> float:
        assert self._current_point is not None
        return self.problem.compute_function_objective(
            self._current_point, normalized_action
        )

    def run_optimization(self) -> None:
        LOG.info(
            "start optimization of %s using %s", self.problem_id, self.optimizer_id
        )
        # COI requires that x₀ of a skeleton point is only fetched
        # right before that point is optimized ("Sequencing
        # Optimizations"). The first one is needed before the loop,
        # because `get_param_names()` counts its parameters.
        self._fetch_x0(self.skeleton_points[0])
        # One plot shows the optimizations of all skeleton points. This
        # works because COI requires the same shape of the optimization
        # space at all skeleton points, which the loop below checks.
        self._signals.new_optimisation_started.emit(
            PreOptimizationMetadata(
                problem_id=self.problem_id,
                objective_name=self.get_objective_name(),
                param_names=self.get_param_names(),
                constraint_names=self.get_constraint_names(),
                max_function_evaluations=_guess_maxfevs(self.optimizer),
            )
        )
        for index, point in enumerate(self.skeleton_points):
            if self._token_source.token.cancellation_requested:
                raise BenignCancelledError
            LOG.info("next skeleton point: %g", point)
            if index == len(self.all_x_0):
                self._fetch_x0(point)
            x_0 = self.all_x_0[index]
            LOG.info("x0 = %s", x_0)
            self._signals.new_skeleton_point_selected.emit(point)
            self._current_point = point
            op_space = self.get_optimization_space()
            try:
                self._check_shapes(point, op_space, x_0)
            except ValueError:
                # Nothing has been written at this point, so `reset()`
                # must not write to it either.
                self.all_x_0.pop()
                raise
            solve = self.optimizer.make_solve_func(
                (op_space.low, op_space.high),
                self.wrapped_constraints,
            )
            optimum = solve(self._env_callback, x_0.copy())
            self._env_callback(optimum.x, final_step=True)

    def get_param_names(self) -> tuple[str, ...]:
        """Read the problem's parameter names or supply defaults.

        Whereas ``problem.get_param_function_names()`` may return an
        empty sequence, the tuple returned by this function will always
        have as many elements as the first result of`
        `get_initial_params()``.
        """
        return _param_names_or_defaults(
            self.problem_id,
            self.problem.get_param_function_names(),
            len(self.all_x_0[0]),
        )

    def get_objective_name(self) -> str:
        return str(self.problem.get_objective_function_name()) or "Objective function"


def validate_x0(array: np.ndarray) -> np.ndarray:
    """Raise BadInitialPoint if array is not a flat floating-point array."""
    array = np.asanyarray(array)
    if array.ndim != 1:
        raise BadInitialPoint(
            f"bad shape: expected a 1-D array, got shape={array.shape}"
        )
    # We exceptionally also accept unsigned ("u") and signed ("i")
    # integers, but only because most optimizers cast them to float
    # without issues. The one thing this guards against is
    # `dtype('object')`, which we can occasionally get if PyJapc returns
    # something weird.
    if array.dtype.kind not in "uif":
        raise BadInitialPoint(
            f"bad type: expected a float array, got dtype={array.dtype}"
        )
    return array


def validate_xi(array: np.ndarray) -> np.ndarray:
    """Raise BadResetPoint if array is not a flat floating-point array."""
    array = np.asanyarray(array)
    if array.ndim != 1:
        raise BadResetPoint(f"bad shape: expected a 1-D array, got shape={array.shape}")
    # We exceptionally also accept unsigned ("u") and signed ("i")
    # integers, but only because most optimizers cast them to float
    # without issues. The one thing this guards against is
    # `dtype('object')`, which we can occasionally get if PyJapc returns
    # something weird.
    if array.dtype.kind not in "uif":
        raise BadResetPoint(
            f"bad type: expected a float array, got dtype={array.dtype}"
        )
    return array


def all_into_flat_array(values: Iterable[float | np.ndarray]) -> np.ndarray:
    """Dump arrays, scalars, etc. into a flat NumPy array."""
    flat_arrays = [np.ravel(np.asanyarray(value)) for value in values]
    return np.concatenate(flat_arrays) if flat_arrays else np.array([])


def _param_names_or_defaults(
    problem_id: str, names: Iterable[str], count: int
) -> tuple[str, ...]:
    """Return *names* if there are *count* of them, generic names otherwise."""
    result = tuple(names)
    if len(result) == count:
        return result
    if result:
        LOG.warning(
            "%s: got %d parameter names for %d parameters, using generic names",
            problem_id,
            len(result),
            count,
        )
    return tuple(f"Actor {i}" for i in range(1, 1 + count))


def _guess_constraint_size(
    problem_id: str, index: int, constraint: constraints.Constraint
) -> tuple[int, bool]:
    """Guess how many values *constraint* returns, before calling it.

    Returns:
        The guess and whether it is certain. It is certain for a
        `~scipy.optimize.LinearConstraint` (rows of *A*) and for array
        bounds. A nonlinear constraint with scalar bounds may still
        return an array; then the guess is one and not certain.

    Raises:
        ValueError: if the lower and upper bounds have different
            lengths.
    """
    if isinstance(constraint, constraints.LinearConstraint):
        shape = getattr(constraint.A, "shape", np.shape(constraint.A))
        return (shape[0] if len(shape) == 2 else 1), True
    try:
        size = np.broadcast(constraint.lb, constraint.ub).size
    except ValueError:
        raise ValueError(
            f"{problem_id}: constraint {index} has {np.size(constraint.lb)} "
            f"lower, but {np.size(constraint.ub)} upper bounds"
        ) from None
    return size, size != 1


def _get_any_obj_repr(obj: t.Any) -> str:
    class_ = type(obj)
    name: str | None = getattr(obj, "__qualname__", None)
    name = name or getattr(class_, "__name__", None)
    if not name:
        return repr(obj)
    module: str = getattr(class_, "__module__", "<unknown module>")
    return f"{module}.{name}"


def _guess_maxfevs(optimizer: opt.Optimizer) -> int | None:
    for attr in ["maxfun", "max_calls", "n_calls", "total_timesteps"]:
        maxfevs = getattr(optimizer, attr, None)
        if maxfevs is not None:
            try:
                return int(maxfevs)
            except TypeError:
                pass
    return None
