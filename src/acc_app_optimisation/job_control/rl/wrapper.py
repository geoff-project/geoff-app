# SPDX-FileCopyrightText: 2020-2026 CERN
# SPDX-FileCopyrightText: 2023-2026 GSI Helmholtzzentrum für Schwerionenforschung
# SPDX-FileNotice: All rights not expressly granted are reserved.
#
# SPDX-License-Identifier: GPL-3.0-or-later OR EUPL-1.2+

from __future__ import annotations

import traceback
import typing as t
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from cernml import coi
from cernml.mpl_utils import MatplotlibFigures, iter_matplotlib_figures
from numpy.typing import NDArray
from PyQt5.QtCore import QObject, QThread, pyqtSignal


class BenignCancelledError(coi.cancellation.CancelledError):
    """Cancellation error that we raise, not the :class:`SingleOptimizable`."""


@dataclass(frozen=True)
class PreRunMetadata:
    """Message object that provides information just before optimization.

    Attributes:
        env_id: The registered name of the environment that is being
            optimized.
        objective_name: The physical meaning of the objective function,
            e.g. a device name.
        param_names: The physical meaning of each parameter, e.g. a
            device name.
        time_limit: A parameter configured on the environment that
            limits the number of steps per episode. `None` if there is
            no limit or no limit could be found (e.g. because it isn't
            specified in the `~gym.envs.registration.EnvSpec`).
        total_timesteps: A parameter configured on the
            RL agent that limits the number of steps performed on the
            environment. `None` if there is no limit or no limit could
            be found (e.g. because the agent is not part of Stable
            Baselines and GeOFF does not know the parameter's name).
    """

    env_id: str
    objective_name: str
    param_names: tuple[str, ...]
    time_limit: int | None
    total_timesteps: int | None

    @classmethod
    def from_env(cls, env: gym.Env, env_id: str, total_timesteps: int | None) -> t.Self:
        """Create an instance based on the data in an environment."""
        action_space = _flatten_to_box(env.action_space)
        num_actions = np.prod(action_space.shape)
        return cls(
            env_id=env_id,
            objective_name="Reward",
            param_names=tuple(f"Action {i}" for i in range(1, 1 + num_actions)),
            time_limit=env.spec.max_episode_steps if env.spec is not None else None,
            total_timesteps=total_timesteps,
        )


class Signals(QObject):
    """Signals emitted by `OptJob`.

    Attributes:
        new_run_started:
            Emitted just before training or execution start. In
            particular this is emitted before the first call to
            `~gym.Env.reset()`.
        new_episode_started:
            Emitted before calling `~gym.Env.reset()`.
        step_started:
            Emitted before calling `~gym.Env.step()`.
        reward_lists_updated:
            Emitted at the end of `~gym.Env.step()`. The argument is a
            list with one entry per episode; each entry is the list of
            all rewards of that episode. Always has at least one entry.
            The last entry keeps growing until the episode has finished.
        objective_updated:
            Emitted at the end of `~gym.Env.step()`, together with
            *reward_lists_updated*. First argument is an array of shape
            :math:`(N,)` with all step indices of the current episode as
            X coordinates, second parameter is an array of the same
            shape with the rewards returned at each step.
        actors_updated:
            Emitted at the end of `~gym.Env.step()`, together with
            *reward_lists_updated*. First argument is an array of shape
            :math:`(N,)` with all step indices of the current episode as
            X coordinates, second parameter is a 2D array of shape
            :math:`(N, A)` shape with the actions chosen at each step.
        run_finished:
            Emitted at the end of training or execution. The Boolean
            argument is True if the algorithm ran until completion,
            False if it was cancelled by the user.
        run_failed:
            Emitted after training or execution ended irregularly
            through an exception *other than*
            `cernml.coi.cancellation.CancelledError`.
    """

    new_run_started = pyqtSignal(PreRunMetadata)
    new_episode_started = pyqtSignal()
    step_started = pyqtSignal()
    reward_lists_updated = pyqtSignal(list)
    objective_updated = pyqtSignal(np.ndarray, np.ndarray)
    actors_updated = pyqtSignal(np.ndarray, np.ndarray)
    run_finished = pyqtSignal(bool)
    run_failed = pyqtSignal(traceback.TracebackException)


class RenderWrapper(gym.Wrapper[NDArray, NDArray, object, object]):
    """Environment wrapper that communicates with the GUI on each step.

    Args:
        env: The environment to wrap.
        cancellation_token: The cancellation token of the
            :py:class:`Job` that uses this wrapper. Its status is
            checked on each :py:meth:`reset()` and :py:meth:`step()`
            call to ensure that loops on this environment can be
            cancelled.
        signals: A collection of signals that are emitted on each
            :py:meth:`step()` call.
    """

    action_space: gym.spaces.Box  # type: ignore[override]
    observation_space: gym.spaces.Box  # type: ignore[override]

    def __init__(
        self,
        env: gym.Env[object, object],
        cancellation_token: coi.cancellation.Token,
        signals: Signals,
    ) -> None:
        super().__init__(env)
        self.action_space = _flatten_to_box(self.env.action_space)
        self.observation_space = _flatten_to_box(self.env.observation_space)
        self.episode_actions: list[NDArray] = []
        self.reward_lists: list[list[float]] = []
        self.signals = signals
        self.cancellation_token = cancellation_token

    def reset(
        self, *, seed: int | None = None, options: coi.InfoDict | None = None
    ) -> tuple[NDArray, coi.InfoDict]:
        self.cancellation_token.raise_if_cancellation_requested()
        self.reward_lists.append([])
        self.episode_actions.clear()
        self.signals.new_episode_started.emit()
        obs, info = self.env.reset(seed=seed, options=options)
        obs = gym.spaces.flatten(self.env.observation_space, obs)
        assert isinstance(obs, np.ndarray), obs
        return obs, info

    def step(
        self, action: NDArray
    ) -> tuple[NDArray, t.SupportsFloat, bool, bool, dict[str, t.Any]]:
        if self.cancellation_token.cancellation_requested:
            raise BenignCancelledError
        self.signals.step_started.emit()
        inner_action = gym.spaces.unflatten(self.env.action_space, action)
        obs, reward, terminated, truncated, info = self.env.step(inner_action)
        obs = gym.spaces.flatten(self.env.observation_space, obs)
        assert isinstance(obs, np.ndarray), obs
        episode_rewards = self.reward_lists[-1]
        episode_rewards.append(float(reward))
        self.episode_actions.append(np.array(action))
        # Send signals.
        xlist = np.arange(len(episode_rewards))
        self.signals.reward_lists_updated.emit(self.reward_lists)
        self.signals.objective_updated.emit(xlist, np.array(episode_rewards))
        self.signals.actors_updated.emit(xlist, np.array(self.episode_actions))
        self._render_env()
        return obs, reward, terminated, truncated, info

    def _render_env(self) -> None:
        if self.render_mode != "matplotlib_figures":
            return
        figures = t.cast(MatplotlibFigures, self.render())
        # `draw()` refreshes the figures immediately on this thread. Do
        # not use `draw_idle()`: it postpones drawing until the next
        # time the (main thread) event loop runs. This leads to a race
        # condition between the main thread drawing the figures and this
        # thread modifying them.
        for _, figure in iter_matplotlib_figures(figures):
            QThread.yieldCurrentThread()
            figure.canvas.draw()


def _flatten_to_box(space: gym.spaces.Space) -> gym.spaces.Box:
    flat = gym.spaces.flatten_space(space)
    if not isinstance(flat, gym.spaces.Box):
        raise TypeError(f"cannot flatten into Box: {space}")
    return flat
