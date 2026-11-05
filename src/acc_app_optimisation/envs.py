# SPDX-FileCopyrightText: 2020-2026 CERN
# SPDX-FileCopyrightText: 2023-2026 GSI Helmholtzzentrum für Schwerionenforschung
# SPDX-FileNotice: All rights not expressly granted are reserved.
#
# SPDX-License-Identifier: GPL-3.0-or-later OR EUPL-1.2+

"""Functionality to search and load environments."""

from __future__ import annotations

import importlib.metadata
import typing as t
from logging import getLogger

from cernml import coi
from cernml.coi.registration import EnvSpec

if t.TYPE_CHECKING:
    from cernml.coi import cancellation
    from cernml.optimizers import Optimizer
    from pyjapc import PyJapc


LOG = getLogger(__name__)

BUILTIN_ENVS: list[str] = [
    # "cern_awake_env.machine",
    # "cern_awake_env.simulation",
    # "cern_isolde_offline_env",
    "cern_leir_transfer_line_env",
    "cern_sps_splitter_opt_env",
    # "cern_sps_tune_env",
    "cern_sps_zs_alignment_env",
    "linac3_beamline_tuning",
    "psb_extr_and_recomb_optim.optimizer",
    "geoff-optimizer-of-extraction-by-ring.optimizer",
    # "sps_blowup",
]


class Metadata:
    """Dataclass that reads problem metadata with fallback.

    This ensures that we use the right fallbacks and don't make any typos.
    """

    def __init__(
        self,
        metadata_holder: coi.protocols.Problem | type[coi.protocols.Problem] | EnvSpec,
    ) -> None:
        self._metadata = dict(coi.Problem.metadata)
        metadata = getattr(metadata_holder, "metadata", None)
        if metadata is None:
            # No metadata available, assume it's an EnvSpec and
            # `entry_point` is a `Problem` subclass.
            metadata_holder = t.cast(
                type[coi.protocols.Problem],
                getattr(metadata_holder, "entry_point", None),
            )
            metadata = getattr(metadata_holder, "metadata", None)
            if metadata is None:
                raise TypeError("cannot find metadata: " + repr(metadata_holder))
        self._metadata.update(metadata)

    @property
    def cancellable(self) -> bool:
        return bool(self._metadata["cern.cancellable"])

    @property
    def needs_japc(self) -> bool:
        return bool(self._metadata["cern.japc"])

    @property
    def machine(self) -> coi.Machine:
        return self._metadata["cern.machine"]

    @property
    def render_modes(self) -> t.Collection[str]:
        if "render.modes" in self._metadata:
            LOG.warning(
                "metadata['render.modes'] is deprecated. "
                "Please use metadata['render_modes'] instead"
            )
            render_modes = self._metadata["render.modes"]
        else:
            render_modes = self._metadata["render_modes"]
        return frozenset(render_modes)


def iter_env_names(
    *,
    machine: coi.Machine | None = None,
    superclass: type | tuple[type, ...] | None = None,
) -> t.Iterator[str]:
    """Return all environments specific to a given machine and use case."""
    assert machine is None or isinstance(machine, coi.Machine), machine
    for spec in coi.registry.all():
        if machine and Metadata(spec).machine != machine:
            continue
        if (
            superclass
            and isinstance(spec.entry_point, type)
            and not issubclass(spec.entry_point, superclass)
        ):
            continue
        yield spec.id


def make_env_by_name(
    name: str,
    make_japc: t.Callable[[], PyJapc],
    token: cancellation.Token,
) -> coi.Problem:
    """Instantiate the environment with the given name.

    Args:
        name: The name to look up in the COI registry.
        make_japc: A factory function that is called if (and only if)
            the environment requires JAPC access. It is called without
            arguments and should return a `PyJapc` object, or raise an
            exception on error.
        token: A cancellation token to pass to the environment if it is
            cancellable. If it isn't cancellable, the token is ignored.

    Returns:
        The instantiated COI problem. Unlike when using `coi.make()`,
        the problem is never wrapped in a `TimeLimit`.
    """
    spec = coi.spec(name)
    metadata = Metadata(spec)
    kwargs: dict[str, t.Any] = {"order_enforce": False}
    if metadata.needs_japc:
        kwargs["japc"] = make_japc()
    if "matplotlib_figures" in metadata.render_modes:
        kwargs["render_mode"] = "matplotlib_figures"
    if metadata.cancellable:
        kwargs["cancellation_token"] = token
    return t.cast(coi.Problem, spec.make(**kwargs))


def get_custom_optimizers(spec: EnvSpec) -> t.Mapping[str, Optimizer]:
    """Return all custom optimizers provided for the environment.

    This takes all endpoints into account: both the interface on the
    environment itself and entry-points.
    """
    optimizers: dict[str, Optimizer] = {}
    if coi.is_custom_optimizer_provider_class(spec.entry_point):
        optimizers.update(spec.entry_point.get_optimizers())
    duplicate_names = set()
    for ep in importlib.metadata.entry_points(
        group="cernml.custom_optimizers", name=spec.id
    ):
        try:
            provider = ep.load()
            if isinstance(provider, type) and issubclass(
                provider, coi.CustomOptimizerProvider
            ):
                next_batch = t.cast(
                    type[coi.CustomOptimizerProvider], provider
                ).get_optimizers()
            elif callable(provider):
                next_batch = provider()
            else:
                LOG.warning(
                    "cannot retrieve optimizers from loaded entry point: %s", ep
                )
                continue
        except Exception:
            # One broken package must not block all other optimizers
            # of this problem, nor the problem itself.
            LOG.exception("cannot load custom optimizers from entry point: %s", ep)
            continue
        duplicate_names.update(optimizers.keys() & next_batch.keys())
        optimizers.update(next_batch)
    if duplicate_names:
        LOG.warning(
            "duplicate names of custom optimizers loaded for %s: %r",
            spec.id,
            duplicate_names,
        )
    return optimizers


def get_custom_policies(
    spec: EnvSpec,
) -> dict[str, coi.CustomPolicyProvider | None]:
    """Return all custom RL policies provided for the environment.

    This takes all endpoints into account: both the interface on the
    environment itself and entry-points.

    The return value is a dict mapping from policy name to the provider
    *instance* it originated from. Given a policy name, you *often* can
    load the policy like this:

        policies[name].load_policy(name)

    However, the dict value may be None if the policy provider is the
    env itself. This is because the env is not instantiated yet at the
    time when this function runs.
    """
    policies: dict[str, coi.CustomPolicyProvider | None] = {}
    env_class = spec.entry_point
    if isinstance(env_class, type) and issubclass(env_class, coi.CustomPolicyProvider):
        policies.update(
            dict.fromkeys(
                t.cast(type[coi.CustomPolicyProvider], env_class).get_policy_names(),
                None,
            )
        )
    duplicate_names = set()
    for ep in importlib.metadata.entry_points(
        group="cernml.custom_policies", name=spec.id
    ):
        try:
            provider_class = ep.load()
            if not callable(provider_class):
                LOG.warning(
                    "cernml.custom_policies entry point must be callable: %s", ep
                )
                continue
            provider = provider_class()
            if not isinstance(provider, coi.CustomPolicyProvider):
                LOG.warning(
                    "cernml.custom_policies entry point must be a subclass "
                    "of CustomPolicyProvider: %s",
                    ep,
                )
                continue
            next_batch = provider.get_policy_names()
        except Exception:
            # One broken package must not block all other policies
            # of this problem, nor the problem itself.
            LOG.exception("cannot load custom policies from entry point: %s", ep)
            continue
        duplicate_names.update(set(policies) & set(next_batch))
        for name in next_batch:
            policies[name] = provider
    if duplicate_names:
        LOG.warning(
            "duplicate names of custom policies loaded for %s: %r",
            spec.id,
            duplicate_names,
        )
    return policies
