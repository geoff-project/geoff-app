# SPDX-FileCopyrightText: 2020-2026 CERN
# SPDX-FileCopyrightText: 2023-2026 GSI Helmholtzzentrum für Schwerionenforschung
# SPDX-FileNotice: All rights not expressly granted are reserved.
#
# SPDX-License-Identifier: GPL-3.0-or-later OR EUPL-1.2+

"""Provide the context manager `disabled_updates()."""

from __future__ import annotations

import typing as t
from contextlib import contextmanager

from PyQt5.QtWidgets import QWidget

if t.TYPE_CHECKING:
    from collections.abc import Iterator

__all__ = ["disabled_updates"]


W = t.TypeVar("W", bound=QWidget)


@contextmanager
def disabled_updates(widget: W) -> Iterator[W]:
    """Temporarily disable painting for the given widget.

    Example:
        >>> _ = getfixture("qtbot")
        >>> w = QWidget()
        >>> assert w.updatesEnabled()
        >>> with disabled_updates(w) as w_inner:
        ...     assert w_inner is w
        ...     assert not w.updatesEnabled()
        >>> assert w.updatesEnabled()
    """
    old_state = widget.updatesEnabled()
    widget.setUpdatesEnabled(False)
    try:
        yield widget
    finally:
        widget.setUpdatesEnabled(old_state)
