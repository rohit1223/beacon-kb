"""Composite connector: one Connector over all of a collection's sources.

A collection can have several connector definitions attached (a docs folder
plus a web site, say).  The planner and the sync engine consume a single
``Connector``; before this module the sync route resolved only the first
definition, so a multi-source collection silently synced one source.

``CompositeConnector`` closes that gap by pure composition over the Task 02.1
``Connector`` interface.  It owns an ordered list of child connectors and
presents their union:

- ``enumerate()`` concatenates every child's entries, preserving each source's
  own ``connector_kind``, so the planner sees one flat source set spanning all
  definitions.  A canonical URI produced by two different children is a
  configuration error (two definitions claiming the same source) and raises a
  typed ``IngestionError`` before any staging happens - a duplicate would
  otherwise inflate the planned point count and fail staged-count validation.
- ``fetch(uri)`` dispatches to the child that enumerated the URI.  The routing
  table is built during ``enumerate()``; a ``fetch`` for an unknown URI (never
  enumerated) is a transient condition, not a deletion, so it returns
  ``TransientFailure`` rather than risking a spurious retirement.

The load-bearing invariant is per-child isolation of fetch outcomes: because
each URI is fetched only by its owning child, a ``TransientFailure`` from one
child connector can never be interpreted as a ``ConfirmedDeletion`` for another
child's source.  The planner's confirm-before-retire pass therefore keeps its
exact per-child transient-versus-deleted semantics - a transient failure in one
child never retires sources of another.

The planner and engine remain unaware this connector exists; that they need no
change is the proof the Task 02.1 connector seam was designed correctly.

Importing this module performs no side effects.
"""

from __future__ import annotations

from beacon.errors import IngestionError
from beacon.ingest.connectors.base import (
    ConfirmedDeletion,
    Connector,
    FetchResult,
    FetchSuccess,
    SourceEntry,
    TransientFailure,
)


class CompositeConnector(Connector):
    """A ``Connector`` composed of several child connectors.

    Args:
        children: Ordered child connectors.  Enumeration is their union;
                  fetch dispatches to the owning child.  May be empty (the
                  union is then empty and every fetch is a transient miss).

    The URI-to-child routing table is populated on each ``enumerate()`` call so
    that ``fetch`` always dispatches against the most recent enumeration.
    """

    def __init__(self, children: list[Connector]) -> None:
        self._children = list(children)
        # Maps a canonical URI to the child connector that enumerated it.
        self._owner: dict[str, Connector] = {}

    # ------------------------------------------------------------------
    # Connector interface
    # ------------------------------------------------------------------

    def enumerate(self) -> list[SourceEntry]:
        """Return the union of every child's enumerated sources.

        Each entry keeps its originating child's ``connector_kind`` so the
        planner records the correct kind per source.  The URI-to-owner routing
        table is rebuilt here so ``fetch`` dispatches correctly.

        Returns:
            The concatenated ``SourceEntry`` list across all children.

        Raises:
            IngestionError: When two definitions enumerate the same canonical
                URI (an ambiguous ownership that would double-count the source).
        """
        self._owner = {}
        entries: list[SourceEntry] = []
        for child in self._children:
            for entry in child.enumerate():
                existing = self._owner.get(entry.uri)
                if existing is not None and existing is not child:
                    raise IngestionError(
                        f"Duplicate canonical URI {entry.uri!r} across connector "
                        f"definitions in one collection: two definitions claim the "
                        f"same source, which would double-count it.  Remove or "
                        f"narrow one definition so each source is owned by exactly "
                        f"one connector."
                    )
                self._owner[entry.uri] = child
                entries.append(entry)
        return entries

    def fetch(self, uri: str) -> FetchResult:
        """Fetch *uri*, dispatching to the child that owns it.

        When the most recent ``enumerate()`` produced *uri*, the fetch goes
        straight to the enumerating child.  When it did not (the planner's
        confirm-before-retire pass fetching a DB-active source that vanished
        from enumeration), every child is polled and the results are combined
        under the planner's own precedence:

        1. Any ``FetchSuccess`` means the source still exists -> return it.
        2. Otherwise, any ``TransientFailure`` blocks retirement -> return it,
           so a transient condition in ANY child never lets the source be
           retired (the per-child isolation invariant).
        3. Otherwise, all children confirmed the source gone -> return
           ``ConfirmedDeletion``.

        Args:
            uri: A canonical URI, typically from ``enumerate()``.

        Returns:
            A ``FetchResult`` per the rules above.
        """
        owner = self._owner.get(uri)
        if owner is not None:
            return owner.fetch(uri)
        return self._fetch_unrouted(uri)

    def _fetch_unrouted(self, uri: str) -> FetchResult:
        """Poll every child for *uri* and combine outcomes conservatively.

        See :meth:`fetch` for the precedence.  With no children, the result is
        ``TransientFailure`` (nothing can confirm a deletion), which is the
        safe default: it never retires a source.

        Args:
            uri: Canonical URI not produced by the most recent enumeration.

        Returns:
            The combined ``FetchResult``.
        """
        saw_transient = False
        for child in self._children:
            result = child.fetch(uri)
            if isinstance(result, FetchSuccess):
                return result
            if isinstance(result, TransientFailure):
                saw_transient = True
        if saw_transient or not self._children:
            return TransientFailure(
                uri=uri,
                reason=(
                    f"CompositeConnector: {uri!r} was not enumerated and no child "
                    f"confirmed its content; treating as transient so it is not "
                    f"retired"
                ),
            )
        return ConfirmedDeletion(uri=uri)

    def close(self) -> None:
        """Close every child connector that owns a closable resource.

        Mirrors the per-connector ``close`` contract (e.g. ``WebConnector``
        owns an ``httpx.Client``); children without a ``close`` method need no
        cleanup and are skipped.
        """
        for child in self._children:
            close = getattr(child, "close", None)
            if callable(close):
                close()
