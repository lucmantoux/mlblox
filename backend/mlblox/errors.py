"""Errors the API can show as plain text: a bad file, a block that cannot run, or an invalid graph."""


class UserDataError(Exception):
    """The file or query cannot be used. Safe to show to the person running the app."""


class BlockError(Exception):
    """One block cannot run. The message is shown on that block."""


class GraphError(Exception):
    """The graph itself is invalid, before any block runs."""
