"""Exceptions shared by the offline planning algorithms."""

class PickRejected(RuntimeError):
    def __init__(self, message, *, details=None):
        super().__init__(message)
        self.details = {} if details is None else details

class TargetNotReady(PickRejected):
    """This image has no usable single target; a warmed acquisition may retry."""
    def __init__(self, message, *, reason='target_geometry', details=None):
        super().__init__(message, details={**(details or {}), 'reason': reason})
