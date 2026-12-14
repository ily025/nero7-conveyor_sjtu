"""Temporal association for single-file infeed."""

class SinglePiecePassage:
    """One accepted exposure per occupied freeze band on a single-piece feed."""

    def __init__(self):
        self.identity = None
        self.epoch = None
        self.last_capture = float('-inf')
        self.clear_since = None
        self.expected_exit = float('-inf')

    def freeze(self, target, config, cutoff):
        self.identity = target.identity
        distance = config.follow_bounds[0] - target.entry_position @ config.direction
        self.expected_exit = target.capture_s + (distance - cutoff) / (target.velocity @ config.direction)

    def occupied(self, epoch, captured, visible, clear_duration):
        if epoch != self.epoch:
            self.epoch = epoch
            self.identity = self.clear_since = None
            self.last_capture = float('-inf')
        if captured <= self.last_capture:
            return True
        self.last_capture = captured
        if self.identity is None:
            return False
        if visible:
            self.clear_since = None
        elif self.clear_since is None:
            self.clear_since = captured
        elif captured >= self.expected_exit and captured - self.clear_since >= clear_duration:
            self.identity = self.clear_since = None
            return False
        return True
