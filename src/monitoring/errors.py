"""Portable errors shared by the monitoring routes and scheduler."""

class MonitoringError(RuntimeError):
    """Static HTTP category only; never include exception messages or input text."""

    def __init__(self, code: str, status: int) -> None:
        """Expose a machine code and required HTTP status to the isolated router."""
        super().__init__(code)
        self.code, self.status = code, status
