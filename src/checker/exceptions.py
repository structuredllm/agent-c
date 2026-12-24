class NotEnforceableSpecError(ValueError):
    """A policy depends on an observation unavailable at enforcement time."""


class AgentCParseError(Exception):
    """
    Error raised when there is an issue parsing Agent-C specifications.
    """

    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"AgentCParseError: {self.message}"

    def __repr__(self):
        return f"AgentCParseError: {self.message}"


class AgentCTypeError(Exception):
    """
    Error raised when there is a type-related issue in Agent-C specifications.
    """

    def __init__(self, message):
        super().__init__(message)
        self.message = message

    def __str__(self):
        return f"AgentCTypeError: {self.message}"

    def __repr__(self):
        return f"AgentCTypeError: {self.message}"
