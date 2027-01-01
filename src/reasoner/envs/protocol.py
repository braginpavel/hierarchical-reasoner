from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class Observation:
    goal: str
    output: str
    feedback: str = ""

    def text(self):
        return f"Goal {self.goal}\nOutput {self.output}\nFeedback {self.feedback}\n"


@dataclass(frozen=True)
class Action:
    verb: str
    argument: str = ""

    @classmethod
    def parse(cls, text):
        verb, sep, arg = text.partition(" ")
        if (
            len(text) > 256
            or not text.isprintable()
            or text != text.strip()
            or arg.startswith(" ")
        ):
            raise ValueError("invalid command")
        if verb in ("THINK", "CALL", "WRITE", "PREDICT", "BEGIN", "CHOOSE"):
            if not arg:
                raise ValueError("missing argument")
        elif verb not in ("STOP", "SUBMIT") and (verb != "END" or sep):
            raise ValueError("unknown or malformed command")
        return cls(verb, arg)


class Environment(Protocol):
    def reset(self, seed: int, task: Any) -> Observation: ...
    def commands(self) -> list[str]: ...
    def step(self, action: Action) -> tuple[Observation, float, bool, dict]: ...


class Adapter:
    """Bind domain-specific reset, action menu and scored step callbacks."""

    def __init__(self, domain, reset, commands, step):
        if domain not in {"software", "optimization", "ml"}:
            raise ValueError(domain)
        self.domain, self.reset, self.commands, self.step = (
            domain,
            reset,
            commands,
            step,
        )
