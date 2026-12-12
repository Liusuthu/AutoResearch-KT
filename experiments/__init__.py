"""Public API for local AutoResearch ideas. See docs/experiments.md."""
from dataclasses import dataclass

from .chat import parse_proposal


@dataclass(frozen=True)
class Trial:
    """One completed development trial. A failed trial has no validation metrics."""
    round: int
    parent: int | None
    status: str
    hypothesis: str
    source: str
    diff: str
    validation: dict | None
    seconds: float
    error: str | None
    usage: dict | None = None

    @property
    def auc(self):
        return self.validation["auc"] if self.validation is not None else None


@dataclass(frozen=True)
class State:
    """Rebuilt from the run ledger on resume. No test scores or credentials."""
    rounds: int
    history: tuple[Trial, ...]
    incumbent: Trial
    parent: Trial

    @property
    def round(self):
        return len(self.history)


class Plugin:
    """Subclass as Idea in ideas/<name>/__init__.py. Override only relevant hooks."""

    def __init__(self, name: str, options: dict):
        self.name = name
        self.options = options

    def inputs(self) -> list[str]:
        """Additional repository files to hash, e.g. an offline knowledge base."""
        return []

    def validate(self, rounds: int) -> None:
        """Raise ValueError for incompatible options before training or calling an LLM."""

    def choose_parent(self, state: State) -> int:
        """Exclusive. Pick one completed, evaluated trial as the next Git parent."""
        return state.incumbent.round

    def history(self, state: State) -> list:
        """Exclusive. Default history matches the original LongCat request."""
        return [
            dict(round=t.round, hypothesis=t.hypothesis, status=t.status, auc=t.auc,
                 seconds=t.seconds, error=t.error)
            for t in state.history
        ]

    def context(self, state: State) -> dict:
        """Add JSON under extensions.<plugin name> in the user message."""
        return {}

    def instructions(self, state: State) -> str:
        """Append instructions to the system message, in config order."""
        return ""

    def propose(self, state: State, system: str, context: dict, chat) -> dict:
        """Exclusive. May consult several agents, but must submit one proposal."""
        return parse_proposal(chat(system, context))

    def review(self, state: State, proposal: dict, chat) -> dict:
        """Pass a proposal to the next reviewer, in config order."""
        return proposal

    def accept(self, state: State, proposal: dict, validation: dict) -> bool:
        """Exclusive. Decide against the incumbent, not necessarily the parent."""
        return validation["auc"] > state.incumbent.auc

    def feature_names(self) -> list[str]:
        return []

    def features(self, fields: dict) -> dict:
        """Return row-wise columns from the causal inputs. No labels."""
        return {}

    def model_bounds(self) -> dict:
        return {}

    def estimator(self, name: str, params: dict):
        """Construct a model whose name was declared by model_bounds()."""
        raise NotImplementedError(name)

    def diagnostics(self, fields: dict, y, p) -> dict:
        """Development folds only. Return JSON summary statistics."""
        return {}
