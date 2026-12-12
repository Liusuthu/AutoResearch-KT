"""Minimal example of an additive prompt extension."""
from experiments import Plugin


class Idea(Plugin):
    def instructions(self, state):
        return self.options.get("note", "Explain the expected effect of the proposed change.")
