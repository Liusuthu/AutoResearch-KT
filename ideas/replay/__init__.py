"""Train ten fixed candidate configurations locally without calling an LLM."""

import json
from pathlib import Path

from experiments import Plugin


class Idea(Plugin):
    def validate(self, rounds):
        self.recipes = json.loads(Path(__file__).with_name("recipes.json").read_text(encoding="utf-8"))
        if rounds > len(self.recipes):
            raise ValueError("The reference run contains only ten proposals")

    def propose(self, state, system, context, chat):
        return {"hypothesis": f"Replay candidate {state.round}.",
                "recipe": self.recipes[state.round - 1]}
