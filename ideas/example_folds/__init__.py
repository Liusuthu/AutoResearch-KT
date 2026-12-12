"""Minimal example of adding development-only metrics to the prompt."""
from experiments import Plugin


class Idea(Plugin):
    def context(self, state):
        folds = state.incumbent.validation["folds"]
        return {"incumbent_fold_auc": [fold["auc"] for fold in folds]}
