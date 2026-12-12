# Round zero. The agent edits this recipe; derived features are row-wise expressions.
RECIPE = {
    "use": ["ability", "attempts", "skill_rate", "skill_attempts", "qid_rate", "skill_set_rate"],
    "derive": {},
    "models": [{"type": "hist", "weight": 1, "params": {"max_iter": 65, "max_leaf_nodes": 15, "learning_rate": 0.10}}],
}
