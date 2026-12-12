"""Load a reproducible combination of trusted, local research modules."""
from copy import deepcopy
from dataclasses import replace
import importlib
import inspect
import json
import pprint
import re

from evaluate import recipe
from research import ROOT, digest, read
from . import Plugin, State, Trial, parse_proposal
from .chat import Chat
from .evaluation import space

EXCLUSIVE = ("choose_parent", "history", "propose", "accept")
DEFAULT = Plugin("baseline", {})
SEED_MODELS = ("hist", "logit", "extra", "agent")


def render_recipe(spec):
    return "RECIPE = " + pprint.pformat(spec, width=104, sort_dicts=False) + "\n"


def json_safe(obj):
    """Reject credentials and non-finite numbers before saving plugin output."""
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    if re.search(r"ak_[A-Za-z0-9]{16,}", text):
        raise ValueError("Credential-like text in experiment input or output")
    return json.loads(text)


def load_trial(folder, row, parent):
    def optional(name):
        path = folder / name
        return path.read_text() if path.is_file() else ""

    return Trial(row["round"], parent, row["status"], row["hypothesis"],
                 optional("train.py"), optional("change.diff"),
                 read(folder / "validation.json") if row["status"] != "crash" else None,
                 row["seconds"], row.get("error"), row.get("usage"))


def load_plugin(spec):
    if not isinstance(spec, dict) or set(spec) - {"name", "options"}:
        raise ValueError("Each plugin needs a name and optional options")
    name = spec.get("name")
    options = spec.get("options", {})
    if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9_]*", name):
        raise ValueError("Use a lowercase module name under ideas/")
    if not isinstance(options, dict):
        raise ValueError(f"{name}: options must be an object")
    directory = ROOT / "ideas" / name
    if not (directory / "__init__.py").is_file():
        raise ValueError(f"Missing ideas/{name}/__init__.py")
    module = importlib.import_module(f"ideas.{name}")
    cls = getattr(module, "Idea", None)
    if not inspect.isclass(cls) or not issubclass(cls, Plugin):
        raise ValueError(f"{name}: define class Idea(Plugin)")
    for first, second in (("feature_names", "features"), ("model_bounds", "estimator")):
        if (getattr(cls, first) is getattr(Plugin, first)) != (getattr(cls, second) is getattr(Plugin, second)):
            raise ValueError(f"{name}: implement both {first} and {second}")
    plugin = cls(name, deepcopy(options))
    # The runner calls hooks positionally. Check the bound version so a
    # missing self, argument or required keyword fails before training.
    for hook, base in vars(Plugin).items():
        if hook.startswith("_") or not inspect.isfunction(base) or getattr(cls, hook) is base:
            continue
        args = list(inspect.signature(base).parameters)[1:]
        method = getattr(plugin, hook)
        try:
            inspect.signature(method).bind(*args)
        except (TypeError, ValueError) as exc:
            expected = f"{name}.{hook}({', '.join(args)})"
            raise ValueError(f"Invalid plugin signature, expected {expected}: {exc}") from None
    return plugin


class Pipeline:
    def __init__(self, specs, rounds=10, seed_model="hist"):
        if not isinstance(specs, list):
            raise ValueError("plugins must be an ordered list")
        if seed_model not in SEED_MODELS:
            raise ValueError(f"Unknown seed model: {seed_model}")
        self.seed_model = seed_model
        self.rounds = rounds
        self.specs = json_safe(specs)
        self.plugins = [load_plugin(s) for s in self.specs]
        if len(set(p.name for p in self.plugins)) != len(specs):
            raise ValueError("Duplicate plugin name")
        for plugin in self.plugins:
            plugin.validate(rounds)
        self.providers = {}
        for hook in EXCLUSIVE:
            owners = [p for p in self.plugins if getattr(type(p), hook) != getattr(Plugin, hook)]
            if len(owners) > 1:
                raise ValueError(f"Only one plugin may implement {hook}: {[p.name for p in owners]}")
            self.providers[hook] = owners[0] if owners else DEFAULT
        self.names, self.bounds = space(self.plugins)

    @classmethod
    def from_manifest(cls, manifest):
        engine = manifest["engine"]
        return cls(engine["plugins"], manifest["rounds"], engine.get("seed_model", "hist"))

    def seed(self):
        """All fixed starts use exactly the same features as the archived experiment."""
        original = ROOT / "train.py"
        if self.seed_model == "hist":
            return original.read_bytes(), "Seed: shallow boosted trees on six history/difficulty fields."
        if self.seed_model == "logit":
            params = {"C": 1.0}
            label = "standardized logistic regression"
        elif self.seed_model == "extra":
            params = {"n_estimators": 40, "min_samples_leaf": 20, "max_depth": 12}
            label = "extremely randomized trees"
        else:
            raise ValueError("Agent initialization requires a recorded proposal")
        spec = recipe(original)
        spec["models"] = [{"type": self.seed_model, "weight": 1, "params": params}]
        return render_recipe(spec).encode(), f"Seed: {label} on six history/difficulty fields."

    @property
    def policy(self):
        provider = self.providers["accept"]
        if provider is DEFAULT:
            return "strict mean validation AUC improvement"
        return f"plugin:{provider.name}.accept"

    def manifest(self):
        files = set((ROOT / "experiments").glob("*.py"))
        files.add(ROOT / "verify_run.py")
        files.add(ROOT / "ideas" / "__init__.py")
        for plugin in self.plugins:
            directory = ROOT / "ideas" / plugin.name
            files.update(p for p in directory.rglob("*")
                         if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."))
            for path in plugin.inputs():
                path = (ROOT / path).resolve()
                if not path.is_relative_to(ROOT) or not path.is_file():
                    raise ValueError(f"{plugin.name}: expected a local input file")
                files.add(path)
        return {"version": 2, "plugins": self.specs, "seed_model": self.seed_model,
                "sources": {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}}

    def state(self, trials, rounds):
        incumbent = next(t for t in reversed(trials) if t.status == "keep")
        state = State(rounds, tuple(trials), incumbent, incumbent)
        index = self.providers["choose_parent"].choose_parent(deepcopy(state))
        if type(index) is not int or not 0 <= index < len(trials) or trials[index].auc is None:
            raise ValueError("choose_parent must return an evaluated earlier round number")
        return replace(state, parent=trials[index])

    def prompt(self, state):
        instructions = [(ROOT / "program.md").read_text()]
        if state is None:
            # Initialization has no incumbent. Strategy hooks start after the first evaluation.
            instructions.append("This is round 0. Design an initial recipe from scratch. "
                                "There are no previous experiments or scores. Choose the input "
                                "features, derived expressions, model family and parameters.")
            return json_safe({"system": "\n\n".join(instructions), "context": {
                "round": 0, "rounds": self.rounds, "features": self.names,
                "model_parameter_ranges": self.bounds, "results": []}})
        context = {"round": state.round, "rounds": state.rounds, "features": self.names,
                   "model_parameter_ranges": self.bounds, "incumbent_train.py": state.incumbent.source,
                   "results": self.providers["history"].history(deepcopy(state))}
        if state.parent.round != state.incumbent.round:
            context["parent"] = {"round": state.parent.round, "train.py": state.parent.source}
        for p in self.plugins:
            note = p.instructions(deepcopy(state))
            info = p.context(deepcopy(state))
            if not isinstance(note, str) or not isinstance(info, dict):
                raise ValueError(f"{p.name}: expected text instructions and a context object")
            if note:
                instructions.append(note)
            if info:
                context.setdefault("extensions", {})[p.name] = info
        return json_safe({"system": "\n\n".join(instructions), "context": context})

    def proposal(self, state, prompt, model):
        chat = Chat(model)
        if state is None:
            seed = parse_proposal(chat(prompt["system"], prompt["context"]))
            return json_safe(dict(seed, usage=chat.usage, calls=chat.calls))
        proposal = self.providers["propose"].propose(
            deepcopy(state), prompt["system"], deepcopy(prompt["context"]), chat)
        for p in self.plugins:
            if not isinstance(proposal, dict) or "invalid" in proposal:
                break
            proposal = p.review(deepcopy(state), proposal, chat)
        if not isinstance(proposal, dict):
            raise ValueError("propose and review must return a proposal object")
        if "invalid" in proposal:
            result = {"invalid": str(proposal["invalid"])[:320] or "Invalid proposal"}
        elif isinstance(proposal.get("hypothesis"), str) and isinstance(proposal.get("recipe"), dict):
            result = {"hypothesis": proposal["hypothesis"][:1000], "recipe": proposal["recipe"]}
        else:
            raise ValueError("Proposal needs a hypothesis and a recipe")
        return json_safe(dict(result, usage=chat.usage, calls=chat.calls))

    def accept(self, state, proposal, validation):
        decision = self.providers["accept"].accept(
            deepcopy(state), deepcopy(proposal), deepcopy(validation))
        if type(decision) is not bool:
            raise ValueError("accept must return a bool")
        return decision
