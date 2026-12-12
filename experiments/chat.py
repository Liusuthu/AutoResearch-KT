"""LongCat calls for experiment strategies. Create a fresh Chat for each round."""
import json
import os
import re
from threading import Lock
import time

import requests

import research


_CREDENTIAL = re.compile(r"ak_[a-zA-Z0-9]{16,}")


def _valid_recipe(recipe):
    """Reviewers need a complete recipe. The evaluator checks names and bounds."""
    if not isinstance(recipe, dict) or set(recipe) != {"use", "derive", "models"}:
        return False
    use, derive, models = recipe["use"], recipe["derive"], recipe["models"]
    return (
        isinstance(use, list) and all(isinstance(name, str) for name in use)
        and isinstance(derive, dict) and all(isinstance(expr, str) for expr in derive.values())
        and isinstance(models, list) and 1 <= len(models) <= 3
        and all(isinstance(model, dict) and isinstance(model.get("type"), str)
                and type(model.get("weight")) in (int, float)
                and isinstance(model.get("params"), dict) for model in models)
    )


def parse_proposal(content: str) -> dict:
    """Reject malformed model replies before handing a proposal to reviewers."""
    if _CREDENTIAL.search(content):
        raise ValueError("Credential-like text in response")
    clean = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content.strip())
    try:
        obj = json.loads(clean)
        if not isinstance(obj["hypothesis"], str) or not _valid_recipe(obj["recipe"]):
            raise ValueError
        # Python's decoder accepts NaN, Infinity and overflowing JSON numbers.
        json.dumps(obj["recipe"], allow_nan=False)
    except (ValueError, TypeError, KeyError):
        return {"invalid": "LongCat returned an invalid structured proposal"}
    return {"hypothesis": obj["hypothesis"][:1000], "recipe": obj["recipe"]}


def _post(payload, key):
    for retry in range(4):
        try:
            response = requests.post(
                research.API, headers={"Authorization": "Bearer " + key},
                json=payload, timeout=(12, 150), allow_redirects=False,
            )
        except (requests.ConnectionError, requests.Timeout):
            if retry == 3:
                raise RuntimeError("LongCat connection timeout; resume this run") from None
            time.sleep(2**retry)
            continue
        except requests.RequestException:
            # Some request errors quote the offending header.
            raise RuntimeError("LongCat request failed; resume this run") from None
        if response.status_code in (429, 500, 502, 503, 504) and retry < 3:
            delay = response.headers.get("Retry-After", "")
            time.sleep(min(60, int(delay)) if delay.isdigit() else 2**retry)
            continue
        if response.status_code != 200:
            raise RuntimeError(f"LongCat HTTP {response.status_code}; resume after access is restored")
        return response


def _sum_usage(total, usage):
    """Sum token counts, including nested fields such as prompt_tokens_details."""
    if not isinstance(total, dict) or not isinstance(usage, dict):
        raise RuntimeError("Invalid LongCat usage")
    result = total.copy()
    for name, count in usage.items():
        previous = total.get(name)
        if isinstance(count, dict):
            result[name] = _sum_usage({} if previous is None else previous, count)
        elif count is None:
            result.setdefault(name, None)
        elif type(count) in (int, float) and not isinstance(previous, dict):
            result[name] = (previous or 0) + count
        else:
            raise RuntimeError("Invalid LongCat usage")
    return result


class Chat:
    """Callable shared by the agents in a round. Only response metadata is retained."""

    def __init__(self, model: str):
        self.model = model
        self.calls = []
        self.usage = {}
        self._lock = Lock()

    def __call__(self, system: str, context: dict, *, temperature=0.7, max_tokens=2500) -> str:
        key = os.getenv("LONGCAT_API_KEY")
        if not key:
            raise SystemExit("Set LONGCAT_API_KEY and rerun the same command to resume.")
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
            ],
            "thinking": {"type": "disabled"},
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = _post(payload, key)
        try:
            data = response.json()
            content = data["choices"][0]["message"].get("content") or ""
            call = {
                "model": data.get("model", self.model),
                "response_id": data.get("id"),
                "usage": data.get("usage", {}),
            }
            if not isinstance(content, str) or not isinstance(call["model"], str):
                raise ValueError
            if call["response_id"] is not None and not isinstance(call["response_id"], str):
                raise ValueError
            metadata = json.dumps(call, ensure_ascii=False, allow_nan=False)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise RuntimeError("Invalid LongCat response; resume this run") from None
        if key in content or key in metadata or _CREDENTIAL.search(content + metadata):
            raise ValueError("Credential-like text in response")
        with self._lock:
            self.usage = _sum_usage(self.usage, call["usage"])
            self.calls.append(call)
        return content
