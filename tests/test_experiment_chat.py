"""Offline compatibility tests for the per-round experiment chat client."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import traceback
import unittest
from unittest.mock import Mock, call, patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import research
from evaluate import BOUNDS, NAMES
from experiments import Trial
from experiments.chat import Chat, parse_proposal
from experiments.pipeline import Pipeline


TEST_KEY = "test-only-credential"


def reply(content="", status=200, headers=None, **metadata):
    response = Mock(status_code=status, headers=headers or {})
    response.json.return_value = {"choices": [{"message": {"content": content}}], **metadata}
    return response


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.getenv = self.enterContext(patch("experiments.chat.os.getenv", return_value=TEST_KEY))
        self.post = self.enterContext(patch("requests.post"))
        self.sleep = self.enterContext(patch("time.sleep"))
        self.chat = Chat("LongCat-2.5")

    def test_default_request_and_structured_proposal(self):
        obj = {"hypothesis": "试" * 1024, "extra": "discard", "recipe": {
            "use": ["wins"], "derive": {}, "models": [{"type": "hist", "weight": 1, "params": {}}],
        }}
        content = f"```json\n{json.dumps(obj)}\n```"
        self.post.return_value = reply(content, id="request-1", model="served", usage={
            "total_tokens": 12, "prompt_tokens_details": {"cached_tokens": 4},
        })
        history = [{"round": 0, "hypothesis": "种子", "status": "keep",
                    "auc": 0.72, "seconds": 3, "error": None}]
        baseline = Pipeline([])
        seed = Trial(0, None, "keep", "种子", "seed", "", {"auc": 0.72}, 3, None)
        state = baseline.state([seed], 10)
        result = baseline.proposal(state, baseline.prompt(state), self.chat.model)
        context = {"round": 1, "rounds": 10, "features": NAMES, "model_parameter_ranges": BOUNDS,
                   "incumbent_train.py": "seed", "results": history}
        self.post.assert_called_once_with(
            research.API, headers={"Authorization": "Bearer " + TEST_KEY}, timeout=(12, 150),
            allow_redirects=False, json={
                "model": self.chat.model, "thinking": {"type": "disabled"},
                "temperature": 0.7, "max_tokens": 2500,
                "messages": [
                    {"role": "system", "content": (research.ROOT / "program.md").read_text()},
                    {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
                ],
            },
        )
        expected = {"hypothesis": "试" * 1000, "recipe": obj["recipe"]}
        self.assertEqual(parse_proposal(content), expected)
        usage = {"total_tokens": 12, "prompt_tokens_details": {"cached_tokens": 4}}
        metadata = {"model": "served", "response_id": "request-1", "usage": usage}
        self.assertEqual(result, {**expected, "usage": usage, "calls": [metadata]})

    def test_only_supported_overrides_and_no_prompt_or_key_retention(self):
        first = {"total_tokens": 10, "prompt_tokens_details": {"cached_tokens": 2}}
        second = {"total_tokens": 7, "prompt_tokens_details": {"cached_tokens": 1, "text_tokens": 3}}
        self.post.side_effect = [
            reply("private answer", usage=first, id="a", extra="ignored"),
            reply("second answer", usage=second),
        ]
        stream = io.StringIO()
        with redirect_stdout(stream), redirect_stderr(stream), self.assertNoLogs():
            text = self.chat("private prompt", {"private input": 1}, temperature=0, max_tokens=40)
            self.assertEqual(text, "private answer")
            self.chat("second prompt", {})
        payload = self.post.call_args_list[0].kwargs["json"]
        self.assertEqual((payload["temperature"], payload["max_tokens"]), (0, 40))
        self.assertEqual(self.chat.calls, [
            {"model": "LongCat-2.5", "response_id": "a", "usage": first},
            {"model": "LongCat-2.5", "response_id": None, "usage": second},
        ])
        self.assertEqual(self.chat.usage, {
            "total_tokens": 17, "prompt_tokens_details": {"cached_tokens": 3, "text_tokens": 3},
        })
        self.assertEqual(first["prompt_tokens_details"], {"cached_tokens": 2})
        for text in (TEST_KEY, "private", "second answer"):
            self.assertNotIn(text, stream.getvalue() + repr(vars(self.chat)))
        for option in ("model", "headers", "url", "thinking", "messages"):
            with self.subTest(option=option), self.assertRaises(TypeError):
                self.chat("system", {}, **{option: "override"})
        self.assertEqual(self.post.call_count, 2)

    def test_missing_key_is_checked_at_call_time(self):
        self.getenv.assert_not_called()
        self.getenv.return_value = None
        with self.assertRaisesRegex(SystemExit, "LONGCAT_API_KEY"):
            self.chat("system", {})
        self.post.assert_not_called()
        self.getenv.return_value = TEST_KEY
        self.post.return_value = reply(None)
        self.assertEqual(self.chat("system", {}), "")
        self.assertEqual(self.chat.usage, {})

    def test_retry_after_backoff_and_final_success(self):
        self.post.side_effect = [
            requests.Timeout(), reply(status=429, headers={"Retry-After": "99"}),
            reply(status=503), reply("ok", usage={"total_tokens": 11}),
        ]
        self.assertEqual(self.chat("system", {}), "ok")
        self.assertEqual(self.sleep.call_args_list, [call(1), call(60), call(4)])
        self.assertEqual(self.post.call_count, 4)
        self.assertEqual(len(self.chat.calls), 1)
        self.assertEqual(self.chat.usage, {"total_tokens": 11})

    def test_failed_requests_never_log_headers_or_body(self):
        malformed = reply()
        malformed.json.side_effect = ValueError(TEST_KEY)
        for failure, attempts, error in [
            (requests.ConnectionError(TEST_KEY), 4, "timeout"),
            (requests.RequestException(TEST_KEY), 1, "request failed"),
            (reply(TEST_KEY, status=500), 4, "HTTP 500"),
            (reply(TEST_KEY, status=401), 1, "HTTP 401"),
            (malformed, 1, "Invalid LongCat response"),
        ]:
            with self.subTest(error=error):
                self.post.reset_mock()
                self.post.side_effect = [failure] * attempts
                stream = io.StringIO()
                with redirect_stdout(stream), redirect_stderr(stream), self.assertNoLogs():
                    with self.assertRaisesRegex(RuntimeError, error) as caught:
                        self.chat("system", {})
                self.assertEqual(self.post.call_count, attempts)
                trace = "".join(traceback.format_exception(caught.exception))
                self.assertNotIn(TEST_KEY, stream.getvalue() + trace)
                self.assertEqual(self.chat.calls, [])
                self.assertEqual(self.chat.usage, {})

    def test_credential_like_content_and_metadata_are_rejected(self):
        lookalike = "ak_" + "X" * 16
        for response in (reply(TEST_KEY), reply(lookalike), reply(id=TEST_KEY), reply(model=lookalike)):
            self.post.return_value = response
            with self.assertRaisesRegex(ValueError, "Credential-like"):
                self.chat("system", {})
            self.assertEqual(self.chat.calls, [])
        with self.assertRaisesRegex(ValueError, "Credential-like"):
            parse_proposal(lookalike)

    def test_invalid_proposals_still_count_usage(self):
        for text in ("", "oops", "[]", "null", '{"hypothesis":"h","recipe":42}'):
            with self.subTest(text=text):
                self.post.return_value = reply(text, usage={"total_tokens": 1})
                actual = parse_proposal(self.chat("system", {}))
                self.assertEqual(actual, {"invalid": "LongCat returned an invalid structured proposal"})
        self.assertEqual(self.chat.usage, {"total_tokens": 5})


if __name__ == "__main__":
    unittest.main()
