import sys
import types
import unittest


def _install_stub_clients():
    for name in ("anthropic", "backoff", "openai", "google", "google.generativeai", "google.generativeai.types"):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            if name == "backoff":
                mod.on_exception = lambda *a, **kw: (lambda fn: fn)
                mod.expo = object()
            elif name == "openai":
                mod.RateLimitError = Exception
                mod.APITimeoutError = Exception
            elif name == "anthropic":
                mod.RateLimitError = Exception
                mod.APITimeoutError = Exception
            elif name == "google.generativeai.types":
                mod.GenerationConfig = object
            sys.modules[name] = mod


_install_stub_clients()

from ai_scientist.llm import extract_json_between_markers  # noqa: E402


class ExtractJsonBetweenMarkersTest(unittest.TestCase):
    def test_extracts_nested_json_without_markdown_fences(self):
        raw = 'Here is the review:\n{"Summary": "good", "Scores": {"Novelty": 4, "Clarity": 5}}\nDone.'
        parsed = extract_json_between_markers(raw)
        self.assertEqual(parsed, {"Summary": "good", "Scores": {"Novelty": 4, "Clarity": 5}})

    def test_extracts_case_insensitive_fenced_json(self):
        raw = "```JSON\n{\"Name\": \"test_idea\", \"Interestingness\": 8}\n```"
        self.assertEqual(extract_json_between_markers(raw), {"Name": "test_idea", "Interestingness": 8})

    def test_handles_none_and_invalid_input(self):
        self.assertIsNone(extract_json_between_markers(None))
        self.assertIsNone(extract_json_between_markers("no json here"))


if __name__ == "__main__":
    unittest.main()
