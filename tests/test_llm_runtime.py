"""Which deployments get a custom temperature (llm_runtime.py)."""
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_runtime import supports_custom_temperature, temperature_kwargs  # noqa: E402


@patch.dict(os.environ, {"LLM_MODEL_SUPPORTS_TEMPERATURE": "", "COMICBOOK_MODEL_SUPPORTS_TEMPERATURE": ""})
class TemperatureRule(unittest.TestCase):
    def test_router_and_reasoning_models_get_none(self):
        for name in ("model-router", "Model-Router", '"model-router"', "gpt-6-luna", "gpt-5.4", "o4-mini"):
            self.assertEqual(temperature_kwargs(1.3, name), {}, name)

    def test_older_models_keep_it(self):
        self.assertEqual(temperature_kwargs(0.7, "gpt-4o"), {"temperature": 0.7})

    def test_name_comes_from_the_environment(self):
        with patch.dict(os.environ, {"AZURE_OPENAI_MODEL": "model-router"}):
            self.assertFalse(supports_custom_temperature())

    def test_override_wins(self):
        with patch.dict(os.environ, {"LLM_MODEL_SUPPORTS_TEMPERATURE": "true"}):
            self.assertTrue(supports_custom_temperature("model-router"))


if __name__ == "__main__":
    unittest.main()
