import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from geophires_x.formula_evaluator import _assign_resolved_value
from geophires_x.input_source_policy import INPUT_ROOT_SETTING
from geophires_x.input_source_policy import REMOTE_INPUT_SETTING
from geophires_x.input_source_policy import input_file_source
from geophires_x.Parameter import floatParameter


class ProfileInputTests(unittest.TestCase):
    def test_standalone_profile_url(self):
        url = "https://example.org/flow.xlsx"
        with patch.dict("os.environ", {REMOTE_INPUT_SETTING: "true"}, clear=True):
            self.assertEqual(input_file_source(url), url)
        with patch.dict("os.environ", {REMOTE_INPUT_SETTING: "false"}, clear=True), self.assertRaises(ValueError):
            input_file_source(url)

    def test_hosted_profiles_use_simulation_root(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {INPUT_ROOT_SETTING: directory}):
            workbook = Path(directory, "temperature.xlsx").resolve()
            self.assertEqual(input_file_source(workbook.name), workbook)
            self.assertEqual(input_file_source(workbook), workbook)
            with self.assertRaises(ValueError):
                input_file_source("../temperature.xlsx")
            with self.assertRaises(ValueError):
                input_file_source("https://example.org/temperature.xlsx")

    def test_float_formula_bounds(self):
        parameter = floatParameter("Target", Min=0.0, Max=10.0)
        for value in (0.0, 10.0):
            _assign_resolved_value(parameter, value)
            self.assertEqual(parameter.value, value)
        for value in (-1.0, 11.0, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                _assign_resolved_value(parameter, value)
