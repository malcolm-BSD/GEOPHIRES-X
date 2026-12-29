from __future__ import annotations

import json
import unittest

from geophires_x_schema_generator import GeophiresXSchemaGenerator
from geophires_x_schema_generator import HipRaXSchemaGenerator
from tests.base_test_case import BaseTestCase


class _CachedGeophiresXSchemaGenerator(GeophiresXSchemaGenerator):
    """Avoid rebuilding the same expensive dummy model for every schema assertion."""

    def __init__(self):
        super().__init__()
        self._parameters_json_cache: tuple[str, str] | None = None
        self._json_schema_cache: tuple[dict, dict] | None = None

    def get_parameters_json(self) -> tuple[str, str]:
        if self._parameters_json_cache is None:
            self._parameters_json_cache = super().get_parameters_json()
        return self._parameters_json_cache

    def generate_json_schema(self) -> tuple[dict, dict]:
        if self._json_schema_cache is None:
            self._json_schema_cache = super().generate_json_schema()
        return self._json_schema_cache


class GeophiresXSchemaGeneratorTestCase(BaseTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.generator = _CachedGeophiresXSchemaGenerator()
        cls.request_schema, cls.result_schema = cls.generator.generate_json_schema()
        input_parameters_json, cls.output_parameters_json = cls.generator.get_parameters_json()
        cls.input_parameters = json.loads(input_parameters_json)

    def test_standalone_request(self):
        properties = self.request_schema["properties"]
        self.assertEqual(set(properties), set(self.input_parameters))
        self.assertTrue(all("UI" not in p for p in self.input_parameters.values()))
        self.assertEqual(properties["Royalty Revenue Basis"]["default"], 1)
        self.assertEqual(
            ["Direct", "Derived"],
            [entry["value"] for entry in properties["VALCO Calculation Mode"]["enum_values"]],
        )
        self.assertEqual(
            [
                {"name": "BASELOAD", "value": "Baseload", "int_value": 1},
                {"name": "DISPATCHABLE", "value": "Dispatchable", "int_value": 2},
            ],
            properties["Operating Mode"]["enum_values"],
        )
        for name in (
            "Absorption Chiller Effect Type",
            "Heat Pump COP",
            "District Heating Demand Option",
            "WACC",
            "Improved Text Output File",
        ):
            self.assertIn(name, properties)
        self.assertNotIn("x-ui", self.request_schema)
        for definition in self.request_schema["properties"].values():
            self.assertNotIn("x-ui", definition)
            self.assertNotIn("x-dependencies", definition)

    def test_combined_load_profiles(self):
        expected = {
            "Operating Mode": {"enum": [2, "Dispatchable"]},
            "Power Plant Type": {"enum": [10]},
            "Dispatch Follow Both Thermal Demands": {"enum": [True]},
        }
        for name, rule in zip(("Annual Heat Demand", "Annual Cooling Demand"), self.request_schema["allOf"]):
            self.assertEqual(
                [
                    {"not": {"properties": expected, "required": list(expected)}},
                    {"required": [name], "properties": {name: {"minItems": 1}}},
                ],
                rule["anyOf"],
            )
        self.assertEqual(len(self.request_schema["allOf"]), 2)

    def test_hip_ra_x_dependency_metadata_is_explicit(self):
        request_schema, _ = HipRaXSchemaGenerator().generate_json_schema()

        self.assertEqual(
            {
                "depends_on": ["Reservoir Temperature"],
                "behavior": "derived_when_omitted_or_below_minimum",
            },
            request_schema["properties"]["Reservoir Depth"]["x-dependencies"],
        )
        self.assertEqual(
            ["Reservoir Temperature", "Reservoir Pressure"],
            request_schema["properties"]["Density Of Reservoir Fluid"]["x-dependencies"]["depends_on"],
        )

    def test_parameters_rst(self):
        rst = self.generator.generate_parameters_reference_rst()
        self.assertIsNotNone(rst)  # TODO sanity checks on content

    def test_outputs_rst(self):
        rst = self.generator.get_output_params_table_rst(self.output_parameters_json)

        self.assertIn(
            """ECONOMIC PARAMETERS
-------------------
    .. list-table:: ECONOMIC PARAMETERS Outputs
       :header-rows: 1

       * - Name
         - Description
         - Preferred Units
         - Default Value Type
       * - Economic Model
""",
            rst,
        )

        self.assertIn(
            """       * - Project IRR
         - Project Internal Rate of Return
         - %
         - number
""",
            rst,
        )

    def test_get_json_schema(self):
        req_schema, result_schema = self.request_schema, self.result_schema
        self.assertIsNotNone(req_schema)  # TODO sanity checks on content
        self.assertIsNotNone(result_schema)  # TODO sanity checks on content

        print(f"Generated result schema: {json.dumps(result_schema, indent=2)}")

        def get_result_prop(cat: str, name: str) -> dict:
            return result_schema["properties"][cat]["properties"][name]

        self.assertIn(
            "multiple of invested capital",
            get_result_prop("ECONOMIC PARAMETERS", "Project MOIC")["description"].lower(),
        )

        self.assertIn(
            "Wellfield cost. ", get_result_prop("CAPITAL COSTS (M$)", "Drilling and completion costs")["description"]
        )

        self.assertIn("Do XLCO(E|H|C) Calculations", req_schema["properties"])
        self.assertIn("XLCO(E|H|C) Carbon Price", req_schema["properties"])
        self.assertIn("XLCOH Avoided Emissions Intensity", req_schema["properties"])
        self.assertIn("XLCO(E|H|C) Carbon Price", req_schema["properties"])
        self.assertIn("XLCOH Thermal REC", req_schema["properties"])
        self.assertIn("XLCO(E|H|C) Water Shadow Price", req_schema["properties"])
        self.assertIn("XLCOC Avoided Emissions Intensity", req_schema["properties"])
        self.assertIn("XLCO(E|H|C) Carbon Price", req_schema["properties"])
        self.assertIn("XLCOC Thermal REC", req_schema["properties"])
        self.assertIn("XLCO(E|H|C) Water Shadow Price", req_schema["properties"])
        self.assertIn("Idle Rig Discount Rate", req_schema["properties"])
        self.assertIn("Do VALCO(E|H|C) Calculations", req_schema["properties"])
        self.assertIn("VALCO Calculation Mode", req_schema["properties"])
        self.assertIn("Project Latitude", req_schema["properties"])
        self.assertIn("Project Longitude", req_schema["properties"])
        self.assertIn("Weather Data Year", req_schema["properties"])
        self.assertEqual(-90.0, req_schema["properties"]["Project Latitude"]["minimum"])
        self.assertEqual(90.0, req_schema["properties"]["Project Latitude"]["maximum"])
        self.assertEqual(-180.0, req_schema["properties"]["Project Longitude"]["minimum"])
        self.assertEqual(180.0, req_schema["properties"]["Project Longitude"]["maximum"])
        self.assertEqual(2024, req_schema["properties"]["Weather Data Year"]["default"])
        self.assertIn("VALCOE System Average Energy Value", req_schema["properties"])
        self.assertIn("VALCOE Technology Capacity Value", req_schema["properties"])
        self.assertIn("VALCOE Basis Capacity Value", req_schema["properties"])
        self.assertIn("VALCOE Capacity Credit", req_schema["properties"])
        self.assertIn("VALCOE Base Flexibility Value", req_schema["properties"])
        self.assertIn("VALCOE Flexibility Multiplier", req_schema["properties"])
        self.assertIn("VALCOH System Average Flexibility Value", req_schema["properties"])
        self.assertIn("VALCOH Technology Energy Value", req_schema["properties"])
        self.assertIn("VALCOH Basis Capacity Value", req_schema["properties"])
        self.assertIn("VALCOH Capacity Credit", req_schema["properties"])
        self.assertIn("VALCOH Base Flexibility Value", req_schema["properties"])
        self.assertIn("VALCOH Flexibility Multiplier", req_schema["properties"])
        self.assertIn("VALCOC System Average Capacity Value", req_schema["properties"])
        self.assertIn("VALCOC Technology Flexibility Value", req_schema["properties"])
        self.assertIn("VALCOC Basis Capacity Value", req_schema["properties"])
        self.assertIn("VALCOC Capacity Credit", req_schema["properties"])
        self.assertIn("VALCOC Base Flexibility Value", req_schema["properties"])
        self.assertIn("VALCOC Flexibility Multiplier", req_schema["properties"])
        self.assertIn(
            "Extended Electricity Breakeven Price (XLCOE Market)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Extended Electricity Breakeven Price (XLCOE Market + Social)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Extended Heat Breakeven Price (XLCOH Market)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Extended Heat Breakeven Price (XLCOH Market + Social)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Extended Cooling Breakeven Price (XLCOC Market)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Extended Cooling Breakeven Price (XLCOC Market + Social)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Value-Adjusted Electricity Breakeven Price (VALCOE)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "VALCOE Energy Adjustment",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Value-Adjusted Heat Breakeven Price (VALCOH)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "VALCOH Capacity Adjustment",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Value-Adjusted Cooling Breakeven Price (VALCOC)",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "VALCOC Flexibility Adjustment",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertIn(
            "Maximum Flowrate per production well",
            result_schema["properties"]["SUMMARY OF RESULTS"]["properties"],
        )
        self.assertEqual(
            ["thermal", "cooling", "electric"],
            get_result_prop("Dispatch Summary", "demand_type")["enum"],
        )
        self.assertIn(
            "analysis_window",
            result_schema["properties"]["Dispatch Summary"]["required"],
        )
        self.assertIn("Dispatch Profile", result_schema["properties"])
        self.assertEqual(
            ["schema_version", "columns", "rows"],
            result_schema["properties"]["Dispatch Profile"]["required"],
        )


if __name__ == "__main__":
    unittest.main()
