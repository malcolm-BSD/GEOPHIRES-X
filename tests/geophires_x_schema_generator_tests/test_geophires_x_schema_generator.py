from __future__ import annotations

import json
import unittest
from collections.abc import Iterator
from contextlib import contextmanager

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

    def setUp(self) -> None:
        super().setUp()
        self._grouped_subtest_failures: list[str] = []

    def tearDown(self) -> None:
        super().tearDown()
        if self._grouped_subtest_failures:
            self.fail("Grouped schema validation failures:\n" + "\n".join(self._grouped_subtest_failures))

    @contextmanager
    def subTest(self, msg=None, **params) -> Iterator[None]:
        """Run every table-driven check but report one result per test method instead of thousands of subtests."""
        try:
            yield
        except self.failureException as exc:
            context = msg if msg is not None else ", ".join(f"{key}={value!r}" for key, value in params.items())
            self._grouped_subtest_failures.append(f"{context}: {exc}")

    def test_geophires_x_enablement_dependencies_are_explicit(self):
        request_schema = self.request_schema

        self.assertEqual(
            [{"parameter": "Reservoir Model", "operator": "in", "values": [6]}],
            request_schema["properties"]["TOUGH2 Executable Path"]["x-dependencies"]["conditions"],
        )
        self.assertEqual(
            [
                {"parameter": "Reservoir Model", "operator": "in", "values": [8]},
                {"parameter": "Well Geometry Configuration", "operator": "in", "values": [1, 5]},
                {"parameter": "Flowrate Model", "operator": "in", "values": [2]},
            ],
            request_schema["properties"]["Flowrate File"]["x-dependencies"]["conditions"],
        )
        self.assertEqual(
            "enable",
            request_schema["properties"]["Drawdown Parameter"]["x-dependencies"]["effect"],
        )
        self.assertEqual(
            [{"parameter": "Economic Model", "operator": "in", "values": [1]}],
            request_schema["properties"]["Fixed Charge Rate"]["x-dependencies"]["conditions"],
        )
        self.assertNotIn("x-dependencies", request_schema["properties"]["Discount Rate"])

        input_parameters = self.input_parameters
        source_dependencies = {
            name: parameter["UI"]["dependency"]
            for name, parameter in input_parameters.items()
            if parameter["UI"]["dependency"] is not None
        }
        schema_dependencies = {
            name: definition["x-dependencies"]
            for name, definition in request_schema["properties"].items()
            if "x-dependencies" in definition
        }
        self.assertEqual(325, len(source_dependencies))
        self.assertEqual(
            schema_dependencies["Water Cost Adjustment Factor"]["conditions"],
            schema_dependencies["Makeup Water Price"]["conditions"],
        )
        self.assertEqual(set(source_dependencies), set(schema_dependencies))
        for name, source_dependency in source_dependencies.items():
            with self.subTest(parameter=name):
                emitted_dependency = {
                    key: value for key, value in schema_dependencies[name].items() if key != "depends_on"
                }
                self.assertEqual(source_dependency, emitted_dependency)

    def test_campus_demand_enablement_and_required_markers(self):
        fields = self.request_schema["properties"]
        for product, source in (("Heat", 1), ("Cooling", 3)):
            name = f"Annual {product} Demand"
            rule = fields[name]["x-dependencies"]
            self.assertEqual(
                rule["conditions"], [{"parameter": "Operating Mode", "operator": "in", "values": [2, "Dispatchable"]}]
            )
            self.assertEqual(rule["match"], "all")
            self.assertEqual(
                rule["any_conditions"],
                [
                    {"parameter": "Power Plant Type", "operator": "in", "values": [10]},
                    {"parameter": "Dispatch Demand Source", "operator": "in", "values": [source, name]},
                ],
            )
            predicate = fields[name]["x-ui"]["required_when"]
            self.assertEqual(
                predicate["properties"],
                {
                    "Operating Mode": {"enum": [2, "Dispatchable"]},
                    "Power Plant Type": {"enum": [10]},
                    "Dispatch Follow Both Thermal Demands": {"enum": [True]},
                },
            )
            self.assertEqual(set(predicate["required"]), set(predicate["properties"]))
            self.assertIn(
                {"anyOf": [{"not": predicate}, {"required": [name], "properties": {name: {"minItems": 1}}}]},
                self.request_schema["allOf"],
            )
        allocation = fields["Heat Allocation to Chiller"]["x-dependencies"]
        self.assertEqual(allocation["match"], "all")
        self.assertEqual(
            allocation["conditions"],
            [
                {"parameter": "Power Plant Type", "operator": "in", "values": [10]},
                {"parameter": "Dispatch Follow Both Thermal Demands", "operator": "in", "values": [False]},
            ],
        )

    def test_royalty_form_choices(self):
        fields = self.request_schema["properties"]
        rule = fields["District Heating Royalty Basis"]["x-dependencies"]
        self.assertEqual(rule["match"], "all")
        self.assertEqual(
            rule["conditions"],
            [
                {"parameter": "Power Plant Type", "operator": "in", "values": [7]},
                {"parameter": "Royalty Revenue Basis", "operator": "in", "values": [2, 4, "Heat", "All energy sales"]},
            ],
        )
        warning = fields["Royalty Revenue Basis"]["x-ui"]["warning"]
        self.assertEqual(
            warning["when"]["properties"],
            {
                "End-Use Option": {"enum": [2]},
                "Royalty Revenue Basis": {"enum": [1, "Electricity"]},
                "Royalty Rate": {"type": "number", "minimum": 0, "exclusiveMinimum": True},
            },
        )
        self.assertEqual(warning["when"]["required"], ["End-Use Option", "Royalty Rate"])
        self.assertEqual(fields["Royalty Revenue Basis"]["default"], 1)

    def test_economic_model_dependencies_match_runtime_consumers(self):
        input_parameters = self.input_parameters

        for parameter_name in ["Discount Rate", "Investment Tax Credit Rate"]:
            with self.subTest(unrestricted=parameter_name):
                self.assertIsNone(input_parameters[parameter_name]["UI"]["dependency"])

        for parameter_name in [
            "Fraction of Investment in Bonds",
            "Inflated Bond Interest Rate",
            "Combined Income Tax Rate",
            "Property Tax Rate",
        ]:
            with self.subTest(bicycle_and_sam=parameter_name):
                dependency = input_parameters[parameter_name]["UI"]["dependency"]
                self.assertEqual("all", dependency["match"])
                self.assertEqual(
                    [{"parameter": "Economic Model", "operator": "in", "values": [3, 5]}],
                    dependency["conditions"],
                )

        for parameter_name in ["Inflated Equity Interest Rate", "Gross Revenue Tax Rate"]:
            with self.subTest(bicycle_only=parameter_name):
                dependency = input_parameters[parameter_name]["UI"]["dependency"]
                self.assertEqual(
                    [{"parameter": "Economic Model", "operator": "in", "values": [3]}],
                    dependency["conditions"],
                )

        inflation_dependency = input_parameters["Inflation Rate"]["UI"]["dependency"]
        self.assertEqual("any", inflation_dependency["match"])
        self.assertEqual(
            [
                {"parameter": "Economic Model", "operator": "in", "values": [3, 5]},
                {
                    "parameter": "Production Tax Credit Inflation Adjusted",
                    "operator": "in",
                    "values": [True],
                },
            ],
            inflation_dependency["conditions"],
        )

        construction_inflation_dependency = input_parameters["Inflation Rate During Construction"]["UI"]["dependency"]
        self.assertEqual("any", construction_inflation_dependency["match"])
        self.assertEqual(
            [
                {"parameter": "Economic Model", "operator": "in", "values": [1, 2, 3, 5]},
                {"parameter": "Reservoir Model", "operator": "in", "values": [7]},
            ],
            construction_inflation_dependency["conditions"],
        )

        construction_loan_upfront_fee_ui = input_parameters["Construction Loan Up-Front Fee"]["UI"]
        self.assertEqual("Economics", construction_loan_upfront_fee_ui["tab"])
        self.assertEqual("SAM financing, construction, and royalties", construction_loan_upfront_fee_ui["group"])
        self.assertEqual(1375, construction_loan_upfront_fee_ui["order"])
        self.assertEqual(
            [{"parameter": "Economic Model", "operator": "in", "values": [5]}],
            construction_loan_upfront_fee_ui["dependency"]["conditions"],
        )

        for parameter_name in [
            "Operation & Maintenance Cost of Surface Plant",
            "Capital Cost for Surface Plant for Direct-use System",
        ]:
            with self.subTest(clgs_only=parameter_name):
                dependency = input_parameters[parameter_name]["UI"]["dependency"]
                self.assertEqual("all", dependency["match"])
                self.assertIn(
                    {"parameter": "Economic Model", "operator": "in", "values": [4]},
                    dependency["conditions"],
                )

    def test_ui_subgroups_are_complete_and_ordered(self):
        input_parameters = self.input_parameters

        for parameter_name, parameter in input_parameters.items():
            with self.subTest(group_is_declared=parameter_name):
                self.assertTrue(parameter["UI"]["group"].strip())

        placements = {}
        for parameter_name, parameter in input_parameters.items():
            ui = parameter["UI"]
            placement = (ui["tab"], ui["group"], ui["order"])
            with self.subTest(unique_placement=placement):
                self.assertNotIn(placement, placements)
            placements[placement] = parameter_name

        legacy_groups = {
            "Economic parameters",
            "VALCO parameters",
            "Direct-use heat and co-generation parameters",
            "Direct-use heat and co-generation price parameters",
            "Electricity and co-generation price parameters",
            "cooling price parameters",
            "Revenue and pricing",
            "AddOn economics",
            "Carbon pricing and emissions",
            "S-DAC-GT costs and finance",
            "S-DAC-GT energy inputs",
            "S-DAC-GT emissions and credits",
            "S-DAC-GT scenario multipliers",
        }
        self.assertFalse(legacy_groups & {parameter["UI"]["group"] for parameter in input_parameters.values()})

        expected_ordered_groups = {
            ("Project", "Output and reporting"): [
                "Improved Text Output File",
                "HTML Output File",
                "Dispatch Profile Output File",
                "Print Output to Console",
                "Generate Dispatch HTML Graphs",
            ],
            ("Economics", "Common operating costs"): [
                "Wellfield O&M Cost",
                "Wellfield O&M Cost Adjustment Factor",
                "Surface Plant O&M Cost",
                "Surface Plant O&M Cost Adjustment Factor",
                "Water Cost",
                "Water Cost Adjustment Factor",
                "Makeup Water Price",
                "Absorption Chiller O&M Cost",
            ],
            ("Economics", "Common cost overrides"): [
                "Total Capital Cost",
                "Total O&M Cost",
                "Exploration Capital Cost",
                "Exploration Capital Cost Adjustment Factor",
                "Contingency Percentage",
                "Common Indirect Capital Cost Percentage",
            ],
            ("Economics", "Common Development costs (CAPEX)"): [
                "Well Drilling Cost Correlation",
                "Well Drilling and Completion Capital Cost",
                "Well Drilling and Completion Capital Cost Adjustment Factor",
                "Injection Well Drilling and Completion Capital Cost",
                "Injection Well Drilling and Completion Capital Cost Adjustment Factor",
                "Well Drilling and Completion Indirect Capital Cost Percentage",
                "All-in Nonvertical Drilling Costs",
                "Redrilling Learning Rate",
                "Reservoir Stimulation Capital Cost",
                "Reservoir Stimulation Capital Cost Adjustment Factor",
                "Reservoir Stimulation Capital Cost per Injection Well",
                "Reservoir Stimulation Capital Cost per Production Well",
                "Reservoir Stimulation Capital Cost per Fracture Surface Area",
                "Reservoir Stimulation Indirect Capital Cost Percentage",
                "Field Gathering System Capital Cost",
                "Field Gathering System Capital Cost Adjustment Factor",
            ],
            ("Economics", "Common surface plant and end-use costs"): [
                "Surface Plant Capital Cost",
                "Surface Plant Capital Cost Adjustment Factor",
                "Capital Cost for Power Plant for Electricity Generation",
                "Absorption Chiller Capital Cost",
                "Heat Pump Capital Cost",
                "Peaking Fuel Cost Rate",
                "Peaking Boiler Efficiency",
                "Peaking Boiler Cost per kW",
                "Transmission/pipeline Cost",
                "CHP Electrical Plant Cost Allocation Ratio",
            ],
            ("Economics", "District heating network economics"): [
                "District Heating Piping Cost Rate",
                "Total District Heating Network Cost",
                "District Heating O&M Cost",
                "District Heating Network Piping Length",
                "District Heating Road Length",
                "District Heating Land Area",
                "District Heating Population",
            ],
            ("Economics", "Common revenues, incentives, and employment"): [
                "Starting Electricity Sale Price",
                "Ending Electricity Sale Price",
                "Electricity Escalation Start Year",
                "Electricity Escalation Rate Per Year",
                "Starting Heat Sale Price",
                "Ending Heat Sale Price",
                "Heat Escalation Start Year",
                "Heat Escalation Rate Per Year",
                "Starting Cooling Sale Price",
                "Ending Cooling Sale Price",
                "Cooling Escalation Start Year",
                "Cooling Escalation Rate Per Year",
                "Annual License Fees Etc",
                "One-time Flat License Fees Etc",
                "Other Incentives",
                "One-time Grants Etc",
                "Production Tax Credit Electricity",
                "Production Tax Credit Heat",
                "Production Tax Credit Cooling",
                "Production Tax Credit Duration",
                "Production Tax Credit Inflation Adjusted",
                "Estimated Jobs Created per MW of Electricity Produced",
            ],
            ("Economics", "Carbon Pricing"): [
                "Starting Carbon Credit Value",
                "Ending Carbon Credit Value",
                "Carbon Escalation Start Year",
                "Carbon Escalation Rate Per Year",
                "Current Grid CO2 production",
                "CO2 produced by Natural Gas",
            ],
            ("Economics", "Add-ons"): [
                "AddOn Nickname",
                "AddOn CAPEX",
                "AddOn OPEX",
                "AddOn Electricity Gained",
                "AddOn Heat Gained",
                "AddOn Profit Gained",
            ],
            ("Economics", "S-DAC-GT"): [
                "WACC",
                "S-DAC-GT CAPEX",
                "S-DAC-GT OPEX",
                "S-DAC-GT CO2 Transportation Cost",
                "S-DAC-GT CO2 Storage Cost",
                "S-DAC-GT Sorbent Replacement Frequency",
                "S-DAC-GT Sorbent Replacement Cost",
                "S-DAC-GT Electrical Energy",
                "S-DAC-GT Thermal Energy",
                "S-DAC-GT Natural Gas Price",
                "S-DAC-GT Natural Gas Energy Density",
                "S-DAC-GT CO2 Percent Energy Devoted To Process",
                "S-DAC-GT CO2 Intensity of Electricity",
                "S-DAC-GT CO2 Intensity of Natural Gas",
                "S-DAC-GT Carbon Credit Price",
                "S-DAC-GT Carbon Credit Duration",
                "S-DAC-GT CAPEX Multiplier",
                "S-DAC-GT OPEX Multiplier",
                "S-DAC-GT Thermal Energy Multiplier",
            ],
            ("Economics", "VALCO"): [
                "VALCO Calculation Mode",
                *[name for name in input_parameters if name.startswith("VALCOE ")],
                *[name for name in input_parameters if name.startswith("VALCOH ")],
                *[name for name in input_parameters if name.startswith("VALCOC ")],
            ],
        }
        for (tab, group), expected_names in expected_ordered_groups.items():
            actual_names = sorted(
                (
                    (parameter["UI"]["order"], name)
                    for name, parameter in input_parameters.items()
                    if parameter["UI"]["tab"] == tab and parameter["UI"]["group"] == group
                ),
            )
            with self.subTest(tab=tab, ordered_group=group):
                self.assertEqual(expected_names, [name for _, name in actual_names])

        for group in {parameter["UI"]["group"] for parameter in input_parameters.values()}:
            ordered_group_names = [
                name
                for _, name in sorted(
                    (parameter["UI"]["order"], name)
                    for name, parameter in input_parameters.items()
                    if parameter["UI"]["group"] == group
                )
            ]
            for index, parameter_name in enumerate(ordered_group_names):
                if not parameter_name.endswith("Cost Adjustment Factor"):
                    continue
                with self.subTest(group=group, paired_adjustment_factor=parameter_name):
                    self.assertGreater(index, 0)
                    self.assertEqual(
                        ordered_group_names[index - 1] + " Adjustment Factor",
                        parameter_name,
                    )

        economics_group_minimum_orders = {
            group: min(
                parameter["UI"]["order"]
                for parameter in input_parameters.values()
                if parameter["UI"]["tab"] == "Economics" and parameter["UI"]["group"] == group
            )
            for group in {
                parameter["UI"]["group"]
                for parameter in input_parameters.values()
                if parameter["UI"]["tab"] == "Economics"
            }
        }
        expected_economics_group_sequence = [
            "Common financial assumptions",
            "Common revenues, incentives, and employment",
            "Add-ons",
            "Carbon Pricing",
            "S-DAC-GT",
            "VALCO",
            "XLCO",
        ]
        self.assertEqual(
            sorted(
                expected_economics_group_sequence,
                key=economics_group_minimum_orders.__getitem__,
            ),
            expected_economics_group_sequence,
        )

        expected_moved_parameters = {
            "Fixed Charge Rate": "Common financial assumptions",
            "Fraction of Investment in Bonds": "Tax-aware financing — BICYCLE and SAM",
            "Salvage Value Rate": "SAM financing, construction, and royalties",
            "Bond Financing Start Year": "SAM financing, construction, and royalties",
            "Fixed Internal Rate": "Common financial assumptions",
            "Exploration Capital Cost": "Common cost overrides",
            "Exploration Capital Cost Adjustment Factor": "Common cost overrides",
            "Contingency Percentage": "Common cost overrides",
            "Common Indirect Capital Cost Percentage": "Common cost overrides",
            "Transmission/pipeline Cost": "Common surface plant and end-use costs",
        }
        for parameter_name, expected_group in expected_moved_parameters.items():
            with self.subTest(moved_parameter=parameter_name):
                self.assertEqual(expected_group, input_parameters[parameter_name]["UI"]["group"])

    def test_xlco_groups_and_dependencies_match_active_commodities(self):
        input_parameters = self.input_parameters

        expected_placement = {
            "Social Discount Rate": ("XLCO", 540),
            "XLCO(E|H|C) Carbon Price": ("XLCO", 550),
            "XLCO(E|H|C) Water Shadow Price": ("XLCO", 560),
            "Idle Rig Discount Rate": ("XLCO", 570),
            "XLCO(E|H|C) Construction Jobs Per Rig": ("XLCO", 580),
            "XLCO(E|H|C) Operations Jobs Per MW": ("XLCO", 590),
            "XLCO(E|H|C) Indirect Jobs Multiplier": ("XLCO", 600),
            "XLCO(E|H|C) Average Monthly Wage": ("XLCO", 610),
            "XLCOE Avoided Emissions Intensity": ("XLCO", 620),
            "XLCOE REC Price": ("XLCO", 630),
            "XLCOE Displaced Water Use Intensity": ("XLCO", 640),
            "XLCOH Avoided Emissions Intensity": ("XLCO", 650),
            "XLCOH Thermal REC": ("XLCO", 660),
            "XLCOH Displaced Water Use Intensity": ("XLCO", 670),
            "XLCOC Avoided Emissions Intensity": ("XLCO", 680),
            "XLCOC Thermal REC": ("XLCO", 690),
            "XLCOC Displaced Water Use Intensity": ("XLCO", 700),
        }
        for parameter_name, (group, order) in expected_placement.items():
            with self.subTest(placement=parameter_name):
                ui = input_parameters[parameter_name]["UI"]
                self.assertEqual("Economics", ui["tab"])
                self.assertEqual(group, ui["group"])
                self.assertEqual(order, ui["order"])
                self.assertNotEqual("XLCO parameters", ui["group"])

        xlco_enabled = {
            "parameter": "Do XLCO(E|H|C) Calculations",
            "operator": "in",
            "values": [True],
        }
        for parameter_name in list(expected_placement)[:8]:
            with self.subTest(shared_dependency=parameter_name):
                dependency = input_parameters[parameter_name]["UI"]["dependency"]
                self.assertEqual("all", dependency["match"])
                self.assertEqual([xlco_enabled], dependency["conditions"])

        electricity_conditions = [
            xlco_enabled,
            {"parameter": "End-Use Option", "operator": "in", "values": [1, 31, 32, 41, 42, 51, 52]},
        ]
        for parameter_name in list(expected_placement)[8:11]:
            with self.subTest(electricity_dependency=parameter_name):
                self.assertEqual(
                    electricity_conditions,
                    input_parameters[parameter_name]["UI"]["dependency"]["conditions"],
                )

        heat_conditions = [
            xlco_enabled,
            {"parameter": "End-Use Option", "operator": "in", "values": [2, 31, 32, 41, 42, 51, 52]},
            {"parameter": "Power Plant Type", "operator": "in", "values": [1, 2, 3, 4, 6, 7, 8, 9]},
        ]
        for parameter_name in list(expected_placement)[11:14]:
            with self.subTest(heat_dependency=parameter_name):
                self.assertEqual(
                    heat_conditions,
                    input_parameters[parameter_name]["UI"]["dependency"]["conditions"],
                )

        cooling_conditions = [
            xlco_enabled,
            {"parameter": "End-Use Option", "operator": "in", "values": [2]},
            {"parameter": "Power Plant Type", "operator": "in", "values": [5]},
        ]
        for parameter_name in list(expected_placement)[14:]:
            with self.subTest(cooling_dependency=parameter_name):
                self.assertEqual(
                    cooling_conditions,
                    input_parameters[parameter_name]["UI"]["dependency"]["conditions"],
                )

    def test_additional_economic_dependencies_preserve_alternate_runtime_paths(self):
        input_parameters = self.input_parameters

        self.assertEqual(
            {
                "effect": "enable",
                "match": "any",
                "conditions": [
                    {"parameter": "Economic Model", "operator": "in", "values": [4]},
                    {"parameter": "Well Drilling Cost Correlation", "operator": "in", "values": [5]},
                ],
                "reason": "Used by CLGS or by the simple per-meter drilling-cost method.",
            },
            input_parameters["All-in Vertical Drilling Costs"]["UI"]["dependency"],
        )
        self.assertEqual(
            [{"parameter": "Well Geometry Configuration", "operator": "in", "values": [1, 2, 4, 5]}],
            input_parameters["All-in Nonvertical Drilling Costs"]["UI"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [{"parameter": "End-Use Option", "operator": "in", "values": [1, 31, 32, 41, 42, 51, 52]}],
            input_parameters["Capital Cost for Power Plant for Electricity Generation"]["UI"]["dependency"][
                "conditions"
            ],
        )
        transmission_dependency = input_parameters["Transmission/pipeline Cost"]["UI"]["dependency"]
        self.assertEqual("any", transmission_dependency["match"])
        self.assertEqual(
            [
                {"parameter": "Total Capital Cost", "operator": "provided", "values": [False]},
                {"parameter": "Economic Model", "operator": "in", "values": [4]},
            ],
            transmission_dependency["conditions"],
        )

        direct_use_clgs_conditions = input_parameters["Capital Cost for Surface Plant for Direct-use System"]["UI"][
            "dependency"
        ]["conditions"]
        self.assertIn(
            {"parameter": "End-Use Option", "operator": "in", "values": [2]},
            direct_use_clgs_conditions,
        )
        self.assertNotIn(
            {"parameter": "End-Use Option", "operator": "in", "values": [2]},
            input_parameters["Operation & Maintenance Cost of Surface Plant"]["UI"]["dependency"]["conditions"],
        )

        valco_heat_names = [
            "VALCOH System Average Energy Value",
            "VALCOH Technology Energy Value",
            "VALCOH System Average Capacity Value",
            "VALCOH Technology Capacity Value",
            "VALCOH System Average Flexibility Value",
            "VALCOH Technology Flexibility Value",
            "VALCOH Basis Capacity Value",
            "VALCOH Capacity Credit",
            "VALCOH Base Flexibility Value",
            "VALCOH Flexibility Multiplier",
        ]
        heat_plant_condition = {
            "parameter": "Power Plant Type",
            "operator": "in",
            "values": [1, 2, 3, 4, 6, 7, 8, 9],
        }
        for parameter_name in valco_heat_names:
            with self.subTest(valco_heat_dependency=parameter_name):
                self.assertIn(
                    heat_plant_condition,
                    input_parameters[parameter_name]["UI"]["dependency"]["conditions"],
                )

        self.assertEqual(
            [
                {"parameter": "Do Carbon Price Calculations", "operator": "in", "values": [True]},
                {"parameter": "End-Use Option", "operator": "in", "values": [1, 31, 32, 41, 42, 51, 52]},
            ],
            input_parameters["Current Grid CO2 production"]["UI"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                {"parameter": "Do Carbon Price Calculations", "operator": "in", "values": [True]},
                {"parameter": "End-Use Option", "operator": "in", "values": [2, 31, 32, 41, 42, 51, 52]},
            ],
            input_parameters["CO2 produced by Natural Gas"]["UI"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [{"parameter": "End-Use Option", "operator": "in", "values": [1, 31, 32, 41, 42, 51, 52]}],
            input_parameters["Estimated Jobs Created per MW of Electricity Produced"]["UI"]["dependency"]["conditions"],
        )

    def test_surface_plant_groups_and_dependencies_match_runtime_routing(self):
        input_parameters = self.input_parameters

        expected_group_members = {
            "Plant configuration": ["Power Plant Type"],
            "Thermal energy storage": ["TESS Enabled"],
            "Absorption chiller": [
                "Use Advanced Absorption Chiller",
                "Absorption Chiller COP",
                "Heat Allocation to Chiller",
            ],
            "Injection conditions": ["Injection Temperature Model", "Injection Temperature"],
            "Common plant operation": [
                "Circulation Pump Efficiency",
                "Utilization Factor",
                "End-Use Efficiency Factor",
                "Ambient Temperature",
                "Surface Piping Length",
                "Plant Outlet Pressure",
            ],
            "Energy prices": ["Electricity Rate", "Heat Rate"],
            "Weather data": ["Weather Data Year"],
            "Cogeneration configuration": ["CHP Fraction", "CHP Bottoming Entering Temperature"],
            "Project delivery": ["Construction Years"],
            "District heating demand": ["District Heating Demand Option"],
            "Dispatch configuration": [
                "Dispatch Follow Both Thermal Demands",
                "Dispatch Demand Source",
                "Dispatch Flow Strategy",
                "Maximum Dispatch Flow Fraction",
                "Minimum Dispatch Flow Fraction",
                "Minimum Dispatch Runtime Fraction",
                "Dispatch Analysis Start Year",
                "Dispatch Analysis End Year",
            ],
            "Dispatch demand profiles": [
                "Annual Heat Demand",
                "Annual Electricity Demand",
                "Annual Cooling Demand",
            ],
            "TESS design and cost": [
                "TESS Volume",
                "TESS Cost per Cubic Meter",
                "TESS Fixed O&M Fraction",
                "TESS Working Fluid",
                "TESS Pressure Mode",
                "TESS Pressure",
                "TESS Pressure Safety Factor",
            ],
            "TESS thermal limits": [
                "TESS Minimum Useful Temperature",
                "TESS Maximum Temperature",
                "TESS Target Temperature",
                "TESS Initial Temperature",
                "TESS Deadband Range",
            ],
            "TESS performance": [
                "TESS Charge Efficiency",
                "TESS Discharge Efficiency",
                "TESS Daily Heat Loss Fraction",
                "TESS Maximum Charge Power",
                "TESS Maximum Discharge Power",
                "TESS Subhourly Demand Peak Multiplier",
            ],
            "TESS controls": [
                "TESS Charge Control Strategy",
                "TESS Charge Flow Fraction",
                "TESS Moving Average Window",
                "TESS SOC Control Gain",
            ],
            "SBT working-fluid properties": [
                "Working Fluid Heat Capacity",
                "Working Fluid Density",
                "Working Fluid Thermal Conductivity",
                "Working Fluid Dynamic Viscosity",
            ],
            "AGS thermodynamic reference": ["Dead-state Pressure"],
            "AGS CO2 power cycle": [
                "Isentropic Efficiency for CO2 Turbine",
                "Generator Conversion Efficiency",
                "Isentropic Efficiency for CO2 Compressor",
                "CO2 Temperature Decline with Cooling",
                "CO2 Turbine Outlet Pressure",
            ],
            "Advanced chiller model": [
                "Absorption Chiller Use Pint",
                "Absorption Chiller Use CoolProp",
                "Absorption Chiller Refrigerant Family",
                "Absorption Chiller Effect Type",
                "Absorption Chiller Effect Multiplier Override",
                "Absorption Chiller Catalog Path",
            ],
            "Chiller hydraulics": [
                "Absorption Chiller Chilled DeltaT",
                "Absorption Chiller Pump Head",
                "Absorption Chiller Pump Efficiency",
            ],
            "Chiller part-load and dispatch": [
                "Absorption Chiller Min Part Load Ratio",
                "Absorption Chiller Turndown Ratio",
                "Absorption Chiller Dispatch Strategy",
                "Absorption Chiller PLR Segments",
            ],
            "Chiller temperature profiles": [
                "Absorption Chiller Use Hourly Temperatures",
                "Absorption Chiller Generator Temperature Profile",
                "Absorption Chiller Evaporator Temperature Profile",
                "Absorption Chiller Condenser Temperature Profile",
            ],
            "District heating demand file": [
                "District Heating Demand File Name",
                "District Heating Demand Data Time Resolution",
                "District Heating Demand Data Column Number",
            ],
            "District heating weather demand": [
                "Temperature File Name",
                "Temperature Data Column Number",
                "Number of Housing Units",
                "Constant Anchor Demand",
                "US Census Division",
            ],
            "Heat pump": ["Heat Pump COP"],
        }

        surface_parameters = {
            name: parameter["UI"]
            for name, parameter in input_parameters.items()
            if parameter["UI"]["tab"] == "SurfacePlant"
        }
        self.assertEqual(89, len(surface_parameters))
        self.assertEqual(
            set(surface_parameters),
            {name for names in expected_group_members.values() for name in names},
        )
        self.assertEqual(
            len(surface_parameters),
            len({ui["order"] for ui in surface_parameters.values()}),
        )
        for group, parameter_names in expected_group_members.items():
            for parameter_name in parameter_names:
                with self.subTest(group=group, parameter=parameter_name):
                    self.assertEqual(group, surface_parameters[parameter_name]["group"])

        chiller_conditions = [
            {"parameter": "End-Use Option", "operator": "in", "values": [2]},
            {"parameter": "Power Plant Type", "operator": "in", "values": [5, 10]},
        ]
        self.assertEqual(
            chiller_conditions,
            surface_parameters["Use Advanced Absorption Chiller"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                *chiller_conditions,
                {"parameter": "Use Advanced Absorption Chiller", "operator": "in", "values": [True]},
            ],
            surface_parameters["Absorption Chiller Effect Type"]["dependency"]["conditions"],
        )

        district_heating_conditions = [
            {"parameter": "End-Use Option", "operator": "in", "values": [2]},
            {"parameter": "Power Plant Type", "operator": "in", "values": [7]},
            {"parameter": "Operating Mode", "operator": "in", "values": [1, "Baseload"]},
        ]
        self.assertEqual(
            district_heating_conditions,
            surface_parameters["District Heating Demand Option"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                *district_heating_conditions,
                {"parameter": "District Heating Demand Option", "operator": "in", "values": [1]},
            ],
            surface_parameters["District Heating Demand File Name"]["dependency"]["conditions"],
        )

        injection_temperature_dependency = surface_parameters["Injection Temperature"]["dependency"]
        self.assertEqual("any", injection_temperature_dependency["match"])
        self.assertEqual(
            [
                {"parameter": "Reservoir Model", "operator": "in", "values": [0, 1, 2, 3, 4, 5, 6, 7]},
                {"parameter": "Injection Temperature Model", "operator": "in", "values": [1]},
            ],
            injection_temperature_dependency["conditions"],
        )
        self.assertIsNone(surface_parameters["Ambient Temperature"]["dependency"])

        ags_conditions = [
            {"parameter": "Is AGS", "operator": "in", "values": [True]},
            {"parameter": "Reservoir Model", "operator": "in", "values": [0, 1, 2, 3, 4, 5, 6, 7]},
            {"parameter": "End-Use Option", "operator": "in", "values": [1]},
        ]
        self.assertEqual(
            ags_conditions,
            surface_parameters["Dead-state Pressure"]["dependency"]["conditions"],
        )
        ags_co2_conditions = [
            *ags_conditions,
            {"parameter": "Heat Transfer Fluid", "operator": "in", "values": [2]},
        ]
        for parameter_name in expected_group_members["AGS CO2 power cycle"]:
            with self.subTest(ags_co2_dependency=parameter_name):
                self.assertEqual(
                    ags_co2_conditions,
                    surface_parameters[parameter_name]["dependency"]["conditions"],
                )

    def test_wellbore_groups_and_dependencies_match_runtime_routing(self):
        input_parameters = self.input_parameters

        expected_group_members = {
            "SBT hydraulics": ["SBT Surface Charge Pressure", "SBT Surface Equipment Pressure Drop"],
            "Well bore control": [
                "Well Geometry Configuration",
                "Heat Transfer Fluid",
                "Water Thermal Conductivity",
                "Maximum Drawdown",
                "Well Integrity Maximum Lifetime",
                "Ramey Production Wellbore Model",
                "Production Wellbore Temperature Drop",
                "Injection Wellbore Temperature Gain",
            ],
            "Wellfield sizing and geometry": [
                "Number of Production Wells",
                "Number of Injection Wells",
                "Number of Doublets",
                "Number of Injection Wells per Production Well",
                "Production Well Diameter",
                "Injection Well Diameter",
                "Well Separation",
            ],
            "Flow, pressure, and operating limits": [
                "Production Flow Rate per Well",
                "Production Wellhead Pressure",
                "Reservoir Hydrostatic Pressure",
            ],
            "Multilateral wells": [
                "Is AGS",
                "Vertical Section Length",
                "Vertical Wellbore Spacing",
                "Number of Multilateral Sections",
                "Number of Multilateral Sections per Vertical Section",
                "Multilaterals Cased",
                "Nonvertical Length per Multilateral Section",
                "Lateral Spacing",
                "Lateral Inclination Angle",
                "Junction Depth",
                "Lateral Endpoint Depth",
                "Nonvertical Wellbore Diameter",
                "Flowrate Model",
                "Lateral Casing Thermal Conductivity",
                "Lateral Cement Thermal Conductivity",
                "Lateral Casing Thickness",
                "Lateral Cement Thickness",
                "Discretization Length",
                "Closed Loop Calculation Start Year",
            ],
        }

        wellbore_parameters = {
            name: parameter["UI"]
            for name, parameter in input_parameters.items()
            if parameter["UI"]["tab"] == "WellBores"
        }
        self.assertEqual(39, len(wellbore_parameters))
        self.assertEqual(
            set(wellbore_parameters),
            {name for names in expected_group_members.values() for name in names},
        )
        self.assertEqual(
            len(wellbore_parameters),
            len({ui["order"] for ui in wellbore_parameters.values()}),
        )
        for group, parameter_names in expected_group_members.items():
            for parameter_name in parameter_names:
                with self.subTest(group=group, parameter=parameter_name):
                    self.assertEqual(group, wellbore_parameters[parameter_name]["group"])

        ags_conditions = [
            {"parameter": "Is AGS", "operator": "in", "values": [True]},
            {"parameter": "Reservoir Model", "operator": "in", "values": [0, 1, 2, 3, 4, 5, 6, 7]},
        ]
        self.assertEqual(
            ags_conditions,
            wellbore_parameters["Heat Transfer Fluid"]["dependency"]["conditions"],
        )
        self.assertEqual(
            ags_conditions,
            wellbore_parameters["Water Thermal Conductivity"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                {"parameter": "Reservoir Model", "operator": "in", "values": [0, 1, 2, 3, 4, 5, 6, 8]},
                {"parameter": "Number of Production Wells", "operator": "provided", "values": [False]},
                {"parameter": "Number of Injection Wells", "operator": "provided", "values": [False]},
                {
                    "parameter": "Number of Injection Wells per Production Well",
                    "operator": "provided",
                    "values": [False],
                },
            ],
            wellbore_parameters["Number of Doublets"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                {"parameter": "Reservoir Model", "operator": "in", "values": [0, 1, 2, 3, 4, 5, 6, 8]},
                {"parameter": "Number of Doublets", "operator": "provided", "values": [False]},
                {"parameter": "Number of Injection Wells", "operator": "provided", "values": [False]},
            ],
            wellbore_parameters["Number of Injection Wells per Production Well"]["dependency"]["conditions"],
        )

        conventional_reservoir_condition = {
            "parameter": "Reservoir Model",
            "operator": "in",
            "values": [0, 1, 2, 3, 4, 5, 6],
        }
        self.assertEqual(
            [conventional_reservoir_condition],
            wellbore_parameters["Ramey Production Wellbore Model"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                conventional_reservoir_condition,
                {"parameter": "Ramey Production Wellbore Model", "operator": "in", "values": [False]},
            ],
            wellbore_parameters["Production Wellbore Temperature Drop"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [{"parameter": "Reservoir Model", "operator": "in", "values": [1, 2, 3, 4, 5, 6, 7]}],
            wellbore_parameters["Injection Wellbore Temperature Gain"]["dependency"]["conditions"],
        )
        flow_dependency = wellbore_parameters["Production Flow Rate per Well"]["dependency"]
        self.assertEqual("any", flow_dependency["match"])
        self.assertEqual(
            [
                {"parameter": "Reservoir Model", "operator": "in", "values": [0, 1, 2, 3, 4, 5, 6, 7]},
                {"parameter": "Flowrate Model", "operator": "in", "values": [1]},
            ],
            flow_dependency["conditions"],
        )
        self.assertEqual(
            [
                {"parameter": "Reservoir Model", "operator": "in", "values": [0, 1, 2, 3, 4, 5, 6, 8]},
                {"parameter": "Reservoir Impedance", "operator": "provided", "values": [False]},
            ],
            wellbore_parameters["Production Wellhead Pressure"]["dependency"]["conditions"],
        )
        conventional_non_ags_conditions = [
            conventional_reservoir_condition,
            {"parameter": "Is AGS", "operator": "in", "values": [False]},
        ]
        for parameter_name in [
            "Reservoir Hydrostatic Pressure",
            "Maximum Drawdown",
            "Well Integrity Maximum Lifetime",
        ]:
            with self.subTest(conventional_wellbore_dependency=parameter_name):
                self.assertEqual(
                    conventional_non_ags_conditions,
                    wellbore_parameters[parameter_name]["dependency"]["conditions"],
                )

        nonvertical_configuration_condition = {
            "parameter": "Well Geometry Configuration",
            "operator": "in",
            "values": [1, 2, 4, 5],
        }
        self.assertEqual(
            [nonvertical_configuration_condition],
            wellbore_parameters["Nonvertical Length per Multilateral Section"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                nonvertical_configuration_condition,
                {
                    "parameter": "Number of Multilateral Sections per Vertical Section",
                    "operator": "provided",
                    "values": [False],
                },
            ],
            wellbore_parameters["Number of Multilateral Sections"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                nonvertical_configuration_condition,
                {"parameter": "Is AGS", "operator": "in", "values": [False]},
                {"parameter": "Number of Multilateral Sections", "operator": "provided", "values": [False]},
            ],
            wellbore_parameters["Number of Multilateral Sections per Vertical Section"]["dependency"]["conditions"],
        )

        sbt_conditions = [
            {"parameter": "Reservoir Model", "operator": "in", "values": [8]},
            {"parameter": "Well Geometry Configuration", "operator": "in", "values": [1, 5]},
        ]
        self.assertEqual(
            sbt_conditions,
            wellbore_parameters["Flowrate Model"]["dependency"]["conditions"],
        )
        for parameter_name in [
            "Vertical Section Length",
            "Vertical Wellbore Spacing",
            "Lateral Spacing",
            "Lateral Inclination Angle",
            "Discretization Length",
            "Junction Depth",
            "Lateral Endpoint Depth",
        ]:
            with self.subTest(sbt_geometry_dependency=parameter_name):
                self.assertEqual(
                    sbt_conditions,
                    wellbore_parameters[parameter_name]["dependency"]["conditions"],
                )
        cased_sbt_conditions = [
            *sbt_conditions,
            {"parameter": "Multilaterals Cased", "operator": "in", "values": [True]},
        ]
        for parameter_name in [
            "Lateral Casing Thermal Conductivity",
            "Lateral Cement Thermal Conductivity",
            "Lateral Casing Thickness",
            "Lateral Cement Thickness",
        ]:
            with self.subTest(sbt_lateral_construction_dependency=parameter_name):
                self.assertEqual(
                    cased_sbt_conditions,
                    wellbore_parameters[parameter_name]["dependency"]["conditions"],
                )

    def test_reservoir_groups_and_dependencies_match_runtime_routing(self):
        input_parameters = self.input_parameters

        expected_group_members = {
            "Limits": ["Reservoir Depth", "Maximum Temperature"],
            "Gradient": ["Gradients", "Thicknesses"],
            "Reservoir volume and Fracture properties": [
                "Reservoir Volume Option",
                "Reservoir Volume",
                "Number of Fractures",
                "Number of Fractures per Stimulated Well",
                "Fracture Separation",
                "Fracture Shape",
                "Fracture Area",
                "Fracture Height",
                "Fracture Width",
            ],
            "Rock and flow properties": [
                "Reservoir Heat Capacity",
                "Reservoir Density",
                "Reservoir Thermal Conductivity",
                "Reservoir Permeability",
                "Reservoir Porosity",
                "Reservoir Impedance",
                "Injectivity Index",
                "Productivity Index",
                "Water Loss Fraction",
            ],
            "Reservoir overpressure": [
                "Overpressure Percentage",
                "Overpressure Depletion Rate",
                "Injection Reservoir Temperature",
                "Injection Reservoir Depth",
                "Injection Reservoir Initial Pressure",
                "Injection Reservoir Inflation Rate",
            ],
            "Thermal drawdown and output profile options": [
                "Drawdown Parameter",
                "Drawdown Parameter Schedule",
                "Gringarten-Stehfest Precision",
                "Reservoir Output File Name",
                "Reservoir Output Profile",
                "Reservoir Output Profile Time Step",
            ],
            "Cylindrical reservoir model": [
                "Cylindrical Reservoir Input Depth",
                "Cylindrical Reservoir Output Depth",
                "Cylindrical Reservoir Length",
                "Cylindrical Reservoir Radius of Effect",
                "Cylindrical Reservoir Radius of Effect Factor",
                "Drilled length",
            ],
            "SBT model": [
                "Flowrate File",
                "Injection Temperature File",
                "SBT Accuracy Desired",
                "SBT Percent Implicit Euler Scheme",
                "SBT Pipe Segment Subdivisions",
                "SBT Generate Wireframe Graphics",
            ],
            "SUTRA output files": [
                "SUTRA Annual Heat File Name",
                "SUTRA Heat Budget File Name",
                "SUTRA Balance and Storage Well Output File Name",
            ],
            "TOUGH2 model": [
                "TOUGH2 Executable Path",
                "TOUGH2 Model/File Name",
                "Reservoir Thickness",
                "Reservoir Width",
            ],
        }

        reservoir_parameters = {
            name: parameter["UI"]
            for name, parameter in input_parameters.items()
            if parameter["UI"]["tab"] == "Reservoir"
        }
        self.assertEqual(53, len(reservoir_parameters))
        self.assertEqual(
            set(reservoir_parameters),
            {name for names in expected_group_members.values() for name in names},
        )
        self.assertEqual(
            len(reservoir_parameters),
            len({ui["order"] for ui in reservoir_parameters.values()}),
        )
        for group, parameter_names in expected_group_members.items():
            for parameter_name in parameter_names:
                with self.subTest(group=group, parameter=parameter_name):
                    self.assertEqual(group, reservoir_parameters[parameter_name]["group"])

        self.assertIsNone(reservoir_parameters["Gradients"]["dependency"])
        self.assertEqual(
            [{"parameter": "Reservoir Model", "operator": "in", "values": [2, 6]}],
            reservoir_parameters["Reservoir Porosity"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [{"parameter": "Reservoir Model", "operator": "in", "values": [3, 4]}],
            reservoir_parameters["Drawdown Parameter"]["dependency"]["conditions"],
        )
        sbt_uloop_conditions = [
            {"parameter": "Reservoir Model", "operator": "in", "values": [8]},
            {"parameter": "Well Geometry Configuration", "operator": "in", "values": [1, 5]},
        ]
        self.assertEqual(
            [
                *sbt_uloop_conditions,
                {"parameter": "Flowrate Model", "operator": "in", "values": [2]},
            ],
            reservoir_parameters["Flowrate File"]["dependency"]["conditions"],
        )
        self.assertEqual(
            sbt_uloop_conditions,
            input_parameters["Injection Temperature Model"]["UI"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                *sbt_uloop_conditions,
                {"parameter": "Injection Temperature Model", "operator": "in", "values": [2]},
            ],
            reservoir_parameters["Injection Temperature File"]["dependency"]["conditions"],
        )
        self.assertEqual(
            [
                {"parameter": "Reservoir Model", "operator": "in", "values": [8]},
                {"parameter": "Well Geometry Configuration", "operator": "in", "values": [1, 2, 5]},
            ],
            reservoir_parameters["SBT Accuracy Desired"]["dependency"]["conditions"],
        )
        for parameter_name in ["SBT Percent Implicit Euler Scheme", "SBT Generate Wireframe Graphics"]:
            with self.subTest(sbt_uloop_dependency=parameter_name):
                self.assertEqual(
                    sbt_uloop_conditions,
                    reservoir_parameters[parameter_name]["dependency"]["conditions"],
                )
        self.assertEqual(
            [{"parameter": "Overpressure Percentage", "operator": "provided", "values": [True]}],
            reservoir_parameters["Injection Reservoir Initial Pressure"]["dependency"]["conditions"],
        )
        for parameter_name in expected_group_members["TOUGH2 model"]:
            with self.subTest(tough2_dependency=parameter_name):
                self.assertEqual(
                    [{"parameter": "Reservoir Model", "operator": "in", "values": [6]}],
                    reservoir_parameters[parameter_name]["dependency"]["conditions"],
                )

    def test_geophires_x_ui_metadata_applies_declared_placement_and_priority(self):
        input_parameters = self.input_parameters
        request_schema = self.request_schema
        properties = request_schema["properties"]

        self.assertEqual(385, len(properties))
        self.assertTrue(all("x-ui" in definition for definition in properties.values()))
        self.assertTrue(all("UI" in definition for definition in input_parameters.values()))
        normalized_tabs = {
            "Project": "project",
            "Reservoir": "reservoir",
            "SurfacePlant": "surface-plant",
            "WellBores": "wellbores",
            "Economics": "economics",
        }
        for parameter_name, parameter in input_parameters.items():
            with self.subTest(parameter=parameter_name):
                declared_ui = dict(parameter["UI"])
                declared_ui["tab"] = normalized_tabs[declared_ui["tab"]]
                self.assertEqual(declared_ui, properties[parameter_name]["x-ui"])
                self.assertNotIn("is_controller", properties[parameter_name]["x-ui"])
        expected_independent_placement = {
            "End-Use Option": ("Project", 1),
            "Operating Mode": ("Project", 2),
            "Economic Model": ("Project", 3),
            "Reservoir Model": ("Project", 4),
            "Plant Lifetime": ("Project", 5),
            "Time steps per year": ("Project", 6),
            "Use Weather Data": ("Project", 7),
            "Do Carbon Price Calculations": ("Project", 8),
            "Do S-DAC-GT Calculations": ("Project", 9),
            "Do AddOn Calculations": ("Project", 10),
            "Do VALCO(E|H|C) Calculations": ("Project", 11),
            "Do XLCO(E|H|C) Calculations": ("Project", 12),
            "Is AGS": ("WellBores", 300),
            "Well Geometry Configuration": ("WellBores", 10),
            "Power Plant Type": ("SurfacePlant", 1),
            "TESS Enabled": ("SurfacePlant", 2),
            "Reservoir Volume Option": ("Reservoir", 100),
            "Reservoir Impedance": ("Reservoir", 250),
            "Total Capital Cost": ("Economics", 2),
            "Total O&M Cost": ("Economics", 3),
        }
        for parameter_name, (tab, order) in expected_independent_placement.items():
            with self.subTest(tab=tab, parameter=parameter_name):
                ui = input_parameters[parameter_name]["UI"]
                self.assertEqual(tab, ui["tab"])
                self.assertEqual(order, ui["order"])
                self.assertIsNone(ui["dependency"])
                self.assertNotIn("x-dependencies", properties[parameter_name])

        valco_mode = input_parameters["VALCO Calculation Mode"]
        self.assertEqual("Economics", valco_mode["UI"]["tab"])
        self.assertEqual("VALCO", valco_mode["UI"]["group"])
        self.assertEqual(
            ["Direct", "Derived"],
            [entry["value"] for entry in properties["VALCO Calculation Mode"]["enum_values"]],
        )
        self.assertEqual(
            ["Do VALCO(E|H|C) Calculations"],
            properties["VALCO Calculation Mode"]["x-dependencies"]["depends_on"],
        )

        self.assertEqual({"tab_labels": {"project": "Project Control"}}, request_schema["x-ui"])
        for order, parameter_name in enumerate(
            [
                "Use Weather Data",
                "Do Carbon Price Calculations",
                "Do S-DAC-GT Calculations",
                "Do AddOn Calculations",
                "Do VALCO(E|H|C) Calculations",
                "Do XLCO(E|H|C) Calculations",
            ],
            start=7,
        ):
            with self.subTest(optional_calculation=parameter_name):
                ui = input_parameters[parameter_name]["UI"]
                self.assertEqual("Optional Calculations", ui["group"])
                self.assertEqual(order, ui["order"])

        weather_dependency = {
            "effect": "enable",
            "match": "all",
            "conditions": [{"parameter": "Use Weather Data", "operator": "in", "values": [True]}],
            "reason": "Used only when weather data are enabled.",
        }
        for order, parameter_name in enumerate(["Project Latitude", "Project Longitude"], start=13):
            with self.subTest(project_location=parameter_name):
                ui = input_parameters[parameter_name]["UI"]
                self.assertEqual("Project", ui["tab"])
                self.assertEqual("Model controls", ui["group"])
                self.assertEqual(order, ui["order"])
                self.assertIsNone(ui["dependency"])
                self.assertNotIn("x-dependencies", properties[parameter_name])

        self.assertEqual(
            {**weather_dependency, "depends_on": ["Use Weather Data"]},
            properties["Weather Data Year"]["x-dependencies"],
        )

        self.assertEqual(
            [
                {"name": "BASELOAD", "value": "Baseload", "int_value": 1},
                {"name": "DISPATCHABLE", "value": "Dispatchable", "int_value": 2},
            ],
            properties["Operating Mode"]["enum_values"],
        )
        self.assertEqual(
            {"tab", "group", "order", "dependency"},
            set(input_parameters["Reservoir Depth"]["UI"]),
        )
        self.assertIsNone(input_parameters["Reservoir Depth"]["UI"]["dependency"])
        self.assertIsNone(input_parameters["Discount Rate"]["UI"]["dependency"])
        self.assertEqual("project", properties["Economic Model"]["x-ui"]["tab"])
        self.assertEqual("project", properties["Reservoir Model"]["x-ui"]["tab"])
        self.assertEqual("project", properties["Project Latitude"]["x-ui"]["tab"])
        self.assertEqual("reservoir", properties["Reservoir Depth"]["x-ui"]["tab"])
        self.assertEqual(10, properties["Reservoir Depth"]["x-ui"]["order"])
        self.assertEqual("wellbores", properties["Number of Production Wells"]["x-ui"]["tab"])
        self.assertEqual("economics", properties["Fixed Internal Rate"]["x-ui"]["tab"])
        self.assertEqual("surface-plant", properties["Use Advanced Absorption Chiller"]["x-ui"]["tab"])
        self.assertIn("Absorption Chiller Effect Type", properties)
        self.assertIn("Heat Pump COP", properties)
        self.assertIn("District Heating Demand Option", properties)
        self.assertIn("WACC", properties)
        self.assertIn("Improved Text Output File", properties)

        self.assertEqual(
            {"parameter": "Reservoir Impedance", "operator": "provided", "values": [False]},
            properties["Injectivity Index"]["x-dependencies"]["conditions"][0],
        )
        self.assertEqual(
            "Direct",
            properties["VALCOE Technology Capacity Value"]["x-dependencies"]["conditions"][-1]["values"][0],
        )
        self.assertEqual(
            "Derived",
            properties["VALCOE Basis Capacity Value"]["x-dependencies"]["conditions"][-1]["values"][0],
        )

        for parameter_name, definition in properties.items():
            dependency = definition.get("x-dependencies")
            if dependency is None:
                continue
            for condition in dependency["conditions"]:
                controller = condition["parameter"]
                with self.subTest(parameter=parameter_name, controller=controller):
                    self.assertIn(controller, properties)

        expected_tabs = {
            "Is AGS": "wellbores",
            "Fracture Shape": "reservoir",
            "Reservoir Volume Option": "reservoir",
            "Reservoir Impedance": "reservoir",
            "Injectivity Index": "reservoir",
            "Productivity Index": "reservoir",
            "Overpressure Percentage": "reservoir",
            "Overpressure Depletion Rate": "reservoir",
            "Injection Temperature Model": "surface-plant",
            "Power Plant Type": "surface-plant",
            "Injection Temperature": "surface-plant",
            "Flowrate Model": "wellbores",
            "Heat Transfer Fluid": "wellbores",
            "Production Wellhead Pressure": "wellbores",
            "Depreciation Schedule": "economics",
            "Well Drilling Cost Correlation": "economics",
        }
        for parameter, expected_tab in expected_tabs.items():
            with self.subTest(parameter=parameter):
                self.assertEqual(expected_tab, properties[parameter]["x-ui"]["tab"])

        for definition in properties.values():
            ui_metadata = definition["x-ui"]
            self.assertGreaterEqual(ui_metadata["order"], 0)
            self.assertIsInstance(ui_metadata["group"], str)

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
