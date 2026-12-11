from __future__ import annotations

import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

# Ruff disabled because imports are order-dependent
# ruff: noqa: I001
from geophires_x.Model import Model
from geophires_x.SBTEconomics import SBTEconomics

# from geophires_x.EconomicsS_DAC_GT import EconomicsS_DAC_GT  # TODO
from geophires_x.SBTReservoir import SBTReservoir
from geophires_x.SBTWellbores import SBTWellbores

from geophires_x.SFReservoir import SFReservoir
from geophires_x.LHSReservoir import LHSReservoir
from geophires_x.MPFReservoir import MPFReservoir
from geophires_x.AGSEconomics import AGSEconomics
from geophires_x.AGSWellBores import AGSWellBores
from geophires_x.CylindricalReservoir import CylindricalReservoir
from geophires_x.EconomicsAddOns import EconomicsAddOns
from geophires_x.EconomicsS_DAC_GT import EconomicsS_DAC_GT
from geophires_x.GeoPHIRESUtils import json_dumpse
from geophires_x.Parameter import Parameter
from geophires_x.SurfacePlantAbsorptionChiller import SurfacePlantHeatingAndCooling
from geophires_x.SurfacePlantAGS import SurfacePlantAGS
from geophires_x.SurfacePlantAbsorptionChiller import SurfacePlantAbsorptionChiller
from geophires_x.SurfacePlantDistrictHeating import SurfacePlantDistrictHeating
from geophires_x.SurfacePlantHeatPump import SurfacePlantHeatPump
from geophires_x.SurfacePlantSUTRA import SurfacePlantSUTRA
from geophires_x.SUTRAEconomics import SUTRAEconomics
from geophires_x.SUTRAReservoir import SUTRAReservoir
from geophires_x.SUTRAWellBores import SUTRAWellBores
from geophires_x.TDPReservoir import TDPReservoir
from geophires_x.TOUGH2Reservoir import TOUGH2Reservoir
from geophires_x.UPPReservoir import UPPReservoir

# noinspection PyProtectedMember
from geophires_x_client import GeophiresXResult, _get_logger
from hip_ra_x.hip_ra_x import HIP_RA_X

_log = _get_logger()

_UI_TAB_LABELS = {
    "project": "Project Control",
}


@lru_cache(maxsize=1)
def get_hidden_input_parameter_schemas() -> dict[str, dict[str, Any]]:
    """Provide legacy input metadata for exports without exposing it in the public schema."""
    input_parameters_json, _ = GeophiresXSchemaGenerator().get_parameters_json(include_hidden_parameters=True)
    return {
        name: {
            "category": parameter["parameter_category"],
            "type": parameter["json_parameter_type"],
            "units": parameter["CurrentUnits"] if isinstance(parameter["CurrentUnits"], str) else None,
        }
        for name, parameter in json.loads(input_parameters_json).items()
        if not parameter["IncludeInGeneratedSchema"]
    }


class GeophiresXSchemaGenerator:
    @staticmethod
    def _dispatch_summary_schema() -> dict:
        number_array_schema = {"type": "array", "items": {"type": "number"}}
        return {
            "type": "object",
            "description": (
                "Structured dispatchable-operation summary emitted for dispatch runs. "
                "Includes dispatch settings, the analyzed operating-year window, scalar summary metrics, "
                "and annual aggregate arrays."
            ),
            "required": [
                "schema_version",
                "demand_type",
                "surfaceplant_mode",
                "dispatch_settings",
                "analysis_window",
                "summary_metrics",
                "annual_aggregates",
            ],
            "properties": {
                "schema_version": {"type": "integer", "enum": [1]},
                "demand_type": {"type": "string", "enum": ["thermal", "cooling", "electric"]},
                "surfaceplant_mode": {"type": "string", "enum": ["thermal", "electric", "chp"]},
                "dispatch_settings": {
                    "type": "object",
                    "required": ["demand_source", "flow_strategy"],
                    "properties": {
                        "demand_source": {
                            "type": "string",
                            "enum": ["Annual Heat Demand", "Annual Electricity Demand", "Annual Cooling Demand"],
                        },
                        "flow_strategy": {
                            "type": "string",
                            "enum": ["Demand Following"],
                        },
                    },
                    "additionalProperties": False,
                },
                "analysis_window": {
                    "type": "object",
                    "required": ["start_year", "end_year", "year_count", "simulation_start_hour"],
                    "properties": {
                        "start_year": {"type": "integer"},
                        "end_year": {"type": "integer"},
                        "year_count": {"type": "integer"},
                        "simulation_start_hour": {"type": "integer"},
                    },
                    "additionalProperties": False,
                },
                "summary_metrics": {
                    "type": "object",
                    "properties": {
                        "dispatch_analysis_start_year": {"type": "number"},
                        "dispatch_analysis_end_year": {"type": "number"},
                        "peak_hourly_demand_mw": {"type": "number"},
                        "average_runtime_fraction": {"type": "number"},
                        "dispatch_capacity_factor": {"type": "number"},
                        "observed_peak_flow_kg_per_sec": {"type": "number"},
                        "annual_served_heat_kwh": {"type": "number"},
                        "annual_served_cooling_kwh": {"type": "number"},
                        "annual_served_electricity_kwh": {"type": "number"},
                        "annual_unmet_heat_kwh": {"type": "number"},
                        "annual_unmet_cooling_kwh": {"type": "number"},
                        "annual_unmet_electricity_kwh": {"type": "number"},
                        "peak_served_heat_kwh": {"type": "number"},
                        "peak_served_cooling_kwh": {"type": "number"},
                        "peak_unmet_heat_kwh": {"type": "number"},
                        "peak_unmet_cooling_kwh": {"type": "number"},
                        "peak_served_electricity_kwh": {"type": "number"},
                        "peak_unmet_electricity_kwh": {"type": "number"},
                        "design_heat_extracted_mw": {"type": "number"},
                        "design_heat_produced_mw": {"type": "number"},
                        "design_cooling_produced_mw": {"type": "number"},
                        "installed_chiller_capacity_mw": {"type": "number"},
                        "design_heat_pump_electricity_consumed_mw": {"type": "number"},
                        "design_pumping_power_mw": {"type": "number"},
                        "design_pumping_power_prod_mw": {"type": "number"},
                        "design_pumping_power_inj_mw": {"type": "number"},
                        "design_flow_kg_per_sec": {"type": "number"},
                        "design_gross_electricity_produced_mw": {"type": "number"},
                        "design_net_electricity_produced_mw": {"type": "number"},
                        "annual_heat_pump_electricity_kwh": {"type": "number"},
                        "annual_district_heating_boiler_kwh": {"type": "number"},
                        "peak_district_heating_boiler_mw": {"type": "number"},
                        "tess_enabled": {"type": "number"},
                        "tess_charge_control_strategy": {"type": "number"},
                        "tess_moving_average_window_hours": {"type": "number"},
                        "tess_volume_m3": {"type": "number"},
                        "tess_usable_capacity_mwh": {"type": "number"},
                        "tess_initial_temperature_c": {"type": "number"},
                        "tess_final_temperature_c": {"type": "number"},
                        "tess_min_temperature_c": {"type": "number"},
                        "tess_max_temperature_c": {"type": "number"},
                        "tess_average_soc": {"type": "number"},
                        "tess_min_soc": {"type": "number"},
                        "tess_max_soc": {"type": "number"},
                        "tess_annual_charge_kwh": {"type": "number"},
                        "tess_annual_discharge_kwh": {"type": "number"},
                        "tess_annual_standby_loss_kwh": {"type": "number"},
                        "tess_annual_efficiency_loss_kwh": {"type": "number"},
                        "tess_annual_curtailed_heat_kwh": {"type": "number"},
                        "tess_equivalent_full_cycles": {"type": "number"},
                        "peak_customer_demand_mw": {"type": "number"},
                        "peak_geothermal_charge_mw": {"type": "number"},
                        "customer_demand_standard_deviation_mw": {"type": "number"},
                        "geothermal_output_standard_deviation_mw": {"type": "number"},
                        "geothermal_output_smoothing_ratio": {"type": "number"},
                        "geothermal_peak_reduction_fraction": {"type": "number"},
                        "geothermal_output_variability_reduction_fraction": {"type": "number"},
                        "annual_tess_served_heat_kwh": {"type": "number"},
                    },
                    "additionalProperties": False,
                },
                "annual_aggregates": {
                    "type": "object",
                    "properties": {
                        "analysis_years": {"type": "array", "items": {"type": "integer"}},
                        "annual_served_heat_kwh": number_array_schema,
                        "annual_served_cooling_kwh": number_array_schema,
                        "annual_served_electricity_kwh": number_array_schema,
                        "annual_unmet_heat_kwh": number_array_schema,
                        "annual_unmet_cooling_kwh": number_array_schema,
                        "annual_heat_demand_kwh": number_array_schema,
                        "annual_curtailed_heat_kwh": number_array_schema,
                        "annual_curtailed_cooling_kwh": number_array_schema,
                        "annual_cooling_demand_kwh": number_array_schema,
                        "annual_unmet_electricity_kwh": number_array_schema,
                        "annual_electricity_demand_kwh": number_array_schema,
                        "annual_heat_pump_electricity_kwh": number_array_schema,
                        "annual_district_heating_boiler_kwh": number_array_schema,
                    },
                    "additionalProperties": False,
                },
            },
            "additionalProperties": False,
        }

    @staticmethod
    def _dispatch_profile_schema() -> dict:
        return {
            "type": "object",
            "description": "Hourly dispatch profile emitted for dispatch runs.",
            "required": ["schema_version", "columns", "rows"],
            "properties": {
                "schema_version": {"type": "integer", "enum": [1]},
                "columns": {"type": "array", "items": {"type": "string"}},
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "number"},
                    },
                },
            },
            "additionalProperties": False,
        }

    def __init__(self):
        # noinspection PyProtectedMember
        self.result_fields_by_category: dict[str, list[Any]] = GeophiresXResult._RESULT_FIELDS_BY_CATEGORY

    @staticmethod
    def _get_dummy_model():
        stash_cwd = Path.cwd()
        stash_sys_argv = sys.argv
        sys.argv = [""]
        try:
            dummy_model = Model(enable_geophires_logging_config=False)
            return dummy_model
        finally:
            sys.argv = stash_sys_argv
            os.chdir(stash_cwd)

    def get_parameter_sources(self) -> list:
        """
        :rtype: list[Tuple[Any, str]]
        """
        dummy_model = self._get_dummy_model()
        sdac_economics = EconomicsS_DAC_GT(dummy_model)
        # S-DAC-GT reuses several standard output names with module-specific units. Its inputs belong in the
        # request schema, but its outputs must not overwrite the canonical GEOPHIRES result definitions.
        sdac_economics.OutputParameterDict = {}
        return [
            (dummy_model.reserv, "Reservoir"),
            (TDPReservoir(dummy_model), "Reservoir"),
            (LHSReservoir(dummy_model), "Reservoir"),
            (MPFReservoir(dummy_model), "Reservoir"),
            (SFReservoir(dummy_model), "Reservoir"),
            (UPPReservoir(dummy_model), "Reservoir"),
            (CylindricalReservoir(dummy_model), "Reservoir"),
            (SBTReservoir(dummy_model), "Reservoir"),
            (SUTRAReservoir(dummy_model), "Reservoir"),
            (TOUGH2Reservoir(dummy_model), "Reservoir"),
            (dummy_model.wellbores, "Well Bores"),
            (AGSWellBores(dummy_model), "Well Bores"),
            (SBTWellbores(dummy_model), "Well Bores"),
            (SUTRAWellBores(dummy_model), "Well Bores"),
            (dummy_model.surfaceplant, "Surface Plant"),
            (SurfacePlantHeatingAndCooling(dummy_model), "Surface Plant"),
            (SurfacePlantAGS(dummy_model), "Surface Plant"),
            (SurfacePlantAbsorptionChiller(dummy_model), "Surface Plant"),
            (SurfacePlantHeatPump(dummy_model), "Surface Plant"),
            (SurfacePlantDistrictHeating(dummy_model), "Surface Plant"),
            (SurfacePlantSUTRA(dummy_model), "Surface Plant"),
            (dummy_model.economics, "Economics"),
            (AGSEconomics(dummy_model), "Economics"),
            (SBTEconomics(dummy_model), "Economics"),
            (SUTRAEconomics(dummy_model), "Economics"),
            (EconomicsAddOns(dummy_model), "Economics"),
            (sdac_economics, "Economics"),
            (dummy_model.outputs, "Outputs"),
        ]

    def get_schema_title(self) -> str:
        return "GEOPHIRES"

    def get_parameter_dependencies(
        self,
        input_params: dict[str, dict[str, object]],
    ) -> dict[str, dict[str, object]]:
        """Read dependency rules directly from each Parameter object's UI metadata."""
        dependencies: dict[str, dict[str, object]] = {}
        for name, parameter in input_params.items():
            ui_metadata = parameter.get("UI")
            if not isinstance(ui_metadata, dict):
                continue
            dependency = ui_metadata.get("dependency")
            if dependency is None:
                continue
            if not isinstance(dependency, dict):
                raise ValueError(f"UI metadata dependency for {name} must be a dictionary or None")
            normalized_dependency = dict(dependency)
            conditions = normalized_dependency.get("conditions")
            if isinstance(conditions, list):
                controllers = conditions + dependency.get("any_conditions", [])
                normalized_dependency["depends_on"] = list(
                    dict.fromkeys(condition["parameter"] for condition in controllers)
                )
            dependencies[name] = normalized_dependency
        return dependencies

    def get_parameter_ui_metadata(
        self,
        input_params: dict[str, dict[str, object]],
        _dependencies: dict[str, dict[str, object]],
    ) -> dict[str, dict[str, object]]:
        """Read simulation-form placement directly from each Parameter object."""
        tab_names = {
            "Project": "project",
            "Reservoir": "reservoir",
            "SurfacePlant": "surface-plant",
            "WellBores": "wellbores",
            "Economics": "economics",
        }
        metadata_by_parameter: dict[str, dict[str, object]] = {}
        for name, parameter in input_params.items():
            metadata = parameter.get("UI")
            if not isinstance(metadata, dict):
                raise ValueError(f"Parameter {name} must define UI metadata")
            metadata = dict(metadata)
            metadata["tab"] = tab_names.get(metadata.get("tab"), metadata.get("tab"))
            metadata_by_parameter[name] = metadata
        return metadata_by_parameter

    def get_parameters_json(self, *, include_hidden_parameters: bool = False) -> tuple[str, str]:
        """Serialize parameter metadata, optionally including runtime compatibility inputs."""

        def with_category(param_dict: dict, category: str):
            def _with_cat(p: Parameter, cat: str):
                p.parameter_category = cat
                return p

            return {
                k: _with_cat(v, category)
                for k, v in param_dict.items()
                if include_hidden_parameters or getattr(v, "IncludeInGeneratedSchema", True)
            }

        parameter_sources = self.get_parameter_sources()
        output_params = {}
        input_params = {}
        for param_source in parameter_sources:
            input_params.update(with_category(param_source[0].ParameterDict, param_source[1]))
            output_params.update(with_category(param_source[0].OutputParameterDict, param_source[1]))

        return json_dumpse(input_params), json_dumpse(output_params)

    def generate_json_schema(self) -> tuple[dict, dict]:
        """
        :return: request schema, result schema
        :rtype: tuple[dict, dict]
        """
        input_params_json, output_params_json = self.get_parameters_json()
        input_params = json.loads(input_params_json)

        properties = {}
        required = []

        for param_name in input_params:
            param = input_params[param_name]

            units_val = param["CurrentUnits"] if isinstance(param["CurrentUnits"], str) else None
            min_val, max_val = _get_min_and_max(param, default_val=None)

            properties[param_name] = {
                "description": param["ToolTipText"],
                "type": param["json_parameter_type"],
                "units": units_val,
                "category": param["parameter_category"],
                "default": _fix_floating_point_error(param["DefaultValue"]),
                "minimum": min_val,
                "maximum": max_val,
            }

            if param["Required"]:
                required.append(param_name)

            if param["ValuesEnum"]:
                properties[param_name]["enum_values"] = param["ValuesEnum"]

        dependencies = self.get_parameter_dependencies(input_params)
        for param_name, dependency in dependencies.items():
            if param_name not in properties:
                raise ValueError(f"Dependency metadata references unknown parameter: {param_name}")

            unknown_dependencies = [name for name in dependency["depends_on"] if name not in properties]
            if unknown_dependencies:
                raise ValueError(
                    f"Dependency metadata for {param_name} references unknown parameters: {unknown_dependencies}"
                )

            if dependency.get("effect") == "enable":
                conditions = dependency.get("conditions")
                if dependency.get("match") not in {"all", "any"}:
                    raise ValueError(f"Dependency metadata for {param_name} must use an all or any match strategy")
                if not isinstance(conditions, list) or not conditions:
                    raise ValueError(f"Dependency metadata for {param_name} must define conditions")
                conditions = conditions + dependency.get("any_conditions", [])
                condition_parameters = [condition.get("parameter") for condition in conditions]
                if set(condition_parameters) != set(dependency["depends_on"]):
                    raise ValueError(f"Dependency metadata for {param_name} must define every depends_on parameter")
                for condition in conditions:
                    controller = condition.get("parameter")
                    allowed_values = condition.get("values")
                    operator = condition.get("operator")
                    if operator not in {"in", "provided"} or not isinstance(allowed_values, list) or not allowed_values:
                        raise ValueError(
                            f"Dependency metadata for {param_name} must provide an in or provided condition for "
                            f"{controller}"
                        )
                    if operator == "provided" and any(not isinstance(value, bool) for value in allowed_values):
                        raise ValueError(
                            f"Dependency metadata for {param_name} must use boolean values with provided conditions"
                        )
                    if operator != "in":
                        continue
                    enum_values = properties[controller].get("enum_values", [])
                    supported_values = []
                    for entry in enum_values:
                        supported_values.extend(
                            value for value in (entry.get("int_value"), entry.get("value")) if value is not None
                        )
                    unsupported_values = [value for value in allowed_values if value not in supported_values]
                    if enum_values and unsupported_values:
                        raise ValueError(
                            f"Dependency metadata for {param_name} uses unsupported {controller} values: "
                            f"{unsupported_values}"
                        )

            properties[param_name]["x-dependencies"] = dependency

        ui_metadata_by_parameter = self.get_parameter_ui_metadata(input_params, dependencies)
        if ui_metadata_by_parameter:
            missing_ui_metadata = sorted(set(properties) - set(ui_metadata_by_parameter))
            if missing_ui_metadata:
                raise ValueError(f"UI metadata is missing parameters: {missing_ui_metadata}")
        for param_name, ui_metadata in ui_metadata_by_parameter.items():
            if param_name not in properties:
                raise ValueError(f"UI metadata references unknown parameter: {param_name}")
            required_ui_fields = {"tab", "group", "order", "dependency"}
            if set(ui_metadata) - {"required_when", "warning"} != required_ui_fields:
                raise ValueError(
                    f"UI metadata for {param_name} must contain these placement fields: {sorted(required_ui_fields)}"
                )
            if ui_metadata.get("tab") not in {
                "project",
                "reservoir",
                "surface-plant",
                "wellbores",
                "economics",
            }:
                raise ValueError(f"UI metadata for {param_name} uses an unsupported tab")
            if not isinstance(ui_metadata.get("group"), str):
                raise ValueError(f"UI metadata group for {param_name} must be a string")
            order = ui_metadata.get("order")
            if not isinstance(order, int) or isinstance(order, bool) or order < 0:
                raise ValueError(f"UI metadata order for {param_name} must be a non-negative integer")
            dependency = ui_metadata.get("dependency")
            if dependency is not None and not isinstance(dependency, dict):
                raise ValueError(f"UI metadata dependency for {param_name} must be a dictionary or None")
            properties[param_name]["x-ui"] = ui_metadata

        request_schema = {
            "definitions": {},
            "$schema": "http://json-schema.org/draft-04/schema#",
            "type": "object",
            "title": f"{self.get_schema_title()} Request Schema",
            "required": required,
            "properties": properties,
        }
        if ui_metadata_by_parameter:
            request_schema["x-ui"] = {"tab_labels": dict(_UI_TAB_LABELS)}

        # Draft 4 expresses "if P then Q" as "not P or Q". Share the same
        # predicate with form clients so validation and required markers agree.
        for name, metadata in ui_metadata_by_parameter.items():
            predicate = metadata.get("required_when")
            if predicate:
                requirement = {"required": [name]}
                if properties[name]["type"] == "array":
                    requirement["properties"] = {name: {"minItems": 1}}
                request_schema.setdefault("allOf", []).append({"anyOf": [{"not": predicate}, requirement]})

        result_schema = self.get_result_json_schema(output_params_json)

        return request_schema, result_schema

    def get_result_json_schema(self, output_params_json) -> dict:
        properties = {}
        required = []

        output_params = json.loads(output_params_json)
        display_name_aliases = {}
        for param_name in output_params:
            if "display_name" in output_params[param_name]:
                display_name = output_params[param_name]["display_name"]
                if display_name not in [None, ""] and display_name != param_name:
                    # output_params[display_name] = output_params[param_name]
                    display_name_aliases[display_name] = output_params[param_name]
                    display_name_aliases[display_name]["output_parameter_name"] = param_name

        output_params = {**output_params, **display_name_aliases}

        for category in self.result_fields_by_category:
            cat_properties = {}

            for field in self.result_fields_by_category[category]:
                param_name = field if isinstance(field, str) else field.field_name

                ignored_output_param_names = ["After-Tax IRR"]  # Silently ignored in favor of "After-tax IRR"

                if param_name in ignored_output_param_names:
                    continue

                if param_name in properties:
                    _log.warning(f"Param {param_name} is already in properties: {properties[param_name]}")

                param = {} if param_name not in properties else properties[param_name]

                if param_name in output_params:
                    output_param = output_params[param_name]
                    param["type"] = output_param["json_parameter_type"]
                    description = output_param["ToolTipText"]
                    if "output_parameter_name" in output_param:
                        if description is not None and description != "":
                            description = f"{output_param['output_parameter_name']}. {description}"
                        else:
                            description = output_param["output_parameter_name"]
                    param["description"] = description
                    param["units"] = (
                        output_param["CurrentUnits"] if isinstance(output_param["CurrentUnits"], str) else None
                    )

                cat_properties[param_name] = param.copy()

            properties[category] = {"type": "object", "properties": cat_properties}

        properties["Dispatch Summary"] = self._dispatch_summary_schema()
        properties["Dispatch Profile"] = self._dispatch_profile_schema()

        result_schema = {
            "definitions": {},
            "$schema": "http://json-schema.org/draft-04/schema#",
            "type": "object",
            "title": f"{self.get_schema_title()} Result Schema",
            "required": required,
            "properties": properties,
        }

        return result_schema

    def generate_parameters_reference_rst(self) -> str:
        input_params_json, output_params_json = self.get_parameters_json()
        input_params: dict = json.loads(input_params_json)

        input_params_by_category: dict = {}
        for input_param_name, input_param in input_params.items():
            category: str = input_param["parameter_category"]
            if category not in input_params_by_category:
                input_params_by_category[category] = {}  # []

            input_params_by_category[category][input_param_name] = input_param

        def get_input_params_table(_category_params, category_name) -> str:
            category_display = category_name if category_name is not None else ""
            _input_rst = f"""
{category_display}
{"-" * len(category_display)}
    .. list-table:: {category_display}{" " if len(category_display) > 0 else ""}Parameters
       :header-rows: 1

       * - Name
         - Description
         - Preferred Units
         - Default Value Type
         - Default Value
         - Min
         - Max"""

            for param_name in _category_params:
                param = input_params[param_name]

                # if param['Required']:
                #     TODO designate required params

                default_value = _fix_floating_point_error(_get_key(param, "DefaultValue"))

                min_val, max_val = _get_min_and_max(param)

                _input_rst += f"""\n       * - {param["Name"]}
         - {_get_key(param, "ToolTipText")}
         - {_get_key(param, "PreferredUnits")}
         - {_get_key(param, "json_parameter_type")}
         - {default_value}
         - {min_val}
         - {max_val}"""

            return _input_rst

        input_rst = ""
        for category, category_params in input_params_by_category.items():
            input_rst += get_input_params_table(category_params, category)

        output_rst = self.get_output_params_table_rst(output_params_json)

        schema_ref_base_url = (
            "https://github.com/softwareengineerprogrammer/GEOPHIRES/blob/main/src/geophires_x_schema_generator/"
        )
        input_schema_ref_rst = ""
        if self.get_input_schema_reference() is not None:
            input_schema_ref_rst = (
                f"Schema: "
                f"`{self.get_input_schema_reference()} "
                f"<{schema_ref_base_url}{self.get_input_schema_reference()}>`__"
            )

        output_schema_ref_rst = ""
        if self.get_output_schema_reference() is not None:
            output_schema_ref_rst = (
                f"Schema: "
                f"`{self.get_output_schema_reference()} "
                f"<{schema_ref_base_url}{self.get_output_schema_reference()}>`__"
            )

        display_title = f"{self.get_schema_title()} Parameters"
        rst = f"""{display_title}
{"=" * len(display_title)}

.. contents::

Input Parameters
################
{input_schema_ref_rst}
{input_rst}

Outputs
#######
{output_schema_ref_rst}
{output_rst}
"""

        return rst

    def get_output_params_table_rst(self, output_params_json) -> str:
        output_schema = self.get_result_json_schema(output_params_json)

        output_params_by_category: dict = {}

        for category, category_params in output_schema["properties"].items():
            if category not in output_params_by_category:
                output_params_by_category[category] = {}  # []

            for param_name, param in category_params["properties"].items():
                output_params_by_category[category][param_name] = param

        def get_output_params_table(_category_params, category_name) -> str:
            category_display = category_name if category_name is not None else ""
            category_display = category_display.replace(" (M$)", "").replace(" (M$/yr)", "")
            _output_rst = f"""
{category_display}
{"-" * len(category_display)}
    .. list-table:: {category_display}{" " if len(category_display) > 0 else ""}Outputs
       :header-rows: 1

       * - Name
         - Description
         - Preferred Units
         - Default Value Type"""

            for _param_name, _param in _category_params.items():
                _output_rst += f"""\n       * - {_param_name}
         - {_get_key(_param, "description")}
         - {_get_key(_param, "units")}
         - {_get_key(_param, "type")}"""

            return _output_rst

        output_rst = ""
        for category, category_params in output_params_by_category.items():
            output_rst += get_output_params_table(category_params, category)

        return output_rst

    def get_input_schema_reference(self) -> str:
        return "geophires-request.json"

    def get_output_schema_reference(self) -> str:
        return "geophires-result.json"


def _get_key(param: dict, k: str, default_val="") -> Any:
    if k in param and str(param[k]) != "":
        return param[k]
    else:
        return default_val


def _get_min_and_max(param: dict, default_val="") -> tuple:
    min_val = _get_key(param, "Min", default_val=default_val)
    max_val = _get_key(param, "Max", default_val=default_val)

    if "AllowableRange" in param:
        # TODO warn if min/max are defined and at odds with allowable range
        min_val = min(param["AllowableRange"])
        max_val = max(param["AllowableRange"])

    return _fix_floating_point_error(min_val), _fix_floating_point_error(max_val)


def _fix_floating_point_error(val: Any) -> Any:
    try:
        if isinstance(val, (float, int)) and math.isinf(float(val)):
            return None
    except (TypeError, ValueError):
        pass

    if ".0000" in str(val):
        return format(float(val), ".1f")

    return val


class HipRaXSchemaGenerator(GeophiresXSchemaGenerator):
    """
    TODO fix JSON & RST metadata generation for outputs that are also inputs (like Reservoir Depth) - currently only
        Names are correctly processed
    """

    def __init__(self):
        dummy_model = HIP_RA_X()

        def _get_result_fields_for_category(
            output_config: list[tuple[Parameter, Callable[[Parameter], str]]],
        ) -> list[Any]:
            return [it[0].Name for it in output_config]

        # noinspection PyProtectedMember
        self.result_fields_by_category: dict[str, list[Any]] = {
            HIP_RA_X._SUMMARY_OF_RESULTS_OUTPUT_CATEGORY: _get_result_fields_for_category(
                dummy_model._get_output_config_for_summary_of_results_category(None, None)
            ),
            HIP_RA_X._SUMMARY_OF_INPUTS_OUTPUT_CATEGORY: _get_result_fields_for_category(
                dummy_model._get_output_config_for_summary_of_inputs_category(None, None)
            ),
        }

    def get_parameter_sources(self) -> list:
        """
        Single implicit input category used to keep the result schema shape consistent
        with the GEOPHIRES result schema (top-level properties -> category -> properties -> fields).

        :rtype: list[Tuple[Any, str]]
        """
        dummy_model = HIP_RA_X()
        return [(dummy_model, None)]

    def get_schema_title(self) -> str:
        return "HIP-RA-X"

    def get_parameter_dependencies(
        self,
        _input_params: dict[str, dict[str, object]],
    ) -> dict[str, dict[str, object]]:
        return HIP_RA_X.PARAMETER_DEPENDENCIES

    def get_parameter_ui_metadata(
        self,
        input_params: dict[str, dict[str, object]],
        dependencies: dict[str, dict[str, object]],
    ) -> dict[str, dict[str, object]]:
        return {}

    def get_result_json_schema(self, output_params_json) -> dict:
        result_schema = super().get_result_json_schema(output_params_json)
        result_schema["properties"].pop("Dispatch Summary", None)
        result_schema["properties"].pop("Dispatch Profile", None)
        return result_schema

    def get_input_schema_reference(self) -> str:
        return "hip-ra-x-request.json"

    def get_output_schema_reference(self) -> str:
        return "hip-ra-x-result.json"
