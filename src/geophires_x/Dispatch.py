"""Dispatchable and baseload operating mode strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from geophires_x.CombinedThermalDispatch import CombinedThermalDispatch
from geophires_x.GeoPHIRESUtils import quantity
from geophires_x.OptionList import Configuration, DispatchDemandSource, DispatchFlowStrategy, EconomicModel, EndUseOptions, OperatingMode
from geophires_x.OptionList import PlantType
from geophires_x.SurfacePlantUtils import SUBCRITICAL_ORC_COEFFICIENTS
from geophires_x.OptionList import TESSChargeControlStrategy, TESSPressureMode
from geophires_x.ThermalStorage import ThermalStorageModel
from geophires_x.Units import EnergyUnit, PowerUnit

if TYPE_CHECKING:
    from geophires_x.Model import Model


def _enum_value_or_str(value: Any) -> str:
    return getattr(value, "value", value)


def _as_float_series(raw_series: Any) -> np.ndarray:
    series = np.asarray(raw_series, dtype=float)
    if series.ndim == 2:
        if series.shape[1] < 2:
            raise ValueError("Dispatch demand profile must contain time-value pairs when a 2D historical array is provided.")
        return series[:, 1]

    if series.ndim != 1:
        raise ValueError("Dispatch demand profile must be a one-dimensional series or a historical array of time-value pairs.")

    return series


def _as_baseline_series(raw_series: Any, parameter_name: str) -> np.ndarray:
    series = np.asarray(raw_series, dtype=float)
    if series.ndim == 0:
        series = np.array([float(series)], dtype=float)
    else:
        series = np.ravel(series).astype(float, copy=False)

    if series.size == 0:
        raise ValueError(f"Dispatchable mode requires a non-empty `{parameter_name}` baseline profile.")

    return series


def _coerce_series_length(
    raw_series: Any,
    target_length: int,
    parameter_name: str,
    default_value: float = 0.0,
) -> np.ndarray:
    series = np.asarray(raw_series, dtype=float)
    if series.ndim == 0:
        return np.full(target_length, float(series), dtype=float)

    series = np.ravel(series).astype(float, copy=False)
    if series.size == 0:
        return np.full(target_length, default_value, dtype=float)

    if series.size == 1 and target_length > 1:
        return np.full(target_length, float(series[0]), dtype=float)

    if series.size != target_length:
        raise ValueError(
            f"Dispatchable mode expected `{parameter_name}` to have {target_length} values, received {series.size}."
        )

    return series


def _resample_series_length(
    raw_series: Any,
    target_length: int,
    parameter_name: str,
    default_value: float = 0.0,
) -> np.ndarray:
    series = np.asarray(raw_series, dtype=float)
    if series.ndim == 0:
        return np.full(target_length, float(series), dtype=float)

    series = np.ravel(series).astype(float, copy=False)
    if series.size == 0:
        return np.full(target_length, default_value, dtype=float)

    if series.size == 1:
        return np.full(target_length, float(series[0]), dtype=float)

    if target_length <= 0:
        raise ValueError(f"Dispatchable mode expected `{parameter_name}` target length to be positive.")

    if series.size == target_length:
        return series.copy()

    source_index = np.linspace(0.0, 1.0, series.size)
    target_index = np.linspace(0.0, 1.0, target_length)
    return np.interp(target_index, source_index, series)


@dataclass
class DemandProfile:
    """Hourly dispatch demand profile normalized to MW."""

    series: np.ndarray
    units: str
    num_timesteps: int
    time_step_hours: float = 1.0
    demand_type: str = "thermal"

    def for_lifetime(self, years: int) -> np.ndarray:
        """Repeat the supplied hourly cycle and trim its last repetition to the project end."""
        return np.resize(self.series, years * 8760)


def _series_to_mw(series: np.ndarray, units: Any, time_step_hours: float) -> np.ndarray:
    units_value = _enum_value_or_str(units)

    if units in [PowerUnit.W, PowerUnit.KW, PowerUnit.MW, PowerUnit.GW] or units_value in [it.value for it in PowerUnit]:
        return series * quantity(1.0, units_value).to("MW").magnitude

    if units in [EnergyUnit.WH, EnergyUnit.KWH, EnergyUnit.MWH, EnergyUnit.GWH, EnergyUnit.MMBTU] or units_value in [
        it.value for it in EnergyUnit
    ]:
        return series * (quantity(1.0, units_value).to("MWh").magnitude / time_step_hours)

    raise ValueError(f"Unsupported dispatch demand units `{units_value}`. Expected hourly energy or thermal power units.")


class DemandProfileFactory:
    """Build dispatch demand profiles from model input parameters."""

    @staticmethod
    def from_model(model: "Model", source: DispatchDemandSource | None = None) -> DemandProfile:
        """Return the hourly dispatch demand profile requested by the model."""
        if source is None:
            source = model.surfaceplant.dispatch_demand_source.value
        if not isinstance(source, DispatchDemandSource):
            source = DispatchDemandSource.from_input_string(source)
        if source == DispatchDemandSource.ANNUAL_HEAT_DEMAND:
            parameter = model.surfaceplant.HeatingDemand
            parameter_name = "Annual Heat Demand"
            demand_type = "thermal"
        elif source == DispatchDemandSource.ANNUAL_COOLING_DEMAND:
            parameter = model.surfaceplant.CoolingDemand
            parameter_name = "Annual Cooling Demand"
            demand_type = "cooling"
        elif source == DispatchDemandSource.ANNUAL_ELECTRICITY_DEMAND:
            parameter = model.surfaceplant.ElectricityDemand
            parameter_name = "Annual Electricity Demand"
            demand_type = "electric"
        else:
            raise ValueError(f"Unsupported dispatch demand source: {_enum_value_or_str(source)}")

        raw_series = parameter.value
        if len(raw_series) == 0:
            raise ValueError(
                f"Dispatchable mode requires `{parameter_name}` to be provided as an hourly demand profile."
            )

        series = _as_float_series(raw_series)
        if not np.all(np.isfinite(series)) or np.any(series < 0):
            raise ValueError(f"{parameter_name} must contain finite, non-negative demands.")

        units = getattr(parameter, "CurrentYUnits", EnergyUnit.KWH)
        series_mw = _series_to_mw(series, units, time_step_hours=1.0)
        return DemandProfile(
            series=series_mw,
            units=PowerUnit.MW.value,
            num_timesteps=len(series_mw),
            demand_type=demand_type,
        )


def _dispatch_target_mode(model: "Model") -> str:
    source = model.surfaceplant.dispatch_demand_source.value
    if not isinstance(source, DispatchDemandSource):
        source = DispatchDemandSource.from_input_string(source)

    if source == DispatchDemandSource.ANNUAL_HEAT_DEMAND:
        return "thermal"
    if source == DispatchDemandSource.ANNUAL_COOLING_DEMAND:
        return "cooling"
    if source == DispatchDemandSource.ANNUAL_ELECTRICITY_DEMAND:
        return "electric"

    raise ValueError(f"Unsupported dispatch demand source: {_enum_value_or_str(source)}")


def _surfaceplant_has_electric_component(enduse_option: EndUseOptions) -> bool:
    return enduse_option in [
        EndUseOptions.ELECTRICITY,
        EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT,
        EndUseOptions.COGENERATION_TOPPING_EXTRA_ELECTRICITY,
        EndUseOptions.COGENERATION_BOTTOMING_EXTRA_HEAT,
        EndUseOptions.COGENERATION_BOTTOMING_EXTRA_ELECTRICITY,
        EndUseOptions.COGENERATION_PARALLEL_EXTRA_HEAT,
        EndUseOptions.COGENERATION_PARALLEL_EXTRA_ELECTRICITY,
    ]


def _surfaceplant_has_heat_component(enduse_option: EndUseOptions) -> bool:
    return enduse_option in [
        EndUseOptions.HEAT,
        EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT,
        EndUseOptions.COGENERATION_TOPPING_EXTRA_ELECTRICITY,
        EndUseOptions.COGENERATION_BOTTOMING_EXTRA_HEAT,
        EndUseOptions.COGENERATION_BOTTOMING_EXTRA_ELECTRICITY,
        EndUseOptions.COGENERATION_PARALLEL_EXTRA_HEAT,
        EndUseOptions.COGENERATION_PARALLEL_EXTRA_ELECTRICITY,
    ]


def _dispatch_surfaceplant_mode(model: "Model") -> str:
    enduse_option = model.surfaceplant.enduse_option.value
    if enduse_option == EndUseOptions.HEAT:
        return "thermal"
    if _surfaceplant_has_electric_component(enduse_option):
        if model.surfaceplant.plant_type.value not in [
            PlantType.SUB_CRITICAL_ORC,
            PlantType.SUPER_CRITICAL_ORC,
            PlantType.SINGLE_FLASH,
            PlantType.DOUBLE_FLASH,
            PlantType.CASCADE,
        ]:
            raise ValueError(
                "Dispatchable electricity and CHP mode currently support subcritical ORC, supercritical ORC, "
                "single-flash, and double-flash plants."
            )
        if _surfaceplant_has_heat_component(enduse_option):
            return "chp"
        return "electric"

    raise ValueError("Dispatchable mode currently supports direct-use heat, pure electricity, and ORC CHP cases.")


def dispatch_ambient_temperature(model: "Model", timestep_index: int | None = None) -> float:
    """Return scalar or weather-profile ambient temperature for a dispatch timestep."""
    weather_data = getattr(model, "weather_data", None)
    fallback_temperature = float(model.surfaceplant.ambient_temperature.value)
    if weather_data is None:
        return fallback_temperature

    hourly_data = getattr(weather_data, "hourly_data", None)
    if hourly_data is None or "temperature_2m" not in hourly_data or len(hourly_data) == 0:
        return fallback_temperature

    index = 0 if timestep_index is None else int(timestep_index) % len(hourly_data)
    return float(hourly_data["temperature_2m"].iloc[index])


def _get_orc_coefficients(
    model: "Model",
    ambient_temperature: float | None = None,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
    ambient_temperature = dispatch_ambient_temperature(model) if ambient_temperature is None else ambient_temperature
    plant_type = model.surfaceplant.plant_type.value

    if plant_type == PlantType.SUB_CRITICAL_ORC:
        return SUBCRITICAL_ORC_COEFFICIENTS[int(ambient_temperature >= 15.)]

    if plant_type == PlantType.SUPER_CRITICAL_ORC:
        if ambient_temperature < 15.0:
            return (-3.78e-1, 7.604e-3, -1.55e-5, -3.7915e-1, 7.4268e-3, -1.499e-5, 49.26, 0.02, 0.0, 56.26, 0.02, 0.0)
        return (-3.7915e-1, 7.4268e-3, -1.499e-5, -4.041e-1, 7.55136e-3, -1.55e-5, 56.26, 0.02, 0.0, 63.26, 0.02, 0.0)

    raise ValueError(
        "Dispatchable electricity mode currently supports only ORC plants in `_get_orc_coefficients`."
    )


def _get_flash_coefficients(
    model: "Model",
    ambient_temperature: float | None = None,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
    ambient_temperature = dispatch_ambient_temperature(model) if ambient_temperature is None else ambient_temperature
    plant_type = model.surfaceplant.plant_type.value

    if plant_type == PlantType.SINGLE_FLASH:
        if ambient_temperature < 15.0:
            return (
                1.78931e-1, 8.65629e-4, -4.27318e-7,
                1.58056e-1, 9.68352e-4, -5.85412e-7,
                -10.2242, 7.79126e-1, -1.11519e-3,
                -5.17039, 7.83893e-1, -1.10232e-3,
            )
        return (
            1.58056e-1, 9.68352e-4, -5.85412e-7,
            1.33708e-1, 1.09230e-3, -7.78996e-7,
            -5.17039, 7.83893e-1, -1.10232e-3,
            -1.89707e-1, 7.88562e-1, -1.08914e-3,
        )

    if plant_type == PlantType.DOUBLE_FLASH:
        if ambient_temperature < 15.0:
            return (
                2.26956e-1, 1.22731e-3, -1.20000e-6,
                1.99847e-1, 1.37050e-3, -1.42165e-6,
                5.22091, 5.02466e-1, -7.70928e-4,
                11.6859, 5.09406e-1, -7.69455e-4,
            )
        return (
            1.99847e-1, 1.37050e-3, -1.42165e-6,
            1.69439e-1, 1.53079e-3, -1.66771e-6,
            11.6859, 5.09406e-1, -7.69455e-4,
            18.0798, 5.16356e-1, -7.67751e-4,
        )

    raise ValueError(
        "Dispatchable electricity mode currently supports only flash plants in `_get_flash_coefficients`."
    )


def _get_reinjection_coefficients(
    model: "Model",
    ambient_temperature: float | None = None,
) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float]:
    plant_type = model.surfaceplant.plant_type.value
    if plant_type in [PlantType.SUB_CRITICAL_ORC, PlantType.SUPER_CRITICAL_ORC]:
        return _get_orc_coefficients(model, ambient_temperature)
    if plant_type in [PlantType.SINGLE_FLASH, PlantType.DOUBLE_FLASH]:
        return _get_flash_coefficients(model, ambient_temperature)

    raise ValueError(
        "Dispatchable electricity mode currently supports subcritical ORC, supercritical ORC, "
        "single-flash, and double-flash plants."
    )


def _electricity_dispatch_state(
    model: "Model",
    produced_temperature_c: float,
    actual_flow_kg_per_sec: float,
    pumping_power_mw: float,
    timestep_index: int | None = None,
    runtime: float = 1.,
    *, well_schedule: bool = False,
) -> dict[str, float]:
    surfaceplant = model.surfaceplant
    ambient_temperature = dispatch_ambient_temperature(model, timestep_index)
    if surfaceplant.plant_type.value == PlantType.CASCADE:
        return surfaceplant.operating_point(model, produced_temperature_c,
                                            actual_flow_kg_per_sec * model.wellbores.nprod.value,
                                            pumping_power_mw, ambient_temperature, timestep_index or 0, runtime,
                                            well_schedule=well_schedule, include_startup=timestep_index is not None,
                                            include_shutdown=timestep_index is not None)
    produced_temperature = np.array([produced_temperature_c], dtype=float)
    plant_entering_temperature = surfaceplant.power_plant_entering_temperature(
        surfaceplant.enduse_option.value,
        np.array([0.0], dtype=float),
        surfaceplant.T_chp_bottom.value,
        produced_temperature,
    )
    availability = surfaceplant.availability_water(
        ambient_temperature,
        plant_entering_temperature,
        ambient_temperature,
    )
    adjusted_tinj, reinjection_temperature, etau = surfaceplant.reinjection_temperature(
        model,
        ambient_temperature,
        plant_entering_temperature,
        model.wellbores.Tinj.value,
        *_get_reinjection_coefficients(model, ambient_temperature),
    )
    electricity_produced, heat_extracted, heat_produced, heat_towards_electricity = surfaceplant.electricity_heat_production(
        surfaceplant.enduse_option.value,
        availability,
        etau,
        model.wellbores.nprod.value,
        actual_flow_kg_per_sec,
        model.reserv.cpwater.value,
        produced_temperature,
        adjusted_tinj,
        reinjection_temperature,
        surfaceplant.T_chp_bottom.value,
        surfaceplant.enduse_efficiency_factor.value,
        surfaceplant.chp_fraction.value,
    )

    gross_electricity_mw = float(np.atleast_1d(electricity_produced)[0])
    heat_extracted_mw = float(np.atleast_1d(heat_extracted)[0])
    heat_towards_electricity_mw = float(np.atleast_1d(heat_towards_electricity)[0])
    net_electricity_mw = gross_electricity_mw - pumping_power_mw

    return {
        "gross_electricity_mw": gross_electricity_mw,
        "net_electricity_mw": net_electricity_mw,
        "heat_extracted_mw": heat_extracted_mw,
        "heat_produced_mw": float(np.atleast_1d(heat_produced)[0]) if np.size(heat_produced) > 0 else 0.0,
        "plant_entering_temperature_c": float(np.atleast_1d(plant_entering_temperature)[0]),
        "ambient_temperature_c": ambient_temperature,
        "availability_mj_per_kg": float(np.atleast_1d(availability)[0]),
        "reinjection_temperature_c": float(np.atleast_1d(reinjection_temperature)[0]),
        "first_law_efficiency": (
            net_electricity_mw / heat_towards_electricity_mw if heat_towards_electricity_mw > 0 else 0.0
        ),
    }


def _dispatch_output_state(
    model: "Model",
    produced_temperature_c: float,
    actual_flow_kg_per_sec: float,
    pumping_power_mw: float,
    cooling_demand_mw: Optional[float] = None,
    timestep_index: int | None = None,
    runtime: float = 1.,
    *, well_schedule: bool = False,
) -> dict[str, float]:
    enduse_option = model.surfaceplant.enduse_option.value
    target_mode = _dispatch_target_mode(model)

    if not _surfaceplant_has_electric_component(enduse_option):
        extracted_heat_mw = (
            model.wellbores.nprod.value
            * actual_flow_kg_per_sec
            * model.reserv.cpwater.value
            * max(produced_temperature_c - model.wellbores.Tinj.value, 0.0)
            / 1.0e6
        )
        plant_type = model.surfaceplant.plant_type.value
        useful_heat_mw = extracted_heat_mw * model.surfaceplant.enduse_efficiency_factor.value
        cooling_produced_mw = 0.0
        heat_pump_electricity_mw = 0.0

        if plant_type == PlantType.HEAT_PUMP:
            heat_pump_cop = model.surfaceplant.heat_pump_cop.value
            if heat_pump_cop <= 1.0:
                raise ValueError("Dispatchable heat-pump mode requires `Heat Pump COP` greater than 1.")
            heat_pump_electricity_mw = extracted_heat_mw / (heat_pump_cop - 1.0)
            useful_heat_mw = (
                extracted_heat_mw * heat_pump_cop / (heat_pump_cop - 1.0) * model.surfaceplant.enduse_efficiency_factor.value
            )
        elif plant_type == PlantType.HEATING_AND_COOLING:
            direct_heat, chiller_heat = model.surfaceplant.split_extracted_heat(extracted_heat_mw)
            efficiency = model.surfaceplant.enduse_efficiency_factor.value
            useful_heat_mw = direct_heat * efficiency
            cooling_produced_mw = chiller_heat * efficiency * model.surfaceplant.absorption_chiller_cop.value
        elif plant_type == PlantType.ABSORPTION_CHILLER:
            useful_heat_mw = extracted_heat_mw
            advanced_enabled = False
            if hasattr(model.surfaceplant, "_advanced_absorption_enabled"):
                advanced_enabled = model.surfaceplant._advanced_absorption_enabled()
            if advanced_enabled and hasattr(model.surfaceplant, "advanced_dispatch_output"):
                dispatch_demand_mw = cooling_demand_mw
                if dispatch_demand_mw is None:
                    dispatch_demand_mw = model.surfaceplant._cooling_demand_peak_mw()
                advanced_output = model.surfaceplant.advanced_dispatch_output(
                    model,
                    float(dispatch_demand_mw),
                    useful_heat_mw * model.surfaceplant.enduse_efficiency_factor.value,
                    produced_temperature_c,
                    timestep_index,
                )
                cooling_produced_mw = advanced_output["cooling_produced_mw"]
                useful_heat_mw = advanced_output["q_gen_mw"]
            else:
                cooling_produced_mw = (
                    useful_heat_mw
                    * model.surfaceplant.absorption_chiller_cop.value
                    * model.surfaceplant.enduse_efficiency_factor.value
                )

        return {
            "dispatch_output_mw": cooling_produced_mw if target_mode == "cooling" else useful_heat_mw,
            "useful_heat_mw": useful_heat_mw,
            "gross_electricity_mw": 0.0,
            "net_electricity_mw": 0.0,
            "extracted_heat_mw": extracted_heat_mw,
            "heat_extracted_mw": extracted_heat_mw,
            "heat_produced_mw": useful_heat_mw,
            "cooling_produced_mw": cooling_produced_mw,
            "heat_pump_electricity_mw": heat_pump_electricity_mw,
            "plant_entering_temperature_c": 0.0,
            "ambient_temperature_c": dispatch_ambient_temperature(model, timestep_index),
            "availability_mj_per_kg": 0.0,
            "reinjection_temperature_c": 0.0,
            "first_law_efficiency": 0.0,
        }

    power_state = _electricity_dispatch_state(
        model,
        produced_temperature_c,
        actual_flow_kg_per_sec,
        pumping_power_mw,
        timestep_index,
        runtime,
        well_schedule=well_schedule,
    )
    power_state["extracted_heat_mw"] = power_state["heat_extracted_mw"]
    power_state["useful_heat_mw"] = power_state["heat_produced_mw"]
    power_state["dispatch_output_mw"] = (
        power_state["useful_heat_mw"] if target_mode == "thermal" else max(power_state["net_electricity_mw"], 0.0)
    )
    return power_state


@dataclass
class DispatchCommand:
    """Flow and runtime command for one dispatch timestep."""

    target_flow_fraction: float
    runtime_fraction: float
    is_shut_in: bool
    target_demand_mw: float = 0.0


@dataclass
class DispatchTimestepResult:
    """Plant output and state values for one dispatch timestep."""

    produced_temperature: float = 0.0
    ambient_temperature: float = 0.0
    plant_outlet_thermal_power: float = 0.0
    plant_outlet_electric_power: float = 0.0
    gross_electric_power: float = 0.0
    cooling_power: float = 0.0
    heat_pump_electricity: float = 0.0
    extracted_heat_power: float = 0.0
    pumping_power: float = 0.0
    served_demand: float = 0.0
    unmet_demand: float = 0.0
    actual_flow: float = 0.0
    runtime_fraction: float = 0.0
    plant_entering_temperature: float = 0.0
    reinjection_temperature: float = 0.0
    availability: float = 0.0
    first_law_efficiency: float = 0.0
    cascade_results: dict | None = None


@dataclass
class DispatchResults:
    """Hourly dispatch results, annual aggregates, and summary metrics."""

    hourly_produced_temperature: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_ambient_temperature: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_flow: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_runtime_fraction: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_demand_served: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_unmet_demand: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_pumping_power: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_geothermal_thermal_output: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_geothermal_electric_output: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_gross_electric_output: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_cooling_output: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_heat_pump_electricity_use: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_heat_extracted: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tentering_powerplant: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_reinjection_temperature: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_availability: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_first_law_efficiency: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_allocation_mw: dict[str, np.ndarray] = field(default_factory=dict)
    hourly_product_sales_mw: dict[str, np.ndarray] = field(default_factory=dict)
    annual_aggregates: dict[str, list] = field(default_factory=dict)
    annual_field_production_kg: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    summary_metrics: dict[str, float] = field(default_factory=dict)
    hourly_thermal_demand: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_temperature: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_soc: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_stored_energy: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_discharge_to_load: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_charge_from_geothermal: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_charge_curtailed: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_standby_loss: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_tess_efficiency_loss: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    hourly_geothermal_charge_command: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    analysis_start_year: int = 1
    analysis_end_year: int = 2
    simulation_start_hour: int = 1
    demand_type: str = "thermal"

    @classmethod
    def initialize(
        cls,
        num_timesteps: int,
        analysis_start_year: int = 1,
        analysis_end_year: int = 2,
        simulation_start_hour: int = 1,
        demand_type: str = "thermal",
    ) -> "DispatchResults":
        """Return zero-initialized dispatch result arrays for an analysis window."""
        zeros = np.zeros(num_timesteps, dtype=float)
        return cls(
            hourly_produced_temperature=zeros.copy(),
            hourly_ambient_temperature=zeros.copy(),
            hourly_flow=zeros.copy(),
            hourly_runtime_fraction=zeros.copy(),
            hourly_demand_served=zeros.copy(),
            hourly_unmet_demand=zeros.copy(),
            hourly_pumping_power=zeros.copy(),
            hourly_geothermal_thermal_output=zeros.copy(),
            hourly_geothermal_electric_output=zeros.copy(),
            hourly_gross_electric_output=zeros.copy(),
            hourly_cooling_output=zeros.copy(),
            hourly_heat_pump_electricity_use=zeros.copy(),
            hourly_heat_extracted=zeros.copy(),
            hourly_tentering_powerplant=zeros.copy(),
            hourly_reinjection_temperature=zeros.copy(),
            hourly_availability=zeros.copy(),
            hourly_first_law_efficiency=zeros.copy(),
            hourly_thermal_demand=zeros.copy(),
            hourly_tess_temperature=zeros.copy(),
            hourly_tess_soc=zeros.copy(),
            hourly_tess_stored_energy=zeros.copy(),
            hourly_tess_discharge_to_load=zeros.copy(),
            hourly_tess_charge_from_geothermal=zeros.copy(),
            hourly_tess_charge_curtailed=zeros.copy(),
            hourly_tess_standby_loss=zeros.copy(),
            hourly_tess_efficiency_loss=zeros.copy(),
            hourly_geothermal_charge_command=zeros.copy(),
            analysis_start_year=analysis_start_year,
            analysis_end_year=analysis_end_year,
            simulation_start_hour=simulation_start_hour,
            demand_type=demand_type,
        )


class ReservoirRecoveryModel(ABC):
    """Interface for reservoir recovery during dispatch shut-in periods."""

    @abstractmethod
    def update(self, state: float, dt_hours: float, is_shut_in: bool) -> float:
        """Return the updated reservoir state after one dispatch interval."""
        raise NotImplementedError


class NoRecoveryModel(ReservoirRecoveryModel):
    """Reservoir recovery model that leaves state unchanged."""

    def update(self, state: float, dt_hours: float, is_shut_in: bool) -> float:
        """Return the input state without recovery."""
        return state


class ReducedOrderRecoveryModel(ReservoirRecoveryModel):
    """Exponential reduced-order recovery model for shut-in periods."""

    def __init__(
        self,
        equilibrium_state: float,
        recovery_time_constant_hours: float,
        state_bounds: tuple[float, float],
    ) -> None:
        """Initialize the recovery state bounds and time constant."""
        self._equilibrium_state = float(equilibrium_state)
        self._recovery_time_constant_hours = max(float(recovery_time_constant_hours), 1.0)
        self._state_min = float(min(state_bounds))
        self._state_max = float(max(state_bounds))

    def update(self, state: float, dt_hours: float, is_shut_in: bool) -> float:
        """Return recovered state when shut in, or clipped state while operating."""
        clipped_state = float(np.clip(state, self._state_min, self._state_max))
        if not is_shut_in or dt_hours <= 0:
            return clipped_state

        recovery_fraction = 1.0 - np.exp(-dt_hours / self._recovery_time_constant_hours)
        recovered_state = clipped_state + (self._equilibrium_state - clipped_state) * recovery_fraction
        return float(np.clip(recovered_state, self._state_min, self._state_max))


class DispatchStrategy(ABC):
    """Interface for converting demand into dispatch commands."""

    @abstractmethod
    def dispatch(self, timestep_state: dict[str, Any], demand: float) -> DispatchCommand:
        """Return the dispatch command for one timestep."""
        raise NotImplementedError


class DemandFollowingDispatchStrategy(DispatchStrategy):
    """Dispatch strategy that follows demand within flow and runtime limits."""

    def dispatch(self, timestep_state: dict[str, Any], demand: float) -> DispatchCommand:
        """Return a demand-following command for the requested timestep demand."""
        if demand <= 0:
            return DispatchCommand(
                target_flow_fraction=0.0,
                runtime_fraction=0.0,
                is_shut_in=True,
                target_demand_mw=0.0,
            )

        max_flow_fraction = timestep_state.get("maximum_dispatch_flow_fraction", 1.0)
        min_flow_fraction = timestep_state.get("minimum_dispatch_flow_fraction", 0.0)
        min_runtime_fraction = timestep_state.get("minimum_dispatch_runtime_fraction", 0.0)
        nominal_output_mw = timestep_state.get("nominal_output_mw", 0.0)

        if nominal_output_mw <= 0:
            return DispatchCommand(
                target_flow_fraction=0.0,
                runtime_fraction=0.0,
                is_shut_in=True,
                target_demand_mw=demand,
            )

        required_fraction = demand / nominal_output_mw
        if required_fraction <= 0:
            return DispatchCommand(
                target_flow_fraction=0.0,
                runtime_fraction=0.0,
                is_shut_in=True,
                target_demand_mw=0.0,
            )

        if min_flow_fraction > 0 and required_fraction < min_flow_fraction:
            runtime_fraction = required_fraction / min_flow_fraction
            runtime_fraction = max(runtime_fraction, min_runtime_fraction)
            runtime_fraction = min(runtime_fraction, 1.0)
            flow_fraction = min_flow_fraction
        else:
            flow_fraction = min(required_fraction, max_flow_fraction)
            runtime_fraction = 1.0

        return DispatchCommand(
            target_flow_fraction=max(0.0, min(flow_fraction, max_flow_fraction)),
            runtime_fraction=max(0.0, min(runtime_fraction, 1.0)),
            is_shut_in=False,
            target_demand_mw=demand,
        )


class DispatchPlantAdapter(ABC):
    """Interface between dispatch controls and reservoir/surface plant physics."""

    @abstractmethod
    def initialize(self, model: "Model", design_state: dict[str, Any]) -> None:
        """Initialize adapter state before the dispatch simulation starts."""
        raise NotImplementedError

    @abstractmethod
    def evaluate_timestep(self, dispatch_command: DispatchCommand, timestep_index: int) -> DispatchTimestepResult:
        """Return plant output for a dispatch command at one timestep."""
        raise NotImplementedError

    @abstractmethod
    def finalize(self) -> None:
        """Finalize adapter state after dispatch simulation completes."""
        raise NotImplementedError


class PlaceholderDispatchPlantAdapter(DispatchPlantAdapter):
    """Placeholder adapter for reservoirs without dispatch timestep physics."""

    def __init__(self, supported_reservoir_name: str) -> None:
        """Record the unsupported reservoir name for error messages."""
        self._supported_reservoir_name = supported_reservoir_name

    def initialize(self, model: "Model", design_state: dict[str, Any]) -> None:
        """Initialize no adapter state for placeholder reservoirs."""
        return None

    def evaluate_timestep(self, dispatch_command: DispatchCommand, timestep_index: int) -> DispatchTimestepResult:
        """Raise because the reservoir has no dispatch implementation."""
        raise NotImplementedError(
            f"Dispatchable timestep simulation has not been implemented yet for {self._supported_reservoir_name}."
        )

    def finalize(self) -> None:
        """Finalize no adapter state for placeholder reservoirs."""
        return None


class FlowDispatchPlantAdapter(DispatchPlantAdapter):
    """Separate well production from surface delivery so storage can operate either loop independently."""

    def _well_state(self, temperature, fraction, pumping, production_pump, injection_pump):
        scale = max(0., fraction) ** 3
        return {
            "produced_temperature_c": temperature,
            "actual_flow_kg_per_sec": self._nominal_flow_kg_per_sec * max(0., fraction),
            "pumping_power_mw": pumping * scale,
            "production_pumping_power_mw": production_pump * scale,
            "injection_pumping_power_mw": injection_pump * scale,
        }

    def thermal_state_for_flow_fraction(self, flow_fraction, target_demand_mw=None, timestep_index=None,
                                        runtime=1., *, well_schedule=False):
        wells = self.well_state_for_flow_fraction(flow_fraction)
        flow = wells["actual_flow_kg_per_sec"]
        temp = wells["produced_temperature_c"]
        tank = getattr(self._model.surfaceplant, "hot_tank", None)
        if tank and timestep_index is None:
            # Surface equipment design conditions use the plant loop rating and tank set point.
            flow = tank.loop_flow.value / self._nprod
            temp = tank.upper.value
        state = _dispatch_output_state(self._model, temp, flow, wells["pumping_power_mw"], target_demand_mw,
                                       timestep_index, runtime, well_schedule=well_schedule)
        if tank and timestep_index is None:
            state["extracted_heat_mw"] = (self._nprod * wells["actual_flow_kg_per_sec"] * self._cpwater
                                          * max(0., wells["produced_temperature_c"] - temp) / 1.e6)
        state.update(wells)
        return state


class CylindricalDispatchPlantAdapter(FlowDispatchPlantAdapter):
    """Dispatch adapter for cylindrical reservoir simulations."""

    def initialize(self, model: "Model", design_state: dict[str, Any]) -> None:
        """Initialize cylindrical reservoir state for dispatch operation."""
        self._model = model
        self._dispatch_mode = _dispatch_target_mode(model)
        self._surfaceplant_mode = _dispatch_surfaceplant_mode(model)
        model.reserv.Calculate(model)
        model.wellbores.Calculate(model)

        self._nominal_flow_kg_per_sec = model.wellbores.prodwellflowrate.value
        self._nprod = model.wellbores.nprod.value
        self._tinj = model.wellbores.Tinj.value
        self._cpwater = model.reserv.cpwater.value
        self._enduse_efficiency = model.surfaceplant.enduse_efficiency_factor.value
        self._initial_heat_content_pj = model.reserv.InitialReservoirHeatContent.value
        self._remaining_heat_content_pj = self._initial_heat_content_pj
        self._initial_reservoir_temperature_c = model.reserv.Trock.value
        self._reservoir_temperature_span_c = max(self._initial_reservoir_temperature_c - self._tinj, 0.0)
        if self._initial_heat_content_pj <= 0 or self._reservoir_temperature_span_c <= 0:
            raise ValueError(
                "Cylindrical dispatchable mode requires a positive initial reservoir heat content. "
                "Check cylindrical reservoir geometry and ensure `Number of Multilateral Sections` is greater than zero."
            )
        self._base_temp_drop_c = float(np.atleast_1d(model.wellbores.ProdTempDrop.value)[0])
        self._base_pumping_power_mw = float(np.atleast_1d(model.wellbores.PumpingPower.value)[0])
        self._base_injection_pumping_power_mw = float(np.atleast_1d(model.wellbores.PumpingPowerInj.value)[0])
        self._base_production_pumping_power_mw = float(np.atleast_1d(model.wellbores.PumpingPowerProd.value)[0])
        self._maximum_dispatch_flow_fraction = model.surfaceplant.maximum_dispatch_flow_fraction.value
        self._recovery_model: ReservoirRecoveryModel = ReducedOrderRecoveryModel(
            equilibrium_state=self._initial_heat_content_pj,
            recovery_time_constant_hours=24.0 * 30.0,
            state_bounds=(0.0, self._initial_heat_content_pj),
        )

    def _current_reservoir_temperature(self) -> float:
        if self._initial_heat_content_pj <= 0 or self._reservoir_temperature_span_c <= 0:
            return self._tinj

        fraction_remaining = max(min(self._remaining_heat_content_pj / self._initial_heat_content_pj, 1.0), 0.0)
        return self._tinj + (fraction_remaining * self._reservoir_temperature_span_c)

    def _temperature_drop_for_flow_fraction(self, flow_fraction: float, current_reservoir_temperature_c: float) -> float:
        if flow_fraction <= 0:
            return 0.0

        scaled_temp_drop = self._base_temp_drop_c / max(flow_fraction, 0.25)
        return min(max(scaled_temp_drop, 0.0), max(current_reservoir_temperature_c - self._tinj, 0.0))

    def well_state_for_flow_fraction(self, flow_fraction):
        current = self._current_reservoir_temperature()
        drop = self._temperature_drop_for_flow_fraction(flow_fraction, current)
        temp = max(self._tinj, current - drop) if flow_fraction > 0 else current
        return self._well_state(temp, flow_fraction, self._base_pumping_power_mw,
                                self._base_production_pumping_power_mw, self._base_injection_pumping_power_mw)

    def evaluate_timestep(self, dispatch_command: DispatchCommand, timestep_index: int) -> DispatchTimestepResult:
        """Evaluate one cylindrical dispatch timestep."""
        if dispatch_command.is_shut_in or dispatch_command.target_flow_fraction <= 0 or dispatch_command.runtime_fraction <= 0:
            self._remaining_heat_content_pj = self._recovery_model.update(
                self._remaining_heat_content_pj,
                dt_hours=1.0,
                is_shut_in=True,
            )
            return DispatchTimestepResult(
                produced_temperature=self._current_reservoir_temperature(),
                ambient_temperature=dispatch_ambient_temperature(self._model, timestep_index),
                unmet_demand=dispatch_command.target_demand_mw,
                runtime_fraction=0.0,
            )

        thermal_state = self.thermal_state_for_flow_fraction(
            dispatch_command.target_flow_fraction,
            dispatch_command.target_demand_mw,
            timestep_index,
            dispatch_command.runtime_fraction,
        )
        potential_output_mw = thermal_state["dispatch_output_mw"] * dispatch_command.runtime_fraction
        served_demand_mw = min(dispatch_command.target_demand_mw, max(potential_output_mw, 0.0))
        unmet_demand_mw = max(dispatch_command.target_demand_mw - served_demand_mw, 0.0)

        extracted_energy_kwh = thermal_state["extracted_heat_mw"] * dispatch_command.runtime_fraction * 1000.0
        self.advance_wells(extracted_energy_kwh, dispatch_command.runtime_fraction)

        return DispatchTimestepResult(
            produced_temperature=thermal_state["produced_temperature_c"],
            ambient_temperature=thermal_state.get("ambient_temperature_c", 0.0),
            plant_outlet_thermal_power=thermal_state["useful_heat_mw"] * dispatch_command.runtime_fraction,
            plant_outlet_electric_power=thermal_state.get("net_electricity_mw", 0.0) * dispatch_command.runtime_fraction,
            gross_electric_power=thermal_state.get("gross_electricity_mw", 0.0) * dispatch_command.runtime_fraction,
            cooling_power=thermal_state.get("cooling_produced_mw", 0.0) * dispatch_command.runtime_fraction,
            heat_pump_electricity=thermal_state.get("heat_pump_electricity_mw", 0.0) * dispatch_command.runtime_fraction,
            extracted_heat_power=thermal_state["extracted_heat_mw"] * dispatch_command.runtime_fraction,
            pumping_power=thermal_state["pumping_power_mw"] * dispatch_command.runtime_fraction,
            served_demand=served_demand_mw,
            unmet_demand=unmet_demand_mw,
            actual_flow=thermal_state["actual_flow_kg_per_sec"],
            runtime_fraction=dispatch_command.runtime_fraction,
            plant_entering_temperature=thermal_state.get("plant_entering_temperature_c", 0.0),
            reinjection_temperature=thermal_state.get("reinjection_temperature_c", 0.0),
            availability=thermal_state.get("availability_mj_per_kg", 0.0),
            first_law_efficiency=thermal_state.get("first_law_efficiency", 0.0),
            cascade_results=thermal_state.get("cascade_results"),
        )

    def advance_wells(self, extracted_energy_kwh, runtime):
        self._remaining_heat_content_pj = max(
            self._remaining_heat_content_pj - (extracted_energy_kwh * 3600.0 * 1000.0 / 1.0e15),
            0.0,
        )
        shut_in_hours = max(1.0 - runtime, 0.0)
        self._remaining_heat_content_pj = self._recovery_model.update(
            self._remaining_heat_content_pj,
            dt_hours=shut_in_hours,
            is_shut_in=shut_in_hours > 0.0,
        )

    def design_metrics(self) -> dict[str, float]:
        """Return design-point metrics for dispatch summary reporting."""
        design_state = self.thermal_state_for_flow_fraction(self._maximum_dispatch_flow_fraction)
        metrics = {
            "design_heat_extracted_mw": design_state["extracted_heat_mw"],
            "design_heat_produced_mw": design_state["useful_heat_mw"],
            "design_cooling_produced_mw": design_state.get("cooling_produced_mw", 0.0),
            "design_heat_pump_electricity_consumed_mw": design_state.get("heat_pump_electricity_mw", 0.0),
            "design_pumping_power_mw": design_state["pumping_power_mw"],
            "design_pumping_power_prod_mw": design_state["production_pumping_power_mw"],
            "design_pumping_power_inj_mw": design_state["injection_pumping_power_mw"],
            "design_flow_kg_per_sec": self._nominal_flow_kg_per_sec,
        }
        if self._surfaceplant_mode in ("electric", "chp"):
            metrics["design_gross_electricity_produced_mw"] = design_state.get("gross_electricity_mw", 0.0)
            metrics["design_net_electricity_produced_mw"] = max(design_state.get("net_electricity_mw", 0.0), 0.0)
        return metrics

    def finalize(self) -> None:
        """Finalize no additional cylindrical adapter state."""
        return None


class AnalyticalReservoirDispatchPlantAdapter(FlowDispatchPlantAdapter):
    """Dispatch adapter using precomputed analytical reservoir output profiles."""

    def __init__(self, supported_reservoir_name: str) -> None:
        """Record the supported analytical reservoir name."""
        self._supported_reservoir_name = supported_reservoir_name

    def initialize(self, model: "Model", design_state: dict[str, Any]) -> None:
        """Initialize baseline reservoir output profiles for dispatch operation."""
        self._model = model
        self._dispatch_mode = _dispatch_target_mode(model)
        self._surfaceplant_mode = _dispatch_surfaceplant_mode(model)
        model.reserv.Calculate(model)
        model.wellbores.Calculate(model)

        self._nominal_flow_kg_per_sec = model.wellbores.prodwellflowrate.value
        self._nprod = model.wellbores.nprod.value
        self._tinj = model.wellbores.Tinj.value
        self._cpwater = model.reserv.cpwater.value
        self._enduse_efficiency = model.surfaceplant.enduse_efficiency_factor.value
        self._maximum_dispatch_flow_fraction = model.surfaceplant.maximum_dispatch_flow_fraction.value
        baseline_length = model.surfaceplant.plant_lifetime.value * 8760

        self._baseline_produced_temperature = _resample_series_length(
            model.wellbores.ProducedTemperature.value,
            baseline_length,
            "ProducedTemperature",
        )
        self._baseline_pumping_power_mw = _resample_series_length(
            model.wellbores.PumpingPower.value,
            baseline_length,
            "PumpingPower",
        )
        self._baseline_pumping_power_prod_mw = _resample_series_length(
            model.wellbores.PumpingPowerProd.value,
            baseline_length,
            "PumpingPowerProd",
        )
        self._baseline_pumping_power_inj_mw = _resample_series_length(
            model.wellbores.PumpingPowerInj.value,
            baseline_length,
            "PumpingPowerInj",
        )
        self._baseline_heat_extracted_mw = (
            self._nprod
            * self._nominal_flow_kg_per_sec
            * self._cpwater
            * np.maximum(self._baseline_produced_temperature - self._tinj, 0.0)
            / 1.0e6
        )
        self._baseline_cumulative_extracted_kwh = np.cumsum(self._baseline_heat_extracted_mw * 1000.0)
        self._baseline_total_extracted_kwh = float(self._baseline_cumulative_extracted_kwh[-1]) if self._baseline_cumulative_extracted_kwh.size > 0 else 0.0
        self._cumulative_extracted_kwh = 0.0

        if self._baseline_total_extracted_kwh <= 0:
            raise ValueError(
                f"{self._supported_reservoir_name} dispatchable mode requires a positive baseline extracted-energy profile."
            )
        self._recovery_model: ReservoirRecoveryModel = ReducedOrderRecoveryModel(
            equilibrium_state=0.0,
            recovery_time_constant_hours=24.0 * 21.0,
            state_bounds=(0.0, self._baseline_total_extracted_kwh),
        )

    def _baseline_index_for_depletion(self) -> int:
        if self._baseline_total_extracted_kwh <= 0:
            return 0

        depletion_fraction = min(max(self._cumulative_extracted_kwh / self._baseline_total_extracted_kwh, 0.0), 1.0)
        return min(int(round(depletion_fraction * (len(self._baseline_produced_temperature) - 1))), len(self._baseline_produced_temperature) - 1)

    def well_state_for_flow_fraction(self, flow_fraction):
        i = self._baseline_index_for_depletion()
        return self._well_state(self._baseline_produced_temperature[i], flow_fraction, self._baseline_pumping_power_mw[i],
                                self._baseline_pumping_power_prod_mw[i], self._baseline_pumping_power_inj_mw[i])

    def evaluate_timestep(self, dispatch_command: DispatchCommand, timestep_index: int) -> DispatchTimestepResult:
        """Evaluate one analytical-reservoir dispatch timestep."""
        baseline_index = self._baseline_index_for_depletion()
        baseline_temperature_c = self._baseline_produced_temperature[baseline_index]

        if dispatch_command.is_shut_in or dispatch_command.target_flow_fraction <= 0 or dispatch_command.runtime_fraction <= 0:
            self._cumulative_extracted_kwh = self._recovery_model.update(
                self._cumulative_extracted_kwh,
                dt_hours=1.0,
                is_shut_in=True,
            )
            return DispatchTimestepResult(
                produced_temperature=self._baseline_produced_temperature[self._baseline_index_for_depletion()],
                ambient_temperature=dispatch_ambient_temperature(self._model, timestep_index),
                unmet_demand=dispatch_command.target_demand_mw,
                runtime_fraction=0.0,
            )

        thermal_state = self.thermal_state_for_flow_fraction(
            dispatch_command.target_flow_fraction,
            dispatch_command.target_demand_mw,
            timestep_index,
            dispatch_command.runtime_fraction,
        )
        potential_output_mw = thermal_state["dispatch_output_mw"] * dispatch_command.runtime_fraction
        served_demand_mw = min(dispatch_command.target_demand_mw, max(potential_output_mw, 0.0))
        unmet_demand_mw = max(dispatch_command.target_demand_mw - served_demand_mw, 0.0)
        extracted_energy_kwh = thermal_state["extracted_heat_mw"] * dispatch_command.runtime_fraction * 1000.0
        self.advance_wells(extracted_energy_kwh, dispatch_command.runtime_fraction)

        return DispatchTimestepResult(
            produced_temperature=thermal_state["produced_temperature_c"],
            ambient_temperature=thermal_state.get("ambient_temperature_c", 0.0),
            plant_outlet_thermal_power=thermal_state["useful_heat_mw"] * dispatch_command.runtime_fraction,
            plant_outlet_electric_power=thermal_state.get("net_electricity_mw", 0.0) * dispatch_command.runtime_fraction,
            gross_electric_power=thermal_state.get("gross_electricity_mw", 0.0) * dispatch_command.runtime_fraction,
            cooling_power=thermal_state.get("cooling_produced_mw", 0.0) * dispatch_command.runtime_fraction,
            heat_pump_electricity=thermal_state.get("heat_pump_electricity_mw", 0.0) * dispatch_command.runtime_fraction,
            extracted_heat_power=thermal_state["extracted_heat_mw"] * dispatch_command.runtime_fraction,
            pumping_power=thermal_state["pumping_power_mw"] * dispatch_command.runtime_fraction,
            served_demand=served_demand_mw,
            unmet_demand=unmet_demand_mw,
            actual_flow=thermal_state["actual_flow_kg_per_sec"],
            runtime_fraction=dispatch_command.runtime_fraction,
            plant_entering_temperature=thermal_state.get("plant_entering_temperature_c", 0.0),
            reinjection_temperature=thermal_state.get("reinjection_temperature_c", 0.0),
            availability=thermal_state.get("availability_mj_per_kg", 0.0),
            first_law_efficiency=thermal_state.get("first_law_efficiency", 0.0),
            cascade_results=thermal_state.get("cascade_results"),
        )

    def advance_wells(self, extracted_energy_kwh, runtime):
        self._cumulative_extracted_kwh += extracted_energy_kwh
        shut_in_hours = max(1.0 - runtime, 0.0)
        self._cumulative_extracted_kwh = self._recovery_model.update(
            self._cumulative_extracted_kwh,
            dt_hours=shut_in_hours,
            is_shut_in=shut_in_hours > 0.0,
        )

    def design_metrics(self) -> dict[str, float]:
        """Return design-point metrics for dispatch summary reporting."""
        design_state = self.thermal_state_for_flow_fraction(self._maximum_dispatch_flow_fraction)
        metrics = {
            "design_heat_extracted_mw": design_state["extracted_heat_mw"],
            "design_heat_produced_mw": design_state["useful_heat_mw"],
            "design_cooling_produced_mw": design_state.get("cooling_produced_mw", 0.0),
            "design_heat_pump_electricity_consumed_mw": design_state.get("heat_pump_electricity_mw", 0.0),
            "design_pumping_power_mw": design_state["pumping_power_mw"],
            "design_pumping_power_prod_mw": design_state["production_pumping_power_mw"],
            "design_pumping_power_inj_mw": design_state["injection_pumping_power_mw"],
            "design_flow_kg_per_sec": self._nominal_flow_kg_per_sec,
        }
        if self._surfaceplant_mode in ("electric", "chp"):
            metrics["design_gross_electricity_produced_mw"] = design_state.get("gross_electricity_mw", 0.0)
            metrics["design_net_electricity_produced_mw"] = max(design_state.get("net_electricity_mw", 0.0), 0.0)
        return metrics

    def finalize(self) -> None:
        """Finalize no additional analytical adapter state."""
        return None


class SBTDispatchPlantAdapter(AnalyticalReservoirDispatchPlantAdapter):
    """Dispatch adapter for supported SBT reservoir configurations."""

    def __init__(self) -> None:
        """Initialize the SBT adapter name."""
        super().__init__("SBTReservoir")

    def initialize(self, model: "Model", design_state: dict[str, Any]) -> None:
        """Validate SBT configuration before analytical dispatch initialization."""
        configuration = model.wellbores.Configuration.value
        if not isinstance(configuration, Configuration):
            configuration = Configuration.from_input_string(configuration)

        if configuration == Configuration.COAXIAL:
            raise NotImplementedError(
                "Dispatchable mode for SBTReservoir currently supports only U-loop style configurations; "
                "coaxial SBT is not implemented."
            )

        if configuration not in [Configuration.ULOOP, Configuration.EAVORLOOP]:
            raise ValueError(
                f"Unsupported SBT configuration for dispatchable mode: {_enum_value_or_str(configuration)}"
            )

        super().initialize(model, design_state)


class DispatchAdapterFactory:
    """Factory for dispatch plant adapters by reservoir type."""

    _registry = {
        "CylindricalReservoir": lambda: CylindricalDispatchPlantAdapter(),
        "MPFReservoir": lambda: AnalyticalReservoirDispatchPlantAdapter("MPFReservoir"),
        "LHSReservoir": lambda: AnalyticalReservoirDispatchPlantAdapter("LHSReservoir"),
        "SFReservoir": lambda: AnalyticalReservoirDispatchPlantAdapter("SFReservoir"),
        "TDPReservoir": lambda: AnalyticalReservoirDispatchPlantAdapter("TDPReservoir"),
        "UPPReservoir": lambda: AnalyticalReservoirDispatchPlantAdapter("UPPReservoir"),
        "SBTReservoir": lambda: SBTDispatchPlantAdapter(),
    }

    @classmethod
    def create(cls, model: "Model") -> DispatchPlantAdapter:
        """Return a dispatch adapter for the model reservoir."""
        adapter_factory = cls._registry.get(model.reserv.__class__.__name__)
        if adapter_factory is not None:
            return adapter_factory()

        raise ValueError(
            f"Dispatchable mode is not supported for reservoir type `{model.reserv.__class__.__name__}`."
        )


class OperatingModeStrategy(ABC):
    """Interface for model operating mode strategies."""

    @abstractmethod
    def run(self, model: "Model", *, calculate_reservoir=None) -> None:
        """Run the model using the selected operating mode strategy."""
        raise NotImplementedError


class BaseloadOperatingModeStrategy(OperatingModeStrategy):
    """Baseload operating mode strategy."""

    def run(self, model: "Model", *, calculate_reservoir=None) -> None:
        """Run the standard baseload calculation sequence."""
        (calculate_reservoir or model.reserv.Calculate)(model)
        model.wellbores.Calculate(model)
        model.surfaceplant.Calculate(model)

        if model.surfaceplant.plant_type.value == PlantType.DISTRICT_HEATING:
            (calculate_reservoir or model.reserv.Calculate)(model)
            model.wellbores.Calculate(model)
            model.surfaceplant.Calculate(model)

        model.economics.Calculate(model)


class DispatchableOperatingModeStrategy(OperatingModeStrategy):
    """Dispatchable operating mode strategy."""

    def __init__(self, dispatch_strategy: DispatchStrategy | None = None) -> None:
        """Initialize the dispatchable strategy with a dispatch control policy."""
        self._dispatch_strategy = dispatch_strategy or DemandFollowingDispatchStrategy()

    def run(self, model: "Model", *, calculate_reservoir=None) -> None:
        """Run dispatchable simulation and economics calculations."""
        flow_strategy = model.surfaceplant.dispatch_flow_strategy.value
        if not isinstance(flow_strategy, DispatchFlowStrategy):
            flow_strategy = DispatchFlowStrategy.from_input_string(flow_strategy)

        if flow_strategy != DispatchFlowStrategy.DEMAND_FOLLOWING:
            raise ValueError(
                f"Unsupported dispatch flow strategy: {_enum_value_or_str(flow_strategy)}"
            )

        demand_profile = DemandProfileFactory.from_model(model)
        dispatch_mode = _dispatch_surfaceplant_mode(model)
        plant_lifetime_years = model.surfaceplant.plant_lifetime.value
        analysis_start_year = model.surfaceplant.dispatch_analysis_start_year.value
        analysis_end_year = model.surfaceplant.dispatch_analysis_end_year.value
        if model.surfaceplant.plant_type.value == PlantType.HEATING_AND_COOLING:
            if model.economics.econmodel.value not in (EconomicModel.FCR, EconomicModel.STANDARDIZED_LEVELIZED_COST,
                                                       EconomicModel.BICYCLE, EconomicModel.SAM_SINGLE_OWNER_PPA):
                raise ValueError("Combined heating and cooling dispatch supports FCR, Standardized Levelized Cost, BICYCLE, and SAM Single Owner PPA.")
        dispatch_demand_mw = demand_profile.for_lifetime(plant_lifetime_years)
        model.dispatch_results = DispatchResults.initialize(
            len(dispatch_demand_mw),
            analysis_start_year=analysis_start_year,
            analysis_end_year=analysis_end_year,
            simulation_start_hour=1,
            demand_type=demand_profile.demand_type,
        )
        model.dispatch_adapter = DispatchAdapterFactory.create(model)
        model.dispatch_adapter.initialize(model, design_state={})
        if model.surfaceplant.plant_type.value == PlantType.CASCADE:
            model.surfaceplant.install(model, len(dispatch_demand_mw))
        design_metrics = getattr(model.dispatch_adapter, "design_metrics", lambda: {})()

        if not hasattr(model.dispatch_adapter, "thermal_state_for_flow_fraction"):
            model.dispatch_adapter.evaluate_timestep(
                DispatchCommand(target_flow_fraction=0.0, runtime_fraction=0.0, is_shut_in=True),
                0,
            )

        plant = model.surfaceplant
        campus = None
        if plant.plant_type.value == PlantType.HEATING_AND_COOLING and (
                self._tess_enabled(model) or plant.follow_both_demands.value or plant._advanced_absorption_enabled()):
            def demand(source, parameter):
                if source == plant.dispatch_demand_source.value:
                    return dispatch_demand_mw
                if parameter.Provided:
                    return DemandProfileFactory.from_model(model, source).for_lifetime(plant_lifetime_years)
                return None

            campus = CombinedThermalDispatch(
                model, demand(DispatchDemandSource.ANNUAL_HEAT_DEMAND, plant.HeatingDemand),
                demand(DispatchDemandSource.ANNUAL_COOLING_DEMAND, plant.CoolingDemand),
                demand_profile.demand_type == "thermal", design_metrics["design_heat_extracted_mw"])
            design_metrics["design_cooling_produced_mw"] = campus.capacity
            design_metrics["installed_chiller_capacity_mw"] = campus.installed_capacity
            if campus.flexible:
                design_metrics["design_heat_produced_mw"] = design_metrics["design_heat_extracted_mw"] * campus.efficiency
        if getattr(plant, "hot_tank", None):
            self._run_hot_brine_cascade(model, dispatch_demand_mw)
        elif self._tess_enabled(model):
            self._run_tess_dispatch(model, dispatch_demand_mw, demand_profile.time_step_hours, campus)
        else:
            self._run_demand_following_dispatch(model, dispatch_demand_mw, campus)

        model.dispatch_adapter.finalize()
        model.dispatch_results.summary_metrics.update(design_metrics)
        self._finalize_dispatch_results(
            model,
            dispatch_demand_mw,
            demand_profile.time_step_hours,
            demand_type=demand_profile.demand_type,
            analysis_start_year=analysis_start_year,
            analysis_end_year=analysis_end_year,
            campus=campus,
        )
        if plant.plant_type.value == PlantType.CASCADE:
            plant.finish(model)
        model.economics.Calculate(model)

    @staticmethod
    def _tess_enabled(model: "Model") -> bool:
        return bool(getattr(model.surfaceplant.tess_enabled, "value", False))

    @staticmethod
    def _data_center_dispatch(plant, trial_state, hour, demand):
        """Follow grid demand using trial net exports after the facility takes its power."""
        low = plant.minimum_dispatch_flow_fraction.value
        high = plant.maximum_dispatch_flow_fraction.value

        def export(flow):
            return trial_state(flow, timestep_index=hour)["dispatch_output_mw"]

        at_low = export(low)
        if at_low >= demand:
            runtime = max(plant.minimum_dispatch_runtime_fraction.value, demand / at_low)
            if plant.circuit.storage_loops and runtime < 1.:
                def energy_error(duration):
                    if duration == 0.:
                        return -demand
                    state = trial_state(low, timestep_index=hour, runtime=duration)
                    return duration * state["dispatch_output_mw"] - demand
                runtime = max(plant.minimum_dispatch_runtime_fraction.value, brentq(energy_error, 0., 1.))
            return DispatchCommand(low, runtime, False, demand)

        at_high = export(high)
        if at_high < demand and high > low:
            # Cubic well pumping can put peak net export below maximum flow.
            peak = minimize_scalar(lambda f: -export(f), bounds=(low, high), method="bounded")
            high, at_high = max(((low, at_low), (peak.x, -peak.fun), (high, at_high)), key=lambda item: item[1])
        if at_high <= 0.:
            return DispatchCommand(0., 0., True, demand)
        if at_high > demand:
            high = brentq(lambda f: export(f) - demand, low, high)
        return DispatchCommand(high, 1., False, demand)

    def _run_hot_brine_cascade(self, model, demand_profile):
        plant = model.surfaceplant
        tank = plant.hot_tank
        adapter = model.dispatch_adapter
        orc = plant.circuit.components[plant.orc]
        separate_schedule = orc.minimum_inlet_temperature.Provided or orc.meter_startups
        for hour, demand in enumerate(demand_profile):
            wells = adapter.well_state_for_flow_fraction(plant.maximum_dispatch_flow_fraction.value)
            well_flow = wells["actual_flow_kg_per_sec"]
            max_flow = well_flow * model.wellbores.nprod.value
            well_c = wells["produced_temperature_c"]
            ambient = dispatch_ambient_temperature(model, hour)

            def point(loop_flow, schedule=False):
                return plant.hot_tank_point(model, well_c, max_flow, wells["pumping_power_mw"], loop_flow,
                                            ambient, hour, well_schedule=schedule)

            flow = tank.loop_flow.value if demand > 0. else 0.
            state = point(flow, separate_schedule)
            if demand > 0. and state["net_electricity_mw"] > demand:
                flow = brentq(lambda rate: point(rate, separate_schedule)["net_electricity_mw"] - demand, 0., flow)
                state = point(flow, separate_schedule)
            if separate_schedule:
                if plant.well_schedule_circuit:
                    plant.well_schedule_circuit.commit_storage(state["cascade_results"])
                state = point(flow)
            results = state["cascade_results"]
            production = results[tank.name].outputs["Production Flow"]
            runtime = production / max_flow if max_flow else 0.
            extracted = state["heat_extracted_mw"]
            adapter.advance_wells(extracted * 1000., runtime)
            net = state["net_electricity_mw"]
            served = min(demand, max(0., net))
            result = DispatchTimestepResult(
                produced_temperature=well_c, ambient_temperature=ambient, actual_flow=well_flow if runtime else 0.,
                runtime_fraction=runtime, pumping_power=state["pumping_mw"], extracted_heat_power=extracted,
                plant_outlet_thermal_power=state["heat_produced_mw"], plant_outlet_electric_power=net,
                gross_electric_power=state["gross_electricity_mw"], cooling_power=state["cooling_produced_mw"],
                served_demand=served, unmet_demand=demand - served, plant_entering_temperature=state["plant_entering_temperature_c"],
                reinjection_temperature=state["reinjection_temperature_c"], availability=state["availability_mj_per_kg"],
                first_law_efficiency=state["first_law_efficiency"], cascade_results=results)
            self._record_geothermal_timestep(model, hour, demand, result)

    def _run_demand_following_dispatch(self, model: "Model", dispatch_demand_mw: np.ndarray,
                                       campus: CombinedThermalDispatch | None = None) -> None:
        plant = model.surfaceplant
        trial_state = model.dispatch_adapter.thermal_state_for_flow_fraction
        schedule_circuit = None
        if plant.plant_type.value == PlantType.CASCADE:
            trial_state = partial(trial_state, well_schedule=True)
            schedule_circuit = plant.well_schedule_circuit
        for timestep_index, timestep_demand_mw in enumerate(dispatch_demand_mw):
            nominal_state = trial_state(
                1.0,
                timestep_index=timestep_index,
            )
            timestep_state = {
                "nominal_output_mw": nominal_state["dispatch_output_mw"],
                "maximum_dispatch_flow_fraction": model.surfaceplant.maximum_dispatch_flow_fraction.value,
                "minimum_dispatch_flow_fraction": model.surfaceplant.minimum_dispatch_flow_fraction.value,
                "minimum_dispatch_runtime_fraction": model.surfaceplant.minimum_dispatch_runtime_fraction.value,
            }
            requested = timestep_demand_mw
            if campus is not None:
                load = campus.load(timestep_index, nominal_state["produced_temperature_c"])
                requested = load.requested_input
                timestep_state["nominal_output_mw"] = nominal_state["extracted_heat_mw"]
            if (requested > 0 and model.surfaceplant.plant_type.value == PlantType.CASCADE
                    and model.surfaceplant.circuit.data_loops):
                dispatch_command = self._data_center_dispatch(plant, trial_state, timestep_index, requested)
            else:
                dispatch_command = self._dispatch_strategy.dispatch(timestep_state, requested)
            if (campus is not None and not dispatch_command.is_shut_in and campus.capacity > 0 and
                    (campus.flexible or not campus.heat_first)):
                # Even with surplus well capacity, the chiller needs enough on-time
                # to deliver the requested hourly energy at its installed rating.
                dispatch_command.runtime_fraction = max(dispatch_command.runtime_fraction,
                                                        min(1., load.cooling / campus.capacity))
            if schedule_circuit is not None:
                reference = trial_state(dispatch_command.target_flow_fraction, timestep_index=timestep_index,
                                        runtime=dispatch_command.runtime_fraction)
                schedule_circuit.commit_storage(reference["cascade_results"])
            timestep_result = model.dispatch_adapter.evaluate_timestep(dispatch_command, timestep_index)

            if campus is not None:
                runtime = timestep_result.runtime_fraction
                heat = cooling = 0.
                if runtime > 0:
                    if runtime != 1. or (campus.advanced and timestep_result.produced_temperature != nominal_state["produced_temperature_c"]):
                        load = campus.load(timestep_index, timestep_result.produced_temperature, runtime)
                    heat, cooling = campus.deliver(timestep_index, timestep_result.extracted_heat_power, load, runtime)
                timestep_result.plant_outlet_thermal_power = heat
                timestep_result.cooling_power = cooling
                timestep_result.served_demand = min(timestep_demand_mw, heat if campus.heat_first else cooling)
                timestep_result.unmet_demand = timestep_demand_mw - timestep_result.served_demand
            self._record_geothermal_timestep(model, timestep_index, timestep_demand_mw, timestep_result)

    @staticmethod
    def _record_geothermal_timestep(
        model: "Model",
        timestep_index: int,
        timestep_demand_mw: float,
        timestep_result: DispatchTimestepResult,
    ) -> None:
        model.dispatch_results.hourly_thermal_demand[timestep_index] = timestep_demand_mw
        if timestep_result.cascade_results is not None:
            plant = model.surfaceplant
            # A hot tank decouples continuous plant circulation from the well pump duty cycle.
            plant.record(timestep_index, timestep_result.cascade_results, 1. if plant.hot_tank else timestep_result.runtime_fraction)
        elif model.surfaceplant.plant_type.value == PlantType.CASCADE and model.surfaceplant.circuit.storage_loops:
            idle = model.surfaceplant.circuit.evaluate(0., None, hour=timestep_index, runtime=0.)
            model.surfaceplant.record(timestep_index, idle, 0.)
        model.dispatch_results.hourly_produced_temperature[timestep_index] = timestep_result.produced_temperature
        model.dispatch_results.hourly_ambient_temperature[timestep_index] = timestep_result.ambient_temperature
        model.dispatch_results.hourly_flow[timestep_index] = timestep_result.actual_flow
        model.dispatch_results.hourly_runtime_fraction[timestep_index] = timestep_result.runtime_fraction
        model.dispatch_results.hourly_demand_served[timestep_index] = timestep_result.served_demand * 1000.0
        model.dispatch_results.hourly_unmet_demand[timestep_index] = timestep_result.unmet_demand * 1000.0
        model.dispatch_results.hourly_pumping_power[timestep_index] = timestep_result.pumping_power
        model.dispatch_results.hourly_geothermal_thermal_output[timestep_index] = timestep_result.plant_outlet_thermal_power
        model.dispatch_results.hourly_geothermal_electric_output[
            timestep_index
        ] = timestep_result.plant_outlet_electric_power
        model.dispatch_results.hourly_gross_electric_output[timestep_index] = timestep_result.gross_electric_power
        model.dispatch_results.hourly_cooling_output[timestep_index] = timestep_result.cooling_power
        model.dispatch_results.hourly_heat_pump_electricity_use[timestep_index] = timestep_result.heat_pump_electricity
        model.dispatch_results.hourly_heat_extracted[timestep_index] = timestep_result.extracted_heat_power
        model.dispatch_results.hourly_tentering_powerplant[timestep_index] = timestep_result.plant_entering_temperature
        model.dispatch_results.hourly_reinjection_temperature[timestep_index] = timestep_result.reinjection_temperature
        model.dispatch_results.hourly_availability[timestep_index] = timestep_result.availability
        model.dispatch_results.hourly_first_law_efficiency[timestep_index] = timestep_result.first_law_efficiency

    @staticmethod
    def _optional_tess_power_limit(value: float) -> float | None:
        return None if float(value) < 0.0 else float(value)

    @staticmethod
    def _build_thermal_storage(
        model: "Model",
        maximum_discharge_power_mw: float | None = None,
    ) -> ThermalStorageModel:
        pressure_mode = model.surfaceplant.tess_pressure_mode.value
        if not isinstance(pressure_mode, TESSPressureMode):
            pressure_mode = TESSPressureMode.from_input_string(pressure_mode)

        pressure_mpa = None if pressure_mode == TESSPressureMode.AUTO else model.surfaceplant.tess_pressure.value
        return ThermalStorageModel(
            volume_m3=model.surfaceplant.tess_volume.value,
            minimum_temperature_c=model.surfaceplant.tess_minimum_useful_temperature.value,
            maximum_temperature_c=model.surfaceplant.tess_maximum_temperature.value,
            initial_temperature_c=model.surfaceplant.tess_initial_temperature.value,
            pressure_mpa=pressure_mpa,
            pressure_safety_factor=model.surfaceplant.tess_pressure_safety_factor.value,
            charge_efficiency=model.surfaceplant.tess_charge_efficiency.value,
            discharge_efficiency=model.surfaceplant.tess_discharge_efficiency.value,
            daily_heat_loss_fraction=model.surfaceplant.tess_daily_heat_loss_fraction.value,
            maximum_charge_power_mw=DispatchableOperatingModeStrategy._optional_tess_power_limit(
                model.surfaceplant.tess_maximum_charge_power.value
            ),
            maximum_discharge_power_mw=DispatchableOperatingModeStrategy._optional_tess_power_limit(
                model.surfaceplant.tess_maximum_discharge_power.value
                if maximum_discharge_power_mw is None
                else maximum_discharge_power_mw
            ),
        )

    @staticmethod
    def _temperature_band_thresholds(model: "Model") -> tuple[float, float]:
        target_temperature = model.surfaceplant.tess_target_temperature.value
        half_deadband = model.surfaceplant.tess_deadband_range.value / 2.0
        lower_threshold = max(
            model.surfaceplant.tess_minimum_useful_temperature.value,
            target_temperature - half_deadband,
        )
        upper_threshold = min(
            model.surfaceplant.tess_maximum_temperature.value,
            target_temperature + half_deadband,
        )
        return lower_threshold, upper_threshold

    @staticmethod
    def _temperature_band_charge_active(
        storage: ThermalStorageModel,
        currently_active: bool,
        lower_threshold_c: float,
        upper_threshold_c: float,
    ) -> bool:
        if storage.state.remaining_charge_capacity_mwh <= 1.0e-12:
            return False
        if storage.temperature_c <= lower_threshold_c:
            return True
        if storage.temperature_c >= upper_threshold_c:
            return False
        return currently_active

    @staticmethod
    def _tess_charge_flow_fraction(model: "Model") -> float:
        return min(
            max(model.surfaceplant.tess_charge_flow_fraction.value, 0.0),
            model.surfaceplant.maximum_dispatch_flow_fraction.value,
        )

    @staticmethod
    def _moving_average_profile(values: np.ndarray, window: int) -> np.ndarray:
        """Return a trailing moving-average profile with partial initial windows."""
        bounded_window = max(int(window), 1)
        cumulative_values = np.cumsum(np.insert(values.astype(float), 0, 0.0))
        averaged_values = np.zeros_like(values, dtype=float)
        for timestep_index in range(values.size):
            start_index = max(0, timestep_index + 1 - bounded_window)
            sample_count = timestep_index + 1 - start_index
            averaged_values[timestep_index] = (
                cumulative_values[timestep_index + 1] - cumulative_values[start_index]
            ) / sample_count
        return averaged_values

    @staticmethod
    def _target_storage_energy_mwh(model: "Model", storage: ThermalStorageModel) -> float:
        """Return the storage energy target implied by the configured target temperature."""
        temperature_span = storage.maximum_temperature_c - storage.minimum_temperature_c
        if temperature_span <= 0.0:
            return 0.0

        target_soc = (
            model.surfaceplant.tess_target_temperature.value - storage.minimum_temperature_c
        ) / temperature_span
        return max(0.0, min(target_soc, 1.0)) * storage.usable_capacity_mwh

    def _moving_average_charge_target_mw(
        self,
        model: "Model",
        storage: ThermalStorageModel,
        moving_average_demand_mw: float,
        time_step_hours: float,
    ) -> float:
        """Return the moving-average geothermal charge target with SOC correction."""
        window_hours = max(model.surfaceplant.tess_moving_average_window.value * time_step_hours, time_step_hours)
        energy_error_mwh = self._target_storage_energy_mwh(model, storage) - storage.stored_energy_mwh
        soc_correction_mw = model.surfaceplant.tess_soc_control_gain.value * energy_error_mwh / window_hours
        return max(float(moving_average_demand_mw) + soc_correction_mw, 0.0)

    @staticmethod
    def _tess_storage_basis_mw(model: "Model", thermal_state: dict[str, float]) -> float:
        target_mode = _dispatch_target_mode(model)
        if target_mode == "electric" or model.surfaceplant.plant_type.value == PlantType.HEATING_AND_COOLING:
            return max(thermal_state.get("extracted_heat_mw", 0.0), 0.0)
        return max(thermal_state.get("useful_heat_mw", 0.0), 0.0)

    @staticmethod
    def _tess_demand_to_storage_ratio(model: "Model", timestep_index: int | None = None,
                                      nominal_state: dict | None = None) -> float:
        if nominal_state is None:
            nominal_state = model.dispatch_adapter.thermal_state_for_flow_fraction(1.0, timestep_index=timestep_index)
        storage_basis_mw = DispatchableOperatingModeStrategy._tess_storage_basis_mw(model, nominal_state)
        if storage_basis_mw <= 0.0:
            return 0.0
        # Electricity is generated on discharge. Well pumping is metered when the
        # wells actually run, which can be a different hour.
        output = "gross_electricity_mw" if _dispatch_target_mode(model) == "electric" else "dispatch_output_mw"
        return max(nominal_state.get(output, 0.0), 0.0) / storage_basis_mw

    def _demand_following_charge_command(
        self,
        model: "Model",
        target_charge_mw: float,
        timestep_index: int | None = None,
    ) -> DispatchCommand:
        """Build a geothermal charge command using the normal demand-following strategy."""
        if target_charge_mw <= 0.0:
            return DispatchCommand(
                target_flow_fraction=0.0,
                runtime_fraction=0.0,
                is_shut_in=True,
                target_demand_mw=0.0,
            )

        nominal_state = model.dispatch_adapter.thermal_state_for_flow_fraction(
            1.0,
            timestep_index=timestep_index,
        )
        timestep_state = {
            "nominal_output_mw": self._tess_storage_basis_mw(model, nominal_state),
            "maximum_dispatch_flow_fraction": model.surfaceplant.maximum_dispatch_flow_fraction.value,
            "minimum_dispatch_flow_fraction": model.surfaceplant.minimum_dispatch_flow_fraction.value,
            "minimum_dispatch_runtime_fraction": model.surfaceplant.minimum_dispatch_runtime_fraction.value,
        }
        dispatch_command = self._dispatch_strategy.dispatch(timestep_state, target_charge_mw)
        dispatch_command.target_demand_mw = target_charge_mw
        return dispatch_command

    def _run_tess_dispatch(self, model: "Model", dispatch_demand_mw: np.ndarray, time_step_hours: float,
                           campus: CombinedThermalDispatch | None = None) -> None:
        control_strategy = model.surfaceplant.tess_charge_control_strategy.value
        if not isinstance(control_strategy, TESSChargeControlStrategy):
            control_strategy = TESSChargeControlStrategy.from_input_string(control_strategy)
        if control_strategy not in [TESSChargeControlStrategy.TEMPERATURE_BAND, TESSChargeControlStrategy.MOVING_AVERAGE]:
            raise NotImplementedError("TESS dispatch currently supports Temperature Band and Moving Average charge control.")

        if campus is not None:
            # Size the discharge connection and estimate the charge schedule at the tank set point.
            storage_equivalent_demand_mw = np.fromiter(
                (campus.load(i, model.surfaceplant.tess_target_temperature.value).requested_input
                 for i in range(len(dispatch_demand_mw))), dtype=float, count=len(dispatch_demand_mw))
        else:
            ratios = np.array([self._tess_demand_to_storage_ratio(model, i) for i in range(len(dispatch_demand_mw))])
            if np.any(ratios <= 0.0):
                raise ValueError("TESS dispatch requires a positive conversion from stored heat to dispatch demand.")
            storage_equivalent_demand_mw = dispatch_demand_mw / ratios
        maximum_discharge_power_mw = model.surfaceplant.tess_maximum_discharge_power.value
        if getattr(model.surfaceplant, "_tess_maximum_discharge_power_auto_sized", False):
            maximum_discharge_power_mw = float(np.max(storage_equivalent_demand_mw))
            if campus is not None:
                maximum_discharge_power_mw *= model.surfaceplant.tess_subhourly_demand_peak_multiplier.value
        storage = self._build_thermal_storage(model, maximum_discharge_power_mw=maximum_discharge_power_mw)
        initial_temperature_c = storage.temperature_c
        lower_threshold, upper_threshold = self._temperature_band_thresholds(model)
        charge_active = storage.temperature_c <= lower_threshold
        charge_flow_fraction = self._tess_charge_flow_fraction(model)
        moving_average_demand_mw = self._moving_average_profile(
            storage_equivalent_demand_mw,
            model.surfaceplant.tess_moving_average_window.value,
        )

        electric_load = _dispatch_target_mode(model) == "electric"
        electric_chp = electric_load and _surfaceplant_has_heat_component(model.surfaceplant.enduse_option.value)
        for timestep_index, timestep_demand_mw in enumerate(dispatch_demand_mw):
            if campus is not None:
                load = campus.load(timestep_index, storage.temperature_c)
                discharge_result = storage.discharge(load.requested_input, dt_hours=time_step_hours)
                heat, cooling = campus.deliver(timestep_index, discharge_result.discharged_to_load_mw, load)
                served_demand_mw = min(timestep_demand_mw, heat if campus.heat_first else cooling)
            else:
                nominal_state = model.dispatch_adapter.thermal_state_for_flow_fraction(1.0, timestep_index=timestep_index)
                demand_to_storage_ratio = self._tess_demand_to_storage_ratio(model, timestep_index, nominal_state)
                if demand_to_storage_ratio <= 0.0:
                    raise ValueError("TESS dispatch requires a positive conversion from stored heat to dispatch demand.")
                storage_demand_mw = timestep_demand_mw / demand_to_storage_ratio
                discharge_result = storage.discharge(storage_demand_mw, dt_hours=time_step_hours)
                served_demand_mw = min(timestep_demand_mw, discharge_result.discharged_to_load_mw * demand_to_storage_ratio)
                if electric_chp:
                    # This configuration feeds stored heat into the CHP cycle.
                    # Both products come from discharge, including during well shut-in.
                    heat = discharge_result.discharged_to_load_mw * nominal_state["useful_heat_mw"] / nominal_state["extracted_heat_mw"]
            unmet_demand_mw = max(timestep_demand_mw - served_demand_mw, 0.0)

            if control_strategy == TESSChargeControlStrategy.TEMPERATURE_BAND:
                charge_active = self._temperature_band_charge_active(
                    storage,
                    charge_active,
                    lower_threshold,
                    upper_threshold,
                )
                if charge_active and charge_flow_fraction > 0.0:
                    dispatch_command = DispatchCommand(
                        target_flow_fraction=charge_flow_fraction,
                        runtime_fraction=1.0,
                        is_shut_in=False,
                        target_demand_mw=0.0,
                    )
                else:
                    dispatch_command = DispatchCommand(
                        target_flow_fraction=0.0,
                        runtime_fraction=0.0,
                        is_shut_in=True,
                        target_demand_mw=0.0,
                    )
            else:
                target_charge_mw = self._moving_average_charge_target_mw(
                    model,
                    storage,
                    moving_average_demand_mw[timestep_index],
                    time_step_hours,
                )
                dispatch_command = self._demand_following_charge_command(model, target_charge_mw, timestep_index)

            timestep_result = model.dispatch_adapter.evaluate_timestep(dispatch_command, timestep_index)
            if electric_load:
                timestep_result.gross_electric_power = discharge_result.discharged_to_load_mw * demand_to_storage_ratio
                timestep_result.plant_outlet_electric_power = timestep_result.gross_electric_power - timestep_result.pumping_power
                served_demand_mw = min(timestep_demand_mw, max(0., timestep_result.plant_outlet_electric_power))
                unmet_demand_mw = timestep_demand_mw - served_demand_mw
            geothermal_charge_command_mw = (
                timestep_result.extracted_heat_power
                if campus is not None or electric_load
                else timestep_result.plant_outlet_thermal_power
            )
            charge_result = storage.charge(
                geothermal_charge_command_mw,
                dt_hours=time_step_hours,
                source_temperature_c=timestep_result.produced_temperature,
            )
            loss_result = storage.apply_losses(dt_hours=time_step_hours)
            charge_active = self._temperature_band_charge_active(
                storage,
                charge_active,
                lower_threshold,
                upper_threshold,
            )

            model.dispatch_results.hourly_thermal_demand[timestep_index] = timestep_demand_mw
            model.dispatch_results.hourly_produced_temperature[timestep_index] = timestep_result.produced_temperature
            model.dispatch_results.hourly_ambient_temperature[timestep_index] = timestep_result.ambient_temperature
            model.dispatch_results.hourly_flow[timestep_index] = timestep_result.actual_flow
            model.dispatch_results.hourly_runtime_fraction[timestep_index] = timestep_result.runtime_fraction
            model.dispatch_results.hourly_demand_served[
                timestep_index
            ] = served_demand_mw * 1000.0 * time_step_hours
            model.dispatch_results.hourly_unmet_demand[
                timestep_index
            ] = unmet_demand_mw * 1000.0 * time_step_hours
            model.dispatch_results.hourly_pumping_power[timestep_index] = timestep_result.pumping_power
            model.dispatch_results.hourly_geothermal_thermal_output[
                timestep_index
            ] = heat if campus is not None or electric_chp else timestep_result.plant_outlet_thermal_power
            model.dispatch_results.hourly_geothermal_electric_output[
                timestep_index
            ] = timestep_result.plant_outlet_electric_power
            model.dispatch_results.hourly_gross_electric_output[timestep_index] = timestep_result.gross_electric_power
            model.dispatch_results.hourly_cooling_output[timestep_index] = cooling if campus is not None else timestep_result.cooling_power
            model.dispatch_results.hourly_heat_pump_electricity_use[timestep_index] = timestep_result.heat_pump_electricity
            model.dispatch_results.hourly_heat_extracted[timestep_index] = timestep_result.extracted_heat_power
            model.dispatch_results.hourly_tentering_powerplant[timestep_index] = timestep_result.plant_entering_temperature
            model.dispatch_results.hourly_reinjection_temperature[
                timestep_index
            ] = timestep_result.reinjection_temperature
            model.dispatch_results.hourly_availability[timestep_index] = timestep_result.availability
            model.dispatch_results.hourly_first_law_efficiency[timestep_index] = timestep_result.first_law_efficiency
            model.dispatch_results.hourly_tess_temperature[timestep_index] = storage.temperature_c
            model.dispatch_results.hourly_tess_soc[timestep_index] = storage.soc_fraction
            model.dispatch_results.hourly_tess_stored_energy[timestep_index] = storage.stored_energy_mwh
            model.dispatch_results.hourly_tess_discharge_to_load[
                timestep_index
            ] = discharge_result.discharged_to_load_mw
            model.dispatch_results.hourly_tess_charge_from_geothermal[
                timestep_index
            ] = charge_result.geothermal_charge_accepted_mw
            model.dispatch_results.hourly_tess_charge_curtailed[timestep_index] = charge_result.curtailed_charge_mw
            model.dispatch_results.hourly_tess_standby_loss[timestep_index] = loss_result.standby_loss_mw
            model.dispatch_results.hourly_tess_efficiency_loss[timestep_index] = (
                charge_result.charge_efficiency_loss_mw + discharge_result.discharge_efficiency_loss_mw
            )
            model.dispatch_results.hourly_geothermal_charge_command[timestep_index] = geothermal_charge_command_mw

        # Storage runs continuously; summarize only the years selected for reporting.
        results = model.dispatch_results
        report = slice((results.analysis_start_year - 1) * 8760, (results.analysis_end_year - 1) * 8760)
        years = results.analysis_end_year - results.analysis_start_year
        demand_in_report = dispatch_demand_mw[report]
        charge_command = results.hourly_geothermal_charge_command[report]
        temperature = results.hourly_tess_temperature[report]
        soc = results.hourly_tess_soc[report]
        annual_kwh_per_mw_hour = 1000.0 * time_step_hours / years

        annual_discharge_kwh = float(np.sum(results.hourly_tess_discharge_to_load[report]) * annual_kwh_per_mw_hour)
        annual_charge_kwh = float(np.sum(results.hourly_tess_charge_from_geothermal[report]) * annual_kwh_per_mw_hour)
        annual_standby_loss_kwh = float(np.sum(results.hourly_tess_standby_loss[report]) * annual_kwh_per_mw_hour)
        annual_efficiency_loss_kwh = float(np.sum(results.hourly_tess_efficiency_loss[report]) * annual_kwh_per_mw_hour)
        annual_curtailed_heat_kwh = float(np.sum(results.hourly_tess_charge_curtailed[report]) * annual_kwh_per_mw_hour)
        peak_customer_demand_mw = float(np.max(demand_in_report))
        peak_geothermal_charge_mw = float(np.max(charge_command))
        customer_std = float(np.std(demand_in_report))
        geothermal_std = float(np.std(charge_command))

        model.dispatch_results.summary_metrics.update(
            {
                "tess_enabled": 1.0,
                "tess_charge_control_strategy": float(control_strategy.int_value),
                "tess_moving_average_window_hours": (
                    float(model.surfaceplant.tess_moving_average_window.value)
                    if control_strategy == TESSChargeControlStrategy.MOVING_AVERAGE
                    else 0.0
                ),
                "tess_volume_m3": float(model.surfaceplant.tess_volume.value),
                "tess_usable_capacity_mwh": float(storage.usable_capacity_mwh),
                "tess_initial_temperature_c": float(initial_temperature_c if report.start == 0 else results.hourly_tess_temperature[report.start-1]),
                "tess_final_temperature_c": float(temperature[-1]),
                "tess_min_temperature_c": float(np.min(temperature)),
                "tess_max_temperature_c": float(np.max(temperature)),
                "tess_average_soc": float(np.average(soc)),
                "tess_min_soc": float(np.min(soc)),
                "tess_max_soc": float(np.max(soc)),
                "tess_annual_charge_kwh": annual_charge_kwh,
                "tess_annual_discharge_kwh": annual_discharge_kwh,
                "tess_annual_standby_loss_kwh": annual_standby_loss_kwh,
                "tess_annual_efficiency_loss_kwh": annual_efficiency_loss_kwh,
                "tess_annual_curtailed_heat_kwh": annual_curtailed_heat_kwh,
                "tess_equivalent_full_cycles": annual_discharge_kwh / max(storage.usable_capacity_mwh * 1000.0, 1.0e-12),
                "peak_customer_demand_mw": peak_customer_demand_mw,
                "peak_geothermal_charge_mw": peak_geothermal_charge_mw,
                "customer_demand_standard_deviation_mw": customer_std,
                "geothermal_output_standard_deviation_mw": geothermal_std,
                "geothermal_output_smoothing_ratio": geothermal_std / customer_std if customer_std > 0.0 else 0.0,
                "geothermal_peak_reduction_fraction": (
                    1.0 - peak_geothermal_charge_mw / peak_customer_demand_mw
                    if peak_customer_demand_mw > 0.0
                    else 0.0
                ),
                "geothermal_output_variability_reduction_fraction": (
                    1.0 - geothermal_std / customer_std if customer_std > 0.0 else 0.0
                ),
                "annual_tess_served_heat_kwh": annual_discharge_kwh,
            }
        )

    @staticmethod
    def _finalize_dispatch_results(
        model: "Model",
        dispatch_demand_mw: np.ndarray,
        time_step_hours: float,
        demand_type: str,
        analysis_start_year: int,
        analysis_end_year: int,
        campus: CombinedThermalDispatch | None = None,
    ) -> None:
        timesteps_per_year = 8760
        plant_lifetime_years = model.surfaceplant.plant_lifetime.value
        efficiency = model.surfaceplant.enduse_efficiency_factor.value
        enduse_option = model.surfaceplant.enduse_option.value
        has_heat_component = _surfaceplant_has_heat_component(enduse_option)
        has_electric_component = _surfaceplant_has_electric_component(enduse_option)
        total_timesteps = plant_lifetime_years * timesteps_per_year
        analysis_start_index = (analysis_start_year - 1) * timesteps_per_year
        analysis_end_index = (analysis_end_year - 1) * timesteps_per_year

        full_hourly_produced_temperature = model.dispatch_results.hourly_produced_temperature
        full_hourly_ambient_temperature = model.dispatch_results.hourly_ambient_temperature
        full_hourly_flow = model.dispatch_results.hourly_flow
        full_hourly_runtime_fraction = model.dispatch_results.hourly_runtime_fraction
        # Preserve all project years before the hourly report is sliced to the analysis window.
        field_flow = full_hourly_flow * model.wellbores.nprod.value * full_hourly_runtime_fraction
        model.dispatch_results.annual_field_production_kg = (
            field_flow.reshape(plant_lifetime_years, timesteps_per_year).sum(axis=1) * time_step_hours * 3600.)
        full_served_demand_kwh = model.dispatch_results.hourly_demand_served
        full_unmet_demand_kwh = model.dispatch_results.hourly_unmet_demand
        full_pumping_power_mw = model.dispatch_results.hourly_pumping_power
        full_hourly_geothermal_thermal_output = model.dispatch_results.hourly_geothermal_thermal_output
        full_hourly_geothermal_electric_output = model.dispatch_results.hourly_geothermal_electric_output
        full_hourly_gross_electric_output = model.dispatch_results.hourly_gross_electric_output
        full_hourly_cooling_output = model.dispatch_results.hourly_cooling_output
        full_hourly_heat_pump_electricity_use = model.dispatch_results.hourly_heat_pump_electricity_use
        full_hourly_heat_extracted = model.dispatch_results.hourly_heat_extracted
        full_hourly_tentering_powerplant = model.dispatch_results.hourly_tentering_powerplant
        full_hourly_reinjection_temperature = model.dispatch_results.hourly_reinjection_temperature
        full_hourly_availability = model.dispatch_results.hourly_availability
        full_hourly_first_law_efficiency = model.dispatch_results.hourly_first_law_efficiency
        full_dispatch_demand_mw = model.dispatch_results.hourly_thermal_demand
        full_hourly_tess_temperature = model.dispatch_results.hourly_tess_temperature
        full_hourly_tess_soc = model.dispatch_results.hourly_tess_soc
        full_hourly_tess_stored_energy = model.dispatch_results.hourly_tess_stored_energy
        full_hourly_tess_discharge_to_load = model.dispatch_results.hourly_tess_discharge_to_load
        full_hourly_tess_charge_from_geothermal = model.dispatch_results.hourly_tess_charge_from_geothermal
        full_hourly_tess_charge_curtailed = model.dispatch_results.hourly_tess_charge_curtailed
        full_hourly_tess_standby_loss = model.dispatch_results.hourly_tess_standby_loss
        full_hourly_tess_efficiency_loss = model.dispatch_results.hourly_tess_efficiency_loss
        full_hourly_geothermal_charge_command = model.dispatch_results.hourly_geothermal_charge_command
        full_dispatch_demand_kwh = full_dispatch_demand_mw * 1000.0 * time_step_hours

        pumping_power_mw = full_pumping_power_mw
        plant_type = model.surfaceplant.plant_type.value
        combined = plant_type == PlantType.HEATING_AND_COOLING
        has_chiller = combined or plant_type == PlantType.ABSORPTION_CHILLER
        tess_enabled = DispatchableOperatingModeStrategy._tess_enabled(model)

        model.economics.timestepsperyear.value = timesteps_per_year
        model.surfaceplant.utilization_factor.value = float(np.average(full_hourly_runtime_fraction))

        model.wellbores.ProducedTemperature.value = full_hourly_produced_temperature
        model.wellbores.PumpingPower.value = pumping_power_mw.copy()
        model.wellbores.PumpingPowerInj.value = pumping_power_mw.copy()
        model.wellbores.PumpingPowerProd.value = np.zeros_like(pumping_power_mw)
        model.wellbores.redrill.value = 0

        served_heat_kwh = full_served_demand_kwh
        unmet_demand_kwh = full_unmet_demand_kwh
        model.surfaceplant.HeatProduced.value = (
            full_served_demand_kwh / (1000.0 * time_step_hours)
            if demand_type == "thermal" and has_heat_component
            else full_hourly_geothermal_thermal_output.copy()
            if has_heat_component
            else np.zeros(total_timesteps)
        )
        if has_heat_component or has_electric_component:
            model.surfaceplant.HeatExtracted.value = full_hourly_heat_extracted.copy()
        else:
            model.surfaceplant.HeatExtracted.value = (
                model.surfaceplant.HeatProduced.value / efficiency if efficiency > 0 else np.zeros_like(served_heat_kwh)
            )
        model.surfaceplant.ElectricityProduced.value = (
            full_hourly_gross_electric_output.copy()
            if has_electric_component
            else np.zeros(total_timesteps)
        )
        model.surfaceplant.NetElectricityProduced.value = (
            np.minimum(full_hourly_geothermal_electric_output, full_dispatch_demand_mw)
            if demand_type == "electric" and has_electric_component
            else full_hourly_geothermal_electric_output.copy()
            if has_electric_component
            else np.zeros(total_timesteps)
        )
        model.surfaceplant.TenteringPP.value = (
            full_hourly_tentering_powerplant.copy() if has_electric_component else np.zeros(total_timesteps)
        )
        model.surfaceplant.Availability.value = (
            full_hourly_availability.copy() if has_electric_component else np.zeros(total_timesteps)
        )
        model.surfaceplant.FirstLawEfficiency.value = (
            full_hourly_first_law_efficiency.copy() if has_electric_component else np.zeros(total_timesteps)
        )

        if plant_type == PlantType.HEAT_PUMP:
            model.surfaceplant.heat_pump_electricity_used.value = full_hourly_heat_pump_electricity_use.copy()
        if has_chiller:
            model.surfaceplant.cooling_produced.value = (
                full_served_demand_kwh / (1000.0 * time_step_hours)
                if demand_type == "cooling"
                else full_hourly_cooling_output.copy()
            )

        product_balance_mw = {}
        if combined:
            plant = model.surfaceplant
            if campus is None:
                plant.direct_heat_input.value, plant.chiller_heat_input.value = plant.split_extracted_heat(plant.HeatExtracted.value)
            for product, source, parameter, potential, delivered in (
                ("heat", DispatchDemandSource.ANNUAL_HEAT_DEMAND, plant.HeatingDemand,
                 full_hourly_geothermal_thermal_output, plant.HeatProduced),
                ("cooling", DispatchDemandSource.ANNUAL_COOLING_DEMAND, plant.CoolingDemand,
                 full_hourly_cooling_output, plant.cooling_produced),
            ):
                if source != plant.dispatch_demand_source.value and parameter.Provided:
                    demand = DemandProfileFactory.from_model(model, source).for_lifetime(plant_lifetime_years)
                    delivered.value = np.minimum(potential, demand)
                    product_balance_mw[f"annual_unmet_{product}_kwh"] = demand - delivered.value
                model.dispatch_results.hourly_product_sales_mw[product] = delivered.value[analysis_start_index:analysis_end_index].copy()
                product_balance_mw[f"annual_curtailed_{product}_kwh"] = np.maximum(potential - delivered.value, 0.)

        if campus is not None:
            window = slice(analysis_start_index, analysis_end_index)
            model.dispatch_results.hourly_allocation_mw = {
                "Well Heat Extracted (MW)": full_hourly_heat_extracted[window].copy(),
                "Heat Allocated to Direct Heating (MW)": plant.direct_heat_input.value[window].copy(),
                "Chiller Driving Heat (MW)": plant.chiller_heat_input.value[window].copy(),
            }
            secondary_demand = campus.cooling if campus.heat_first else campus.heat
            if secondary_demand is not None:
                column = "Cooling Demand (MW)" if campus.heat_first else "Thermal Demand (MW)"
                model.dispatch_results.hourly_allocation_mw[column] = secondary_demand[window].copy()
            if campus.advanced:
                model.dispatch_results.hourly_allocation_mw["Chiller Pump Power (MW)"] = campus.pump_mw[window].copy()
        if has_chiller:
            plant = model.surfaceplant
            plant.chiller_pumping_kwh.value = np.zeros(plant_lifetime_years)
            if plant._advanced_absorption_enabled():
                if campus is not None:
                    chiller_pump_mw = campus.pump_mw
                else:
                    produced_cooling = plant.cooling_produced.value if tess_enabled else full_hourly_cooling_output
                    chiller_pump_mw = plant.chilled_water_pump_power(produced_cooling)
                plant.chiller_pumping_kwh.value = chiller_pump_mw.reshape(-1, timesteps_per_year).sum(axis=1) * 1000.
                # Wellbore outputs retain well pumping alone. Purchases include both circuits.
                pumping_power_mw = full_pumping_power_mw = full_pumping_power_mw + chiller_pump_mw

        model.surfaceplant.PumpingkWh.value = np.zeros(plant_lifetime_years)
        model.surfaceplant.HeatkWhExtracted.value = np.zeros(plant_lifetime_years)
        model.surfaceplant.HeatkWhProduced.value = np.zeros(plant_lifetime_years)
        model.surfaceplant.TotalkWhProduced.value = np.zeros(plant_lifetime_years)
        model.surfaceplant.NetkWhProduced.value = np.zeros(plant_lifetime_years)
        model.surfaceplant.RemainingReservoirHeatContent.value = np.zeros(plant_lifetime_years)
        if plant_type == PlantType.HEAT_PUMP:
            model.surfaceplant.heat_pump_electricity_kwh_used.value = np.zeros(plant_lifetime_years)
        if has_chiller:
            model.surfaceplant.cooling_kWh_Produced.value = np.zeros(plant_lifetime_years)
        if plant_type == PlantType.DISTRICT_HEATING:
            model.surfaceplant.util_factor_array.value = np.zeros(plant_lifetime_years)
            model.surfaceplant.annual_ng_demand.value = np.zeros(plant_lifetime_years)
            model.surfaceplant.max_peaking_boiler_demand.value = 0.0
            model.surfaceplant.daily_heating_demand.value = np.zeros(365)
            model.surfaceplant.hourly_heating_demand.value = np.zeros(timesteps_per_year)
            model.surfaceplant.annual_heating_demand.value = 0.0
            model.surfaceplant.dh_geothermal_heating.value = np.zeros(plant_lifetime_years * 365)
            model.surfaceplant.dh_natural_gas_heating.value = np.zeros(plant_lifetime_years * 365)

        for year_index in range(plant_lifetime_years):
            start = year_index * timesteps_per_year
            end = start + timesteps_per_year
            if has_heat_component:
                model.surfaceplant.HeatkWhProduced.value[year_index] = float(
                    np.sum(model.surfaceplant.HeatProduced.value[start:end] * 1000.0)
                )
            model.surfaceplant.HeatkWhExtracted.value[year_index] = float(np.sum(model.surfaceplant.HeatExtracted.value[start:end] * 1000.0))
            model.surfaceplant.PumpingkWh.value[year_index] = float(np.sum(pumping_power_mw[start:end] * 1000.0))
            if has_electric_component:
                model.surfaceplant.TotalkWhProduced.value[year_index] = float(
                    np.sum(model.surfaceplant.ElectricityProduced.value[start:end] * 1000.0)
                )
                model.surfaceplant.NetkWhProduced.value[year_index] = float(
                    np.sum(model.surfaceplant.NetElectricityProduced.value[start:end] * 1000.0)
                )
            if plant_type == PlantType.HEAT_PUMP:
                model.surfaceplant.heat_pump_electricity_kwh_used.value[year_index] = float(
                    np.sum(model.surfaceplant.heat_pump_electricity_used.value[start:end] * 1000.0)
                )
            if has_chiller:
                model.surfaceplant.cooling_kWh_Produced.value[year_index] = float(
                    np.sum(model.surfaceplant.cooling_produced.value[start:end] * 1000.0)
                )

        model.surfaceplant.RemainingReservoirHeatContent.value = model.surfaceplant.remaining_reservoir_heat_content(
            model.reserv.InitialReservoirHeatContent.value,
            model.surfaceplant.HeatkWhExtracted.value,
        )

        if plant_type == PlantType.DISTRICT_HEATING:
            daily_demand_mwh = full_dispatch_demand_kwh.reshape(-1, 24).sum(axis=1) / 1000.0
            daily_geothermal_mwh = full_served_demand_kwh.reshape(-1, 24).sum(axis=1) / 1000.0
            daily_unmet_mwh = full_unmet_demand_kwh.reshape(-1, 24).sum(axis=1) / 1000.0

            days_per_year = 365
            for year_index in range(plant_lifetime_years):
                day_start = year_index * days_per_year
                day_end = day_start + days_per_year
                model.surfaceplant.util_factor_array.value[year_index] = float(
                    np.sum(daily_geothermal_mwh[day_start:day_end]) / max(np.sum(daily_demand_mwh[day_start:day_end]), 1.0e-12)
                )
                model.surfaceplant.annual_ng_demand.value[year_index] = float(daily_unmet_mwh[day_start:day_end].sum())

            model.surfaceplant.daily_heating_demand.value = daily_demand_mwh[:days_per_year].copy()
            model.surfaceplant.hourly_heating_demand.value = (full_dispatch_demand_kwh[:timesteps_per_year] / 1000.0).copy()
            model.surfaceplant.annual_heating_demand.value = float(np.sum(model.surfaceplant.daily_heating_demand.value) / 1000.0)
            model.surfaceplant.dh_geothermal_heating.value = daily_geothermal_mwh / 24.0
            model.surfaceplant.dh_natural_gas_heating.value = daily_unmet_mwh / 24.0
            if daily_unmet_mwh.size > 0:
                model.surfaceplant.max_peaking_boiler_demand.value = float(np.max(daily_unmet_mwh) / 20.0)

        model.surfaceplant._calculate_derived_outputs(model)

        annual_served_kwh = (
            model.surfaceplant.HeatkWhProduced.value if demand_type == "thermal" else model.surfaceplant.NetkWhProduced.value
        )
        annual_heat_delivered_kwh = model.surfaceplant.HeatkWhProduced.value.copy()
        annual_electricity_delivered_kwh = (np.maximum(model.surfaceplant.NetElectricityProduced.value, 0.)
                                            .reshape(-1, timesteps_per_year).sum(axis=1) * 1000.)
        if demand_type == "electric":
            annual_served_kwh = annual_electricity_delivered_kwh
        annual_cooling_delivered_kwh = (
            model.surfaceplant.cooling_kWh_Produced.value.copy() if has_chiller else np.zeros(plant_lifetime_years)
        )
        external_chillers = []
        if plant_type == PlantType.CASCADE:
            internal = {chiller.name for chiller, _ in model.surfaceplant.circuit.data_loops.values()}
            external_chillers = [name for name in model.surfaceplant.chillers if name not in internal]
            for name in external_chillers:
                unit = model.surfaceplant.circuit.components[name]
                cooling = unit.OutputParameterDict["Cooling Delivered"].value
                annual_cooling_delivered_kwh += cooling.reshape(-1, timesteps_per_year).sum(axis=1) * 1000.
        if demand_type == "cooling":
            annual_served_kwh = annual_cooling_delivered_kwh
        annual_unmet_kwh = np.array([
            float(np.sum(unmet_demand_kwh[year_index * timesteps_per_year:(year_index + 1) * timesteps_per_year]))
            for year_index in range(plant_lifetime_years)
        ])
        dispatch_demand_kwh = full_dispatch_demand_kwh
        annual_demand_kwh = np.array([
            float(np.sum(dispatch_demand_kwh[year_index * timesteps_per_year:(year_index + 1) * timesteps_per_year]))
            for year_index in range(plant_lifetime_years)
        ])

        analysis_year_slice = slice(analysis_start_year - 1, analysis_end_year - 1)

        model.dispatch_results.simulation_start_hour = analysis_start_index + 1
        model.dispatch_results.hourly_produced_temperature = full_hourly_produced_temperature[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_ambient_temperature = full_hourly_ambient_temperature[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_flow = full_hourly_flow[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_runtime_fraction = full_hourly_runtime_fraction[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_demand_served = full_served_demand_kwh[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_unmet_demand = full_unmet_demand_kwh[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_pumping_power = full_pumping_power_mw[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_geothermal_thermal_output = full_hourly_geothermal_thermal_output[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_geothermal_electric_output = full_hourly_geothermal_electric_output[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_gross_electric_output = full_hourly_gross_electric_output[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_cooling_output = full_hourly_cooling_output[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_heat_pump_electricity_use = full_hourly_heat_pump_electricity_use[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_heat_extracted = full_hourly_heat_extracted[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_tentering_powerplant = full_hourly_tentering_powerplant[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_reinjection_temperature = full_hourly_reinjection_temperature[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_availability = full_hourly_availability[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_first_law_efficiency = full_hourly_first_law_efficiency[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_thermal_demand = full_dispatch_demand_mw[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_tess_temperature = full_hourly_tess_temperature[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_tess_soc = full_hourly_tess_soc[analysis_start_index:analysis_end_index].copy()
        model.dispatch_results.hourly_tess_stored_energy = full_hourly_tess_stored_energy[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_tess_discharge_to_load = full_hourly_tess_discharge_to_load[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_tess_charge_from_geothermal = full_hourly_tess_charge_from_geothermal[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_tess_charge_curtailed = full_hourly_tess_charge_curtailed[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_tess_standby_loss = full_hourly_tess_standby_loss[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_tess_efficiency_loss = full_hourly_tess_efficiency_loss[
            analysis_start_index:analysis_end_index
        ].copy()
        model.dispatch_results.hourly_geothermal_charge_command = full_hourly_geothermal_charge_command[
            analysis_start_index:analysis_end_index
        ].copy()

        analysis_served_kwh = annual_served_kwh[analysis_year_slice]
        analysis_heat_delivered_kwh = annual_heat_delivered_kwh[analysis_year_slice]
        analysis_electricity_delivered_kwh = annual_electricity_delivered_kwh[analysis_year_slice]
        analysis_cooling_delivered_kwh = annual_cooling_delivered_kwh[analysis_year_slice]
        analysis_unmet_kwh = annual_unmet_kwh[analysis_year_slice]
        analysis_demand_kwh = annual_demand_kwh[analysis_year_slice]
        analysis_hourly_served_kwh = model.dispatch_results.hourly_demand_served
        analysis_hourly_unmet_kwh = model.dispatch_results.hourly_unmet_demand
        analysis_hourly_demand_mw = model.dispatch_results.hourly_thermal_demand

        if demand_type == "thermal":
            design_output_metric = "design_heat_produced_mw"
        elif demand_type == "cooling":
            design_output_metric = "design_cooling_produced_mw"
        else:
            design_output_metric = "design_net_electricity_produced_mw"
        design_output_mw = model.dispatch_results.summary_metrics.get(design_output_metric, 0.0)
        observed_peak_output_mw = float(np.max(analysis_hourly_served_kwh) / 1000.0) if analysis_hourly_served_kwh.size > 0 else 0.0
        capacity_basis_mw = max(design_output_mw, observed_peak_output_mw)
        average_runtime_fraction = float(np.average(model.dispatch_results.hourly_runtime_fraction))
        average_capacity_factor = float(
            np.average(
                analysis_hourly_served_kwh / (capacity_basis_mw * 1000.0)
            )
        ) if capacity_basis_mw > 0 else 0.0

        model.dispatch_results.annual_aggregates = {"analysis_years": list(range(analysis_start_year, analysis_end_year))}
        if has_heat_component:
            model.dispatch_results.annual_aggregates["annual_served_heat_kwh"] = analysis_heat_delivered_kwh.tolist()
        if has_electric_component:
            model.dispatch_results.annual_aggregates["annual_served_electricity_kwh"] = analysis_electricity_delivered_kwh.tolist()
        for key, hourly_mw in product_balance_mw.items():
            annual_kwh = hourly_mw.reshape(-1, timesteps_per_year).sum(axis=1) * 1000.0
            model.dispatch_results.annual_aggregates[key] = annual_kwh[analysis_year_slice].tolist()
        if combined or demand_type == "cooling" or external_chillers:
            model.dispatch_results.summary_metrics["annual_served_cooling_kwh"] = float(np.mean(analysis_cooling_delivered_kwh))
            model.dispatch_results.annual_aggregates["annual_served_cooling_kwh"] = analysis_cooling_delivered_kwh.tolist()
        model.dispatch_results.summary_metrics.update(
            {
                "dispatch_analysis_start_year": float(analysis_start_year),
                "dispatch_analysis_end_year": float(analysis_end_year),
                "peak_hourly_demand_mw": float(np.max(analysis_hourly_demand_mw)),
                "average_runtime_fraction": average_runtime_fraction,
                "dispatch_capacity_factor": average_capacity_factor,
                "observed_peak_flow_kg_per_sec": float(np.max(model.dispatch_results.hourly_flow)),
            }
        )
        if has_heat_component:
            model.dispatch_results.summary_metrics.update(
                {
                    "annual_served_heat_kwh": float(np.mean(analysis_heat_delivered_kwh)),
                }
            )
        if has_electric_component:
            model.dispatch_results.summary_metrics.update(
                {
                    "annual_served_electricity_kwh": float(np.mean(analysis_electricity_delivered_kwh)),
                }
            )
        if plant_type == PlantType.HEAT_PUMP:
            analysis_heat_pump_kwh = model.surfaceplant.heat_pump_electricity_kwh_used.value[analysis_year_slice]
            model.dispatch_results.annual_aggregates["annual_heat_pump_electricity_kwh"] = analysis_heat_pump_kwh.tolist()
            model.dispatch_results.summary_metrics["annual_heat_pump_electricity_kwh"] = float(np.mean(analysis_heat_pump_kwh))
        if plant_type == PlantType.DISTRICT_HEATING:
            analysis_ng_kwh = model.surfaceplant.annual_ng_demand.value[analysis_year_slice] * 1000.0
            model.dispatch_results.annual_aggregates["annual_district_heating_boiler_kwh"] = analysis_ng_kwh.tolist()
            model.dispatch_results.summary_metrics.update(
                {
                    "annual_district_heating_boiler_kwh": float(np.mean(analysis_ng_kwh)),
                    "peak_district_heating_boiler_mw": float(model.surfaceplant.max_peaking_boiler_demand.value),
                }
            )
        if demand_type == "thermal":
            model.dispatch_results.annual_aggregates.update(
                {
                    "annual_unmet_heat_kwh": analysis_unmet_kwh.tolist(),
                    "annual_heat_demand_kwh": analysis_demand_kwh.tolist(),
                }
            )
            model.dispatch_results.summary_metrics.update(
                {
                    "peak_served_heat_kwh": float(np.max(analysis_hourly_served_kwh)),
                    "peak_unmet_heat_kwh": float(np.max(analysis_hourly_unmet_kwh)),
                    "annual_unmet_heat_kwh": float(np.mean(analysis_unmet_kwh)),
                }
            )
        elif demand_type == "cooling":
            model.dispatch_results.annual_aggregates.update(
                {
                    "annual_unmet_cooling_kwh": analysis_unmet_kwh.tolist(),
                    "annual_cooling_demand_kwh": analysis_demand_kwh.tolist(),
                }
            )
            model.dispatch_results.summary_metrics.update(
                {
                    "annual_served_cooling_kwh": float(np.mean(analysis_cooling_delivered_kwh)),
                    "annual_unmet_cooling_kwh": float(np.mean(analysis_unmet_kwh)),
                    "peak_served_cooling_kwh": float(np.max(analysis_hourly_served_kwh)),
                    "peak_unmet_cooling_kwh": float(np.max(analysis_hourly_unmet_kwh)),
                }
            )
        else:
            model.dispatch_results.annual_aggregates.update(
                {
                    "annual_unmet_electricity_kwh": analysis_unmet_kwh.tolist(),
                    "annual_electricity_demand_kwh": analysis_demand_kwh.tolist(),
                }
            )
            model.dispatch_results.summary_metrics.update(
                {
                    "peak_served_electricity_kwh": float(np.max(analysis_hourly_served_kwh)),
                    "peak_unmet_electricity_kwh": float(np.max(analysis_hourly_unmet_kwh)),
                    "annual_unmet_electricity_kwh": float(np.mean(analysis_unmet_kwh)),
                }
            )


def create_operating_mode_strategy(operating_mode: OperatingMode) -> OperatingModeStrategy:
    """Return the operating mode strategy for the selected operating mode."""
    if operating_mode == OperatingMode.DISPATCHABLE:
        return DispatchableOperatingModeStrategy()

    return BaseloadOperatingModeStrategy()


def build_dispatch_summary_json(model: "Model") -> dict[str, Any] | None:
    """Return dispatch summary data for JSON output, if dispatch results exist."""
    dispatch_results = getattr(model, "dispatch_results", None)
    if dispatch_results is None:
        return None

    analysis_start_year = int(getattr(dispatch_results, "analysis_start_year", 1))
    analysis_end_year = int(getattr(dispatch_results, "analysis_end_year", 2))

    return {
        "schema_version": 1,
        "demand_type": getattr(dispatch_results, "demand_type", "thermal"),
        "surfaceplant_mode": _dispatch_surfaceplant_mode(model),
        "dispatch_settings": {
            "demand_source": _enum_value_or_str(model.surfaceplant.dispatch_demand_source.value),
            "flow_strategy": _enum_value_or_str(model.surfaceplant.dispatch_flow_strategy.value),
        },
        "analysis_window": {
            "start_year": analysis_start_year,
            "end_year": analysis_end_year,
            "year_count": analysis_end_year - analysis_start_year,
            "simulation_start_hour": int(getattr(dispatch_results, "simulation_start_hour", 1)),
        },
        "summary_metrics": dict(dispatch_results.summary_metrics),
        "annual_aggregates": dict(dispatch_results.annual_aggregates),
    }
