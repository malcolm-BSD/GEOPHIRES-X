"""Single operating-point components for liquid-water surface plant cascades."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass, field, replace

from .GeoPHIRESUtils import quantity
from .Parameter import OutputParameter, ReadParameter, floatParameter
from .SurfacePlantUtils import SUBCRITICAL_ORC_COEFFICIENTS
from .Units import CurrencyFrequencyUnit, CurrencyUnit, EnergyCostUnit, EnergyUnit, FlowRateUnit, PercentUnit, PowerUnit, TemperatureUnit, TimeUnit, Units


def monetary_value(entry, unit):
    """Normalize a USD amount or rate to the parameter's declared units."""
    try:
        amount, *units = entry.sValue.split()
        value = quantity(float(amount), " ".join(units) or unit.value).to(unit.value).magnitude
        if not math.isfinite(value):
            raise ValueError("nonfinite amount")
        return value
    except Exception as exc:
        raise ValueError(f"{entry.Name} requires a finite amount in units compatible with {unit.value}") from exc


@dataclass(frozen=True)
class WaterStream:
    """On-stream state using a common constant-cp, 0 °C enthalpy reference."""

    flow_kg_s: float
    temperature_c: float | None
    cp_j_kg_k: float
    fluid: str = "project brine"

    def __post_init__(self):
        if not math.isfinite(self.flow_kg_s) or self.flow_kg_s < 0:
            raise ValueError("Water stream mass flow must be finite and nonnegative")
        if not math.isfinite(self.cp_j_kg_k) or self.cp_j_kg_k <= 0:
            raise ValueError("Water stream heat capacity must be finite and positive")
        if self.temperature_c is None:
            if self.flow_kg_s:
                raise ValueError("A flowing water stream requires a temperature")
        elif not math.isfinite(self.temperature_c):
            raise ValueError("Water stream temperature must be finite")

    @property
    def specific_enthalpy_kj_kg(self):
        if self.temperature_c is None:
            return None
        return self.temperature_c * self.cp_j_kg_k / 1000


@dataclass
class ComponentResult:
    outlets: dict[str, WaterStream] = field(default_factory=dict)
    outputs: dict[str, float | bool | None] = field(default_factory=dict)


class WaterComponent:
    """Parameter and output definitions belong to each installed instance."""

    inlets = ()
    outlets = ()
    boundary_outlets = ()
    variable_om_output = None

    def __init__(self, name, reservoir, wellbores):
        self.name = name
        self.reservoir = reservoir
        self.wellbores = wellbores
        self.ParameterDict = {}
        self.OutputParameterDict = {}
        self.capex = self.add_parameter("Installed Capital Cost", 0., Units.CURRENCY, CurrencyUnit.MDOLLARS, Min=0.)
        self.fixed_om = self.add_parameter("Fixed Annual O&M", 0., Units.CURRENCYFREQUENCY,
                                           CurrencyFrequencyUnit.MDOLLARSPERYEAR, Min=0.)
        if self.variable_om_output:
            self.variable_om = self.add_parameter("Variable O&M per MWh Delivered", 0., Units.ENERGYCOST,
                                                  EnergyCostUnit.DOLLARSPERMWH, Min=0.)

    def add_parameter(self, name, default, unit_type, unit, **bounds):
        parameter = floatParameter(
            name, DefaultValue=default, UnitType=unit_type, PreferredUnits=unit,
            CurrentUnits=unit, AllowFormulaInput=False, **bounds,
        )
        self.ParameterDict[name] = parameter
        return parameter

    def read_parameters(self, model, entries):
        for name, entry in entries.items():
            if name not in self.ParameterDict:
                raise ValueError(f"Unknown parameter {entry.Name}")
            parameter = self.ParameterDict[name]
            entry = copy(entry)
            if parameter.UnitType in (Units.CURRENCY, Units.CURRENCYFREQUENCY, Units.ENERGYCOST):
                value = monetary_value(entry, parameter.PreferredUnits)
                if value < 0:
                    raise ValueError(f"{entry.Name} requires a nonnegative cost")
                entry.sValue = str(value)
            ReadParameter(entry, parameter, model)
            if not math.isfinite(self.ParameterDict[name].value):
                raise ValueError(f"{entry.Name} must be finite")

    def Calculate(self, inlets, ambient_temperature_c=None):
        """Evaluate without recording history or changing an input stream."""
        raise NotImplementedError


class SubcriticalORC(WaterComponent):
    variable_om_output = "Gross Electricity"
    inlets = ("brine_in",)
    outlets = ("brine_out",)

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.minimum_inlet_temperature = self.add_parameter(
            "Minimum Inlet Temperature", 0., Units.TEMPERATURE, TemperatureUnit.CELSIUS,
            ToolTipText="When specified, bypass the ORC below this brine inlet temperature.",
        )
        self.restart_inlet_temperature = self.add_parameter(
            "Restart Inlet Temperature", 0., Units.TEMPERATURE, TemperatureUnit.CELSIUS,
            ToolTipText="Resume ORC operation at or above this temperature after bypass. "
                        "Defaults to the Minimum Inlet Temperature when omitted.",
        )
        self.minimum_run_time = self.add_parameter(
            "Minimum Run Time", 0., Units.TIME, TimeUnit.HOUR, Min=0., auto_raise_exception_on_invalid_read=True,
            ToolTipText="Minimum hours of brine flow through the ORC before temperature can switch it to bypass.",
        )
        self.minimum_bypass_time = self.add_parameter(
            "Minimum Bypass Time", 0., Units.TIME, TimeUnit.HOUR, Min=0., auto_raise_exception_on_invalid_read=True,
            ToolTipText="Minimum hours of bypass flow before the inlet temperature can restart the ORC.",
        )
        self.hours_in_position = None  # The first flowing sample selects the initial position.
        self.startup_energy = self.add_parameter(
            "Startup Energy", 0., Units.ENERGY, EnergyUnit.MWH, Min=0., auto_raise_exception_on_invalid_read=True,
            ToolTipText="Electricity consumed once on first generation and on first generation after bypass.",
        )
        self.startup_cost = self.add_parameter(
            "Startup Cost", 0., Units.CURRENCY, CurrencyUnit.DOLLARS, Min=0.,
            ToolTipText="Additional operating cost per ORC startup, excluding its metered electricity.",
        )
        self.shutdown_energy = self.add_parameter(
            "Shutdown Energy", 0., Units.ENERGY, EnergyUnit.MWH, Min=0., auto_raise_exception_on_invalid_read=True,
            ToolTipText="Electricity consumed once when a previously generating ORC enters flowing bypass.",
        )
        self.shutdown_cost = self.add_parameter(
            "Shutdown Cost", 0., Units.CURRENCY, CurrencyUnit.DOLLARS, Min=0.,
            ToolTipText="Additional operating cost per ORC shutdown, excluding its metered electricity.",
        )
        self.startup_pending = True
        self.OutputParameterDict["Shutdown"] = OutputParameter("Shutdown", UnitType=Units.NONE)
        self.OutputParameterDict["Startup"] = OutputParameter("Startup", UnitType=Units.NONE)
        self.bypassed = False
        self.bypass_entries = 0
        self.restarts = 0
        self.OutputParameterDict["Bypass Flow Rate"] = OutputParameter(
            "Bypass Flow Rate", UnitType=Units.FLOWRATE, PreferredUnits=FlowRateUnit.KGPERSEC,
            CurrentUnits=FlowRateUnit.KGPERSEC, ToolTipText="On-stream brine mass flow through the ORC bypass.",
        )
        for label in ("Gross Electricity", "Heat Removed", "Startup Power", "Shutdown Power"):
            self.OutputParameterDict[label] = OutputParameter(
                label, UnitType=Units.POWER, PreferredUnits=PowerUnit.MW, CurrentUnits=PowerUnit.MW,
            )

    @property
    def meter_startups(self):
        return self.startup_energy.Provided or self.startup_cost.Provided

    @property
    def meter_shutdowns(self):
        return self.shutdown_energy.Provided or self.shutdown_cost.Provided

    @property
    def timed_bypass(self):
        return self.minimum_run_time.value > 0 or self.minimum_bypass_time.value > 0

    def read_parameters(self, model, entries):
        super().read_parameters(model, entries)
        if self.timed_bypass and not self.minimum_inlet_temperature.Provided:
            raise ValueError(f"{self.name}: minimum run and bypass times require Minimum Inlet Temperature")
        if self.restart_inlet_temperature.Provided:
            if not self.minimum_inlet_temperature.Provided:
                raise ValueError(f"{self.name}: Restart Inlet Temperature requires Minimum Inlet Temperature")
            if self.restart_inlet_temperature.value < self.minimum_inlet_temperature.value:
                raise ValueError(f"{self.name}: Restart Inlet Temperature must be at least Minimum Inlet Temperature")
        else:
            self.restart_inlet_temperature.value = self.minimum_inlet_temperature.value
        self.plant = model.surfaceplant

    def Calculate(self, inlets, ambient_temperature_c=None, *, apply_bypass=True, include_startup=True,
                  include_shutdown=True, runtime=1., control_temperature_c=None):
        inlet = inlets["brine_in"]
        ambient = self.plant.ambient_temperature.value if ambient_temperature_c is None else ambient_temperature_c
        outlet = inlet
        gross = heat = availability = 0.
        bypass = False
        if apply_bypass and inlet.flow_kg_s > 0 and self.minimum_inlet_temperature.Provided:
            threshold = self.restart_inlet_temperature if self.bypassed else self.minimum_inlet_temperature
            sensed = inlet.temperature_c if control_temperature_c is None else control_temperature_c
            bypass = sensed < threshold.value
            if bypass != self.bypassed and self.hours_in_position is not None:
                minimum = self.minimum_bypass_time.value if self.bypassed else self.minimum_run_time.value
                if self.hours_in_position < minimum and not math.isclose(self.hours_in_position, minimum, rel_tol=1e-12):
                    bypass = self.bypassed
        if inlet.flow_kg_s and not bypass and inlet.temperature_c > ambient:
            coefficients = SUBCRITICAL_ORC_COEFFICIENTS[int(ambient >= 15.)]
            outlet_c, efficiency = self.plant.power_cycle_performance(ambient, inlet.temperature_c, *coefficients)
            if outlet_c < inlet.temperature_c and efficiency > 0:
                availability = float(self.plant.availability_water(ambient, inlet.temperature_c, ambient))
                heat = inlet.flow_kg_s * inlet.cp_j_kg_k * (inlet.temperature_c - outlet_c) / 1e6
                gross = min(heat, availability * float(efficiency) * inlet.flow_kg_s)
                outlet = replace(inlet, temperature_c=float(outlet_c))
        # Scheduling trials ignore the physical valve and auxiliaries. Only commit() changes the accepted operating state.
        startup = include_startup and self.startup_pending and gross > 0 and runtime > 0
        startup_power = self.startup_energy.value / runtime if startup else 0.  # MW during on-time
        shutdown = include_shutdown and bypass and not self.startup_pending and runtime > 0
        shutdown_power = self.shutdown_energy.value / runtime if shutdown else 0.
        return ComponentResult({"brine_out": outlet}, {
            "Gross Electricity": gross, "Heat Removed": heat, "Availability": availability,
            "Startup": startup, "Startup Power": startup_power,
            "Shutdown": shutdown, "Shutdown Power": shutdown_power,
            "Bypass Flow Rate": inlet.flow_kg_s if bypass else 0.,
        })

    def commit(self, result, runtime):
        """Update the valve only from an accepted interval with flowing brine."""
        if runtime > 0 and result.outlets["brine_out"].flow_kg_s > 0:
            bypassed = result.outputs["Bypass Flow Rate"] > 0
            if bypassed:
                self.startup_pending = True
            elif result.outputs["Startup"]:
                self.startup_pending = False
            if self.timed_bypass:
                # Timed cascades evaluate one hour per interval in both operating modes.
                if self.hours_in_position is None or bypassed != self.bypassed:
                    self.hours_in_position = 0.
                self.hours_in_position += runtime
            if bypassed != self.bypassed:
                if bypassed:
                    self.bypass_entries += 1
                else:
                    self.restarts += 1
                self.bypassed = bypassed


class FixedSplitter(WaterComponent):
    inlets = ("in",)
    outlets = ("first", "remainder")

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.fraction = self.add_parameter(
            "First Outlet Fraction", 0.5, Units.PERCENT, PercentUnit.TENTH, Min=0, Max=1,
        )

    def Calculate(self, inlets, ambient_temperature_c=None):
        inlet = inlets["in"]
        first_flow = inlet.flow_kg_s * self.fraction.value
        return ComponentResult({
            "first": replace(inlet, flow_kg_s=first_flow),
            "remainder": replace(inlet, flow_kg_s=inlet.flow_kg_s - first_flow),
        })


class HeatExchanger(WaterComponent):
    variable_om_output = "Useful Heat Delivered"
    inlets = ("water_in",)
    outlets = ("water_out",)

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.target = self.add_parameter(
            "Target Outlet Temperature", 65., Units.TEMPERATURE, TemperatureUnit.CELSIUS,
        )
        self.capacity = self.add_parameter(
            "Maximum Heat Transfer Rate", 0., Units.POWER, PowerUnit.MW, Min=0,
        )
        for label in ("Heat Removed", "Useful Heat Delivered"):
            self.OutputParameterDict[label] = OutputParameter(
                label, UnitType=Units.POWER, PreferredUnits=PowerUnit.MW, CurrentUnits=PowerUnit.MW,
            )

    def duty_mw(self, inlet_c, capacity_rate):
        duty = capacity_rate * max(0., inlet_c - self.target.value)
        return min(duty, self.capacity.value) if self.capacity.Provided else duty

    def Calculate(self, inlets, ambient_temperature_c=None, maximum_duty_mw=None):
        inlet = inlets["water_in"]
        duty_mw = 0.
        outlet = inlet
        if inlet.flow_kg_s:
            capacity_rate = inlet.flow_kg_s * inlet.cp_j_kg_k / 1e6
            duty_mw = self.duty_mw(inlet.temperature_c, capacity_rate)
            if maximum_duty_mw is not None:
                duty_mw = min(duty_mw, maximum_duty_mw)
            outlet = replace(inlet, temperature_c=inlet.temperature_c - duty_mw / capacity_rate)
        return ComponentResult({"water_out": outlet}, {"Heat Removed": duty_mw, "Useful Heat Delivered": duty_mw})


class Mixer(WaterComponent):
    inlets = ("in1", "in2")
    outlets = ("out",)

    def Calculate(self, inlets, ambient_temperature_c=None):
        first, second = inlets["in1"], inlets["in2"]
        if (first.fluid, first.cp_j_kg_k) != (second.fluid, second.cp_j_kg_k):
            raise ValueError(f"{self.name} requires a common fluid and heat-capacity convention")
        flow = first.flow_kg_s + second.flow_kg_s
        temperature = None
        if flow:
            enthalpy_flow = sum(s.flow_kg_s * s.specific_enthalpy_kj_kg for s in (first, second) if s.flow_kg_s)
            temperature = enthalpy_flow * 1000 / (flow * first.cp_j_kg_k)
        return ComponentResult({"out": replace(first, flow_kg_s=flow, temperature_c=temperature)})


class ReinjectionCheck(WaterComponent):
    inlets = ("brine_in",)

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.OutputParameterDict["Temperature Deviation"] = OutputParameter(
            "Temperature Deviation", UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.KELVIN, CurrentUnits=TemperatureUnit.KELVIN,
        )
        self.OutputParameterDict["Mismatch"] = OutputParameter("Mismatch", value=False)

    def Calculate(self, inlets, ambient_temperature_c=None):
        inlet = inlets["brine_in"]
        deviation = None
        if inlet.flow_kg_s:
            deviation = inlet.temperature_c - self.wellbores.Tinj.value
        mismatch = deviation is not None and not math.isclose(deviation, 0., abs_tol=1e-9)
        return ComponentResult(outputs={"Temperature Deviation": deviation, "Mismatch": mismatch})
