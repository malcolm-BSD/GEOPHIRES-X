"""Temperature-band control of a full, mixed geothermal-brine storage vessel."""

from math import isclose

from scipy.optimize import brentq

from .CascadeComponents import ComponentResult, WaterComponent, WaterStream
from .Parameter import OutputParameter
from .Units import EnergyUnit, FlowRateUnit, PercentUnit, PowerUnit, TemperatureUnit, Units, VolumeUnit


class HotBrineStorage(WaterComponent):
    variable_om_output = "Heat Supplied to Plant"
    inlets = ("well_in", "plant_return")
    outlets = ("plant_supply", "injection_out")

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        limits = dict(Min=1.e-9, auto_raise_exception_on_invalid_read=True)
        self.volume = self.add_parameter("Tank Volume", 2000., Units.VOLUME, VolumeUnit.METERS3, **limits)
        self.loop_flow = self.add_parameter("Plant Loop Flow Rate", 20., Units.FLOWRATE, FlowRateUnit.KGPERSEC, **limits)
        self.loss = self.add_parameter("Standing Loss per Day", 0., Units.PERCENT, PercentUnit.TENTH,
                                       Min=0., Max=1., auto_raise_exception_on_invalid_read=True)
        self.lower = self.add_parameter("Charge Start Temperature", 125., Units.TEMPERATURE, TemperatureUnit.CELSIUS)
        self.upper = self.add_parameter("Charge Stop Temperature", 135., Units.TEMPERATURE, TemperatureUnit.CELSIUS)
        self.initial = self.add_parameter("Initial Temperature", 135., Units.TEMPERATURE, TemperatureUnit.CELSIUS)
        self.OutputParameterDict["Within Temperature Range"] = OutputParameter("Within Temperature Range", UnitType=Units.NONE)
        for labels, kind, unit in (
            (("Opening Temperature", "Tank Temperature", "Plant Return Temperature"), Units.TEMPERATURE, TemperatureUnit.CELSIUS),
            (("Production Flow", "Injection Flow", "Plant Loop Flow"), Units.FLOWRATE, FlowRateUnit.KGPERSEC),
            (("Well Heat Added", "Heat Supplied to Plant", "Standing Heat Loss", "Well Pumping Power"), Units.POWER, PowerUnit.MW),
            (("Stored Heat",), Units.ENERGY, EnergyUnit.MWH),
        ):
            for label in labels:
                self.OutputParameterDict[label] = OutputParameter(label, UnitType=kind, CurrentUnits=unit, PreferredUnits=unit)

    def read_parameters(self, model, entries):
        super().read_parameters(model, entries)
        if self.lower.value >= self.upper.value:
            raise ValueError(f"{self.name}: Charge Stop Temperature must exceed Charge Start Temperature")
        self.OutputParameterDict["Stored Heat"].ToolTipText = "Sensible heat in the full vessel relative to the cascade brine reference of 0 degC."
        self.temperature = self.initial.value
        self.charging = self.temperature <= self.lower.value
        self.mass = self.volume.value * self.reservoir.rhowater.value

    def balance(self, evaluate, well_c, max_well_flow, loop_flow, cp, ambient, runtime):
        """Solve a one-hour implicit mixed-tank balance using hourly mean charge and withdrawal.

        evaluate(supply temperature, well flow) returns a fresh downstream operating
        point. Trials never advance either storage vessel or the ORC. Equal well and
        injection flows keep the vessel full independently of plant circulation.
        """
        opening = self.temperature
        call = self.charging or opening <= self.lower.value
        available = max_well_flow if call and opening < self.upper.value and well_c > opening else 0.
        inventory_rate = self.mass / 3600.
        mean_loop_flow = loop_flow * runtime
        # Lose this fraction of the opening sensible heat above ambient over the hour.
        loss = inventory_rate * max(0., opening - ambient) * (1. - (1. - self.loss.value) ** (1. / 24.))

        def trial(temp, flow):
            state = evaluate(temp, flow)
            returned = state["plant_return"]
            if returned.fluid != "project brine" or not isclose(returned.cp_j_kg_k, cp):
                raise ValueError(f"{self.name}: the plant return must carry project brine")
            if not isclose(returned.flow_kg_s, loop_flow, rel_tol=1.e-9, abs_tol=1.e-9):
                raise ValueError(f"{self.name}: all circulating brine must return to the tank")
            heat_draw = mean_loop_flow * (temp - returned.temperature_c) if loop_flow else 0.
            residual = inventory_rate * (temp - opening) + heat_draw + loss - flow * (well_c - temp)
            return residual, state

        flow = available
        if available and well_c > self.upper.value:
            # Net ORC power can affect the data center and thus the brine return.
            # Include pumping in this trial when shortening the charge interval.
            full_residual, _ = trial(self.upper.value, available)
            if full_residual < 0.:
                flow = brentq(lambda f: trial(self.upper.value, f)[0], 0., available)
        high = max(opening, well_c) if flow else opening
        residual, state = trial(high, flow)
        # For a fixed-temperature return the mixed enthalpy equation is linear.
        # Accept that solution directly, or solve again for load-dependent return temperatures.
        temp = high - residual / (inventory_rate + flow + mean_loop_flow)
        if temp != high:
            residual, state = trial(temp, flow)
        if abs(residual) > 1.e-8:
            temp = brentq(lambda t: trial(t, flow)[0], -273.15, high, xtol=1.e-10)
            residual, state = trial(temp, flow)
            if abs(residual) * cp / 1.e6 > 1.e-7:
                raise ValueError(f"{self.name}: plant return did not close the hourly brine energy balance")
        returned = state.pop("plant_return")
        heat = flow * (well_c - temp) * cp / 1.e6
        draw = mean_loop_flow * (temp - returned.temperature_c) * cp / 1.e6 if loop_flow else 0.
        state["cascade_results"][self.name] = ComponentResult(
            {"plant_supply": WaterStream(loop_flow, temp, cp), "injection_out": WaterStream(flow, temp, cp)},
            {"Within Temperature Range": self.lower.value - 1.e-8 <= temp <= self.upper.value + 1.e-8,
             "Opening Temperature": opening, "Tank Temperature": temp, "Plant Return Temperature": returned.temperature_c,
             "Production Flow": flow, "Injection Flow": flow, "Plant Loop Flow": mean_loop_flow,
             "Well Heat Added": heat, "Heat Supplied to Plant": draw, "Standing Heat Loss": loss * cp / 1.e6,
             "Well Pumping Power": state["pumping_mw"] * runtime,
             "Stored Heat": self.mass * cp * temp / 3.6e9})
        state["heat_extracted_mw"] = heat
        return state

    def commit(self, result):
        self.temperature = result.outputs["Tank Temperature"]
        if self.temperature >= self.upper.value - 1.e-8:
            self.charging = False
        elif self.temperature <= self.lower.value:
            self.charging = True
