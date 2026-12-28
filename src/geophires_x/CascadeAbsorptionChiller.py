"""Constant-COP absorption chiller and fixed-return chilled-water customer."""

from dataclasses import replace

from .CascadeComponents import ComponentResult, WaterComponent, WaterStream
from .Parameter import OutputParameter
from .Units import FlowRateUnit, PercentUnit, PowerUnit, TemperatureUnit, Units


class AbsorptionChiller(WaterComponent):
    variable_om_output = "Cooling Delivered"
    inlets = ("driving_brine_in", "chilled_water_return")
    outlets = ("driving_brine_out", "chilled_water_supply")

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.setpoint = self.add_parameter("Chilled Water Supply Temperature", 7., Units.TEMPERATURE,
                                           TemperatureUnit.CELSIUS, Min=0.)
        self.brine_floor = self.add_parameter("Minimum Driving Brine Outlet Temperature", 80., Units.TEMPERATURE,
                                              TemperatureUnit.CELSIUS, Min=0.)
        self.rating = self.add_parameter("Rated Cooling Capacity", 2., Units.POWER, PowerUnit.MW, Min=0.)
        self.cop = self.add_parameter("Thermal COP", 0.7, Units.PERCENT, PercentUnit.TENTH, Min=0.1, Max=1.5)
        for label in ("Driving Heat Used", "Cooling Delivered", "Heat Rejected", "Unmet Cooling"):
            self.OutputParameterDict[label] = OutputParameter(
                label, UnitType=Units.POWER, PreferredUnits=PowerUnit.MW, CurrentUnits=PowerUnit.MW)
        label = "Achieved Chilled Water Supply Temperature"
        self.OutputParameterDict[label] = OutputParameter(
            label, UnitType=Units.TEMPERATURE, PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS)

    def available_cooling_mw(self, brine):
        if not brine.flow_kg_s:
            return 0.
        hot_rate = brine.flow_kg_s * brine.cp_j_kg_k / 1e6
        driving_heat = hot_rate * max(brine.temperature_c - self.brine_floor.value, 0.)
        return min(self.rating.value, driving_heat * self.cop.value)

    def Calculate(self, inlets, ambient_temperature_c=None):
        brine = inlets["driving_brine_in"]
        water = inlets["chilled_water_return"]
        if water.fluid != "chilled water" or brine.fluid != "project brine":
            raise ValueError(f"{self.name} requires separate geothermal brine and chilled-water circuits")

        hot_rate = brine.flow_kg_s * brine.cp_j_kg_k / 1e6
        cold_rate = water.flow_kg_s * water.cp_j_kg_k / 1e6
        requested = cold_rate * max(water.temperature_c - self.setpoint.value, 0.) if cold_rate else 0.
        cooling = min(requested, self.available_cooling_mw(brine))
        driving_heat = cooling / self.cop.value
        brine_out, supply = brine, water
        if cooling:
            brine_out = replace(brine, temperature_c=brine.temperature_c - driving_heat / hot_rate)
            supply = replace(water, temperature_c=water.temperature_c - cooling / cold_rate)
        return ComponentResult({"driving_brine_out": brine_out, "chilled_water_supply": supply}, {
            "Driving Heat Used": driving_heat, "Cooling Delivered": cooling,
            "Heat Rejected": driving_heat + cooling, "Unmet Cooling": requested - cooling,
            "Achieved Chilled Water Supply Temperature": supply.temperature_c if cold_rate else None,
        })


class ChilledWaterLoad(WaterComponent):
    """The customer prescribes return conditions before the supply is calculated."""

    inlets = ("supply_water",)
    outlets = ("return_water",)
    boundary_outlets = outlets
    variable_om_output = "Cooling Received"

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.OutputParameterDict["Cooling Received"] = OutputParameter(
            "Cooling Received", UnitType=Units.POWER, PreferredUnits=PowerUnit.MW, CurrentUnits=PowerUnit.MW)
        self.return_temperature = self.add_parameter("Return Water Temperature", 12., Units.TEMPERATURE,
                                                     TemperatureUnit.CELSIUS, Min=0.)
        self.flow = self.add_parameter("Circulating Water Flow", 84., Units.FLOWRATE, FlowRateUnit.KGPERSEC, Min=0.)

    def boundary_streams(self, running):
        flow = self.flow.value if running else 0.
        return {"return_water": WaterStream(flow, self.return_temperature.value if flow else None,
                                           4200., "chilled water")}

    def Calculate(self, inlets, ambient_temperature_c=None):
        supply = inlets["supply_water"]
        if supply.fluid != "chilled water":
            raise ValueError(f"{self.name} requires a chilled-water supply")
        cooling = (supply.flow_kg_s * supply.cp_j_kg_k * max(0., self.return_temperature.value - supply.temperature_c)
                   / 1e6 if supply.flow_kg_s else 0.)
        return ComponentResult({"return_water": replace(
            supply, temperature_c=self.return_temperature.value if supply.flow_kg_s else None)},
            {"Cooling Received": cooling})
