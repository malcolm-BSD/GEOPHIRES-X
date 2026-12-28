"""Ideal stratified chilled-water tank and the two parallel headers."""

from dataclasses import replace

from .CascadeComponents import ComponentResult, WaterComponent, WaterStream
from .Parameter import OutputParameter
from .Units import EnergyUnit, PercentUnit, PowerUnit, TemperatureUnit, Units


class ColdWaterHeader(WaterComponent):
    inlets = ("from_chiller", "from_tank")
    outlets = ("to_dc", "to_tank")


class ReturnWaterHeader(WaterComponent):
    inlets = ("from_dc", "from_tank")
    outlets = ("to_chiller", "to_tank")


class ChilledWaterStorage(WaterComponent):
    variable_om_output = "Discharge Rate"
    inlets = ("cold_in", "warm_in")
    outlets = ("cold_out", "warm_out")

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.capacity = self.add_parameter("Usable Cooling Capacity", 3.528, Units.ENERGY, EnergyUnit.MWH, Min=1.e-9)
        self.initial = self.add_parameter("Initial State of Charge", 0.5, Units.PERCENT, PercentUnit.TENTH, Min=0, Max=1)
        self.loss = self.add_parameter("Standing Loss per Day", 0., Units.PERCENT, PercentUnit.TENTH, Min=0, Max=1)
        self.charge_limit = self.add_parameter("Maximum Charge Rate", 1.764, Units.POWER, PowerUnit.MW, Min=0)
        self.discharge_limit = self.add_parameter("Maximum Discharge Rate", 1.764, Units.POWER, PowerUnit.MW, Min=0)
        self.cold = self.add_parameter("Design Cold Water Temperature", 7., Units.TEMPERATURE, TemperatureUnit.CELSIUS)
        self.warm = self.add_parameter("Design Warm Water Temperature", 12., Units.TEMPERATURE, TemperatureUnit.CELSIUS)
        for label, kind, unit in [
            ("Opening Stored Cooling", Units.ENERGY, EnergyUnit.MWH), ("Stored Cooling", Units.ENERGY, EnergyUnit.MWH),
            ("Standing Loss", Units.ENERGY, EnergyUnit.MWH), ("State of Charge", Units.PERCENT, PercentUnit.TENTH),
            ("Cold Inventory Fraction", Units.PERCENT, PercentUnit.TENTH),
            ("Charge Rate", Units.POWER, PowerUnit.MW), ("Discharge Rate", Units.POWER, PowerUnit.MW),
        ]:
            self.OutputParameterDict[label] = OutputParameter(label, UnitType=kind, CurrentUnits=unit, PreferredUnits=unit)

    def read_parameters(self, model, entries):
        super().read_parameters(model, entries)
        if self.warm.value <= self.cold.value:
            raise ValueError("Storage design warm temperature must exceed design cold temperature")
        self.energy = self.capacity.value * self.initial.value
        self.cold_fraction = self.initial.value
        # Thermal capacity of the entire water mass in MWh/K.
        self.thermal_capacity = self.capacity.value / (self.warm.value - self.cold.value)

    def balance(self, dc, brine, electricity, chiller, recovery, cold_header, warm_header, hour, runtime):
        """Calculate one hour from opening inventory. Only record() commits it.

        Standby heat gain erodes both stored cooling and cold inventory toward
        the warm reference, including during shut-in. The warm layer mixes the
        actual return water; its temperature follows from mass and energy.
        """
        retain = (1. - self.loss.value) ** (1. / 24.)
        energy = self.energy * retain
        fraction = self.cold_fraction * retain
        loss = self.energy - energy
        cold = self.cold.value
        warm = self.warm.value
        if fraction < 1. - 1.e-12:
            warm -= (energy - fraction * self.capacity.value) / ((1. - fraction) * self.thermal_capacity)
        cp = 4200.
        k = cp / 1.e6
        available = chiller.available_cooling_mw(brine) if runtime else 0.
        load = dc.request.value if dc.is_scheduled(hour) else 0.
        flow = dc.flow.value
        if runtime and not available:
            # With only the tank circulating, its remaining cold volume can
            # supply the customer for part of the interval. Use interval-mean flow.
            flow = min(flow, fraction * self.thermal_capacity / (k * runtime))
        rate = flow * k
        served = min(load, max(0., electricity), rate * max(0., dc.max_return.value - cold))
        if cold > dc.max_supply.value or not runtime:
            served = 0.

        # A fraction of the customer flow can be displaced by cold inventory.
        # The chiller must serve the rest even if plenty of MWh remain stored
        # in the partly cooled warm layer.
        discharge_limit = min(self.discharge_limit.value, energy / runtime) if runtime else 0.
        max_cooling = available + discharge_limit
        if served:
            max_flow_share = fraction * self.thermal_capacity / (runtime * rate)
            if max_flow_share < 1. - 1.e-12:
                max_cooling = min(max_cooling, available / (1. - max_flow_share))
            # At fixed cold supply, heat that recovery can take above its
            # target adds to the sustainable facility load.
            minimum_residual = rate * max(0., recovery.target.value - cold)
            if max_cooling < minimum_residual:
                served = min(served, max_cooling)
            elif recovery.capacity.Provided:
                served = min(served, max_cooling + recovery.capacity.value)

        supply = WaterStream(flow if served else 0., cold if served else None, cp, "chilled water")
        facility = dc.Calculate({"electricity_in": served, "chilled_water_in": supply})
        facility.outputs["Unserved Electrical Load"] = load - served
        # Do not subcool the tank's return below the cold supply temperature.
        recovered = recovery.Calculate({"water_in": facility.outlets["warm_water_out"]}, maximum_duty_mw=served)
        returned = recovered.outlets["water_out"]
        need = max(0., served - recovered.outputs["Useful Heat Delivered"])
        discharge = max(0., need - available)
        discharge_flow = returned.flow_kg_s * discharge / need if need else 0.
        charge = charge_flow = 0.
        if runtime and available > need and warm > cold:
            charge = min(available - need, self.charge_limit.value, max(0., self.capacity.value - energy) / runtime,
                         (1. - fraction) * self.thermal_capacity * (warm - cold) / runtime)
            charge_flow = charge / (k * (warm - cold))
        direct_flow = max(0., returned.flow_kg_s - discharge_flow)
        chiller_flow = direct_flow + charge_flow
        mixed = None
        if chiller_flow:
            mixed = (direct_flow * (returned.temperature_c or 0.) + charge_flow * warm) / chiller_flow
        chilled = chiller.Calculate({"driving_brine_in": brine, "chilled_water_return":
                                     WaterStream(chiller_flow, mixed, cp, "chilled water")})
        closing = min(self.capacity.value, max(0., energy + (charge - discharge) * runtime))
        closing_fraction = min(1., max(0., fraction + (charge_flow - discharge_flow) * k * runtime / self.thermal_capacity))
        cold_out = WaterStream(discharge_flow, cold if discharge_flow else None, cp, "chilled water")
        warm_out = WaterStream(charge_flow, warm if charge_flow else None, cp, "chilled water")
        tank = ComponentResult({"cold_out": cold_out, "warm_out": warm_out}, {
            "Opening Stored Cooling": self.energy, "Standing Loss": loss, "Stored Cooling": closing,
            "State of Charge": closing / self.capacity.value, "Cold Inventory Fraction": closing_fraction,
            "Charge Rate": charge, "Discharge Rate": discharge,
        })
        return {dc.name: facility, recovery.name: recovered, chiller.name: chilled, self.name: tank,
                cold_header.name: ComponentResult({"to_dc": supply, "to_tank": replace(supply, flow_kg_s=charge_flow,
                                                                                       temperature_c=cold)}),
                warm_header.name: ComponentResult({"to_chiller": WaterStream(chiller_flow, mixed, cp, "chilled water"),
                                                   "to_tank": replace(returned, flow_kg_s=discharge_flow)})}

    def commit(self, result):
        self.energy = result.outputs["Stored Cooling"]
        self.cold_fraction = result.outputs["Cold Inventory Fraction"]
