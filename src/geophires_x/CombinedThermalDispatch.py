"""Hourly control of a combined heating and absorption-cooling plant."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ThermalLoad:
    """Inputs are MW of heat before end-use efficiency; products and pump load are MW."""
    direct_input: float
    chiller_input: float
    cooling: float
    pump: float
    requested_input: float


class CombinedThermalDispatch:
    def __init__(self, model, heat, cooling, heat_first, design_heat_mw):
        self.model = model
        self.plant = plant = model.surfaceplant
        self.heat = heat
        self.cooling = cooling
        self.heat_first = heat_first
        self.flexible = plant.follow_both_demands.value
        if self.flexible and (heat is None or cooling is None):
            raise ValueError("Dispatch Follow Both Thermal Demands requires Annual Heat Demand and Annual Cooling Demand.")
        self.fraction = plant.chiller_allocation.value / 100.
        self.efficiency = plant.enduse_efficiency_factor.value
        self.cop = plant.absorption_chiller_cop.value
        self.advanced = plant._advanced_absorption_enabled()
        design_chiller_heat = design_heat_mw * (1. if self.flexible else self.fraction)
        if self.advanced:
            self.capacity = float(plant._heat_following_cooling_request_mw(design_chiller_heat, plant._advanced_absorption_chiller()))
        else:
            self.capacity = design_chiller_heat * self.efficiency * self.cop
        if self.flexible:
            self.capacity = min(self.capacity, float(np.max(cooling)))
        self.installed_capacity = self.capacity
        if self.advanced and self.capacity > 0:
            bank = plant.dispatch_chiller_bank(self.capacity, exact_size=True)
            self.installed_capacity = sum(unit.nominal_cooling_kW * count for unit, count in bank.units) / 1000.
        hours = plant.plant_lifetime.value * 8760
        plant.direct_heat_input.value = np.zeros(hours)
        plant.chiller_heat_input.value = np.zeros(hours)
        self.pump_mw = np.zeros(hours)

    def load(self, hour, source_temperature, runtime=1.):
        """Convert this hour's loads into a well or tank heat request at its supply temperature."""
        heat = self.heat[hour] / runtime if self.heat is not None else 0.
        cooling = self.capacity if self.cooling is None else min(self.cooling[hour] / runtime, self.capacity)
        direct = heat / self.efficiency if self.efficiency > 0 else 0.
        pump = 0.
        if self.advanced and cooling > 0 and self.efficiency > 0:
            state = self.plant.advanced_dispatch_output(
                self.model, cooling, float("inf"), source_temperature, hour, design_capacity_mw=self.capacity)
            cooling = state["cooling_produced_mw"]
            drive = state["q_gen_mw"] / self.efficiency
            pump = state.get("pump_power_mw", 0.)
        else:
            drive = cooling / (self.cop * self.efficiency) if self.cop * self.efficiency > 0 else 0.
        if self.flexible:
            requested = direct + drive
        elif self.heat_first:
            requested = direct / (1. - self.fraction) if self.fraction < 1. else 0.
        else:
            requested = drive / self.fraction if self.fraction > 0 else 0.
        return ThermalLoad(direct, drive, cooling, pump, requested)

    def deliver(self, hour, available_heat, load, runtime=1.):
        """Allocate delivered thermal power once, downstream of storage losses."""
        # The adapter returns hourly-average extraction. Enforce chiller capacity
        # and minimum part load during the fraction of the hour the wells run.
        available_heat /= runtime
        if not self.flexible:
            direct, drive = self.plant.split_extracted_heat(available_heat)
        elif self.heat_first:
            direct = min(available_heat, load.direct_input)
            drive = min(available_heat - direct, load.chiller_input)
        else:
            drive = min(available_heat, load.chiller_input)
            direct = min(available_heat - drive, load.direct_input)

        if self.advanced:
            # The existing hourly bank scales its requested output and auxiliary
            # pump power together when generator heat is limited.
            drive = min(drive, load.chiller_input)
            fraction = drive / load.chiller_input if load.chiller_input > 0 else 0.
            cooling = load.cooling * fraction
            self.pump_mw[hour] = load.pump * fraction * runtime
        else:
            cooling = min(self.capacity, drive * self.efficiency * self.cop)
        self.plant.direct_heat_input.value[hour] = direct * runtime
        self.plant.chiller_heat_input.value[hour] = drive * runtime
        return direct * self.efficiency * runtime, cooling * runtime
