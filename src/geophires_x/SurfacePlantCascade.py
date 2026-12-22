"""ORC topping plant with an input-defined downstream brine circuit."""

import numpy as np

from .CascadeComponents import HeatExchanger, ReinjectionCheck, SubcriticalORC
from .CascadeAbsorptionChiller import AbsorptionChiller
from .CascadeEconomics import CascadeEconomics
from .OptionList import DispatchDemandSource, EndUseOptions, OperatingMode, PlantType
from .Parameter import OutputParameter
from .SurfacePlant import SurfacePlant
from .Units import EnergyFrequencyUnit, Units, TemperatureUnit
from .WaterCascade import WaterCascade


class SurfacePlantCascade(SurfacePlant):
    def __init__(self, model):
        super().__init__(model)
        self.plant_type.value = PlantType.CASCADE
        self.enduse_option.value = EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT

    def validate_configuration(self):
        if self.enduse_option.value not in (EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT,
                                            EndUseOptions.COGENERATION_TOPPING_EXTRA_ELECTRICITY):
            raise ValueError("The ORC cascade requires a topping-cycle End-Use Option (31 or 32)")
        if self.operating_mode.value == OperatingMode.DISPATCHABLE:
            if self.dispatch_demand_source.value != DispatchDemandSource.ANNUAL_ELECTRICITY_DEMAND:
                raise ValueError("The ORC cascade follows Annual Electricity Demand")
            if self.tess_enabled.value:
                raise ValueError("For hot storage in a cascade, declare a HotBrineStorage component and leave TESS Enabled off")

    def install(self, model, sample_count):
        self.circuit = WaterCascade(model)
        components = self.circuit.components
        orcs = [name for name, unit in components.items() if isinstance(unit, SubcriticalORC)]
        checks = [name for name, unit in components.items() if isinstance(unit, ReinjectionCheck)]
        if len(orcs) != 1 or len(checks) != 1:
            raise ValueError("The topping cascade requires one SubcriticalORC and one ReinjectionCheck")
        self.orc, self.check = orcs[0], checks[0]
        orc = components[self.orc]
        self.hot_tank = self.circuit.hot_tank
        scheduled_load = any(components[name].start_hour.Provided or components[name].end_hour.Provided
                             for name in self.circuit.data_loops)
        self.hourly = (self.hot_tank is not None or orc.meter_startups or orc.meter_shutdowns or orc.timed_bypass
                       or bool(self.circuit.storage_loops) or scheduled_load)
        if self.hourly:
            sample_count = 8760 * self.plant_lifetime.value
        self.well_schedule_circuit = None
        if (self.operating_mode.value == OperatingMode.DISPATCHABLE and self.circuit.storage_loops
                and (orc.minimum_inlet_temperature.Provided or orc.startup_energy.value > 0)):
            # Storage affects the onsite electrical load used to size well commands.
            # Keep its no-bypass inventory separate from delivered energy and sales.
            self.well_schedule_circuit = WaterCascade(model)
        supply = self.circuit.source
        if self.hot_tank:
            tank = self.hot_tank.name
            supply = f"{tank}.plant_supply"
            if self.circuit.connections[self.check]["brine_in"] != f"{tank}.injection_out":
                raise ValueError(f"Connect the reinjection check to {tank}.injection_out")
            self.return_component, self.return_port = self.circuit.connections[tank]["plant_return"].split(".")
        if self.circuit.connections[self.orc]["brine_in"] != supply:
            raise ValueError(f"Connect the topping ORC inlet to {supply}")
        self.exchangers = [name for name, unit in components.items() if isinstance(unit, HeatExchanger)]
        self.chillers = [name for name, unit in components.items() if isinstance(unit, AbsorptionChiller)]
        self.cascade_economics = CascadeEconomics(self, model)
        for unit in components.values():
            for output in unit.OutputParameterDict.values():
                if output.Name in ("Mismatch", "Startup", "Shutdown", "Within Temperature Range"):
                    output.value = np.zeros(sample_count, dtype=bool)
                elif output.UnitType == Units.TEMPERATURE:
                    output.value = np.full(sample_count, np.nan)
                else:
                    output.value = np.zeros(sample_count)

    def operating_point(self, model, temperature, total_flow, pumping_mw, ambient, hour=0, runtime=1.,
                        *, well_schedule=False, include_startup=True, include_shutdown=True, injection_flow=0.,
                        control_temperature_c=None):
        circuit = self.well_schedule_circuit if well_schedule and self.well_schedule_circuit else self.circuit
        results = circuit.evaluate(total_flow, temperature, ambient, pumping_mw=pumping_mw, hour=hour,
                                   runtime=runtime, apply_orc_bypass=not well_schedule,
                                   include_startup=include_startup and not well_schedule,
                                   include_shutdown=include_shutdown and not well_schedule, injection_flow=injection_flow,
                                   control_temperature_c=control_temperature_c)
        power = results[self.orc].outputs
        net = power["Gross Electricity"] - pumping_mw - power["Startup Power"] - power["Shutdown Power"]
        internal_use = sum(results[name].outputs["Electricity Consumed"] for name in self.circuit.data_loops)
        deviation = results[self.check].outputs["Temperature Deviation"]
        specified = model.wellbores.Tinj.value
        # The once-through circuit uses the specified injection temperature. A hot
        # tank replaces this estimate with the enthalpy of the displaced brine.
        extracted = total_flow * model.reserv.cpwater.value * (temperature - specified) / 1e6
        return {
            "cascade_results": results,
            "gross_electricity_mw": power["Gross Electricity"],
            "net_electricity_mw": net - internal_use,
            "heat_extracted_mw": extracted,
            "heat_produced_mw": sum(results[name].outputs["Useful Heat Delivered"] for name in self.exchangers),
            "cooling_produced_mw": sum(results[name].outputs["Cooling Delivered"] for name in self.chillers),
            "reinjection_temperature_c": np.nan if deviation is None else specified + deviation,
            "plant_entering_temperature_c": temperature,
            "ambient_temperature_c": ambient,
            "availability_mj_per_kg": power["Availability"],
            "first_law_efficiency": net / power["Heat Removed"] if power["Heat Removed"] > 0 else 0.,
        }

    def hot_tank_point(self, model, well_c, max_flow, pump_mw, loop_flow, ambient, hour, runtime=1., *, well_schedule=False):
        """Balance the mixed tank and the actual plant return at independent well and loop flows."""
        def evaluate(temp, injection_flow):
            # Wells run at their available rate for the required fraction of the hour.
            pumping = pump_mw * injection_flow / max_flow if max_flow else 0.
            state = self.operating_point(model, temp, loop_flow, pumping, ambient, hour, runtime,
                                         well_schedule=well_schedule, injection_flow=injection_flow,
                                         control_temperature_c=self.hot_tank.temperature)
            state["plant_return"] = state["cascade_results"][self.return_component].outlets[self.return_port]
            state["pumping_mw"] = pumping
            return state

        return self.hot_tank.balance(evaluate, well_c, max_flow, loop_flow, model.reserv.cpwater.value,
                                     ambient, runtime)

    def record(self, index, results, runtime):
        self.circuit.components[self.orc].commit(results[self.orc], runtime)
        self.circuit.commit_storage(results)
        if self.hot_tank:
            self.hot_tank.commit(results[self.hot_tank.name])
        for name, result in results.items():
            for key, output in self.circuit.components[name].OutputParameterDict.items():
                value = result.outputs[key]
                if output.UnitType == Units.POWER:
                    output.value[index] = value if self.circuit.components[name] is self.hot_tank else value * runtime
                else:
                    output.value[index] = value

    def annual_kwh(self, model, series):
        if self.hourly or self.operating_mode.value == OperatingMode.DISPATCHABLE:
            return series.reshape(-1, 8760).sum(axis=1) * 1000.
        return np.array([self.integrate_time_series_slice(series, year, model.economics.timestepsperyear.value,
                                                         self.utilization_factor.value)
                         for year in range(self.plant_lifetime.value)])

    def meter_grid(self, model, net_mw):
        self.grid_export_kwh = self.annual_kwh(model, np.maximum(net_mw, 0.))
        self.grid_import_kwh = self.annual_kwh(model, np.maximum(-net_mw, 0.))

    def finish(self, model):
        orc = self.circuit.components[self.orc]

        def annual_transition(event):
            count = orc.OutputParameterDict[event].value.reshape(-1, 8760).sum(axis=1)
            mwh = self.annual_kwh(model, orc.OutputParameterDict[f"{event} Power"].value) / 1000.
            label = f"Cascade {self.orc} Annual {event}s"
            self.OutputParameterDict[label] = OutputParameter(label, value=count.tolist())
            label = f"Cascade {self.orc} Annual {event} Electricity"
            self.OutputParameterDict[label] = OutputParameter(
                label, value=mwh, UnitType=Units.ENERGYFREQUENCY,
                CurrentUnits=EnergyFrequencyUnit.MWhPERYEAR, PreferredUnits=EnergyFrequencyUnit.MWhPERYEAR)
            return count, mwh

        if orc.meter_startups:
            self.annual_orc_starts, self.annual_startup_mwh = annual_transition("Startup")
        if orc.meter_shutdowns:
            self.annual_orc_shutdowns, self.annual_shutdown_mwh = annual_transition("Shutdown")
        if orc.minimum_inlet_temperature.Provided:
            self.OutputParameterDict[f"Cascade {self.orc} Bypass Flow Rate"] = orc.OutputParameterDict["Bypass Flow Rate"]
        if self.operating_mode.value == OperatingMode.DISPATCHABLE:
            self.meter_grid(model, self.NetElectricityProduced.value)
        outputs = self.circuit.components[self.check].OutputParameterDict
        mismatch = outputs["Mismatch"].value
        self.mismatch_count = int(np.count_nonzero(mismatch))
        flowing = outputs["Temperature Deviation"].value
        flowing = flowing[np.isfinite(flowing)]
        self.return_range_c = None
        if flowing.size:
            specified = model.wellbores.Tinj.value
            self.return_range_c = (specified + flowing.min(), specified + flowing.max())
        if np.any(mismatch):
            deviations = outputs["Temperature Deviation"].value[mismatch]
            model.logger.warning("Cascade reinjection mismatch at %d operating points: %.2f to %.2f K "
                                 "relative to specified %.2f degC", len(deviations), deviations.min(),
                                 deviations.max(), model.wellbores.Tinj.value)
        self.annual_heat_kwh = {}
        self.annual_cooling_kwh = {}
        self.annual_dc_electricity_kwh = {}
        products = [(name, "Useful Heat Delivered", self.annual_heat_kwh) for name in self.exchangers]
        products.extend((name, "Cooling Delivered", self.annual_cooling_kwh) for name in self.chillers)
        products.extend((name, "Electricity Consumed", self.annual_dc_electricity_kwh) for name in self.circuit.data_loops)
        for name, product, deliveries in products:
            series = self.circuit.components[name].OutputParameterDict[product].value
            annual = self.annual_kwh(model, series)
            deliveries[name] = annual
            label = f"Cascade {name} Annual {product}"
            self.OutputParameterDict[label] = OutputParameter(
                label, value=annual, UnitType=Units.ENERGYFREQUENCY,
                CurrentUnits=EnergyFrequencyUnit.KWhPERYEAR, PreferredUnits=EnergyFrequencyUnit.KWhPERYEAR,
            )
        temperatures = [(name, "Achieved Chilled Water Supply Temperature") for name in self.chillers]
        temperatures.extend((name, "Warm Return Temperature") for name in self.circuit.data_loops)
        for name, label in temperatures:
            series = self.circuit.components[name].OutputParameterDict[label].value
            key = f"Cascade {name} {label}"
            self.OutputParameterDict[key] = OutputParameter(
                key, value=[float(t) if np.isfinite(t) else None for t in series],
                UnitType=Units.TEMPERATURE, PreferredUnits=TemperatureUnit.CELSIUS, CurrentUnits=TemperatureUnit.CELSIUS)
        label = "Cascade Reinjection Mismatch Count"
        self.OutputParameterDict[label] = OutputParameter(label, value=self.mismatch_count)
        tanks = [loop[0] for loop in self.circuit.storage_loops.values()]
        if self.hot_tank:
            tanks.append(self.hot_tank)
        for tank in tanks:
            for key, output in tank.OutputParameterDict.items():
                label = f"Cascade {tank.name} {key}"
                if key == "Within Temperature Range":
                    self.OutputParameterDict[label] = OutputParameter(label, value=output.value.tolist(), UnitType=Units.NONE)
                elif key == "Plant Return Temperature":
                    self.OutputParameterDict[label] = OutputParameter(
                        label, value=[float(t) if np.isfinite(t) else None for t in output.value],
                        UnitType=Units.TEMPERATURE, CurrentUnits=TemperatureUnit.CELSIUS, PreferredUnits=TemperatureUnit.CELSIUS)
                else:
                    self.OutputParameterDict[label] = output

    def Calculate(self, model):
        wells = model.wellbores
        temperatures = wells.ProducedTemperature.value
        count = len(temperatures)
        self.install(model, count)
        flow = np.broadcast_to(wells.nprod.value * wells.operating_flow_rate, (count,))
        pumping = np.broadcast_to(wells.PumpingPower.value, (count,))
        runtime = 1.
        if self.hourly:
            # Keep the well/reservoir reporting grid; storage and metered energy use hourly intervals.
            native_years = model.reserv.timevector.value
            count = self.plant_lifetime.value * 8760
            years = (np.arange(count) + 0.5) / 8760.
            temperatures, flow, pumping = [np.interp(years, native_years, series)
                                           for series in (temperatures, flow, pumping)]
            runtime = self.utilization_factor.value
        ambient = np.broadcast_to(self.ambient_temperature_profile(model, count), (count,))
        fields = {
            "gross_electricity_mw": self.ElectricityProduced, "net_electricity_mw": self.NetElectricityProduced,
            "heat_extracted_mw": self.HeatExtracted, "heat_produced_mw": self.HeatProduced,
            "availability_mj_per_kg": self.Availability, "first_law_efficiency": self.FirstLawEfficiency,
        }
        for output in fields.values():
            output.value = np.empty(count)
        self.TenteringPP.value = np.array(wells.ProducedTemperature.value)
        if self.hot_tank:
            fields["plant_entering_temperature_c"] = self.TenteringPP
            self.TenteringPP.value = np.empty(count)
        for index, temperature in enumerate(temperatures):
            if self.hot_tank:
                state = self.hot_tank_point(model, temperature, flow[index] * runtime, pumping[index],
                                            self.hot_tank.loop_flow.value, ambient[index], index, runtime)
                # The native baseload integrator applies utilization to on-stream MW.
                state["heat_extracted_mw"] = state["heat_extracted_mw"] / runtime if runtime else 0.
                pumping[index] = state["pumping_mw"]
            else:
                state = self.operating_point(model, temperature, flow[index], pumping[index], ambient[index], index, runtime)
            self.record(index, state["cascade_results"], runtime)
            for key, output in fields.items():
                output.value[index] = state[key]
        self.meter_grid(model, self.NetElectricityProduced.value * runtime)
        if self.hourly:
            for annual, series in [(self.HeatkWhExtracted, self.HeatExtracted.value), (self.PumpingkWh, pumping),
                                   (self.TotalkWhProduced, self.ElectricityProduced.value),
                                   (self.NetkWhProduced, self.NetElectricityProduced.value),
                                   (self.HeatkWhProduced, self.HeatProduced.value)]:
                annual.value = series.reshape(-1, 8760).sum(axis=1) * runtime * 1000.
            # Downsample interval means for the native surface report. Taking
            # instantaneous samples can alias a daily load entirely into its off hours.
            boundaries = np.linspace(0, count, len(native_years) + 1)
            for output in fields.values():
                integral = np.r_[0., np.cumsum(output.value)]
                output.value = np.diff(np.interp(boundaries, np.arange(count + 1), integral)) / np.diff(boundaries)
        else:
            (self.HeatkWhExtracted.value, self.PumpingkWh.value, self.TotalkWhProduced.value,
             self.NetkWhProduced.value, self.HeatkWhProduced.value) = self.annual_electricity_pumping_power(
                self.plant_lifetime.value, self.enduse_option.value, self.HeatExtracted.value,
                model.economics.timestepsperyear.value, self.utilization_factor.value, wells.PumpingPower.value,
                self.ElectricityProduced.value, self.NetElectricityProduced.value, self.HeatProduced.value)
        self.RemainingReservoirHeatContent.value = self.remaining_reservoir_heat_content(
            model.reserv.InitialReservoirHeatContent.value, self.HeatkWhExtracted.value)
        self._calculate_derived_outputs(model)
        self.finish(model)
