"""ORC-powered facility with a closed chilled-water and heat recovery circuit."""

from dataclasses import replace

from .CascadeComponents import ComponentResult, WaterComponent, WaterStream
from .Parameter import OutputParameter
from .Units import FlowRateUnit, PowerUnit, TemperatureUnit, TimeUnit, Units


class DataCenter(WaterComponent):
    variable_om_output = "Electricity Consumed"
    inlets = ("electricity_in", "chilled_water_in")
    outlets = ("warm_water_out",)

    def __init__(self, name, reservoir, wellbores):
        super().__init__(name, reservoir, wellbores)
        self.request = self.add_parameter("Requested Electrical Load", 1.764, Units.POWER, PowerUnit.MW, Min=0.)
        self.start_hour = self.add_parameter("Daily Operating Start Hour", 0., Units.TIME, TimeUnit.HOUR, Min=0., Max=24.)
        self.end_hour = self.add_parameter("Daily Operating End Hour Exclusive", 24., Units.TIME, TimeUnit.HOUR, Min=0., Max=24.)
        self.flow = self.add_parameter("Circulating Water Flow", 84., Units.FLOWRATE, FlowRateUnit.KGPERSEC, Min=0.)
        self.max_supply = self.add_parameter("Maximum Supply Water Temperature", 7., Units.TEMPERATURE,
                                             TemperatureUnit.CELSIUS, Min=0.)
        self.max_return = self.add_parameter("Maximum Return Water Temperature", 12., Units.TEMPERATURE,
                                             TemperatureUnit.CELSIUS, Min=0.)
        for key in ("Electricity Consumed", "Unserved Electrical Load", "Heat Added to Water"):
            self.OutputParameterDict[key] = OutputParameter(
                key, UnitType=Units.POWER, PreferredUnits=PowerUnit.MW, CurrentUnits=PowerUnit.MW)
        self.OutputParameterDict["Warm Return Temperature"] = OutputParameter(
            "Warm Return Temperature", UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS, CurrentUnits=TemperatureUnit.CELSIUS)

    def Calculate(self, inlets, ambient_temperature_c=None):
        water = inlets["chilled_water_in"]
        if water.fluid != "chilled water":
            raise ValueError(f"{self.name} requires chilled water")
        heat_capacity = water.flow_kg_s * water.cp_j_kg_k / 1e6
        served = 0.
        warm = water
        if heat_capacity and water.temperature_c <= self.max_supply.value + 1.e-9:
            served = min(self.request.value, max(0., inlets["electricity_in"]),
                         heat_capacity * max(0., self.max_return.value - water.temperature_c))
            warm = replace(water, temperature_c=water.temperature_c + served / heat_capacity)
        return ComponentResult({"warm_water_out": warm}, {
            "Electricity Consumed": served, "Unserved Electrical Load": self.request.value - served,
            "Heat Added to Water": served, "Warm Return Temperature": warm.temperature_c,
        })

    def is_scheduled(self, hour):
        local = hour % 24
        if self.start_hour.value > self.end_hour.value:
            return local >= self.start_hour.value or local < self.end_hour.value
        return self.start_hour.value <= local < self.end_hour.value

    def balance_loop(self, brine, electricity_mw, chiller, recovery, hour=0):
        """Find an operating point shared by the three pieces of equipment.

        Walk backwards through the two coolers to bound the warm return that
        can deliver an acceptable supply. Heat removable at that return bounds
        the electrical load. For part load find the coldest balanced return.
        """
        flow = self.flow.value
        cp = 4200.  # Same liquid-water convention as the fixed chilled-water customer.
        capacity_rate = flow * cp / 1e6
        load = self.request.value if self.is_scheduled(hour) else 0.
        requested = min(load, max(0., electricity_mw))
        cooling = chiller.available_cooling_mw(brine)
        served = 0.
        warm_c = None
        if capacity_rate and requested:
            chiller_in_limit = self.max_supply.value
            if chiller.setpoint.value <= chiller_in_limit:
                chiller_in_limit += cooling / capacity_rate
            upper = self.max_return.value
            if recovery.target.value > chiller_in_limit:
                upper = min(upper, chiller_in_limit)
            elif recovery.capacity.Provided:
                upper = min(upper, chiller_in_limit + recovery.capacity.value / capacity_rate)

            recovered = recovery.duty_mw(upper, capacity_rate)
            chiller_demand = max(0., capacity_rate * (upper - chiller.setpoint.value) - recovered)
            served = min(requested, recovered + min(cooling, chiller_demand))
            if served > 0:
                # A supply at the chiller setpoint needs this return temperature.
                warm_c = chiller.setpoint.value + served / capacity_rate
                if served > cooling:
                    # Recovery must remove at least the duty beyond the chiller rating.
                    warm_c = max(warm_c, recovery.target.value + (served - cooling) / capacity_rate)
                if recovered >= served:
                    # A colder recovery customer can carry the entire load itself.
                    warm_c = min(warm_c, recovery.target.value + served / capacity_rate)

        warm = WaterStream(flow if served else 0., warm_c, cp, "chilled water")
        recovered = recovery.Calculate({"water_in": warm})
        chilled = chiller.Calculate({"driving_brine_in": brine,
                                     "chilled_water_return": recovered.outlets["water_out"]})
        facility = self.Calculate({"electricity_in": served,
                                   "chilled_water_in": chilled.outlets["chilled_water_supply"]})
        facility.outputs["Unserved Electrical Load"] = load - facility.outputs["Electricity Consumed"]
        return {self.name: facility, recovery.name: recovered, chiller.name: chilled}
