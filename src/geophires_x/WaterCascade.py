"""Compile and evaluate the once-through water circuit of a surface plant."""

from __future__ import annotations

from math import isclose

from .CascadeAbsorptionChiller import AbsorptionChiller, ChilledWaterLoad
from .CascadeDataCenter import DataCenter
from .CascadeHotBrineStorage import HotBrineStorage
from .CascadeChilledWaterStorage import ChilledWaterStorage, ColdWaterHeader, ReturnWaterHeader
from .CascadeComponents import FixedSplitter, HeatExchanger, Mixer, ReinjectionCheck, SubcriticalORC, WaterStream


WATER_COMPONENT_TYPES = {
    cls.__name__: cls for cls in (SubcriticalORC, FixedSplitter, HeatExchanger, Mixer, ReinjectionCheck,
                                  AbsorptionChiller, ChilledWaterLoad, DataCenter, ChilledWaterStorage, HotBrineStorage)
}


class WaterCascade:
    """Install components after reservoir and wellbore initialization.

    Both baseload samples and dispatch trials can evaluate the same circuit.
    Results belong to the caller until it accepts the operating point.
    """

    source = "production.brine_out"
    electricity = "plant.electricity_available"

    def __init__(self, model, component_types=None):
        registry = WATER_COMPONENT_TYPES if component_types is None else component_types
        self.components = {}
        self.connections = {}
        self.reservoir = model.reserv
        entries = model.InputParameters
        for key, entry in entries.items():
            if not key.startswith("Component."):
                continue
            name = key[len("Component."):]
            if not name.isidentifier() or name in ("production", "plant"):
                raise ValueError(f"Invalid cascade instance name: {name}")
            factory = registry.get(entry.sValue)
            if entry.sValue == "WaterHeader":
                factory = ColdWaterHeader if f"Connect.{name}.from_chiller" in entries else ReturnWaterHeader
            if factory is None:
                raise ValueError(f"Unknown water component type for {name}: {entry.sValue}")
            self.components[name] = factory(name, model.reserv, model.wellbores)
            self.connections[name] = {}
        if not self.components:
            raise ValueError("A water cascade requires at least one component")

        parameters = {name: {} for name in self.components}
        available = {self.source}
        self.data_loops = {}
        self.storage_loops = {}
        if any(isinstance(unit, DataCenter) for unit in self.components.values()):
            available.add(self.electricity)
        for name, component in self.components.items():
            available.update(f"{name}.{port}" for port in component.outlets)
        used = set()
        for key, entry in entries.items():
            group, _, address = key.partition(".")
            if group not in ("Parameter", "Connect"):
                continue
            name, _, field = address.partition(".")
            if name not in self.components:
                raise ValueError(f"Unknown component in {key}")
            if group == "Parameter":
                parameters[name][field] = entry
                continue
            if field not in self.components[name].inlets:
                raise ValueError(f"Unknown water inlet: {address}")
            source = entry.sValue
            if source not in available:
                raise ValueError(f"Unknown water outlet {source} for {address}")
            if source in used:
                raise ValueError(f"{source} is already connected; use a splitter to divide flow")
            self.connections[name][field] = source
            used.add(source)
        for name, component in self.components.items():
            missing = set(component.inlets) - self.connections[name].keys()
            if missing:
                raise ValueError(f"Missing water connections on {name}: {sorted(missing)}")
            component.read_parameters(model, parameters[name])
        self.order = []
        ready_ports = {self.source}
        self.boundaries = {name: unit for name, unit in self.components.items() if unit.boundary_outlets}
        for name, unit in self.boundaries.items():
            ready_ports.update(f"{name}.{port}" for port in unit.boundary_outlets)
        pending = dict(self.components)
        needs = {name: set(links.values()) for name, links in self.connections.items()}
        produces = {name: {f"{name}.{port}" for port in unit.outlets} for name, unit in pending.items()}
        tanks = [unit for unit in self.components.values() if isinstance(unit, HotBrineStorage)]
        if len(tanks) > 1:
            raise ValueError("Only one geothermal hot brine tank may control the production wells")
        self.hot_tank = tanks[0] if tanks else None
        if self.hot_tank:
            name = self.hot_tank.name
            if self.connections[name]["well_in"] != self.source:
                raise ValueError(f"Connect {name}.well_in to production.brine_out")
            # The tank supplies the downstream loop at the trial mixed temperature.
            # Its return closes the mass and energy balance after graph evaluation.
            ready_ports.update(produces[name])
            del pending[name]
        for name, dc in self.components.items():
            if not isinstance(dc, DataCenter):
                continue
            links = self.connections[name]
            cold = self.components.get(links["chilled_water_in"].split(".")[0])
            supply = links["chilled_water_in"]
            if isinstance(cold, ColdWaterHeader):
                supply = self.connections[cold.name]["from_chiller"]
            chiller_name = supply.split(".")[0]
            chiller = self.components.get(chiller_name)
            if (links["electricity_in"] != self.electricity or not isinstance(chiller, AbsorptionChiller)
                    or supply != f"{chiller_name}.chilled_water_supply"):
                raise ValueError(f"{name} needs plant.electricity_available and a chiller supply")
            chiller_links = self.connections[chiller_name]
            return_source = chiller_links["chilled_water_return"]
            members = []
            if isinstance(cold, ColdWaterHeader):
                warm = self.components.get(return_source.split(".")[0])
                tank = self.components.get(self.connections[cold.name]["from_tank"].split(".")[0])
                if not isinstance(warm, ReturnWaterHeader) or not isinstance(tank, ChilledWaterStorage):
                    raise ValueError(f"{name} requires a return header and a chilled-water tank")
                expected = {
                    name: {"chilled_water_in": f"{cold.name}.to_dc"},
                    cold.name: {"from_tank": f"{tank.name}.cold_out"},
                    warm.name: {"from_tank": f"{tank.name}.warm_out"},
                    tank.name: {"cold_in": f"{cold.name}.to_tank", "warm_in": f"{warm.name}.to_tank"},
                    chiller_name: {"chilled_water_return": f"{warm.name}.to_chiller"},
                }
                for member, ports in expected.items():
                    for port, source in ports.items():
                        if self.connections[member][port] != source:
                            raise ValueError(f"Connect {member}.{port} to {source} for parallel tank operation")
                if not isclose(tank.cold.value, chiller.setpoint.value, abs_tol=1.e-9):
                    raise ValueError("The directly charged tank cold layer must match the chiller supply setpoint")
                return_source = self.connections[warm.name]["from_dc"]
                self.storage_loops[name] = tank, cold, warm
                members.extend((tank.name, cold.name, warm.name))
            recovery_name = return_source.split(".")[0]
            recovery = self.components.get(recovery_name)
            if (not isinstance(recovery, HeatExchanger) or return_source != f"{recovery_name}.water_out"
                    or self.connections[recovery_name]["water_in"] != f"{name}.warm_water_out"):
                raise ValueError(f"Connect {name}'s warm return through a recovery exchanger to {chiller_name}")
            generators = [key for key, unit in self.components.items() if isinstance(unit, SubcriticalORC)]
            if len(generators) != 1:
                raise ValueError("The data center requires one ORC supplying plant.electricity_available")
            produces[generators[0]].add(self.electricity)
            self.data_loops[name] = (chiller, recovery)
            needs[name] = {self.electricity, chiller_links["driving_brine_in"]}
            for member in (chiller_name, recovery_name, *members):
                produces[name].update(produces[member])
                del pending[member]
        while pending:
            ready = [name for name in pending if ready_ports.issuperset(needs[name])]
            if not ready:
                raise ValueError(f"Cycle in once-through water circuit: {', '.join(pending)}")
            for name in ready:
                ready_ports.update(produces[name])
                del pending[name]
            self.order.extend(ready)
        if available != used:
            raise ValueError(f"Unconnected water outlets: {sorted(available - used)}")

    def commit_storage(self, results):
        for tank, _, _ in self.storage_loops.values():
            tank.commit(results[tank.name])

    def evaluate(self, flow_kg_s, temperature_c, ambient_temperature_c=None, pumping_mw=0., hour=0, runtime=1.,
                 *, apply_orc_bypass=True, include_startup=True, include_shutdown=True, injection_flow=0., control_temperature_c=None):
        """Return fresh per-instance results at the supplied wellhead conditions."""
        streams = {self.source: WaterStream(flow_kg_s, temperature_c, self.reservoir.cpwater.value)}
        if self.hot_tank:
            streams[f"{self.hot_tank.name}.plant_supply"] = streams[self.source]
            streams[f"{self.hot_tank.name}.injection_out"] = WaterStream(
                injection_flow, temperature_c, self.reservoir.cpwater.value)
        for name, unit in self.boundaries.items():
            for port, stream in unit.boundary_streams(flow_kg_s > 0).items():
                streams[f"{name}.{port}"] = stream
        results = {}
        for name in self.order:
            component = self.components[name]
            if name in self.data_loops:
                chiller, recovery = self.data_loops[name]
                brine = streams[self.connections[chiller.name]["driving_brine_in"]]
                if name in self.storage_loops:
                    tank, cold, warm = self.storage_loops[name]
                    balanced = tank.balance(component, brine, streams[self.electricity], chiller, recovery,
                                            cold, warm, hour, runtime)
                else:
                    balanced = component.balance_loop(brine, streams[self.electricity], chiller, recovery, hour)
                for member, result in balanced.items():
                    streams.update({f"{member}.{port}": stream for port, stream in result.outlets.items()})
                results.update(balanced)
                continue
            inlets = {port: streams[source] for port, source in self.connections[name].items()}
            if isinstance(component, SubcriticalORC):
                result = component.Calculate(inlets, ambient_temperature_c, apply_bypass=apply_orc_bypass,
                                             include_startup=include_startup, include_shutdown=include_shutdown, runtime=runtime,
                                             control_temperature_c=control_temperature_c)
            else:
                result = component.Calculate(inlets, ambient_temperature_c=ambient_temperature_c)
            if self.data_loops and isinstance(component, SubcriticalORC):
                power = result.outputs
                streams[self.electricity] = max(
                    0., power["Gross Electricity"] - pumping_mw - power["Startup Power"] - power["Shutdown Power"])
            for port in self.components[name].boundary_outlets:
                prescribed = streams[f"{name}.{port}"]
                if not isclose(result.outlets[port].flow_kg_s, prescribed.flow_kg_s, abs_tol=1.e-10):
                    raise ValueError(f"{name}.{port} return flow does not match its connected supply")
            streams.update({f"{name}.{port}": stream for port, stream in result.outlets.items()})
            results[name] = result
        return results
