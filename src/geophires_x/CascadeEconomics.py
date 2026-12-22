"""Component costs and external sales for an installed surface plant cascade."""

from dataclasses import dataclass

import numpy as np

from .CascadeAbsorptionChiller import ChilledWaterLoad
from .CascadeComponents import monetary_value
from .Parameter import OutputParameter
from .Units import CurrencyFrequencyUnit, CurrencyUnit, EnergyCostUnit, EnergyFrequencyUnit, Units


@dataclass(frozen=True)
class Export:
    source: str
    product: str
    price_usd_mwh: float


class CascadeEconomics:
    def __init__(self, plant, model):
        units = plant.circuit.components
        sources = {"plant.net_electricity": "electricity"}
        sources.update({f"{name}.useful_heat": "heat" for name in plant.exchangers})
        sources.update({f"{name}.cooling_received": "cooling" for name, unit in units.items()
                        if isinstance(unit, ChilledWaterLoad)})
        entries = model.InputParameters
        self.exports = {}
        used = set()
        for key, entry in entries.items():
            if not key.startswith("Export."):
                continue
            name = key.removeprefix("Export.")
            source = entry.sValue
            if not name.isidentifier() or source not in sources:
                raise ValueError(f"Invalid external sale {key}: {source}. Available meters: {', '.join(sources)}")
            if source in used:
                raise ValueError(f"Export meter {source} is already sold")
            if f"Price.{name}" not in entries:
                raise ValueError(f"{key} requires Price.{name} (USD/MWh)")
            price = monetary_value(entries[f"Price.{name}"], EnergyCostUnit.DOLLARSPERMWH)
            self.exports[name] = Export(source, sources[source], price)
            used.add(source)
        for key in entries:
            if key.startswith("Price.") and key.removeprefix("Price.") not in self.exports:
                raise ValueError(f"{key} requires a matching export")

        # Bypass can turn a grid exporter into a pumping load within a year.
        orc = units[plant.orc]
        self.meters_grid_separately = (plant.hot_tank is not None or bool(self.exports) or orc.minimum_inlet_temperature.Provided
                                       or orc.meter_startups or orc.meter_shutdowns)
        self.has_capex = any(unit.capex.Provided for unit in units.values())
        self.has_om = any(unit.fixed_om.Provided or (unit.variable_om_output and unit.variable_om.Provided)
                          for unit in units.values())
        for enabled, aggregate in ((self.has_capex, model.economics.ccplantfixed),
                                   (self.has_capex, model.economics.totalcapcost),
                                   (self.has_om, model.economics.oamplantfixed),
                                   (self.has_om, model.economics.oamtotalfixed)):
            if enabled and aggregate.Valid:
                raise ValueError(f"Choose either component costs or {aggregate.Name}")

    def calculate(self, model):
        """Meter accepted operating results once per year, after dispatch demand capping."""
        plant = model.surfaceplant
        years = plant.plant_lifetime.value
        self.capex = 0.
        self.fixed_om = 0.
        self.variable_om = np.zeros(years)
        self.component_variable_om = {}
        self.export_mwh = {}
        self.sales_musd = {}
        self.product_sales = {product: np.zeros(years) for product in ("electricity", "heat", "cooling")}
        self.product_mwh = {product: np.zeros(years) for product in self.product_sales}

        def publish(label, value, unit_type, unit):
            model.economics.OutputParameterDict[label] = OutputParameter(
                label, value=value, UnitType=unit_type, CurrentUnits=unit, PreferredUnits=unit)

        for name, component in plant.circuit.components.items():
            self.capex += component.capex.value
            self.fixed_om += component.fixed_om.value
            variable = np.zeros(years)
            if component.variable_om_output and component.variable_om.value:
                series = component.OutputParameterDict[component.variable_om_output].value
                variable = plant.annual_kwh(model, series) * component.variable_om.value / 1e9
            if name == plant.orc and component.meter_startups:
                self.startup_cost_musd = plant.annual_orc_starts * component.startup_cost.value / 1e6
                variable += self.startup_cost_musd
                publish(f"Cascade {name} Annual Startup Cost", self.startup_cost_musd,
                        Units.CURRENCYFREQUENCY, CurrencyFrequencyUnit.MDOLLARSPERYEAR)
            if name == plant.orc and component.meter_shutdowns:
                self.shutdown_cost_musd = plant.annual_orc_shutdowns * component.shutdown_cost.value / 1e6
                variable += self.shutdown_cost_musd
                publish(f"Cascade {name} Annual Shutdown Cost", self.shutdown_cost_musd,
                        Units.CURRENCYFREQUENCY, CurrencyFrequencyUnit.MDOLLARSPERYEAR)
            self.component_variable_om[name] = variable
            self.variable_om += variable
            if self.has_capex:
                publish(f"Cascade {name} Installed Capital Cost", component.capex.value, Units.CURRENCY, CurrencyUnit.MDOLLARS)
            if self.has_om:
                publish(f"Cascade {name} Annual Operating Cost", component.fixed_om.value + variable,
                        Units.CURRENCYFREQUENCY, CurrencyFrequencyUnit.MDOLLARSPERYEAR)

        for name, export in self.exports.items():
            component = export.source.split(".")[0]
            if export.product == "electricity":
                kwh = plant.grid_export_kwh
            elif export.product == "heat":
                kwh = plant.annual_heat_kwh[component]
            else:
                kwh = plant.annual_kwh(model, plant.circuit.components[component].OutputParameterDict["Cooling Received"].value)
            mwh = kwh / 1000.
            revenue = mwh * export.price_usd_mwh / 1e6
            self.export_mwh[name] = mwh
            self.sales_musd[name] = revenue
            self.product_mwh[export.product] += mwh
            self.product_sales[export.product] += revenue
            publish(f"Cascade Export {name} Delivery", mwh, Units.ENERGYFREQUENCY, EnergyFrequencyUnit.MWhPERYEAR)
            publish(f"Cascade Export {name} Revenue", revenue, Units.CURRENCYFREQUENCY, CurrencyFrequencyUnit.MDOLLARSPERYEAR)
