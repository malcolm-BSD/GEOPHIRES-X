import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geophires_x.Dispatch import DemandProfileFactory
from geophires_x.Dispatch import build_dispatch_summary_json
from geophires_x.DispatchReporting import dispatch_profile_columns
from geophires_x.DispatchReporting import dispatch_profile_row
from geophires_x.Model import Model
from geophires_x.OptionList import DispatchDemandSource
from geophires_x.OutputsUtils import heat_allocation_profile
from geophires_x_schema_generator import GeophiresXSchemaGenerator

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CAMPUS = EXAMPLES / "example_campus_heating_cooling_dispatch.txt"


class DispatchEconomicsTestCase(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def demand_file(self, product, values):
        path = self.directory / f"{product}.csv"
        with path.open("w", encoding="utf-8") as output:
            output.write("Time (hour),Demand (kWh)\n")
            for hour, value in enumerate(values):
                output.write(f"{hour},{value}\n")
        return path

    def model(self, heat=(1000, 0), cooling=(400, 400), **parameters):
        # Use the shipped campus case with small loads whose sales can be checked by hand.
        overrides = {
            "Annual Heat Demand": None,
            "Annual Cooling Demand": None,
            "Dispatch Follow Both Thermal Demands": False,
            "Heat Allocation to Chiller": 60,
            "Number of Production Wells": 3,
            "Number of Injection Wells": 3,
            **parameters,
        }
        for name, values in (("Annual Heat Demand", heat), ("Annual Cooling Demand", cooling)):
            if values is not None:
                overrides[name] = self.demand_file(name, values)
        lines = [line for line in CAMPUS.read_text().splitlines() if line.split(",")[0] not in overrides]
        lines.extend(f"{name}, {value}" for name, value in overrides.items() if value is not None)
        path = self.directory / "campus.txt"
        path.write_text("\n".join(lines), encoding="utf-8")
        model = Model(enable_geophires_logging_config=False, input_file=path)
        model.read_parameters()
        return model

    def test_metered_sales_royalties_and_cash_flow_through_final_year(self):
        for economic_model in (1, 2, 3):
            with self.subTest(economic_model=economic_model):
                model = self.model(
                    **{
                        "Economic Model": economic_model,
                        "Dispatch Analysis Start Year": 2,
                        "Dispatch Analysis End Year": 3,
                        "Royalty Rate": None,
                        "Royalty Rate Schedule": ".02, .04, .06",
                    }
                )
                model.Calculate()
                plant, econ, report = model.surfaceplant, model.economics, model.dispatch_results
                # 4380 hours/year sell 1000 kWh heat and 400 kWh cooling; the other hours are shut in.
                heat, cooling = 4380 * 1000, 4380 * 400
                np.testing.assert_allclose(plant.HeatkWhProduced.value, [heat] * 3)
                np.testing.assert_allclose(plant.cooling_kWh_Produced.value, [cooling] * 3)
                operating = slice(plant.construction_years.value, None)
                receipts = (heat * 0.04 + cooling * 0.06) / 1e6
                np.testing.assert_allclose(econ.HeatRevenue.value[operating], heat * 0.04 / 1e6)
                np.testing.assert_allclose(econ.CoolingRevenue.value[operating], cooling * 0.06 / 1e6)
                royalties = receipts * np.array([0.02, 0.04, 0.06])
                np.testing.assert_allclose(econ.annual_royalty_cost.value[operating], royalties)
                self.assertAlmostEqual(econ.royalty_holder_total_revenue.value, royalties.sum())
                np.testing.assert_allclose(econ.annual_royalty_cost.value[: operating.start], 0.0)
                pumping = plant.PumpingkWh.value * plant.electricity_cost_to_buy.value / 1e6
                # Reported annual O&M already includes the average operating royalty.
                fixed_om = econ.Coam.value - royalties.mean()
                np.testing.assert_allclose(
                    econ.TotalRevenue.value[operating], receipts - royalties - fixed_om - pumping
                )
                design_cooling_mw = report.summary_metrics["design_heat_extracted_mw"] * 0.60 * 0.70
                capex_per_mw = econ._indirect_cost_factor * econ._contingency_factor * 1000 / 3.517 * 2500 / 1e6
                self.assertAlmostEqual(econ.chillercapex.value, design_cooling_mw * capex_per_mw)
                self.assertGreater(econ.LCOH.value, 0.0)
                self.assertAlmostEqual(econ.LCOC.value / econ.LCOH.value, (0.60 / 0.40) * heat / cooling)
                self.assertEqual(report.annual_aggregates["analysis_years"], [2])
                self.assertEqual(len(report.hourly_thermal_demand), 8760)
                np.testing.assert_allclose(report.annual_aggregates["annual_curtailed_cooling_kwh"], [4380 * 650])
                np.testing.assert_allclose(report.annual_aggregates["annual_unmet_cooling_kwh"], [4380 * 400])
                columns = dispatch_profile_columns(report)
                values = dispatch_profile_row(report, 0)
                self.assertEqual(len(columns), len(values))
                row = dict(zip(columns, values))
                self.assertAlmostEqual(row["Heat Delivered (MW)"], 1.0)
                self.assertAlmostEqual(row["Cooling Delivered (MW)"], 0.4)

    def test_cooling_led_optional_heat_market(self):
        for heat, heat_kwh in ((None, 1000), ((250, 250), 250)):
            with self.subTest(heat=heat):
                model = self.model(
                    heat,
                    (1050, 0),
                    **{
                        "Dispatch Demand Source": "Annual Cooling Demand",
                        "Royalty Revenue Basis": "Heat",
                        "Plant Lifetime": 1,
                    },
                )
                model.Calculate()
                np.testing.assert_allclose(model.surfaceplant.HeatkWhProduced.value, [4380 * heat_kwh])
                np.testing.assert_allclose(model.surfaceplant.cooling_kWh_Produced.value, [4380 * 1050])
                self.assertAlmostEqual(
                    model.economics.annual_royalty_cost.value[-1] * 1e6, 4380 * heat_kwh * 0.04 * 0.04
                )

    def test_demand_beyond_one_year_repeats_without_reset_at_year_boundary(self):
        # The second year is deliberately different. The final year repeats year one.
        loads = np.repeat([500, 900], 8760)
        model = self.model(loads, None)
        model.Calculate()
        np.testing.assert_allclose(model.surfaceplant.HeatkWhProduced.value, np.array([500, 900, 500]) * 8760)

    def test_short_and_long_cycles_for_all_three_demand_sources(self):
        model = self.model()
        plant = model.surfaceplant
        for source, parameter in (
            (DispatchDemandSource.ANNUAL_HEAT_DEMAND, plant.HeatingDemand),
            (DispatchDemandSource.ANNUAL_COOLING_DEMAND, plant.CoolingDemand),
            (DispatchDemandSource.ANNUAL_ELECTRICITY_DEMAND, plant.ElectricityDemand),
        ):
            for length in (7, 8760, 9000, 20000):
                with self.subTest(source=source, length=length):
                    parameter.value = np.arange(length)
                    series = DemandProfileFactory.from_model(model, source).for_lifetime(2)
                    np.testing.assert_allclose(series, (np.arange(17520) % length) / 1000.0)

    def test_zero_allocation_to_primary_records_unmet_demand(self):
        model = self.model(**{"Heat Allocation to Chiller": 100, "Plant Lifetime": 1})
        model.Calculate()
        totals = model.dispatch_results.annual_aggregates
        np.testing.assert_allclose(totals["annual_unmet_heat_kwh"], [4380 * 1000])
        np.testing.assert_allclose(model.economics.annual_royalty_cost.value, 0.0)

    def test_royalty_on_metered_electricity_with_minimum_flow(self):
        load = self.demand_file("electricity", [1, 2])
        model = self.model(
            None,
            None,
            **{
                "Plant Lifetime": 1,
                "End-Use Option": 1,
                "Power Plant Type": 1,
                "Dispatch Demand Source": "Annual Electricity Demand",
                "Annual Electricity Demand": load,
                "Minimum Dispatch Flow Fraction": 1,
                "Minimum Dispatch Runtime Fraction": 1,
                "Starting Electricity Sale Price": 0.1,
                "Ending Electricity Sale Price": 0.1,
            },
        )
        model.Calculate()
        np.testing.assert_allclose(model.surfaceplant.NetkWhProduced.value, [3 * 4380])
        self.assertGreater(min(model.dispatch_results.hourly_geothermal_electric_output), 0.002)
        self.assertAlmostEqual(model.economics.annual_royalty_cost.value[-1] * 1e6, 3 * 4380 * 0.1 * 0.04)
        # Importing power in one hour does not reverse royalties on earlier exports.
        model.surfaceplant.NetElectricityProduced.value[0] = -10.0
        np.testing.assert_allclose(model.economics.royalty_electricity_kwh(model), [3 * 4380 - 1])

    def test_district_royalty_includes_boiler_only_when_elected(self):
        loads = np.repeat([80000, 90000], 8760)
        for basis in ("All customer heat", "Geothermal heat"):
            with self.subTest(basis=basis):
                model = self.model(loads, None, **{"Power Plant Type": 7, "District Heating Royalty Basis": basis})
                model.Calculate()
                plant, econ = model.surfaceplant, model.economics
                demand = np.array([80000, 90000, 80000]) * 8760
                geothermal = np.asarray(plant.HeatkWhProduced.value)
                boiler = np.asarray(plant.annual_ng_demand.value) * 1000
                self.assertTrue(np.all(boiler > 0))
                np.testing.assert_allclose(geothermal + boiler, demand)
                np.testing.assert_allclose(econ.HeatRevenue.value[-3:], demand * 0.04 / 1e6)
                royalty_basis = demand if basis == "All customer heat" else geothermal
                np.testing.assert_allclose(econ.annual_royalty_cost.value[-3:], royalty_basis * 0.04 * 0.04 / 1e6)

    def test_campus_delivers_twice_as_much_cooling_in_each_operating_year(self):
        model = Model(input_file=CAMPUS, enable_geophires_logging_config=False)
        model.read_parameters()
        model.Calculate()
        plant = model.surfaceplant
        self.assertTrue(np.all(plant.HeatkWhProduced.value > 0))
        np.testing.assert_allclose(plant.cooling_kWh_Produced.value, 2 * plant.HeatkWhProduced.value, rtol=1e-9)
        for product in ("heat", "cooling"):
            np.testing.assert_allclose(
                model.dispatch_results.annual_aggregates[f"annual_unmet_{product}_kwh"], 0, atol=1e-5
            )

    def test_sam_storage_project_finances_both_metered_products(self):
        model = Model(
            input_file=EXAMPLES / "campus_dispatch" / "cooling_priority_storage_sam.txt",
            enable_geophires_logging_config=False,
        )
        model.read_parameters()
        model.Calculate()
        plant, econ, dispatch = model.surfaceplant, model.economics, model.dispatch_results
        sam = econ.sam_economics_calculations
        sales = {source.name: source for source in sam.capacity_payment_revenue_sources}
        for product, output, tariff in (
            ("Heat", plant.HeatkWhProduced, 0.04),
            ("Cooling", plant.cooling_kWh_Produced, 0.06),
        ):
            self.assertTrue(np.all(output.value > 0))
            np.testing.assert_allclose(sales[product].amount_provided, output.value)
            np.testing.assert_allclose(sales[product].revenue_usd, output.value * tariff, atol=0.5)
            np.testing.assert_allclose(sam.production_royalties_usd[product], output.value * tariff * 0.04)
        summary = build_dispatch_summary_json(model)
        schema = GeophiresXSchemaGenerator._dispatch_summary_schema()["properties"]
        for section in ("summary_metrics", "annual_aggregates"):
            self.assertEqual(set(summary[section]) - set(schema[section]["properties"]), set())
        self.assertGreater(sum(dispatch.hourly_tess_discharge_to_load), 0)
        self.assertGreater(sum(dispatch.hourly_tess_charge_from_geothermal), 0)
        np.testing.assert_allclose(
            sum(sam.thermal_operating_costs_usd.values()), plant.PumpingkWh.value * plant.electricity_cost_to_buy.value
        )
        np.testing.assert_allclose(econ.TotalRevenue.value, np.asarray(sam.after_tax_cash_flow_usd) / 1e6)
        rows = {r[0]: r[1:] for r in sam.sam_cash_flow_profile if r}
        heat_cost = rows["Present value of annual heat costs ($)"][0]
        cooling_cost = rows["Present value of annual cooling costs ($)"][0]
        self.assertAlmostEqual(heat_cost + cooling_cost, rows["Present value of annual costs ($)"][0], delta=2)
        weights = (1 + sam.nominal_discount_rate.value / 100) ** -np.arange(2, dtype=float)
        direct, drive = (
            a.value.reshape(-1, 8760).sum(axis=1) for a in (plant.direct_heat_input, plant.chiller_heat_input)
        )
        self.assertAlmostEqual(
            cooling_cost / (heat_cost + cooling_cost),
            np.dot(drive, weights) / np.dot(direct + drive, weights),
            places=6,
        )
        self.assertGreater(econ.LCOH.value, 0)
        self.assertGreater(econ.LCOC.value, 0)

    def check_sales(self, model, *, heat=0.0, cooling=0.0, electricity=0.0, purchases=0.0):
        """Independent operating-year dollar reconciliation using the fixture tariffs."""
        econ = model.economics
        sales = heat * 0.04 + cooling * 0.06 + electricity * 0.10
        np.testing.assert_allclose(econ.HeatRevenue.value[-1] * 1e6, heat * 0.04)
        np.testing.assert_allclose(econ.CoolingRevenue.value[-1] * 1e6, cooling * 0.06)
        np.testing.assert_allclose(econ.ElecRevenue.value[-1] * 1e6, electricity * 0.10)
        np.testing.assert_allclose(econ.annual_royalty_cost.value[-1] * 1e6, sales * 0.04)
        self.assertAlmostEqual(econ.royalty_holder_total_revenue.value * 1e6, sales * 0.04, places=5)
        fixed_om = econ.Coam.value - econ.royalties_average_annual_cost.value
        expected = sales * 0.96 - fixed_om * 1e6 - purchases * model.surfaceplant.electricity_cost_to_buy.value
        np.testing.assert_allclose(econ.TotalRevenue.value[-1] * 1e6, expected)

    def test_chp_royalties_follow_each_meter_in_both_control_directions(self):
        for heat_led in (True, False):
            with self.subTest(heat_led=heat_led):
                electric_file = self.demand_file("electricity", [100, 0])
                model = self.model(
                    **{
                        "End-Use Option": 51,
                        "Power Plant Type": 1,
                        "Plant Lifetime": 1,
                        "Gradients": 75,
                        "CHP Fraction": 0.4,
                        "Minimum Dispatch Flow Fraction": 1,
                        "Minimum Dispatch Runtime Fraction": 1,
                        "Dispatch Demand Source": "Annual Heat Demand" if heat_led else "Annual Electricity Demand",
                        "Annual Electricity Demand": electric_file,
                        "Starting Electricity Sale Price": 0.10,
                        "Ending Electricity Sale Price": 0.10,
                    }
                )
                model.Calculate()
                r = model.dispatch_results
                if heat_led:
                    heat = 4380 * 1000
                    electricity = (
                        np.maximum(r.hourly_gross_electric_output - r.hourly_pumping_power, 0.0).sum() * 1000.0
                    )
                else:
                    heat = r.hourly_geothermal_thermal_output.sum() * 1000.0
                    electricity = 4380 * 100
                self.assertGreater(heat, 0.0)
                self.assertGreater(electricity, 0.0)
                self.check_sales(model, heat=heat, electricity=electricity)

    def test_standalone_heat_pump_and_cooling_royalties(self):
        for plant_type in (6, 5):
            with self.subTest(plant_type=plant_type):
                heat_pump = plant_type == 6
                model = self.model(
                    (1000, 0),
                    (400, 0),
                    **{
                        "Power Plant Type": plant_type,
                        "Plant Lifetime": 1,
                        "Heat Pump COP": 4,
                        "Dispatch Demand Source": "Annual Heat Demand" if heat_pump else "Annual Cooling Demand",
                    },
                )
                model.Calculate()
                pumping = model.dispatch_results.hourly_pumping_power.sum() * 1000.0
                self.check_sales(
                    model,
                    heat=4380 * 1000 if heat_pump else 0.0,
                    cooling=0.0 if heat_pump else 4380 * 400,
                    purchases=pumping + (4380 * 250 if heat_pump else 0.0),
                )

    def test_storage_charge_earns_no_royalty(self):
        model = self.model(
            **{
                "Power Plant Type": 9,
                "Plant Lifetime": 1,
                "TESS Enabled": True,
                "TESS Initial Temperature": 120,
                "TESS Maximum Discharge Power": 0,
                "Gradients": 90,
            }
        )
        model.Calculate()
        self.assertGreater(model.dispatch_results.hourly_tess_charge_from_geothermal.sum(), 0.0)
        self.check_sales(model, purchases=model.dispatch_results.hourly_pumping_power.sum() * 1000.0)

    def test_follow_both_demands_and_prioritize_the_selected_load(self):
        for heat_first in (True, False):
            with self.subTest(heat_first=heat_first):
                model = self.model(
                    (100000, 0, 1000),
                    (100000, 700, 0),
                    **{
                        "Plant Lifetime": 1,
                        "Dispatch Follow Both Thermal Demands": True,
                        "Dispatch Demand Source": "Annual Heat Demand" if heat_first else "Annual Cooling Demand",
                    },
                )
                model.Calculate()
                plant = model.surfaceplant
                extracted = plant.HeatExtracted.value
                heat = plant.HeatProduced.value
                cooling = plant.cooling_produced.value
                self.assertGreater(extracted[0], 1.0)
                self.assertAlmostEqual(heat[0], extracted[0] if heat_first else 0.0)
                self.assertAlmostEqual(cooling[0], 0.0 if heat_first else extracted[0] * 0.7)
                np.testing.assert_allclose(heat[1:3], [0, 1.0])
                np.testing.assert_allclose(cooling[1:3], [0.7, 0])
                np.testing.assert_allclose(heat + cooling / 0.7, extracted, atol=1e-10)
                self.check_sales(
                    model,
                    heat=heat.sum() * 1000.0,
                    cooling=cooling.sum() * 1000.0,
                    purchases=model.dispatch_results.hourly_pumping_power.sum() * 1000.0,
                )
                self.assertAlmostEqual(model.economics.LCOC.value / model.economics.LCOH.value, 1 / 0.7)

    def test_follow_both_requires_both_profiles(self):
        with self.assertRaisesRegex(ValueError, "requires Annual Heat Demand and Annual Cooling Demand"):
            self.model(cooling=None, **{"Dispatch Follow Both Thermal Demands": True}).Calculate()

    def test_combined_tank_supplies_both_products_with_wells_shut_in(self):
        for flexible in (False, True):
            with self.subTest(flexible=flexible):
                model = self.model(
                    (1000, 0),
                    (350, 350),
                    **{
                        "Plant Lifetime": 1,
                        "TESS Enabled": True,
                        "TESS Volume": 3000000,
                        "TESS Charge Flow Fraction": 0,
                        "TESS Daily Heat Loss Fraction": 0,
                        "TESS Initial Temperature": 160,
                        "Dispatch Follow Both Thermal Demands": flexible,
                    },
                )
                model.Calculate()
                p, r = model.surfaceplant, model.dispatch_results
                np.testing.assert_allclose(p.HeatkWhExtracted.value, 0.0)
                np.testing.assert_allclose(
                    r.hourly_tess_discharge_to_load, p.direct_heat_input.value + p.chiller_heat_input.value
                )
                unit, annual = heat_allocation_profile(model, annual=True)
                self.assertEqual(unit, "GWh/year")
                np.testing.assert_allclose(annual[("DIRECT HEAT", "ALLOCATED")], [4.38])
                np.testing.assert_allclose(
                    annual[("CHILLER", "DRIVING HEAT")], [p.chiller_heat_input.value.sum() / 1000.0]
                )
                self.check_sales(model, heat=4380 * 1000, cooling=(8760 if flexible else 4380) * 350)

    def test_advanced_combined_chiller_uses_generator_heat_and_pump_power(self):
        for storage in (False, True):
            with self.subTest(storage=storage):
                model = self.model(
                    (1200, 0),
                    (1400, 1400),
                    **{
                        "Plant Lifetime": 1,
                        "Use Advanced Absorption Chiller": True,
                        "TESS Enabled": storage,
                        "Dispatch Follow Both Thermal Demands": True,
                        "TESS Volume": 3000000,
                        "TESS Charge Flow Fraction": 0,
                        "TESS Initial Temperature": 160,
                        "Absorption Chiller Catalog Path": "data/absorption_chiller_catalog_default.csv",
                    },
                )
                model.Calculate()
                p, r = model.surfaceplant, model.dispatch_results
                heat_available = r.hourly_tess_discharge_to_load if storage else p.HeatExtracted.value
                self.assertTrue(np.all(p.direct_heat_input.value + p.chiller_heat_input.value <= heat_available + 1e-9))
                self.assertGreater(p.chiller_heat_input.value[1], 0.0)
                self.assertGreater(p.cooling_kWh_Produced.value[0], 0.0)
                self.assertGreater(p.chiller_pumping_kwh.value[0], 0.0)
                purchases = model.wellbores.PumpingPower.value.sum() * 1000.0 + p.chiller_pumping_kwh.value[0]
                self.check_sales(
                    model, heat=p.HeatkWhProduced.value[0], cooling=p.cooling_kWh_Produced.value[0], purchases=purchases
                )

    def test_storage_chp_coproducts_are_metered_on_discharge(self):
        load = self.demand_file("electricity", [10, 0])
        model = self.model(
            None,
            None,
            **{
                "End-Use Option": 51,
                "Power Plant Type": 1,
                "Gradients": 75,
                "CHP Fraction": 0.4,
                "Dispatch Demand Source": "Annual Electricity Demand",
                "Annual Electricity Demand": load,
                "Starting Electricity Sale Price": 0.10,
                "Ending Electricity Sale Price": 0.10,
                "Plant Lifetime": 1,
                "TESS Enabled": True,
                "TESS Volume": 3000000,
                "TESS Daily Heat Loss Fraction": 0,
                "TESS Charge Flow Fraction": 0,
                "TESS Initial Temperature": 160,
            },
        )
        model.Calculate()
        p, r = model.surfaceplant, model.dispatch_results
        np.testing.assert_allclose(p.HeatkWhExtracted.value, 0.0)
        self.assertGreater(r.hourly_geothermal_thermal_output[0], 0.0)
        np.testing.assert_allclose(r.hourly_geothermal_thermal_output[1::2], 0.0)
        self.check_sales(model, heat=p.HeatkWhProduced.value[0], electricity=4380 * 10)

    def test_part_hour_operation_respects_chiller_nameplate(self):
        model = self.model(
            (1000, 0),
            (350, 700),
            **{"Plant Lifetime": 1, "Dispatch Follow Both Thermal Demands": True, "Minimum Dispatch Flow Fraction": 1},
        )
        model.Calculate()
        p, r = model.surfaceplant, model.dispatch_results
        self.assertTrue(0 < r.hourly_runtime_fraction[0] < 1)
        np.testing.assert_allclose(r.hourly_runtime_fraction[:2], [0.5, 1.0])
        np.testing.assert_allclose(p.cooling_produced.value[:2], [0.35, 0.7])
        self.assertAlmostEqual(
            r.annual_aggregates["annual_unmet_cooling_kwh"][0], 4380 * 1050 - p.cooling_kWh_Produced.value[0], places=5
        )

    def test_campus_storage_example_balances_energy_and_year_two_royalties(self):
        model = Model(
            input_file=EXAMPLES / "campus_dispatch" / "heat_priority_storage.txt", enable_geophires_logging_config=False
        )
        model.read_parameters()
        model.Calculate()
        r, p, econ = model.dispatch_results, model.surfaceplant, model.economics
        self.assertEqual(r.annual_aggregates["analysis_years"], [2])
        self.assertGreater(r.hourly_tess_charge_from_geothermal.sum(), 0.0)
        self.assertGreater(r.hourly_tess_discharge_to_load.sum(), 0.0)
        delta_storage = np.diff(r.hourly_tess_stored_energy)
        net_charge = (
            r.hourly_tess_charge_from_geothermal
            - r.hourly_tess_discharge_to_load
            - r.hourly_tess_standby_loss
            - r.hourly_tess_efficiency_loss
        )
        np.testing.assert_allclose(delta_storage, net_charge[1:], atol=1e-7)
        for key, annual in (("heat", p.HeatkWhProduced.value), ("cooling", p.cooling_kWh_Produced.value)):
            self.assertAlmostEqual(annual[1], r.hourly_product_sales_mw[key].sum() * 1000.0, places=4)
        receipts = 0.04 * p.HeatkWhProduced.value + 0.06 * p.cooling_kWh_Produced.value
        np.testing.assert_allclose(econ.annual_royalty_cost.value[-2:], 0.04 * receipts / 1e6)
        # Electrical kWh of chilled-water pumping from cooling kWh, 30 m head,
        # 5 K chilled-water delta-T and 70% hydraulic efficiency.
        np.testing.assert_allclose(
            p.chiller_pumping_kwh.value, p.cooling_kWh_Produced.value * 9.81 * 30 / (4186 * 5 * 0.70)
        )

    def test_storage_power_purchases_during_charging_do_not_reduce_royalty_base(self):
        load = self.demand_file("electricity", [10000, 0])
        model = self.model(
            None,
            None,
            **{
                "End-Use Option": 1,
                "Power Plant Type": 1,
                "Gradients": 90,
                "Plant Lifetime": 1,
                "Dispatch Demand Source": "Annual Electricity Demand",
                "Annual Electricity Demand": load,
                "Starting Electricity Sale Price": 0.10,
                "Ending Electricity Sale Price": 0.10,
                "TESS Enabled": True,
                "TESS Volume": 1000,
                "TESS Initial Temperature": 120,
            },
        )
        model.Calculate()
        r = model.dispatch_results
        net = r.hourly_gross_electric_output - r.hourly_pumping_power
        exports = np.maximum(net, 0.0).sum() * 1000.0
        imports = np.maximum(-net, 0.0).sum() * 1000.0
        self.assertGreater(imports, 0.0)
        self.assertGreater(exports, 0.0)
        self.check_sales(model, electricity=exports, purchases=imports)
