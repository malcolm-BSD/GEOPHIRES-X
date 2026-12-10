import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from geophires_x.Dispatch import DemandProfileFactory
from geophires_x.DispatchReporting import dispatch_profile_columns
from geophires_x.DispatchReporting import dispatch_profile_row
from geophires_x.Model import Model
from geophires_x.OptionList import DispatchDemandSource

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
        overrides = {"Annual Heat Demand": None, "Annual Cooling Demand": None, **parameters}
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
                row = dict(zip(dispatch_profile_columns(report), dispatch_profile_row(report, 0), strict=True))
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

    def test_combined_dispatch_validates_plant_and_financial_options(self):
        for parameter, value, message in (
            ("TESS Enabled", "True", "TESS"),
            ("Use Advanced Absorption Chiller", "True", "fixed COP"),
            ("Economic Model", 5, "SAM_SINGLE_OWNER_PPA"),
        ):
            with self.subTest(parameter=parameter), self.assertRaisesRegex(ValueError, message):
                self.model(**{parameter: value}).Calculate()
