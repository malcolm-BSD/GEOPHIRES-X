from pathlib import Path

import numpy as np
import pytest

from geophires_x.CascadeAbsorptionChiller import AbsorptionChiller
from geophires_x.CascadeChilledWaterStorage import ChilledWaterStorage
from geophires_x.CascadeChilledWaterStorage import ColdWaterHeader
from geophires_x.CascadeChilledWaterStorage import ReturnWaterHeader
from geophires_x.CascadeComponents import HeatExchanger
from geophires_x.CascadeComponents import WaterStream
from geophires_x.CascadeDataCenter import DataCenter
from geophires_x.levelized_costs import build_levelized_cost_bases
from geophires_x.Model import Model
from geophires_x.WaterCascade import WaterCascade

CIRCUIT = """Reservoir Model, 4
Injection Temperature, 60
Component.mix, Mixer
Component.greenhouse, HeatExchanger
Component.district, HeatExchanger
Component.split, FixedSplitter
Component.injection, ReinjectionCheck
Parameter.split.First Outlet Fraction, 0.70
Parameter.greenhouse.Target Outlet Temperature, 45 degC
Connect.split.in, production.brine_out
Connect.district.water_in, split.first
Connect.greenhouse.water_in, split.remainder
Connect.mix.in1, district.water_out
Connect.mix.in2, greenhouse.water_out
Connect.injection.brine_in, mix.out
"""


def installed_circuit(tmp_path, text=CIRCUIT):
    path = tmp_path / "cascade.txt"
    path.write_text(text)
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.reserv.Calculate(model)
    model.wellbores.Calculate(model)
    return model, WaterCascade(model)


def test_split_exchange_and_recombine(tmp_path):
    model, circuit = installed_circuit(tmp_path)
    result = circuit.evaluate(100.0, 100.0)
    cp = model.reserv.cpwater.value
    assert result["district"].outputs["Useful Heat Delivered"] == pytest.approx(70 * cp * 35 / 1e6)
    assert result["greenhouse"].outputs["Useful Heat Delivered"] == pytest.approx(30 * cp * 55 / 1e6)
    mixed = result["mix"].outlets["out"]
    assert mixed.temperature_c == pytest.approx(59)
    assert mixed.flow_kg_s == 100
    assert mixed.specific_enthalpy_kj_kg == pytest.approx(59 * cp / 1000)
    assert result["injection"].outputs["Temperature Deviation"] == pytest.approx(-1)
    assert result["injection"].outputs["Mismatch"]
    assert model.wellbores.Tinj.value == 60
    assert circuit.components["district"].reservoir is model.reserv
    assert circuit.components["greenhouse"].wellbores is model.wellbores
    shut_in = circuit.evaluate(0.0, None)
    assert shut_in["district"].outputs["Useful Heat Delivered"] == 0
    assert shut_in["mix"].outlets["out"].temperature_c is None
    assert shut_in["injection"].outputs == {"Mismatch": False, "Temperature Deviation": None}
    assert circuit.evaluate(100.0, 100.0) == result


def test_rating_applies_to_only_one_instance(tmp_path):
    _, circuit = installed_circuit(tmp_path, CIRCUIT + "Parameter.greenhouse.Maximum Heat Transfer Rate, 5000 kW\n")
    result = circuit.evaluate(100.0, 100.0)
    assert result["greenhouse"].outputs["Heat Removed"] == pytest.approx(5.0)
    assert result["district"].outlets["water_out"].temperature_c == pytest.approx(65.0)
    assert result["greenhouse"].outlets["water_out"].temperature_c > 45
    assert circuit.evaluate(100.0, 40.0)["greenhouse"].outputs["Useful Heat Delivered"] == 0


@pytest.mark.parametrize(
    ("original", "replacement", "message"),
    [
        ("split.remainder", "split.first", "already connected"),
        ("split.remainder", "split.third", "Unknown water outlet"),
        ("Connect.mix.in1", "Connect.mix.in3", "Unknown water inlet"),
        ("Connect.mix.in1, district.water_out", "", "Missing water connections"),
        ("Parameter.split.First Outlet Fraction", "Parameter.split.Fraction", "Unknown parameter"),
        ("Connect.mix.in1, district.water_out", "Connect.mix.in2, district.water_out", "Duplicate cascade input"),
        ("Connect.split.in, production.brine_out", "Connect.split.in, mix.out", "already connected"),
    ],
)
def test_invalid_circuit(tmp_path, original, replacement, message):
    with pytest.raises(ValueError, match=message):
        installed_circuit(tmp_path, CIRCUIT.replace(original, replacement))


def test_rejects_cycle(tmp_path):
    cyclic = CIRCUIT.replace("Connect.split.in, production.brine_out", "Connect.split.in, mix.out")
    cyclic = cyclic.replace("Connect.injection.brine_in, mix.out", "Connect.injection.brine_in, production.brine_out")
    with pytest.raises(ValueError, match="Cycle in once-through water circuit"):
        installed_circuit(tmp_path, cyclic)


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_orc_cascade_examples(mode, tmp_path):
    path = Path(__file__).resolve().parents[1] / "examples" / f"orc_cascade_{mode}.txt"
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.Calculate()
    plant = model.surfaceplant
    assert model.wellbores.Tinj.value == 60.0
    np.testing.assert_allclose(plant.return_range_c, [59.0, 59.0])
    np.testing.assert_allclose(sum(plant.annual_heat_kwh.values()), plant.HeatkWhProduced.value)
    assert set(plant.annual_heat_kwh) == {"district", "greenhouse"}
    assert plant.NetkWhProduced.value[0] > 0
    assert model.economics.Cplant.value > 0
    # ORC exit, not wellhead temperature, sets the inlet enthalpy to both customers.
    wellhead = 150.0
    point = plant.circuit.evaluate(100.0, wellhead, ambient_temperature_c=15.0)
    orc = point["power"]
    outlet = orc.outlets["brine_out"].temperature_c
    assert outlet == pytest.approx(62.6 + 0.0894 * wellhead)
    availability = plant.availability_water(15.0, wellhead, 15.0)
    assert orc.outputs["Gross Electricity"] == pytest.approx(100.0 * availability * (-0.091841 + 0.002713 * wellhead))
    np.testing.assert_allclose(
        point["district"].outputs["Useful Heat Delivered"], 70 * model.reserv.cpwater.value * (outlet - 65) / 1e6
    )
    if mode == "dispatch":
        runtimes = model.dispatch_results.hourly_runtime_fraction
        assert np.any((runtimes > 0.0) & (runtimes < 1.0))
        assert plant.mismatch_count == np.count_nonzero(runtimes)
        gross = plant.circuit.components["power"].OutputParameterDict["Gross Electricity"].value
        np.testing.assert_allclose(gross, plant.ElectricityProduced.value)
        assert np.all(gross[runtimes == 0] == 0)
        index = np.flatnonzero((runtimes > 0.0) & (runtimes < 1.0))[0]
        dispatch = model.dispatch_results
        trial = plant.circuit.evaluate(
            dispatch.hourly_flow[index] * model.wellbores.nprod.value,
            dispatch.hourly_produced_temperature[index],
            dispatch.hourly_ambient_temperature[index],
        )
        assert gross[index] == pytest.approx(trial["power"].outputs["Gross Electricity"] * runtimes[index])
    else:
        assert plant.mismatch_count == len(model.wellbores.ProducedTemperature.value)
        np.testing.assert_allclose(
            plant.NetElectricityProduced.value, plant.ElectricityProduced.value - model.wellbores.PumpingPower.value
        )
    model.outputs.output_file = str(tmp_path / "cascade.out")
    model.outputs.PrintOutputs(model)
    report = Path(model.outputs.output_file).read_text(encoding="utf-8")
    assert "district annual heat delivery" in report
    assert "Mixed brine return temperature (degC): 59.00 to 59.00" in report


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
@pytest.mark.parametrize("control", ["bypass", "hysteresis"])
def test_temperature_bypass_and_export_meters(mode, control, tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    case = examples / f"orc_cascade_{control}_{mode}.txt"
    model = Model(enable_geophires_logging_config=False, input_file=case)
    model.read_parameters()
    model.Calculate()
    plant, econ = model.surfaceplant, model.economics
    orc = plant.circuit.components["power"]
    minimum = orc.minimum_inlet_temperature.value
    cp = model.reserv.cpwater.value

    # These are trial points. A cold trial cannot latch a subsequent warm trial.
    for inlet in (minimum, minimum - 0.01, minimum, minimum + 0.01):
        point = plant.circuit.evaluate(100.0, inlet, 15.0)
        outlet = point["power"].outlets["brine_out"]
        assert outlet.flow_kg_s == 100.0
        assert (outlet.temperature_c == inlet) == (inlet < minimum)
        assert (point["power"].outputs["Gross Electricity"] == 0.0) == (inlet < minimum)
        assert (point["power"].outputs["Heat Removed"] == 0.0) == (inlet < minimum)
        for port, flow in (("first", 70.0), ("remainder", 30.0)):
            branch = point["split"].outlets[port]
            assert branch.temperature_c == outlet.temperature_c
            assert branch.flow_kg_s == flow
    assert plant.circuit.evaluate(0.0, None)["power"].outputs["Bypass Flow Rate"] == 0.0

    reference_case = tmp_path / "ordinary_well_schedule.txt"
    source = case.read_text().replace("orc_cascade_electric_load.csv", str(examples / "orc_cascade_electric_load.csv"))
    reference_case.write_text(
        "\n".join(
            line
            for line in source.splitlines()
            if not line.startswith(
                ("Parameter.power.Minimum Inlet Temperature", "Parameter.power.Restart Inlet Temperature")
            )
        )
    )
    reference = Model(enable_geophires_logging_config=False, input_file=reference_case)
    reference.read_parameters()
    reference.Calculate()
    temperature = model.wellbores.ProducedTemperature.value
    pumping = np.broadcast_to(model.wellbores.PumpingPower.value, temperature.shape)
    runtime = np.ones_like(temperature)
    flow = np.full_like(temperature, 100.0)
    if mode == "dispatch":
        dispatch = model.dispatch_results
        flow = dispatch.hourly_flow * model.wellbores.nprod.value
        runtime = dispatch.hourly_runtime_fraction
        np.testing.assert_allclose(dispatch.hourly_flow, reference.dispatch_results.hourly_flow)
        np.testing.assert_allclose(runtime, reference.dispatch_results.hourly_runtime_fraction)
        assert np.any(runtime == 0.0)
        assert np.any((runtime > 0.0) & (runtime < 1.0))

    bypass = (temperature < minimum) & (flow > 0)
    if control == "hysteresis":
        # Each decision lasts until the next flowing measurement outside the band.
        lower = temperature < minimum
        upper = temperature >= orc.restart_inlet_temperature.value
        active = (flow > 0) & (runtime > 0)
        trip = np.flatnonzero(active & lower)[0]
        restart = np.flatnonzero(active & upper & (np.arange(len(flow)) > trip))[0]
        bypass = np.zeros_like(active)
        bypass[trip:restart] = active[trip:restart]
        in_band = active & ~lower & ~upper
        assert np.any(in_band[:trip])
        assert np.any(in_band[trip:restart])
        assert (orc.bypass_entries, orc.restarts) == (1, 1)
    assert bypass.any()
    assert np.any((flow > 0) & ~bypass)
    np.testing.assert_allclose(orc.OutputParameterDict["Bypass Flow Rate"].value, np.where(bypass, flow, 0.0))
    gross = np.where(bypass, 0.0, reference.surfaceplant.ElectricityProduced.value)
    np.testing.assert_allclose(plant.ElectricityProduced.value, gross)
    net = gross - pumping
    if mode == "dispatch":
        demand = dispatch.hourly_thermal_demand  # MW of requested electricity in this dispatch mode
        net = np.minimum(net, demand)
        np.testing.assert_allclose(dispatch.hourly_demand_served[bypass], 0.0)
        np.testing.assert_allclose(dispatch.hourly_unmet_demand[bypass], demand[bypass] * 1000.0)
    np.testing.assert_allclose(plant.NetElectricityProduced.value, net)
    exported = plant.annual_kwh(model, np.maximum(net, 0.0))
    imported = plant.annual_kwh(model, np.maximum(-net, 0.0))
    assert imported[0] > 0.0
    years = slice(plant.construction_years.value, None)
    electric_sales = exported * 80.0 / 1e9
    np.testing.assert_allclose(econ.ElecRevenue.value[years], electric_sales)
    heat_sales = np.zeros_like(electric_sales)
    for name, fraction, target, price in (("district", 0.7, 65.0, 35.0), ("greenhouse", 0.3, 45.0, 25.0)):
        expected = (
            reference.surfaceplant.circuit.components[name].OutputParameterDict["Useful Heat Delivered"].value.copy()
        )
        expected[bypass] = flow[bypass] * fraction * cp * (temperature[bypass] - target) * runtime[bypass] / 1e6
        actual = plant.circuit.components[name].OutputParameterDict["Useful Heat Delivered"].value
        np.testing.assert_allclose(actual, expected)
        heat_sales += plant.annual_kwh(model, expected) * price / 1e9
    np.testing.assert_allclose(econ.HeatRevenue.value[years], heat_sales)
    purchases = imported * plant.electricity_cost_to_buy.quantity().to("USD/kWh").magnitude / 1e6
    np.testing.assert_allclose(
        econ.TotalRevenue.value[years], electric_sales + heat_sales - purchases - econ.Coam.value
    )


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_orc_minimum_times_and_export_revenue(mode):
    case = Path(__file__).resolve().parents[1] / "examples" / f"orc_cascade_dwell_{mode}.txt"
    model = Model(enable_geophires_logging_config=False, input_file=case)
    model.read_parameters()
    model.Calculate()
    plant = model.surfaceplant
    orc = plant.circuit.components["power"]
    hour = np.arange(8760)
    if mode == "dispatch":
        dispatch = model.dispatch_results
        temperature = dispatch.hourly_produced_temperature
        flow = dispatch.hourly_flow * model.wellbores.nprod.value
        runtime = dispatch.hourly_runtime_fraction
        pumping = dispatch.hourly_pumping_power
        assert np.any(runtime == 0.0)
        assert np.any((runtime > 0.0) & (runtime < 1.0))
    else:
        years = model.reserv.timevector.value
        midpoints = (hour + 0.5) / 8760.0
        temperature = np.interp(midpoints, years, model.wellbores.ProducedTemperature.value)
        runtime = np.full(8760, plant.utilization_factor.value)
        flow = np.full(8760, 100.0)
        pumping = np.interp(midpoints, years, model.wellbores.PumpingPower.value) * runtime

    # Independently locate the first eligible flowing sample for each switch.
    opening_hours = np.r_[0.0, np.cumsum(runtime[:-1])]
    cold = (temperature < 142.0) & (runtime > 0.0)
    hot = (temperature >= 145.0) & (runtime > 0.0)
    trip = np.flatnonzero(cold & (opening_hours >= 160.0))[0]
    restart = np.flatnonzero(hot & (opening_hours >= opening_hours[trip] + 960.0))[0]
    assert cold[:trip].any()
    assert hot[trip:restart].any()
    bypass = (hour >= trip) & (hour < restart)
    assert (orc.bypass_entries, orc.restarts) == (1, 1)
    np.testing.assert_allclose(orc.OutputParameterDict["Bypass Flow Rate"].value, np.where(bypass, flow, 0.0))

    # Rebuild generation and both thermal deliveries from the physical route at 15 degC ambient.
    gross = flow * runtime * plant.availability_water(15.0, temperature, 15.0) * (0.002713 * temperature - 0.091841)
    gross[bypass] = 0.0
    np.testing.assert_allclose(orc.OutputParameterDict["Gross Electricity"].value, gross)
    net = gross - pumping
    if mode == "dispatch":
        net = np.minimum(net, dispatch.hourly_thermal_demand)
        np.testing.assert_allclose(
            dispatch.hourly_unmet_demand[bypass], dispatch.hourly_thermal_demand[bypass] * 1000.0
        )
    splitter_temperature = np.where(bypass, temperature, 62.6 + 0.0894 * temperature)
    heat_capacity = flow * runtime * model.reserv.cpwater.value / 1e6
    mwh = {
        "grid": np.maximum(net, 0.0).sum(),
        "district_heat": np.sum(0.7 * heat_capacity * (splitter_temperature - 65.0)),
        "greenhouse_heat": np.sum(0.3 * heat_capacity * (splitter_temperature - 45.0)),
    }
    prices = {"grid": 80.0, "district_heat": 35.0, "greenhouse_heat": 25.0}
    sales = {name: energy * prices[name] / 1e6 for name, energy in mwh.items()}
    for name, energy in mwh.items():
        np.testing.assert_allclose(plant.cascade_economics.export_mwh[name], energy)
        np.testing.assert_allclose(plant.cascade_economics.sales_musd[name], sales[name])
    np.testing.assert_allclose(model.economics.ElecRevenue.value[-1], sales["grid"])
    np.testing.assert_allclose(model.economics.HeatRevenue.value[-1], sales["district_heat"] + sales["greenhouse_heat"])
    np.testing.assert_allclose(plant.grid_import_kwh, np.maximum(-net, 0.0).sum() * 1000.0)


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_orc_startup_energy_cost_and_exports(mode):
    examples = Path(__file__).resolve().parents[1] / "examples"
    model = Model(enable_geophires_logging_config=False, input_file=examples / f"orc_cascade_startup_{mode}.txt")
    reference = Model(enable_geophires_logging_config=False, input_file=examples / f"orc_cascade_dwell_{mode}.txt")
    for case in (model, reference):
        case.read_parameters()
        case.Calculate()
    plant, ordinary = model.surfaceplant, reference.surfaceplant
    outputs = plant.circuit.components["power"].OutputParameterDict
    gross = ordinary.circuit.components["power"].OutputParameterDict["Gross Electricity"].value
    bypass = ordinary.circuit.components["power"].OutputParameterDict["Bypass Flow Rate"].value
    # First generation, then first generation following the last flowing bypass hour.
    starts = np.zeros(8760, dtype=bool)
    generating = np.flatnonzero(gross > 0.0)
    starts[generating[0]] = True
    starts[generating[generating > np.flatnonzero(bypass > 0.0)[-1]][0]] = True
    np.testing.assert_array_equal(outputs["Startup"].value, starts)
    np.testing.assert_array_equal(plant.annual_orc_starts, [2])
    np.testing.assert_allclose(plant.annual_startup_mwh, [0.5])
    np.testing.assert_allclose(outputs["Gross Electricity"].value, gross)
    debit_mwh = starts * 0.250
    np.testing.assert_allclose(outputs["Startup Power"].value, debit_mwh)
    if mode == "dispatch":
        actual, baseline = model.dispatch_results, reference.dispatch_results
        np.testing.assert_allclose(actual.hourly_flow, baseline.hourly_flow)
        np.testing.assert_allclose(actual.hourly_runtime_fraction, baseline.hourly_runtime_fraction)
        assert np.any((actual.hourly_runtime_fraction[starts] > 0) & (actual.hourly_runtime_fraction[starts] < 1))
        raw_net = baseline.hourly_geothermal_electric_output - debit_mwh
        np.testing.assert_allclose(actual.hourly_geothermal_electric_output, raw_net)
        net = np.minimum(raw_net, actual.hourly_thermal_demand)
        np.testing.assert_allclose(
            actual.hourly_unmet_demand, (actual.hourly_thermal_demand - np.maximum(net, 0.0)) * 1000.0
        )
        assert np.any(net[starts] < 0.0)
    else:
        midpoint = (np.arange(8760) + 0.5) / 8760.0
        pumping = np.interp(midpoint, model.reserv.timevector.value, model.wellbores.PumpingPower.value)
        net = gross - pumping * plant.utilization_factor.value - debit_mwh
    np.testing.assert_allclose(plant.NetkWhProduced.value, [net.sum() * 1000.0])
    exported = np.maximum(net, 0.0).sum()
    np.testing.assert_allclose(plant.cascade_economics.export_mwh["grid"], exported)
    np.testing.assert_allclose(model.economics.ElecRevenue.value[-1], exported * 80.0 / 1e6)
    np.testing.assert_allclose(plant.grid_import_kwh, np.maximum(-net, 0.0).sum() * 1000.0)
    np.testing.assert_allclose(model.economics.HeatRevenue.value, reference.economics.HeatRevenue.value)
    econ = model.economics
    assert econ.Coamplant.value - reference.economics.Coamplant.value == pytest.approx(500.0 / 1e6)
    assert econ.Coam.value - reference.economics.Coam.value == pytest.approx(500.0 / 1e6)
    import_cost = (plant.grid_import_kwh - ordinary.grid_import_kwh) * plant.electricity_cost_to_buy.quantity().to(
        "USD/kWh"
    ).magnitude
    change_usd = (econ.ElecRevenue.value[-1] - reference.economics.ElecRevenue.value[-1]) * 1e6 - import_cost - 500.0
    np.testing.assert_allclose(
        (econ.TotalRevenue.value[-1] - reference.economics.TotalRevenue.value[-1]) * 1e6, change_usd
    )


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_orc_shutdown_energy_cost_and_exports(mode):
    examples = Path(__file__).resolve().parents[1] / "examples"
    model = Model(enable_geophires_logging_config=False, input_file=examples / f"orc_cascade_shutdown_{mode}.txt")
    reference = Model(enable_geophires_logging_config=False, input_file=examples / f"orc_cascade_startup_{mode}.txt")
    for case in (model, reference):
        case.read_parameters()
        case.Calculate()
    plant, baseline = model.surfaceplant, reference.surfaceplant
    outputs = plant.circuit.components["power"].OutputParameterDict
    ordinary = baseline.circuit.components["power"].OutputParameterDict
    for key in ("Startup", "Startup Power", "Gross Electricity", "Bypass Flow Rate"):
        np.testing.assert_array_equal(outputs[key].value, ordinary[key].value)

    trip = np.flatnonzero(ordinary["Bypass Flow Rate"].value > 0.0)[0]
    assert np.any(ordinary["Gross Electricity"].value[:trip] > 0.0)
    np.testing.assert_array_equal(np.flatnonzero(outputs["Shutdown"].value), [trip])
    debit = np.zeros(8760)
    debit[trip] = 0.100
    np.testing.assert_allclose(outputs["Shutdown Power"].value, debit)
    np.testing.assert_array_equal(plant.annual_orc_shutdowns, [1])
    np.testing.assert_allclose(plant.annual_shutdown_mwh, [0.1])
    if mode == "dispatch":
        actual, normal = model.dispatch_results, reference.dispatch_results
        np.testing.assert_array_equal(actual.hourly_flow, normal.hourly_flow)
        np.testing.assert_array_equal(actual.hourly_runtime_fraction, normal.hourly_runtime_fraction)
        np.testing.assert_allclose(
            actual.hourly_geothermal_electric_output, normal.hourly_geothermal_electric_output - debit
        )
        np.testing.assert_allclose(actual.hourly_unmet_demand, normal.hourly_unmet_demand)
    np.testing.assert_allclose(plant.NetkWhProduced.value - baseline.NetkWhProduced.value, [-100.0])
    np.testing.assert_allclose(plant.grid_import_kwh - baseline.grid_import_kwh, [100.0])
    np.testing.assert_array_equal(plant.grid_export_kwh, baseline.grid_export_kwh)

    econ, other = model.economics, reference.economics
    np.testing.assert_array_equal(econ.ElecRevenue.value, other.ElecRevenue.value)
    np.testing.assert_array_equal(econ.HeatRevenue.value, other.HeatRevenue.value)
    purchase_usd = 100.0 * plant.electricity_cost_to_buy.quantity().to("USD/kWh").magnitude
    for _ in range(2):
        ledger = plant.cascade_economics
        np.testing.assert_allclose(ledger.shutdown_cost_musd * 1e6, [150.0])
        np.testing.assert_allclose((ledger.variable_om - baseline.cascade_economics.variable_om) * 1e6, [150.0])
        assert (econ.Coam.value - other.Coam.value) * 1e6 == pytest.approx(150.0)
        np.testing.assert_allclose(
            econ.annual_variable_energy_cost(model, "USD/yr") - other.annual_variable_energy_cost(reference, "USD/yr"),
            [purchase_usd],
        )
        np.testing.assert_allclose(
            (econ.TotalRevenue.value[-1] - other.TotalRevenue.value[-1]) * 1e6, -150.0 - purchase_usd
        )
        econ.Calculate(model)


def test_shutdown_only_on_accepted_transition_after_generation(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_baseload.txt"
    path = tmp_path / "shutdown_only.txt"
    path.write_text(
        example.read_text()
        + """
Parameter.power.Minimum Inlet Temperature, 140 degC
Parameter.power.Shutdown Energy, 100 kWh
"""
    )
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.reserv.Calculate(model)
    plant = model.surfaceplant
    plant.install(model, 1)
    assert plant.hourly
    orc = plant.circuit.components[plant.orc]

    def accept(index, temperature, flow, runtime):
        results = plant.circuit.evaluate(flow, temperature, runtime=runtime)
        plant.record(index, results, runtime)
        return results["power"].outputs["Shutdown"]

    assert not accept(0, 130.0, 100.0, 1.0)  # Initial bypass before any generation.
    assert not accept(1, 150.0, 100.0, 1.0)
    assert not accept(2, None, 0.0, 1.0)  # Standby.
    assert not accept(3, 130.0, 100.0, 0.0)
    for _ in range(2):
        assert plant.circuit.evaluate(100.0, 130.0, runtime=0.25)["power"].outputs["Shutdown Power"] == 0.4
        trial = plant.operating_point(model, 130.0, 100.0, 0.0, 15.0, well_schedule=True)
        assert not trial["cascade_results"]["power"].outputs["Shutdown"]
    assert accept(4, 130.0, 100.0, 0.25)
    assert not accept(5, None, 0.0, 0.0)
    assert not accept(6, 130.0, 100.0, 1.0)
    assert not accept(7, 150.0, 100.0, 1.0)
    assert accept(8, 130.0, 100.0, 0.5)
    np.testing.assert_array_equal(np.flatnonzero(orc.OutputParameterDict["Shutdown"].value), [4, 8])
    np.testing.assert_allclose(orc.OutputParameterDict["Shutdown Power"].value[[4, 8]], [0.1, 0.1])


def test_startup_auxiliary_precedes_data_center_load_and_trials_do_not_charge(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_data_center_baseload.txt"
    path = tmp_path / "onsite_startup.txt"
    path.write_text(
        source.read_text()
        + """
Parameter.power.Minimum Inlet Temperature, 140 degC
Parameter.power.Startup Energy, 2 MWh
"""
    )
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.reserv.Calculate(model)
    plant = model.surfaceplant
    plant.install(model, 1)
    cold = plant.operating_point(model, 139.0, 100.0, 0.0, 15.0, runtime=0.5)["cascade_results"]
    assert not cold["power"].outputs["Startup"]
    plant.record(0, cold, 0.5)
    trial = plant.operating_point(model, 150.0, 100.0, 0.0, 15.0, runtime=0.5, well_schedule=True)
    assert trial["cascade_results"]["dc"].outputs["Electricity Consumed"] > 0.0
    assert not trial["cascade_results"]["power"].outputs["Startup"]
    for _ in range(2):
        startup = plant.operating_point(model, 150.0, 100.0, 0.0, 15.0, runtime=0.5)
        results = startup["cascade_results"]
        assert results["power"].outputs["Startup Power"] == 4.0
        assert results["dc"].outputs["Electricity Consumed"] == 0.0
        assert startup["net_electricity_mw"] == pytest.approx(startup["gross_electricity_mw"] - 4.0)
    plant.record(1, results, 0.5)
    plant.record(2, plant.circuit.evaluate(0.0, None, runtime=0.0), 0.0)
    resumed = plant.operating_point(model, 150.0, 100.0, 0.0, 15.0, runtime=0.5)["cascade_results"]
    assert resumed["dc"].outputs["Electricity Consumed"] > 0.0
    assert not resumed["power"].outputs["Startup"]


def test_startup_cost_is_applied_in_actual_year_without_bypass(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_baseload.txt"
    path = tmp_path / "cost_only.txt"
    path.write_text(
        source.read_text().replace("Plant Lifetime, 1", "Plant Lifetime, 2")
        + """
Parameter.power.Startup Cost, 1 KUSD
Parameter.power.Fixed Annual O&M, 0.02 MUSD/year
"""
    )
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.Calculate()
    plant, econ = model.surfaceplant, model.economics
    np.testing.assert_array_equal(plant.annual_orc_starts, [1, 0])
    np.testing.assert_allclose(plant.cascade_economics.startup_cost_musd, [0.001, 0.0])
    assert econ.Coamplant.value == pytest.approx(0.0205)
    for _ in range(2):
        np.testing.assert_allclose(econ.annual_operating_cost_adjustment(model, "USD/yr"), [500.0, -500.0])
        econ.Calculate(model)
        assert econ.Coamplant.value == pytest.approx(0.0205)


def test_orc_dwell_uses_only_accepted_flowing_hours(tmp_path):
    case = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_dwell_baseload.txt"
    path = tmp_path / "short_holds.txt"
    path.write_text(case.read_text().replace("160 hr", "90 min").replace("960 hr", "1 hr"))
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.reserv.Calculate(model)
    plant = model.surfaceplant
    plant.install(model, 1)
    orc = plant.circuit.components["power"]

    def accept(temperature, runtime, flow=100.0):
        result = plant.circuit.evaluate(flow, temperature, runtime=runtime)
        plant.record(0, result, runtime)
        return orc.bypassed

    assert accept(140.0, 0.5)  # Cold startup selects bypass immediately.
    assert accept(147.0, 0.5)  # Warm early. Complete the first bypass hour.
    assert not accept(145.0, 0.5)  # Equality at both the restart and time thresholds.
    for _ in range(4):
        plant.circuit.evaluate(100.0, 140.0)
    assert not accept(140.0, 1.0, flow=0.0)
    assert not accept(140.0, 0.0)
    assert orc.hours_in_position == 0.5
    assert not accept(140.0, 1.0)  # Cold excursion during the run hold.
    assert not accept(144.0, 0.25)  # The cold request expired.
    assert accept(140.0, 0.25)
    assert (orc.bypass_entries, orc.restarts) == (2, 1)


@pytest.mark.parametrize(
    ("settings", "hourly"),
    [
        ("Parameter.power.Minimum Run Time, 1 hr", True),
        ("Parameter.power.Minimum Bypass Time, 1 hr", True),
        ("Parameter.power.Minimum Run Time, 0 hr\nParameter.power.Minimum Bypass Time, 0 hr", False),
    ],
)
def test_orc_durations_are_independent(tmp_path, settings, hourly):
    case = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_bypass_baseload.txt"
    path = tmp_path / "durations.txt"
    path.write_text(case.read_text() + "\n" + settings)
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.surfaceplant.install(model, 1)
    assert model.surfaceplant.hourly == hourly


@pytest.mark.parametrize("parameter", ["Minimum Run Time", "Minimum Bypass Time"])
def test_orc_rejects_negative_duration(tmp_path, parameter):
    case = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_bypass_baseload.txt"
    path = tmp_path / "negative_duration.txt"
    path.write_text(case.read_text() + f"\nParameter.power.{parameter}, -1 hr")
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    with pytest.raises(RuntimeError, match="outside of valid range"):
        model.surfaceplant.install(model, 1)


def test_hysteresis_switches_only_on_accepted_flow():
    case = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_hysteresis_baseload.txt"
    model = Model(enable_geophires_logging_config=False, input_file=case)
    model.read_parameters()
    model.reserv.Calculate(model)
    model.wellbores.Calculate(model)
    plant = model.surfaceplant
    plant.install(model, 1)
    orc = plant.circuit.components["power"]

    def accept(temperature, flow=100.0, runtime=1.0):
        result = plant.circuit.evaluate(flow, temperature)
        plant.record(0, result, runtime)
        return orc.bypassed

    assert not accept(143.0)  # Starts enabled inside the band.
    assert not accept(142.0)
    assert accept(141.99)
    # Neither a hot trial nor a schedule projection can release the physical latch.
    assert plant.circuit.evaluate(100.0, 146.0)["power"].outputs["Gross Electricity"] > 0
    assert plant.circuit.evaluate(100.0, 143.0, apply_orc_bypass=False)["power"].outputs["Gross Electricity"] > 0
    assert accept(146.0, flow=0.0)
    assert accept(146.0, runtime=0.0)
    for temperature in (142.0, 144.99, 141.0, 144.99):
        assert accept(temperature, runtime=0.5)
    assert not accept(145.0)
    assert not accept(143.0)
    assert accept(140.0)
    assert (orc.bypass_entries, orc.restarts) == (2, 1)
    plant.install(model, 1)
    assert not plant.circuit.components["power"].bypassed


@pytest.mark.parametrize(
    ("lower_setting", "message"),
    [
        ("", "requires Minimum Inlet Temperature"),
        ("Parameter.power.Minimum Inlet Temperature, 146 degC", "must be at least"),
    ],
)
def test_invalid_restart_temperature(tmp_path, lower_setting, message):
    case = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_hysteresis_baseload.txt"
    path = tmp_path / "invalid_restart.txt"
    path.write_text(case.read_text().replace("Parameter.power.Minimum Inlet Temperature, 142 degC", lower_setting))
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    with pytest.raises(ValueError, match=message):
        model.surfaceplant.install(model, 1)


def test_dispatch_bypass_preserves_storage_dependent_well_schedule(tmp_path):
    case = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_storage_dispatch.txt"
    bypass_case = tmp_path / "cold_storage_plant.txt"
    source = case.read_text().replace(
        "orc_cascade_electric_load.csv", str(case.with_name("orc_cascade_electric_load.csv"))
    )
    bypass_case.write_text(source + "\nParameter.power.Minimum Inlet Temperature, 180 degC\n")
    reference = Model(enable_geophires_logging_config=False, input_file=case)
    reference.read_parameters()
    reference.Calculate()
    model = Model(enable_geophires_logging_config=False, input_file=bypass_case)
    model.read_parameters()
    model.Calculate()
    actual = model.dispatch_results
    np.testing.assert_allclose(actual.hourly_flow, reference.dispatch_results.hourly_flow)
    np.testing.assert_allclose(actual.hourly_runtime_fraction, reference.dispatch_results.hourly_runtime_fraction)
    np.testing.assert_allclose(actual.hourly_unmet_demand, actual.hourly_thermal_demand * 1000.0)
    plant = model.surfaceplant
    np.testing.assert_allclose(plant.annual_dc_electricity_kwh["dc"], 0.0)
    np.testing.assert_allclose(plant.circuit.components["tank"].OutputParameterDict["Discharge Rate"].value, 0.0)
    np.testing.assert_allclose(model.economics.ElecRevenue.value, 0.0)
    np.testing.assert_allclose(plant.cascade_economics.sales_musd["recovered_heat"], 0.0)
    assert (
        plant.cascade_economics.sales_musd["district_heat"][0]
        > reference.surfaceplant.cascade_economics.sales_musd["district_heat"][0]
    )


def test_baseload_bypass_with_project_sale_prices(tmp_path):
    case = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_baseload.txt"
    path = tmp_path / "bypass_project_prices.txt"
    path.write_text(case.read_text() + "\nParameter.power.Minimum Inlet Temperature, 180 degC\n")
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.Calculate()
    plant, econ = model.surfaceplant, model.economics
    assert plant.NetkWhProduced.value[0] < 0.0
    np.testing.assert_allclose(econ.ElecRevenue.value, 0.0)
    np.testing.assert_allclose(plant.grid_import_kwh, plant.PumpingkWh.value)
    purchases = plant.PumpingkWh.value * plant.electricity_cost_to_buy.quantity().to("USD/kWh").magnitude / 1e6
    years = slice(plant.construction_years.value, None)
    np.testing.assert_allclose(
        econ.TotalRevenue.value[years], econ.HeatRevenue.value[years] - purchases - econ.Coam.value
    )


@pytest.mark.parametrize(
    ("hot_c", "rating_mw", "cold_flow", "expected_cooling"),
    [
        (100.0, 2.0, 84.0, 1.764),  # both streams exactly meet the design point
        (100.0, 0.5, 84.0, 0.5),  # equipment capacity binds
        (85.0, 2.0, 84.0, 0.441),  # available driving heat binds
        (75.0, 2.0, 84.0, 0.0),  # brine arrives below the outlet floor
        (100.0, 2.0, 0.0, 0.0),  # no customer circulation
    ],
)
def test_chiller_balances(hot_c, rating_mw, cold_flow, expected_cooling):
    unit = AbsorptionChiller("ac", None, None)
    unit.rating.value = rating_mw
    result = unit.Calculate(
        {
            "driving_brine_in": WaterStream(30.0, hot_c, 4200.0),
            "chilled_water_return": WaterStream(cold_flow, 12.0, 4200.0, "chilled water"),
        }
    )
    brine = result.outlets["driving_brine_out"]
    supply = result.outlets["chilled_water_supply"]
    assert brine.flow_kg_s == 30.0
    assert supply.flow_kg_s == cold_flow
    assert supply.fluid == "chilled water"
    driving_heat = result.outputs["Driving Heat Used"]
    assert driving_heat == pytest.approx(expected_cooling / 0.7)
    assert 30 * (hot_c - brine.temperature_c) * 0.0042 == pytest.approx(driving_heat)
    assert cold_flow * (12 - supply.temperature_c) * 0.0042 == pytest.approx(expected_cooling)
    assert result.outputs["Heat Rejected"] == pytest.approx(expected_cooling + driving_heat)
    assert result.outputs["Unmet Cooling"] == pytest.approx(cold_flow * 5 * 0.0042 - expected_cooling)


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_chiller_cascade_examples(mode, tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    reference = Model(enable_geophires_logging_config=False, input_file=examples / f"orc_cascade_{mode}.txt")
    reference.read_parameters()
    reference.Calculate()
    path = examples / f"orc_cascade_chiller_{mode}.txt"
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.Calculate()
    plant = model.surfaceplant
    chiller = plant.circuit.components["chiller"]
    heat = chiller.OutputParameterDict["Driving Heat Used"].value
    cooling = chiller.OutputParameterDict["Cooling Delivered"].value
    temps = chiller.OutputParameterDict["Achieved Chilled Water Supply Temperature"].value
    np.testing.assert_allclose(cooling, heat * 0.7)
    np.testing.assert_allclose(reference.surfaceplant.HeatProduced.value - plant.HeatProduced.value, heat)
    np.testing.assert_allclose(plant.annual_heat_kwh["district"], reference.surfaceplant.annual_heat_kwh["district"])
    np.testing.assert_allclose(
        plant.annual_cooling_kwh["chiller"],
        (reference.surfaceplant.HeatkWhProduced.value - plant.HeatkWhProduced.value) * 0.7,
    )
    np.testing.assert_allclose(plant.NetkWhProduced.value, reference.surfaceplant.NetkWhProduced.value)
    np.testing.assert_allclose(plant.return_range_c, [59.0, 59.0])
    if mode == "dispatch":
        dispatch = model.dispatch_results
        runtime = dispatch.hourly_runtime_fraction
        assert np.any((runtime > 0) & (runtime < 1))
        np.testing.assert_allclose(cooling, dispatch.hourly_cooling_output)
        np.testing.assert_allclose(
            dispatch.annual_aggregates["annual_served_cooling_kwh"], plant.annual_cooling_kwh["chiller"]
        )
        assert np.all(np.isnan(temps[runtime == 0]))
        assert np.all(cooling[runtime == 0] == 0)
        active = runtime > 0
        np.testing.assert_allclose(cooling[active], 24 * 0.0042 * (12 - temps[active]) * runtime[active])
        assert np.any(temps[active] > chiller.setpoint.value)
    else:
        np.testing.assert_allclose(temps, 7.0)
        np.testing.assert_allclose(plant.annual_cooling_kwh["chiller"], [0.504 * 8760 * 0.90 * 1000])

    # A warmer setpoint in the input reduces cooling and leaves more heat for the greenhouse.
    updated = tmp_path / "warmer.txt"
    updated.write_text(
        path.read_text()
        .replace("Supply Temperature, 7 degC", "Supply Temperature, 11 degC")
        .replace("orc_cascade_electric_load.csv", str(examples / "orc_cascade_electric_load.csv"))
    )
    warmer = Model(enable_geophires_logging_config=False, input_file=updated)
    warmer.read_parameters()
    warmer.Calculate()
    warmer_unit = warmer.surfaceplant.circuit.components["chiller"]
    warmer_supply = warmer_unit.OutputParameterDict["Achieved Chilled Water Supply Temperature"].value
    np.testing.assert_allclose(warmer_supply[np.isfinite(warmer_supply)], 11.0)
    assert warmer.surfaceplant.annual_cooling_kwh["chiller"][0] < plant.annual_cooling_kwh["chiller"][0]
    assert warmer.surfaceplant.annual_heat_kwh["greenhouse"][0] > plant.annual_heat_kwh["greenhouse"][0]


@pytest.mark.parametrize(
    ("brine_c", "power", "recovery_limit", "served", "recovered"),
    [
        (100.0, 2.0, None, 1.764, 0.3528),  # 7 -> 12 -> 11 -> 7 degC
        (100.0, 0.5, None, 0.5, 0.0),  # ORC power limits the facility; return is below 11
        (85.0, 2.0, None, 0.441, 0.0),  # chiller driving heat limits the facility
        (100.0, 2.0, 0.1, 1.764, 0.1),  # rated recovery capacity binds
        (100.0, 0.0, None, 0.0, 0.0),
        (70.0, 2.0, None, 0.0, 0.0),
    ],
)
def test_data_center_balanced_loop(brine_c, power, recovery_limit, served, recovered):
    dc = DataCenter("dc", None, None)
    recovery = HeatExchanger("recovery", None, None)
    recovery.target.value = 11.0
    if recovery_limit is not None:
        recovery.capacity.Provided = True
        recovery.capacity.value = recovery_limit
    chiller = AbsorptionChiller("chiller", None, None)
    result = dc.balance_loop(WaterStream(30.0, brine_c, 4200.0), power, chiller, recovery)
    assert result["dc"].outputs["Electricity Consumed"] == pytest.approx(served)
    assert result["dc"].outputs["Heat Added to Water"] == pytest.approx(served)
    assert result["dc"].outputs["Unserved Electrical Load"] == pytest.approx(dc.request.value - served)
    assert result["recovery"].outputs["Useful Heat Delivered"] == pytest.approx(recovered)
    assert result["chiller"].outputs["Cooling Delivered"] == pytest.approx(served - recovered)
    supply = result["chiller"].outlets["chilled_water_supply"]
    warm = result["dc"].outlets["warm_water_out"]
    after_recovery = result["recovery"].outlets["water_out"]
    assert warm.flow_kg_s == after_recovery.flow_kg_s == supply.flow_kg_s
    if served:
        assert supply.temperature_c <= dc.max_supply.value + 1e-9
        assert warm.temperature_c <= dc.max_return.value + 1e-9
        assert (warm.temperature_c - after_recovery.temperature_c) * 84 * 0.0042 == pytest.approx(recovered)
    else:
        assert warm.temperature_c is None


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_data_center_cascade_examples(mode):
    path = Path(__file__).resolve().parents[1] / "examples" / f"orc_cascade_data_center_{mode}.txt"
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.Calculate()
    plant = model.surfaceplant
    dc = plant.circuit.components["dc"].OutputParameterDict
    consumed = dc["Electricity Consumed"].value
    warm = dc["Warm Return Temperature"].value
    assert np.nanmax(warm) == pytest.approx(12.0)
    assert plant.annual_dc_electricity_kwh["dc"][0] > 0
    assert plant.annual_heat_kwh["recovery"][0] > 0
    np.testing.assert_allclose(
        plant.annual_dc_electricity_kwh["dc"], plant.annual_heat_kwh["recovery"] + plant.annual_cooling_kwh["chiller"]
    )
    np.testing.assert_allclose(plant.HeatkWhProduced.value, sum(plant.annual_heat_kwh.values()))
    remaining = plant.ElectricityProduced.value - model.wellbores.PumpingPower.value - consumed
    if mode == "baseload":
        np.testing.assert_allclose(plant.NetElectricityProduced.value, remaining)
        np.testing.assert_allclose(consumed, 0.504)
    else:
        dispatch = model.dispatch_results
        np.testing.assert_allclose(dispatch.hourly_geothermal_electric_output, remaining, atol=1.0e-10)
        assert "annual_served_cooling_kwh" not in dispatch.annual_aggregates
        np.testing.assert_allclose(dispatch.hourly_unmet_demand, 0.0, atol=1.0e-6)
        assert np.any((dispatch.hourly_runtime_fraction > 0.0) & (dispatch.hourly_runtime_fraction < 1.0))
        assert np.all(consumed[dispatch.hourly_runtime_fraction == 0] == 0.0)
        assert np.all(np.isnan(warm[dispatch.hourly_runtime_fraction == 0]))
        assert np.any(dc["Unserved Electrical Load"].value > 0.0)


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_chilled_storage_cascade(mode, tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    path = examples / f"orc_cascade_storage_{mode}.txt"
    if mode == "baseload":
        # Exercise partial utilization, chronological interpolation and year rollover.
        source = path.read_text().replace("Plant Lifetime, 1", "Plant Lifetime, 2")
        path = tmp_path / "two_years.txt"
        path.write_text(
            source.replace("Utilization Factor, 1.00", "Utilization Factor, 0.8").replace(
                "Economic Model, 1", "Economic Model, 2"
            )
        )
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.Calculate()
    plant = model.surfaceplant
    tank = plant.circuit.components["tank"]
    history = {name: output.value for name, output in tank.OutputParameterDict.items()}
    opening, closing = history["Opening Stored Cooling"], history["Stored Cooling"]
    charge, discharge, loss = history["Charge Rate"], history["Discharge Rate"], history["Standing Loss"]
    assert len(closing) == 8760 * plant.plant_lifetime.value
    assert opening[0] == pytest.approx(0.8)
    np.testing.assert_allclose(opening[1:], closing[:-1], atol=1.0e-12)
    np.testing.assert_allclose(closing, opening + charge - discharge - loss, atol=1.0e-12)
    np.testing.assert_allclose(history["State of Charge"], closing / 1.6)
    assert closing.min() >= -1.0e-12
    assert closing.max() <= 1.6 + 1.0e-12
    assert charge.max() > 0
    assert discharge.max() > 0
    assert not np.any((charge > 1.0e-12) & (discharge > 1.0e-12))
    assert np.all(loss > 0.0)
    dc = plant.circuit.components["dc"].OutputParameterDict["Electricity Consumed"].value
    recovery = plant.circuit.components["recovery"].OutputParameterDict["Useful Heat Delivered"].value
    cooling = plant.circuit.components["chiller"].OutputParameterDict["Cooling Delivered"].value
    np.testing.assert_allclose(dc - recovery, cooling + discharge - charge, atol=1.0e-12)
    # Reconstruct cash flows from physical meters and the input prices, independently of the ledger.
    econ = model.economics
    construction = plant.construction_years.value
    mwh = {
        name: plant.circuit.components[name]
        .OutputParameterDict["Useful Heat Delivered"]
        .value.reshape(-1, 8760)
        .sum(axis=1)
        for name in ("district", "greenhouse", "recovery")
    }
    grid_mwh = np.asarray(plant.NetkWhProduced.value) / 1000.0
    heat_sales = (35 * mwh["district"] + 25 * mwh["greenhouse"] + 15 * mwh["recovery"]) / 1e6
    grid_sales = 80 * grid_mwh / 1e6
    variable_om = (2 * mwh["district"] + 4 * mwh["greenhouse"]) / 1e6
    annual_plant_cost = 0.435 + variable_om
    assert econ.Cplant.value == pytest.approx(16.65)
    assert econ.CCap.value == pytest.approx(
        16.65 + econ.Cexpl.value + econ.Cwell.value + econ.Cstim.value + econ.Cgath.value + econ.Cpiping.value
    )
    assert econ.Coamplant.value == pytest.approx(np.mean(annual_plant_cost))
    np.testing.assert_allclose(econ.HeatRevenue.value[construction:], heat_sales)
    np.testing.assert_allclose(econ.ElecRevenue.value[construction:], grid_sales)
    np.testing.assert_allclose(econ.CoolingRevenue.value, 0.0)
    np.testing.assert_allclose(econ.TotalRevenue.value[:construction], -econ.CCap.value / construction)
    np.testing.assert_allclose(
        econ.TotalRevenue.value[construction:],
        heat_sales + grid_sales - annual_plant_cost - econ.Coamwell.value - econ.Coamwater.value,
    )
    np.testing.assert_allclose(econ.TotalCummRevenue.value, np.cumsum(econ.TotalRevenue.value))
    annual_project_cost = annual_plant_cost + econ.Coamwell.value + econ.Coamwater.value
    capital = econ.CCap.value * (1 + econ.inflrateconstruction.value)
    if mode == "baseload":
        discount = (1.0 + econ.discountrate.value) ** -np.arange(plant.plant_lifetime.value, dtype=float)
        levelized_cost = capital + sum(annual_project_cost * discount)
    else:
        levelized_cost = capital * econ.FCR.value + np.mean(annual_project_cost)
    bases = build_levelized_cost_bases(econ, model)
    assert sum(b.baseline_discounted_cost_musd for b in bases.values()) == pytest.approx(levelized_cost)
    assert set(plant.cascade_economics.sales_musd) == {"grid", "district_heat", "greenhouse_heat", "recovered_heat"}
    np.testing.assert_allclose(plant.annual_dc_electricity_kwh["dc"], dc.reshape(-1, 8760).sum(axis=1) * 1000)
    np.testing.assert_allclose(plant.HeatkWhProduced.value, sum(plant.annual_heat_kwh.values()))
    assert not dc.reshape(-1, 24)[:, :8].any()
    assert np.any((dc > 0) & (discharge > 0))
    runtime = model.dispatch_results.hourly_runtime_fraction if mode == "dispatch" else np.full_like(charge, 0.8)
    assert np.all(charge <= runtime * tank.charge_limit.value + 1.0e-12)
    assert np.all(discharge <= runtime * tank.discharge_limit.value + 1.0e-12)
    if mode == "dispatch":
        assert np.any(runtime == 0.0)
        assert np.any((runtime > 0.0) & (runtime < 1.0))
        assert np.all(loss[runtime == 0.0] > 0.0)
        np.testing.assert_allclose(model.dispatch_results.hourly_unmet_demand, 0.0, atol=1.0e-6)

    # Both trial directions must leave the accepted inventory untouched.
    final = tank.energy, tank.cold_fraction
    for hour in (0, 12):
        trial = plant.circuit.evaluate(100.0, 150.0, 15.0, hour=hour, runtime=0.4)
        assert trial["tank"].outputs["Opening Stored Cooling"] == pytest.approx(final[0])
        assert (tank.energy, tank.cold_fraction) == final


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_only_declared_external_cooling_is_sold(mode, tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    case = (
        (examples / f"orc_cascade_chiller_{mode}.txt")
        .read_text()
        .replace("orc_cascade_electric_load.csv", str(examples / "orc_cascade_electric_load.csv"))
    )
    path = tmp_path / "cooling_contract.txt"
    path.write_text(
        case
        + """
Parameter.power.Installed Capital Cost, 0 MUSD
Parameter.cooling_load.Fixed Annual O&M, 0 USD/year
Export.customer, cooling_load.cooling_received
Price.customer, 100 USD/MWh
Royalty Rate, 0.05
Royalty Revenue Basis, All energy sales
"""
    )
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.Calculate()
    plant, econ = model.surfaceplant, model.economics
    expected = plant.annual_cooling_kwh["chiller"] * 0.10 / 1e6
    assert expected[0] > 0
    assert econ.Cplant.value == econ.Coamplant.value == 0.0
    np.testing.assert_allclose(econ.CoolingRevenue.value[plant.construction_years.value :], expected)
    np.testing.assert_allclose(econ.ElecRevenue.value, 0.0)
    np.testing.assert_allclose(econ.HeatRevenue.value, 0.0)
    np.testing.assert_allclose(econ.annual_royalty_cost.value[plant.construction_years.value :], expected * 0.05)
    cashflow = econ.TotalRevenue.value.copy()
    econ.Calculate(model)
    np.testing.assert_allclose(econ.TotalRevenue.value, cashflow)


@pytest.mark.parametrize(
    ("terms", "message"),
    [
        ("Export.a, district.useful_heat\nExport.b, district.useful_heat\nPrice.a, 20\nPrice.b, 15", "already sold"),
        ("Export.a, power.brine_out\nPrice.a, 20", "Invalid external sale"),
        ("Price.unknown, 20", "matching export"),
        ("Export.a, district.useful_heat", "requires Price.a"),
        ("Export.a, plant.net_electricity\nPrice.a, 1 MW", "units compatible"),
        ("Export.a, plant.net_electricity\nPrice.a, 1\nPrice.a, 2", "Duplicate cascade input"),
        ("Parameter.mix.Fixed Annual O&M, -1", "nonnegative"),
    ],
)
def test_invalid_cascade_financial_inputs(terms, message, tmp_path):
    examples = Path(__file__).resolve().parents[1] / "examples"
    case = tmp_path / "invalid.txt"
    case.write_text((examples / "orc_cascade_baseload.txt").read_text() + "\n" + terms + "\n")

    def install_cascade():
        model = Model(enable_geophires_logging_config=False, input_file=case)
        model.read_parameters()
        model.surfaceplant.install(model, 1)

    with pytest.raises(ValueError, match=message):
        install_cascade()


def test_tank_only_discharge_and_recharge_with_actual_return_temperature():
    tank = ChilledWaterStorage("tank", None, None)
    tank.capacity.value = 0.1
    tank.initial.value = 1.0
    tank.read_parameters(None, {})
    dc = DataCenter("dc", None, None)
    recovery = HeatExchanger("recovery", None, None)
    recovery.target.value = 11.0
    chiller = AbsorptionChiller("chiller", None, None)
    cold = ColdWaterHeader("cold", None, None)
    warm = ReturnWaterHeader("warm", None, None)
    # The brine is too cool to drive refrigeration. Only a fraction of the
    # nominal hourly circulation is available from the small cold layer.
    result = tank.balance(dc, WaterStream(30.0, 75.0, 4200.0), 2.0, chiller, recovery, cold, warm, 12, 1.0)
    tank_out = result["tank"]
    assert result["chiller"].outputs["Cooling Delivered"] == 0.0
    assert tank_out.outputs["Cold Inventory Fraction"] == pytest.approx(0.0)
    assert tank_out.outputs["Discharge Rate"] == pytest.approx(0.08)
    # Warm water returning at 11 rather than 12 degC retains 0.02 MWh.
    assert tank_out.outputs["Stored Cooling"] == pytest.approx(0.02)
    assert result["warm"].outlets["to_tank"].temperature_c == pytest.approx(11.0)
    assert result["warm"].outlets["to_tank"].flow_kg_s == pytest.approx(tank_out.outlets["cold_out"].flow_kg_s)
    tank.commit(tank_out)
    result = tank.balance(dc, WaterStream(30.0, 100.0, 4200.0), 0.0, chiller, recovery, cold, warm, 13, 0.25)
    assert result["tank"].outlets["warm_out"].temperature_c == pytest.approx(11.0)
    assert result["tank"].outputs["Charge Rate"] == pytest.approx(0.32)
    assert result["chiller"].outputs["Cooling Delivered"] == pytest.approx(0.32)
    assert result["tank"].outputs["Stored Cooling"] == pytest.approx(0.1)


@pytest.mark.parametrize("mode", ["baseload", "dispatch"])
def test_hot_brine_storage_supplies_full_cascade(mode):
    examples = Path(__file__).resolve().parents[1] / "examples"
    model = Model(enable_geophires_logging_config=False, input_file=examples / f"orc_cascade_hot_storage_{mode}.txt")
    model.read_parameters()
    model.Calculate()
    plant = model.surfaceplant
    tank = plant.hot_tank
    meter = {k: v.value for k, v in tank.OutputParameterDict.items()}
    opening, supply = meter["Opening Temperature"], meter["Tank Temperature"]
    wells, loop = meter["Production Flow"], meter["Plant Loop Flow"]
    charged, draw, loss = meter["Well Heat Added"], meter["Heat Supplied to Plant"], meter["Standing Heat Loss"]
    factor = model.reserv.cpwater.value / 1.0e6

    np.testing.assert_allclose(opening[0], tank.initial.value)
    np.testing.assert_allclose(opening[1:], supply[:-1])
    np.testing.assert_array_equal(wells, meter["Injection Flow"])
    np.testing.assert_allclose((supply - opening) * tank.mass * factor / 3600.0, charged - draw - loss, atol=1.0e-8)
    np.testing.assert_allclose(np.diff(meter["Stored Heat"]), (charged - draw - loss)[1:], atol=1.0e-8)
    np.testing.assert_allclose(draw[loop > 0], (loop * (supply - meter["Plant Return Temperature"]) * factor)[loop > 0])
    np.testing.assert_allclose(plant.HeatkWhExtracted.value, [charged.sum() * 1000.0])
    np.testing.assert_allclose(plant.cascade_economics.export_mwh["grid"] * 1000.0, plant.grid_export_kwh)
    assert np.any((wells == 0.0) & (draw > 0.0))
    assert np.any((opening <= tank.lower.value) & (wells > 0.0) & (draw > 0.0))
    assert not np.any((opening >= tank.upper.value - 1.0e-8) & (wells > 0.0))
    assert np.max(supply) <= tank.upper.value + 1.0e-8

    injection = plant.circuit.components[plant.check].OutputParameterDict["Temperature Deviation"].value
    assert np.all(np.isnan(injection[wells == 0.0]))
    np.testing.assert_allclose(injection[wells > 0.0], supply[wells > 0.0] - model.wellbores.Tinj.value)
    if mode == "dispatch":
        d = model.dispatch_results
        well_c = d.hourly_produced_temperature
        np.testing.assert_allclose(wells, d.hourly_flow * model.wellbores.nprod.value * d.hourly_runtime_fraction)
        np.testing.assert_allclose(d.hourly_tentering_powerplant, supply)
        assert np.any((loop == 0.0) & (wells > 0.0))
        assert np.all(d.hourly_pumping_power[wells == 0.0] == 0.0)
        np.testing.assert_allclose(d.hourly_demand_served + d.hourly_unmet_demand, d.hourly_thermal_demand * 1000.0)
    else:
        well_c = np.interp(
            (np.arange(8760) + 0.5) / 8760.0, model.reserv.timevector.value, model.wellbores.ProducedTemperature.value
        )
    np.testing.assert_allclose(charged, wells * (well_c - supply) * factor, atol=1.0e-8)


def test_hot_brine_storage_cold_source_and_fractional_runtime():
    path = Path(__file__).resolve().parents[1] / "examples" / "orc_cascade_hot_storage_baseload.txt"
    model = Model(enable_geophires_logging_config=False, input_file=path)
    model.read_parameters()
    model.reserv.Calculate(model)
    plant = model.surfaceplant
    plant.install(model, 1)
    tank = plant.hot_tank
    tank.temperature = tank.lower.value - 2.0
    tank.charging = True
    for i, well_c in enumerate((115.0, 160.0)):
        state = plant.hot_tank_point(model, well_c, 50.0, 2.0, 18.0, 15.0, i, 0.5)
        result = state["cascade_results"][tank.name].outputs
        assert result["Plant Loop Flow"] == 9.0
        assert result["Heat Supplied to Plant"] > 0.0
        assert result["Opening Temperature"] == tank.temperature
        if i == 0:
            assert result["Production Flow"] == result["Well Pumping Power"] == 0.0
            assert not result["Within Temperature Range"]
        else:
            assert result["Production Flow"] == 50.0
            assert result["Well Pumping Power"] == 1.0
        delta = (result["Tank Temperature"] - tank.temperature) * tank.mass * model.reserv.cpwater.value / 3.6e9
        assert delta == pytest.approx(
            result["Well Heat Added"] - result["Heat Supplied to Plant"] - result["Standing Heat Loss"]
        )
        plant.record(i, state["cascade_results"], 0.5)
        assert tank.temperature == result["Tank Temperature"]
