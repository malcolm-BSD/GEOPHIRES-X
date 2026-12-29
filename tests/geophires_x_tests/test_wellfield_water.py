import re
from pathlib import Path

import numpy as np
import pytest

from geophires_x.Model import Model


def assert_water_report(text, annual_volumes):
    average = re.search(r"Average Annual Makeup Water Volume:\s+([\d.]+) m\*\*3/yr", text)
    assert average is not None
    assert float(average.group(1)) == pytest.approx(np.mean(annual_volumes), abs=0.005)
    table = text.split("***ANNUAL WELLFIELD WATER USE***")[1].strip().split("\n\n", 1)[0].splitlines()
    assert table[0].split() == ["Operating", "Year", "Makeup", "Water", "(m**3)"]
    assert [row.split() for row in table[1:]] == [
        [str(year), f"{volume:.2f}"] for year, volume in enumerate(annual_volumes, start=1)
    ]


@pytest.mark.parametrize("injectors", [1, 2, 3])
def test_impedance_power_uses_total_injected_mass(tmp_path, injectors):
    case = tmp_path / "unequal-wells.txt"
    case.write_text(
        f"Reservoir Model, 4\nReservoir Impedance, 0.5\nNumber of Production Wells, 2\n"
        f"Number of Injection Wells, {injectors}\nProduction Flow Rate per Well, 50\n"
        "Water Loss Fraction, 0.02\nPlant Lifetime, 1\n"
    )
    model = Model(enable_geophires_logging_config=False, input_file=case)
    model.read_parameters()
    model.reserv.Calculate(model)
    wells = model.wellbores
    wells.Calculate(model)
    expected_mw = wells.DPOverall.value * 102 / wells.rhowaterinj / model.surfaceplant.pump_efficiency.value / 1000
    assert np.all(expected_mw > 0)
    np.testing.assert_allclose(wells.PumpingPower.value, expected_mw)


@pytest.mark.parametrize(
    ("mode", "cap", "fixed_bill"),
    [("baseload", 1.0, False), ("dispatch", 1.0, False), ("dispatch", 0.5, True)],
)
def test_hot_tank_makeup_meter_and_price(tmp_path, mode, cap, fixed_bill):
    examples = Path(__file__).resolve().parents[1] / "examples"
    source = (examples / f"orc_cascade_hot_storage_{mode}_75_25_4p5km.txt").read_text()
    source = source.replace("orc_cascade_electric_load.csv", str(examples / "orc_cascade_electric_load.csv"))
    settings = "\nWater Loss Fraction, 0.02\nMakeup Water Price, 2 USD/m**3\nWater Cost Adjustment Factor, 1.5\n"
    if mode == "dispatch":
        settings += f"Maximum Dispatch Flow Fraction, {cap}\n"
    if fixed_bill:
        settings += "Water Cost, 0.012 MUSD/yr\n"
    case = tmp_path / "water.txt"
    case.write_text(source + settings)
    model = Model(enable_geophires_logging_config=False, input_file=case)
    model.read_parameters()
    model.Calculate()
    production = model.surfaceplant.hot_tank.OutputParameterDict["Production Flow"].value
    tonnes = np.sum(production) * 3600 / 1000
    assert tonnes > 0
    wells = model.wellbores
    np.testing.assert_allclose(wells.OutputParameterDict["Annual Wellfield Production"].value, [tonnes])
    np.testing.assert_allclose(wells.OutputParameterDict["Annual Wellfield Injection"].value, [tonnes * 1.02])
    np.testing.assert_allclose(wells.annual_makeup_volume.value, [tonnes * 0.02])
    expected_musd = 0.012 if fixed_bill else tonnes * 0.02 * 2 * 1.5 / 1e6
    np.testing.assert_allclose(model.economics.annual_water_cost.value, [expected_musd])
    assert model.economics.Coamwater.value == pytest.approx(expected_musd)
    report = tmp_path / "water.out"
    model.outputs.output_file = str(report)
    model.outputs.PrintOutputs(model)
    assert_water_report(report.read_text(encoding="utf-8"), [tonnes * 0.02])


def test_baseload_profile_integrates_at_year_boundaries_and_honors_total_om(tmp_path, monkeypatch):
    case = tmp_path / "profile.txt"
    case.write_text(
        "Plant Lifetime, 2\nNumber of Production Wells, 2\nWater Loss Fraction, 0.1\n"
        "Utilization Factor, 0.5\nTotal O&M Cost, 3\n"
    )
    model = Model(enable_geophires_logging_config=False, input_file=case)
    model.read_parameters()
    model.Calculate()
    wells = model.wellbores
    # Each well ramps linearly from 10 to 30 kg/s over two years, with no sample at the year boundary.
    model.reserv.timevector.value = np.array([0.0, 2.0])
    monkeypatch.setattr(type(wells), "operating_flow_rate", property(lambda self: np.array([10.0, 30.0])))
    model.economics.calculate_operating_and_maintenance_costs(model)
    np.testing.assert_allclose(wells.annual_makeup_volume.value, np.array([15, 25]) * 2 * 0.5 * 31536 * 0.1)
    np.testing.assert_array_equal(model.economics.annual_water_cost.value, [0.0, 0.0])
    assert model.economics.Coam.value == pytest.approx(3)
    report = tmp_path / "annual-water.out"
    model.outputs.output_file = str(report)
    model.outputs.PrintOutputs(model)
    assert_water_report(report.read_text(encoding="utf-8"), wells.annual_makeup_volume.value)


def test_water_price_and_fixed_bill_precedence(tmp_path):
    settings = "Plant Lifetime, 1\nWater Loss Fraction, 0.02\nWater Cost Adjustment Factor, 1.5\n"
    cases = [
        ("", 0.925, None),
        ("Makeup Water Price, 0", 0, None),
        ("Makeup Water Price, 2", 2, None),
        ("Makeup Water Price, 2\nWater Cost, 0.012", 2, 0.012),
        ("Makeup Water Price, 2\nWater Cost, 0.012\nTotal O&M Cost, 3", 2, 0),
    ]
    reference_volume = None
    for index, (overrides, price, fixed_bill) in enumerate(cases):
        deck = tmp_path / f"price-{index}.txt"
        deck.write_text(settings + overrides + "\n")
        model = Model(enable_geophires_logging_config=False, input_file=deck)
        model.read_parameters()
        model.Calculate()
        volume = model.wellbores.annual_makeup_volume.value
        assert np.all(volume > 0)
        if reference_volume is None:
            reference_volume = volume.copy()
        np.testing.assert_array_equal(volume, reference_volume)
        assert model.economics.makeup_water_price.value == price
        expected = volume * price * 1.5 / 1e6 if fixed_bill is None else fixed_bill
        np.testing.assert_allclose(model.economics.annual_water_cost.value, expected)
        assert model.economics.Coamwater.value == pytest.approx(np.mean(expected))
