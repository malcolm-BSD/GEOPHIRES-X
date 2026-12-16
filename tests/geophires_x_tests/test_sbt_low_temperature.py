"""Independent balances for the low-temperature, fixed-flow supercritical ORC example."""

from pathlib import Path

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.integrate import quad

from geophires_x.Model import Model
from geophires_x.Parameter import ParameterEntry


def test_low_temperature_sbt_energy_and_price():
    deck = Path(__file__).resolve().parents[1] / "examples" / "example_SBT_Lo_T.txt"
    model = Model(False, input_file=str(deck))
    model.read_parameters()
    model.Calculate()
    reservoir, plant, econ = model.reserv, model.surfaceplant, model.economics
    native = reservoir.NonLinearTime_temperature.value
    time = native[:, 0] / (365 * 86400)
    temperature = native[:, 1]
    np.testing.assert_equal(plant.TenteringPP.value[0], 3.0)
    # Frozen refinement benchmarks from 641 native nodes, independent of the .out
    # and the reporting cadence. Tolerances cover temporal discretization error.
    np.testing.assert_allclose(
        np.interp([1, 10, 30], time, temperature), [58.49902, 59.04738, 58.92028], atol=0.05, rtol=0
    )
    np.testing.assert_allclose(plant.NetkWhProduced.value.sum(), 559286.91, rtol=0.005)

    # Independent of the report interpolation, plant availability helper and annual integrator.
    ambient_k = 276.15

    def gross_mw(temp_c):
        availability = (
            quad(
                lambda k: (4.041650 - 0.01204 * k + 1.605e-5 * k * k) * (1 - ambient_k / k), ambient_k, temp_c + 273.15
            )[0]
            * 2.2046
            / 947.83
        )
        eta5 = -0.378 + 0.007604 * temp_c - 0.0000155 * temp_c**2
        eta15 = -0.37915 + 0.0074268 * temp_c - 0.00001499 * temp_c**2
        return 6 * availability * max(0.0, 1.2 * eta5 - 0.2 * eta15)

    head = reservoir.loop_hydraulics[1][:, 4]
    density = PropsSI("D", "T", 297.15, "P", 10e6, "Water")
    pump_mw = 6 * np.maximum(0.0, head) / (1000 * density * 0.75)
    gross, pumping = np.zeros(30), np.zeros(30)
    for i, dt in enumerate(np.diff(time)):
        year = int((time[i] + time[i + 1]) / 2)
        hours = dt * 8760 * 0.9
        average_gross = quad(
            lambda f, start, end: gross_mw(start + f * (end - start)),
            0,
            1,
            args=(temperature[i], temperature[i + 1]),
            epsabs=1e-12,
        )[0]
        gross[year] += 1000 * hours * average_gross
        pumping[year] += 1000 * hours * (pump_mw[i] + pump_mw[i + 1]) / 2
    net = gross - pumping
    np.testing.assert_allclose(plant.TotalkWhProduced.value, gross, rtol=1e-4, atol=0.05)
    np.testing.assert_allclose(plant.PumpingkWh.value, pumping, atol=1e-6)
    np.testing.assert_allclose(plant.NetkWhProduced.value, net, rtol=1e-4, atol=0.05)

    # Bulk rock inventory above 24 C at the midpoint of the 2.4--2.5 km target interval.
    initial_pj = 8136407202.64 * 2663 * 1112 * (3 + 2.45 * 31.25 - 24) / 1e15
    np.testing.assert_allclose(reservoir.InitialReservoirHeatContent.quantity().to("PJ").magnitude, initial_pj)
    np.testing.assert_allclose(
        plant.RemainingReservoirHeatContent.quantity().to("PJ").magnitude,
        initial_pj - np.cumsum(plant.HeatkWhExtracted.value) * 3.6e-9,
    )

    # BICYCLE debt/equity, tax, O&M and price escalation use the deck's default rates.
    years = np.arange(1, 31)
    discount = (1 + 0.5 * 0.05 * (1 - 0.02) + 0.5 * 0.10) ** -years
    escalation = 1.02**years
    capex = econ.CCap.value * 1e6
    recovery = capex / discount.sum()
    tax = (recovery - capex / 30) * 0.02 / 0.98
    cost = (recovery + tax + econ.Coam.value * 1e6 * escalation) / 0.98
    np.testing.assert_allclose(econ.LCOE.value, 100 * (cost @ discount) / (net @ (escalation * discount)), rtol=1e-5)

    finer = Model(False, input_file=str(deck))
    finer.InputParameters["Time steps per year"] = ParameterEntry("Time steps per year", "8")
    finer.read_parameters()
    finer.Calculate()
    np.testing.assert_array_equal(finer.reserv.NonLinearTime_temperature.value, native)
    np.testing.assert_allclose(finer.surfaceplant.NetkWhProduced.value, plant.NetkWhProduced.value, atol=1e-6, rtol=0)
    np.testing.assert_allclose(finer.economics.LCOE.value, econ.LCOE.value, rtol=1e-8)
