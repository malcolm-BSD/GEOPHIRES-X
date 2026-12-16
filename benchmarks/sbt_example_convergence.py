"""Run a fixed-route SBT mesh refinement and independently check these two example decks."""

import argparse
import importlib
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.constants import g
from scipy.integrate import quad

from geophires_x.Model import Model
from geophires_x.Parameter import ParameterEntry


def check_balances(model, heat):
    r, p, e = model.reserv, model.surfaceplant, model.economics
    time, heads = r.loop_hydraulics
    temp = r.NonLinearTime_temperature.value[:, 1]
    flow, inlet, efficiency, utilization = (20, 20, 0.8, 0.6) if heat else (80, 60, 0.75, 0.9)
    inlet_density = PropsSI("D", "T", inlet + 273.15, "P", 1e7, "Water")
    pump = flow * np.maximum(0, heads[:, 4]) / (1000 * efficiency * inlet_density)
    np.testing.assert_allclose(heads[:, 5], pump, atol=1e-11)
    years = p.plant_lifetime.value
    mean_temp = np.diff(time) @ ((temp[:-1] + temp[1:]) / 2) / years
    cp = PropsSI("C", "T", mean_temp + 273.15, "P", (2000 if heat else 5850) * 1000 * g, "Water")

    def power(t):
        if heat:
            return max(0, t - inlet) * flow * cp * 0.82 / 1e6
        # Integrate water availability from the deck's 10 C ambient datum.
        availability = (
            quad(lambda k: (4.041650 - 0.01204 * k + 1.605e-5 * k**2) * (1 - 283.15 / k), 283.15, t + 273.15)[0]
            * 2.2046
            / 947.83
        )
        eta5 = -0.378 + 0.007604 * t - 0.0000155 * t**2
        eta15 = -0.37915 + 0.0074268 * t - 0.00001499 * t**2
        return flow * availability * max(0, (eta5 + eta15) / 2)

    useful, pumping = np.zeros(years), np.zeros(years)
    for i, dt in enumerate(np.diff(time)):
        year = int((time[i] + time[i + 1]) / 2)
        weight = dt * utilization * 8760 * 1000
        useful[year] += weight * quad(lambda f, a, b: power(a + f * (b - a)), 0, 1, args=(temp[i], temp[i + 1]))[0]
        pumping[year] += weight * (pump[i] + pump[i + 1]) / 2
    np.testing.assert_allclose(p.PumpingkWh.value, pumping, atol=2e-5)
    annual = useful if heat else useful - pumping
    np.testing.assert_allclose(p.HeatkWhProduced.value if heat else p.NetkWhProduced.value, annual, rtol=1e-5, atol=0.1)

    capex, om = e.CCap.value * 1e6, e.Coam.value * 1e6
    if heat:
        discount = 1.07 ** -np.arange(years)
        costs = capex + (om + pumping * p.electricity_cost_to_buy.value) @ discount
        discounted_energy = annual @ discount
        price = 293.1 * costs / discounted_energy
        np.testing.assert_allclose(r.InitialReservoirHeatContent.value, 607.2)
    else:
        year = np.arange(1, years + 1)
        discount = (1 + 0.5 * 0.05 * 0.98 + 0.5 * 0.10) ** -year
        escalation = 1.02**year
        recovery = capex / sum(discount)
        tax = (recovery - capex / years) * 0.02 / 0.98
        costs = ((recovery + tax + om * escalation) / 0.98) @ discount
        discounted_energy = annual @ (discount * escalation)
        price = 100 * costs / discounted_energy
    np.testing.assert_allclose(e.LCOH.value if heat else e.LCOE.value, price, rtol=1e-5)
    return {
        "native_nodes": len(time),
        "cells_per_pipe_segment": r.pipe_subdivisions.value,
        "price": price,
        "price_unit": "USD/MMBtu" if heat else "cents/kWh",
        "lifetime_kWh": sum(annual),
        "annual_kWh": annual.tolist(),
        "annual_pumping_kWh": pumping.tolist(),
        "discounted_cost_USD": costs,
        "discounted_energy_kWh": discounted_energy,
        "year_end_C": np.interp(np.arange(1, years + 1), time, temp).tolist(),
        "max_outlet_C": float(max(temp)),
        "capex_USD": capex,
        "annual_om_USD": om,
    }


def run(case, temporal, spatial, report_steps, cells_per_segment=None):
    module = importlib.import_module("geophires_x.SBTReservoir")
    heat = case == "ULoop"
    deck = Path(__file__).resolve().parents[1] / "tests" / "examples" / f"example_SBT_{case}.txt"
    model = Model(False, input_file=str(deck))
    model.InputParameters["Time steps per year"] = ParameterEntry("Time steps per year", str(report_steps))
    model.read_parameters()
    if cells_per_segment is None:
        model.reserv.pipe_subdivisions.value *= spatial
    else:
        model.reserv.pipe_subdivisions.value = cells_per_segment
    startup = module.startup_time_points

    def refined_startup(*args):
        grid = np.unique(np.r_[np.arange(0, 1000, 100), np.arange(1000, 10001, 1000), startup(*args)])
        return module.subdivide_pipe_nodes(grid, temporal)

    with ExitStack() as stack:
        stack.enter_context(patch.object(module, "_SBT_FINE_LOG_INTERVALS", module._SBT_FINE_LOG_INTERVALS * temporal))
        stack.enter_context(patch.object(module, "startup_time_points", refined_startup))
        model.Calculate()
    return check_balances(model, heat)


def check_convergence(result, baseline):
    """Check every project year as well as the levelized price and lifetime total."""
    if result["case"] != baseline["case"]:
        raise ValueError("The baseline must use the same example deck.")
    np.testing.assert_allclose(result["price"], baseline["price"], rtol=0.005, atol=0, err_msg="Levelized price")
    np.testing.assert_allclose(
        result["lifetime_kWh"], baseline["lifetime_kWh"], rtol=0.005, atol=0, err_msg="Lifetime output"
    )
    np.testing.assert_allclose(result["annual_kWh"], baseline["annual_kWh"], rtol=0.01, atol=0, err_msg="Annual output")
    np.testing.assert_allclose(
        result["year_end_C"], baseline["year_end_C"], rtol=0, atol=0.05, err_msg="Year-end outlet"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["Hi_T", "ULoop"])
    parser.add_argument("--temporal", type=int, default=1)
    mesh = parser.add_mutually_exclusive_group()
    mesh.add_argument("--spatial", type=int, default=1, help="Multiply the example's cells per pipe segment.")
    mesh.add_argument("--cells-per-segment", type=int, help="Use an absolute cell count on the same drilled route.")
    parser.add_argument("--report-steps", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path, help="Check the refinement against a saved baseline JSON.")
    args = parser.parse_args()
    if min(args.temporal, args.spatial, args.report_steps) < 1 or (
        args.cells_per_segment is not None and args.cells_per_segment < 1
    ):
        parser.error("Refinement factors and report steps must be positive.")
    result = run(args.case, args.temporal, args.spatial, args.report_steps, args.cells_per_segment)
    result.update(
        case=args.case,
        temporal=args.temporal,
        spatial=args.spatial if args.cells_per_segment is None else None,
        report_steps=args.report_steps,
    )
    serialized = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)
    if args.compare:
        check_convergence(result, json.loads(args.compare.read_text(encoding="utf-8")))
