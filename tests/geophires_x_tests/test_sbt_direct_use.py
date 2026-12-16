from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.integrate import quad

from geophires_x.Model import Model
from geophires_x.SBTReservoir import subdivide_pipe_nodes


def test_refinement_preserves_each_drilled_segment_and_lateral():
    deck = Path(__file__).resolve().parents[1] / "examples/example_SBT_ULoop.txt"
    model = Model(False, input_file=str(deck))
    model.read_parameters()
    factor = model.reserv.pipe_subdivisions.value
    assert factor == 2
    coords = model.wellbores.uloop_wireframe()
    for offset in (0, 3, 6):
        original = np.stack(coords[offset : offset + 3], axis=-1)
        fine = np.stack([subdivide_pipe_nodes(v, factor) for v in coords[offset : offset + 3]], axis=-1)
        np.testing.assert_array_equal(fine[::factor], original)
        segment = np.linalg.norm(np.diff(original, axis=0), axis=-1)
        refined = np.linalg.norm(np.diff(fine, axis=0), axis=-1)
        np.testing.assert_allclose(refined, np.repeat(segment / factor, factor, axis=0))


def test_uloop_depth_and_direct_use_calendar_balances():
    deck = Path(__file__).resolve().parents[1] / "examples/example_SBT_ULoop.txt"
    model = Model(False, input_file=str(deck))
    model.read_parameters()
    r, wells, plant = model.reserv, model.wellbores, model.surfaceplant
    with patch.object(r, "Calculate_Uloop"):
        r.Calculate(model)
    assert r.depth.quantity().to("m").magnitude == 2000

    # Two calendar years with a cold startup, shut-in and prescribed restart.
    plant.plant_lifetime.value = 2
    time = np.array([0.0, 0.4, 1.1, 1.25, 2.0])
    outlet = np.array([12.0, 55.0, 24.0, 27.0, 46.0])
    inlet = np.array([20.0, 20.0, 30.0, 30.0, 20.0])
    flow = np.array([20.0, 12.0, 0.0, 0.0, 20.0])
    pump = np.array([0.01, 0.05, 0.0, 0.0, 0.02])
    history = np.zeros((len(time), 6))
    history[:, 5] = pump
    r.loop_hydraulics = time, history
    r.operating_profiles = flow, inlet
    r.NonLinearTime_temperature.value = np.column_stack((time * 31536000, outlet))
    r.timevector.value = time
    r.Tresoutput.value = outlet
    wells.Calculate(model)
    np.testing.assert_allclose(wells.tot_vert_m.value, 4000)
    # One straight 1000 m lateral and one curved lateral between the same wells.
    assert 2000 < wells.tot_lateral_m.value < 2020
    np.testing.assert_allclose(wells.total_drilled_length.value, (4000 + wells.tot_lateral_m.value) / 1000)
    r.cpwater.value = 4200.0
    plant.Calculate(model)

    def heat(t):
        return 4200e-6 * np.interp(t, time, flow) * np.interp(t, time, outlet - inlet)

    def annual(fn):
        return [
            8760 * 1000 * 0.60 * quad(fn, yr, yr + 1, points=time[(time > yr) & (time < yr + 1)], epsabs=1e-10)[0]
            for yr in range(2)
        ]

    np.testing.assert_allclose(plant.HeatkWhExtracted.value, annual(heat))
    np.testing.assert_allclose(plant.HeatkWhProduced.value, annual(lambda t: 0.82 * max(heat(t), 0)))
    np.testing.assert_allclose(plant.PumpingkWh.value, annual(lambda t: np.interp(t, time, pump)))
    assert plant.HeatProduced.value[0] == 0.0
    expected_peak = max(heat(t) for t in np.linspace(0, 2, 10001))
    np.testing.assert_allclose(plant.design_heat_extracted_mw, expected_peak, rtol=1e-6)
