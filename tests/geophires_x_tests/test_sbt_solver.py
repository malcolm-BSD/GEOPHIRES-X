import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import erfc
from scipy.special import jv
from scipy.special import yv

from geophires_x.Model import Model
from geophires_x.NumpyUtils import np_trapz
from geophires_x.SBTHydraulics import upstream_weights
from geophires_x.SBTLinearSolver import NeighbourHistory
from geophires_x.SBTLinearSolver import cylinder_response
from geophires_x.SBTLinearSolver import solve_step


def corrected_dense_step(dt, theta, rates, upstream, heat, resistance, response, previous, inlet, rock_rhs, method):
    """Independently assemble the corrected dense equations, element by element (54e22884)."""
    n = len(previous)
    matrix = np.zeros((3 * n, 3 * n))
    rhs = np.zeros(3 * n)
    for i, rate in enumerate(rates):
        fluid = 3 * i
        wall, pulse = fluid + 1, fluid + 2
        if i == 0:
            matrix[fluid, fluid] = 1 / dt + rate * theta * 2
            rhs[fluid] = 1 / dt * previous[i] + rate * inlet * 2 - rate * previous[i] * (1 - theta) * 2
        else:
            matrix[fluid, ::3] = -rate * theta * upstream[i]
            matrix[fluid, fluid] += 1 / dt + rate * theta
            rhs[fluid] = previous[i] / dt + rate * (1 - theta) * (upstream[i] @ previous - previous[i])
        matrix[fluid, pulse] = heat[i]
        matrix[wall, fluid : pulse + 1] = (1, -1, resistance[i])
        matrix[pulse, wall] = 1
        matrix[pulse, 2::3] = response[i]
        rhs[pulse] = rock_rhs[i]
    return np.linalg.solve(matrix, rhs)


class JunctionTest(unittest.TestCase):
    def test_grouped_heat_history_against_individual_signed_pulses(self):
        # Two point sources and a finite line interact at different diffusion ages.
        spacing = np.array([1.0, 3.0, 8.0])
        receiver, source = np.array([1, 0, 1]), np.array([2, 1, 0])
        radii = np.array([[1.0, 1.0, 1.0], [2.4, 3.0, 3.7], [8.0, 8.0, 8.0]])

        def step(age, support_age=None):
            count = spacing.searchsorted(np.sqrt(age if support_age is None else support_age), side="right")
            values = (erfc(radii[:count] / np.sqrt(4 * age)) / radii[:count]) @ [0.25, 0.5, 0.25]
            return receiver[:count], source[:count], values

        cutoff_ages = spacing**2
        ages = np.sort(
            np.r_[
                np.geomspace(0.2, 1e5, 751),
                np.linspace(83, 83.02, 39),
                cutoff_ages,
                cutoff_ages * (1 - 1e-12),
                cutoff_ages * (1 + 1e-12),
            ]
        )[::-1]
        increments = np.random.default_rng(32).normal(size=(3, len(ages)))
        expected = np.zeros(3)
        for j, age in enumerate(ages):
            rows, cols, values = step(age)
            np.add.at(expected, rows, values * increments[cols, j])
        actual = NeighbourHistory(step, spacing, receiver, source, 1.0, 1.0).sum(ages, increments)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)

    def test_enthalpy_mixing(self):
        # One element per stem, then two per branch. The producer receives both outlets.
        weights = upstream_weights(1, 1, 2, np.array([15.0, 45.0]), 60.0)
        temperatures = np.array([22.0, 70.0, 33.0, 40.0, 44.0, 100.0])
        self.assertEqual(weights[1] @ temperatures, (15 * 40 + 45 * 100) / 60)

    def test_uloop_fine_mesh_with_layered_gradient(self):
        # Thermal diffusion reaches the neighboring laterals during the 30-year history.
        template = Path(__file__).resolve().parents[1] / "examples/example_SBT_ULoop.txt"
        with tempfile.TemporaryDirectory() as directory:
            deck = Path(directory) / "fine-loop.txt"
            deck.write_text(
                template.read_text()
                + """
Vertical Section Length, 500
Vertical Wellbore Spacing, 250
Lateral Spacing, 8
Discretization Length, 25
Number of Multilateral Sections, 6
Surface Temperature, 20
Gradients, 0.5, 33
Thicknesses, 0.25, 1.0
Plant Lifetime, 30
SBT Generate Wireframe Graphics, False
"""
            )
            model = Model(False, deck)
            model.read_parameters()
            model.Calculate()

        reservoir, wells, plant = model.reserv, model.wellbores, model.surfaceplant
        expected_rock = 20 + 0.25 * 0.5 + 0.25 * 33
        self.assertAlmostEqual(reservoir.Trock.value, expected_rock)
        native = reservoir.NonLinearTime_temperature.value[:, 1]
        self.assertGreater(np.max(native), 20)
        self.assertLessEqual(np.max(native), expected_rock)
        np.testing.assert_allclose(
            plant.HeatExtracted.value,
            wells.nprod.value
            * wells.prodwellflowrate.value
            * reservoir.cpwater.value
            * (wells.ProducedTemperature.value - wells.Tinj.value)
            / 1e6,
        )

    def test_isothermal_trajectories(self):
        fixture = Path(__file__).resolve().parents[2] / "benchmarks/rice_sbt.txt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "isothermal.txt"
            for diameter, theta in [(0.156, 0.0), (0.3048, 0.5), (0.156, 1.0)]:
                with self.subTest(diameter=diameter, theta=theta):
                    # CI uses the same diameter ratio and junction on a smaller mesh.
                    path.write_text(
                        fixture.read_text() + f"\nGradient 1, 0\nInjection Temperature, 22\n"
                        f"Nonvertical Wellbore Diameter, {diameter}\nSBT Percent Implicit Euler Scheme, {theta}\n"
                        "Number of Multilateral Sections, 2\nPlant Lifetime, 1\n"
                    )
                    model = Model(False, path)
                    model.read_parameters()

                    def equilibrium_step(*args):
                        solution = solve_step(*args)
                        # All native fluid/wall offsets and heat pulses must stay zero.
                        np.testing.assert_array_equal(solution, np.zeros_like(solution))
                        return solution

                    with patch("geophires_x.SBTReservoir.solve_step", equilibrium_step):
                        model.reserv.Calculate(model)
                    np.testing.assert_allclose(
                        model.reserv.NonLinearTime_temperature.value[:, 1], 22, atol=1e-6, rtol=0
                    )

    def test_full_cylinder_tables(self):
        for count, points in ((25, 200), (50, 400), (100, 500), (200, 1000), (400, 2000)):
            grid = np.logspace(-10, 8, points)
            arguments = np.logspace(-5, 5, count)
            expected = [
                2
                / (2.5 * np.pi**3)
                * np_trapz((1 - np.exp(-(grid**2) * a)) / (grid**3 * (jv(1, grid) ** 2 + yv(1, grid) ** 2)), grid)
                for a in arguments
            ]
            np.testing.assert_array_equal(expected, cylinder_response(arguments, grid, 2.5))

    def test_raw_trajectories_at_all_accuracy_levels(self):
        fixture = Path(__file__).resolve().parents[2] / "benchmarks/rice_sbt.txt"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "loop.txt"
            for accuracy in range(1, 6):
                with self.subTest(accuracy=accuracy):
                    path.write_text(
                        fixture.read_text() + f"\nSBT Accuracy Desired, {accuracy}\n"
                        "Number of Multilateral Sections, 2\nPlant Lifetime, 1\n"
                    )
                    history = []
                    for solver in (corrected_dense_step, solve_step):
                        trajectory = []

                        previous_step = None

                        def record(*args, solver=solver, trajectory=trajectory):
                            nonlocal previous_step
                            solution = solver(*args[:-1], "sparse")
                            # Coupling can take several trials for one timestep. Compare its
                            # accepted solution, independently of nonlinear iteration count.
                            previous = args[7]
                            if previous is previous_step:
                                trajectory[-1] = solution.copy()
                            else:
                                trajectory.append(solution.copy())
                            previous_step = previous
                            return solution

                        model = Model(False, path)
                        model.read_parameters()
                        with patch("geophires_x.SBTReservoir.solve_step", record):
                            model.reserv.Calculate(model)
                        history.append(np.asarray(trajectory).reshape(len(trajectory), -1, 3))
                    np.testing.assert_allclose(history[1][:, :, :2], history[0][:, :, :2], atol=1e-6, rtol=0)
                    np.testing.assert_allclose(history[1][:, :, 2], history[0][:, :, 2], atol=1e-6, rtol=1e-8)

    def test_step_equivalence_and_singularity(self):
        n = 40
        rates = np.linspace(0.1, 1, n)
        up = np.eye(n, k=-1)
        args = (200.0, 0.7, rates, up, -rates, rates, np.eye(n), rates, 20.0, rates)
        np.testing.assert_allclose(solve_step(*args, "sparse"), solve_step(*args, "dense"), atol=1e-12)
        for method in ["dense", "sparse"]:
            with self.assertRaisesRegex(np.linalg.LinAlgError, "SBT linear system"):
                solve_step(1.0, 1.0, rates, up, rates * 0, rates * 0, np.zeros_like(up), rates, 20.0, rates, method)
