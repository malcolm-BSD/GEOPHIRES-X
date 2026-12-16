import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from geophires_x.Model import Model
from geophires_x.Parameter import ParameterEntry
from geophires_x_client import GeophiresInputParameters
from geophires_x_client import GeophiresXClient
from tests.base_test_case import BaseTestCase


class SurfacePlantTestCase(BaseTestCase):
    def test_plant_selection_by_end_use(self):
        from geophires_x.SurfacePlantDoubleFlash import SurfacePlantDoubleFlash
        from geophires_x.SurfacePlantIndustrialHeat import SurfacePlantIndustrialHeat
        from geophires_x.SurfacePlantSubcriticalORC import SurfacePlantSubcriticalOrc

        for end_use, plant_type, expected in (
            ("1", None, SurfacePlantSubcriticalOrc),
            ("42", None, SurfacePlantSubcriticalOrc),
            ("42", "4", SurfacePlantDoubleFlash),
            ("2", None, SurfacePlantIndustrialHeat),
        ):
            with self.subTest(end_use=end_use, plant_type=plant_type):
                model = self._workaround_module_initialization_order_dependency()
                model.InputParameters = {"End-Use Option": ParameterEntry("End-Use Option", end_use)}
                if plant_type is not None:
                    model.InputParameters["Power Plant Type"] = ParameterEntry("Power Plant Type", plant_type)
                model.read_parameters()
                self.assertIsInstance(model.surfaceplant, expected)

    def test_missing_plant_outlet_pressure_silently_uses_default_behavior(self):
        test_cases = [
            ("Subcritical ORC", "1", True),
            ("Single-Flash", "3", False),
        ]

        for plant_name, plant_type, expected_builtin_correlation in test_cases:
            with self.subTest(plant_name=plant_name):
                model = self._workaround_module_initialization_order_dependency()
                model.InputParameters = {
                    "End-Use Option": ParameterEntry("End-Use Option", "1"),
                    "Power Plant Type": ParameterEntry("Power Plant Type", plant_type),
                }

                with patch.object(model.logger, "warning") as warning:
                    model.surfaceplant.read_parameters(model)

                warning.assert_not_called()
                self.assertEqual(
                    expected_builtin_correlation,
                    model.surfaceplant.usebuiltinoutletplantcorrelation.value,
                )
                if not expected_builtin_correlation:
                    self.assertEqual(100, model.surfaceplant.plant_outlet_pressure.value)

    def test_integrate_time_series_slice_1_time_step_per_year(self):
        self._workaround_module_initialization_order_dependency()
        from geophires_x.SurfacePlant import SurfacePlant

        time_steps_per_year = 1
        utilization_factor = 0.9

        def _integrate_slice(series: np.ndarray, _i: int) -> np.float64:
            return SurfacePlant.integrate_time_series_slice(series, _i, time_steps_per_year, utilization_factor)

        plant_lifetime = 20
        ElectricityProduced = [
            456.1403991563267,
            456.1403991563267,
            456.9435504549861,
            457.36358815671883,
            457.6422257879382,
            457.8482065397373,
            458.01033644148254,
            458.1433031993208,
            458.2555647922617,
            458.35241646970593,
            458.4373827710431,
            458.51292228292505,
            458.58081486894883,
            458.6423884476247,
            458.69865878571187,
            458.7504193786508,
            458.7983013143066,
            458.84281435825204,
            458.8843758887934,
            458.9233317382275,
        ]

        NetElectricityProduced = [
            402.39393233698496,
            402.39393233698496,
            403.2023017770401,
            403.6250678276089,
            403.9055150923539,
            404.11283347253067,
            404.2760161602529,
            404.40984628330665,
            404.52283676542146,
            404.6203172528295,
            404.70583517837395,
            404.78186509759365,
            404.8501984341015,
            404.9121717307827,
            404.9688073512418,
            405.020903944086,
            405.0690966955198,
            405.11389868149865,
            405.15572999069246,
            405.19493870111074,
        ]

        TotalkWhProduced = np.zeros(plant_lifetime)
        NetkWhProduced = np.zeros(plant_lifetime)
        for i in range(plant_lifetime):
            TotalkWhProduced[i] = _integrate_slice(ElectricityProduced, i)
            NetkWhProduced[i] = _integrate_slice(NetElectricityProduced, i)

        self.assertAlmostEqual(3194711457.45603, NetkWhProduced[-1], places=3)
        self.assertAlmostEqual(TotalkWhProduced[-2], TotalkWhProduced[-1], delta=308_000)

    def _workaround_module_initialization_order_dependency(self) -> Model:
        stash_cwd = Path.cwd()
        stash_sys_argv = sys.argv

        sys.argv = [""]

        m = Model(enable_geophires_logging_config=False)

        sys.argv = stash_sys_argv
        os.chdir(stash_cwd)

        return m

    def test_flash_plant_with_impedance_model_warning(self):
        try:
            with self.assertLogs(level="WARNING") as logs:
                params = GeophiresInputParameters(
                    {
                        "Reservoir Impedance": 0.001,
                        "Power Plant Type": 4,
                    }
                )
                GeophiresXClient().get_geophires_result(params)
                self.assertHasLogRecordWithMessage(
                    logs,
                    "Flash plant is being used with impedance model. When reservoir impedance "
                    "is specified, no flashing is allowed in production wells or at surface.",
                )
        except AssertionError as ae:
            if "CI" in os.environ or "TOXPYTHON" in os.environ:
                # TODO to investigate and fix
                self.skipTest("Skipping due to intermittent failure on GitHub Actions")
            else:
                raise ae

    def test_heat_rate_is_deprecated_and_ignored(self):
        input_file = Path(__file__).parent.parent / "examples" / "example3.txt"
        client = GeophiresXClient(enable_caching=False)

        baseline = client.get_geophires_result(
            GeophiresInputParameters(
                from_file_path=input_file,
                params={"Print Output to Console": 0},
            )
        )

        with self.assertLogs(level="WARNING") as logs:
            deprecated = client.get_geophires_result(
                GeophiresInputParameters(
                    from_file_path=input_file,
                    params={"Heat Rate": 0.9, "Print Output to Console": 0},
                )
            )

        self.assertHasLogRecordWithMessage(
            logs,
            '"Heat Rate" is deprecated and ignored; use "Starting Heat Sale Price", '
            '"Ending Heat Sale Price", "Heat Escalation Rate Per Year", and '
            '"Heat Escalation Start Year" instead.',
        )
        self.assertEqual(
            baseline.result["SUMMARY OF RESULTS"],
            deprecated.result["SUMMARY OF RESULTS"],
        )
        self.assertEqual(
            baseline.result["REVENUE & CASHFLOW PROFILE"],
            deprecated.result["REVENUE & CASHFLOW PROFILE"],
        )

    def test_one_time_step_per_year_and_one_year_lifetime(self):
        input_file = Path(__file__).parent.parent / "examples" / "Fervo_Project_Cape-2.txt"
        params = GeophiresInputParameters(
            from_file_path=input_file,
            params={"Plant Lifetime": 1, "Time steps per year": 1},
        )

        result = GeophiresXClient().get_geophires_result(params)

        self.assertEqual(1, result.result["ECONOMIC PARAMETERS"]["Project lifetime"]["value"])
