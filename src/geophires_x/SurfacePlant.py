from __future__ import annotations

import copy
import numpy as np

from .EconomicsUtils import CONSTRUCTION_CAPEX_SCHEDULE_PARAMETER_NAME
from .GeoPHIRESUtils import quantity, saturation_pressure_water_MPa
from .NumpyUtils import np_trapz
from .OptionList import DispatchDemandSource, DispatchFlowStrategy, EndUseOptions, OperatingMode, PlantType, \
    TESSChargeControlStrategy, TESSPressureMode, TESSWorkingFluid
from .Parameter import boolParameter, floatParameter, intParameter, OutputParameter, ReadParameter, \
    TimeSeriesParameter, strParameter, \
    coerce_int_params_to_enum_values
from .SurfacePlantUtils import MAX_CONSTRUCTION_YEARS
from .Units import *
import geophires_x.Model as Model


class SurfacePlant:
    @staticmethod
    def integrate_time_series_slice(
        series: np.ndarray,
        _i: int,
        time_steps_per_year: int,
        utilization_factor: float
    ) -> np.float64:
        slice_start_index = _i * time_steps_per_year
        slice_end_index = ((_i + 1) * time_steps_per_year) + 1
        _slice = list(series[slice_start_index:slice_end_index])

        # Note that len(_slice) - 1 may be less than time_steps_per_year for the last slice.

        if len(_slice) == 1:
            extrapolated_future_datapoint = _slice[0]
            if slice_start_index - 1 > 0:
                delta = series[slice_start_index] - series[slice_start_index - 1]
                extrapolated_future_datapoint = _slice[0] + delta
            _slice.append(extrapolated_future_datapoint)

        dx_steps = len(_slice) - 1

        integral = np_trapz(
            _slice,
            dx=1. / dx_steps * 365. * 24.
        )

        return integral * 1000. * utilization_factor

    def remaining_reservoir_heat_content(self, InitialReservoirHeatContent: np.ndarray, HeatkWhExtracted:  np.ndarray) -> np.ndarray:
        """
        Calculate reservoir heat content
        :param InitialReservoirHeatContent: Initial reservoir heat content [PJ]
        :param HeatkWhExtracted: Heat extracted from reservoir [kWh]
        :return: Remaining reservoir heat content [PJ]

        """
        # calculate reservoir heat content
        return InitialReservoirHeatContent - np.add.accumulate(HeatkWhExtracted) * 3600 * 1E3 / 1E15

    def power_plant_entering_temperature(self, enduse_option: EndUseOptions, timevector: np.ndarray,
                                         T_chp_bottom: float, ProducedTemperature: np.ndarray) -> np.ndarray:
        """
        Calculate power plant entering temperature based on end-use option and power plant type (see docs for details)
        :param enduse_option: end-use option
        :param timevector: time vector
        :param T_chp_bottom: power plant entering temperature used in CHP bottoming cycle
        :param ProducedTemperature: produced temperature
        :return: power plant entering temperature

        """
        if enduse_option in [EndUseOptions.COGENERATION_BOTTOMING_EXTRA_ELECTRICITY, EndUseOptions.COGENERATION_BOTTOMING_EXTRA_HEAT]:
            TenteringPP = np.full(len(timevector), T_chp_bottom)
        else:
            TenteringPP = ProducedTemperature
        return TenteringPP

    def availability_water(self, T0: float, T1: float, T2: float) -> float:
        """
        Availability water: copied from GEOPHIRES v1.0 Fortran Code
        :param T0: T0
        :param T1: T1
        :param T2: T2
        :return: Availability water [MJ/kg]
        """
        A = 4.041650
        B = -1.204E-2
        C = 1.60500E-5

        T0 = T0 + 273.15
        T1 = T1 + 273.15
        T2 = T2 + 273.15
        availability = ((A - B * T0) * (T1 - T2) + (B - C * T0) / 2.0 * (T1 ** 2 - T2 ** 2) + C / 3.0 * (
                T1 ** 3 - T2 ** 3) - A * T0 * np.log(T1 / T2)) * 2.2046 / 947.83  # MJ/kg

        return availability

    def ambient_temperature_profile(self, model: Model, target_length: int):
        weather_data = getattr(model, "weather_data", None)
        if weather_data is None:
            return self.ambient_temperature.value

        hourly_data = getattr(weather_data, "hourly_data", None)
        if hourly_data is None or "temperature_2m" not in hourly_data or len(hourly_data) == 0:
            return self.ambient_temperature.value

        hourly_temperature = np.asarray(hourly_data["temperature_2m"], dtype=float)
        if target_length <= 0:
            return np.array([], dtype=float)
        if len(hourly_temperature) == target_length:
            return hourly_temperature.copy()

        return hourly_temperature[np.arange(target_length) % len(hourly_temperature)]

    def electricity_temperature_coefficients(
        self,
        ambient_temperature,
        low_temperature_coefficients: tuple[float, ...],
        high_temperature_coefficients: tuple[float, ...],
    ):
        ambient = np.asarray(ambient_temperature, dtype=float)
        if ambient.ndim == 0:
            return low_temperature_coefficients if float(ambient) < 15.0 else high_temperature_coefficients

        low_temperature_mask = ambient < 15.0
        return tuple(
            np.where(low_temperature_mask, low_coefficient, high_coefficient)
            for low_coefficient, high_coefficient in zip(low_temperature_coefficients, high_temperature_coefficients)
        )

    def reinjection_temperature(self, model: Model, ambient_temperature: float, TenteringPP: np.ndarray, Tinj: float,
                                C01: float, C11: float, C21: float, D01: float, D11: float, D21: float,
                                C02: float, C12: float, C22: float, D02: float, D12: float, D22: float) -> tuple:
        """
        Calculate reinjection temperature based on ambient temperature, power plant entering temperature and injection temperature.
        (see docs for details)
        :param model: The container class of the application, giving access to everything else, including the logger
        :param ambient_temperature: ambient temperature
        :param TenteringPP: power plant entering temperature
        :param Tinj: injection temperature
        :param C01: C01
        :param C11: C11
        :param C21: C21
        :param D02: D02
        :param D12: D12
        :param D22: D22
        :return: injection temperature, reinjection temperature, and etau
        """
        ReinjTemp, etau = self.power_cycle_performance(
            ambient_temperature, TenteringPP, C01, C11, C21, D01, D11, D21, C02, C12, C22, D02, D12, D22,
        )
        if np.min(ReinjTemp) < Tinj:
            user_injection_temp = Tinj
            Tinj = np.min(ReinjTemp)
            msg = (f'Model-calculated reinjection temperature ({Tinj:2f}) is lower than input reinjection temperature '
                   f'({user_injection_temp}); input reinjection temperature will be ignored.')
            model.logger.warning(msg)
        return Tinj, ReinjTemp, etau

    @staticmethod
    def power_cycle_performance(ambient_temperature, TenteringPP, C01, C11, C21, D01, D11, D21,
                                C02, C12, C22, D02, D12, D22):
        """Return cycle brine outlet and utilization efficiency before any reinjection constraints."""
        ambient_temperature = np.asarray(ambient_temperature, dtype=float)
        Tfraction = np.where(
            ambient_temperature < 15.,
            (ambient_temperature - 5.) / 10.,
            (ambient_temperature - 15.) / 10.,
        )
        etaull = C21*TenteringPP**2 + C11*TenteringPP + C01
        etauul = D21*TenteringPP**2 + D11*TenteringPP + D01
        etau = (1.-Tfraction)*etaull + Tfraction*etauul

        # On the cold side of the fitted efficiency curve the plant shuts down.
        # A negative efficiency on its hot, descending side is outside the fit.
        slope = (1 - Tfraction) * (2 * C21 * TenteringPP + C11) + Tfraction * (2 * D21 * TenteringPP + D11)
        etau = np.where((etau < 0) & (slope >= 0), 0., etau)

        reinjtll = C22*TenteringPP**2 + C12*TenteringPP + C02
        reinjtul = D22*TenteringPP**2 + D12*TenteringPP + D02
        ReinjTemp = (1.-Tfraction)*reinjtll + Tfraction*reinjtul

        return ReinjTemp, etau

    def electricity_heat_production(self, enduse_option: EndUseOptions, availability: np.ndarray, etau: np.ndarray, nprod: int,
                                    prodwellflowrate: float, cpwater: float, ProducedTemperature: np.ndarray, Tinj: float,
                                    ReinjTemp: float, T_chp_bottom: float, enduse_efficiency_factor: float, chp_fraction: float) -> tuple:
        """
        Calculate electricity/heat production based on end-use option (see docs for details)
        :param enduse_option: end-use option
        :param availability: geofluid availability
        :param etau: etau
        :param nprod: number of production wells
        :param prodwellflowrate: production well flow rate
        :param cpwater: specific heat capacity of water
        :param ProducedTemperature: produced temperature
        :param Tinj: injection temperature
        :param ReinjTemp: reinjection temperature
        :param T_chp_bottom: power plant entering temperature used in CHP bottoming cycle
        :param enduse_efficiency_factor: end-use efficiency factor
        :param chp_fraction: fraction of produced geofluid flow rate going to direct-use heat application in CHP parallel cycle
        :return: electricity produced, heat extracted, heat produced, and heat extracted towards electricity
        """
        HeatProduced = np.empty(0)
        HeatExtractedTowardsElectricity = np.empty(0)
        # calculate electricity/heat - first, calculate the total amount of heat extracted from geofluid [MWth] (same for all)
        HeatExtracted = nprod * prodwellflowrate * cpwater * (ProducedTemperature - Tinj) / 1E6

        def _clamp_electricity(electricity: np.ndarray) -> np.ndarray:
            if np.any(electricity < 0):
                # TODO: make message more informative (possibly by hinting that maximum temperature may be too high)
                if hasattr(self, 'logger'):
                    self.logger.warning('Electricity production calculated as negative. Clamping to zero.')
                electricity = np.maximum(electricity, 0)

            return electricity

        # next do the electricity produced - the same for all, except enduse=5, where it is recalculated
        ElectricityProduced = availability * etau * nprod * prodwellflowrate
        if np.any(ElectricityProduced < 0):
            raise RuntimeError('Electricity production calculated as negative outside the power plant correlation range.')

        if enduse_option == EndUseOptions.ELECTRICITY:
            # pure electricity
            HeatExtractedTowardsElectricity = HeatExtracted

        elif enduse_option in [EndUseOptions.COGENERATION_TOPPING_EXTRA_ELECTRICITY, EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT]:
            # enduse_option = 3: cogen topping cycle
            # Useful heat for direct-use application [MWth]
            HeatProduced = enduse_efficiency_factor * nprod * prodwellflowrate * cpwater * (ReinjTemp - Tinj) / 1E6
            HeatExtractedTowardsElectricity = nprod * prodwellflowrate * cpwater * (ProducedTemperature - ReinjTemp) / 1E6

        elif enduse_option in [EndUseOptions.COGENERATION_BOTTOMING_EXTRA_HEAT, EndUseOptions.COGENERATION_BOTTOMING_EXTRA_ELECTRICITY]:
            # enduse_option = 4: cogen bottoming cycle
            # Useful heat for direct-use application [MWth]
            HeatProduced = enduse_efficiency_factor * nprod * prodwellflowrate * cpwater * (ProducedTemperature - T_chp_bottom) / 1E6
            HeatExtractedTowardsElectricity = nprod * prodwellflowrate * cpwater * (T_chp_bottom - Tinj) / 1E6

        elif enduse_option in [EndUseOptions.COGENERATION_PARALLEL_EXTRA_ELECTRICITY, EndUseOptions.COGENERATION_PARALLEL_EXTRA_HEAT]:
            # enduse_option = 5: cogen split of mass flow rate
            # electricity part [MWe]
            ElectricityProduced = _clamp_electricity(
                availability * etau * nprod * prodwellflowrate * (1. - chp_fraction)
            )
            # useful heat part for direct-use application [MWth]
            HeatProduced = enduse_efficiency_factor * chp_fraction * nprod * prodwellflowrate * cpwater * (ProducedTemperature - Tinj) / 1E6
            HeatExtractedTowardsElectricity = (1. - chp_fraction) * nprod * prodwellflowrate * cpwater * (ProducedTemperature - Tinj) / 1E6

        return ElectricityProduced, HeatExtracted, HeatProduced, HeatExtractedTowardsElectricity

    @staticmethod
    def first_law_efficiency(net_power, heat_towards_electricity):
        """Return zero at shut-in when there is no heat input."""
        return np.divide(net_power, heat_towards_electricity, out=np.zeros_like(net_power),
                         where=heat_towards_electricity != 0)

    def annual_electricity_pumping_power(self, plant_lifetime: int,enduse_option: EndUseOptions, HeatExtracted: np.ndarray,
                                         time_steps_per_year: int, utilization_factor: float, PumpingPower: np.ndarray,
                                         ElectricityProduced: np.ndarray, NetElectricityProduced: np.ndarray, HeatProduced: np.ndarray) -> tuple:
        """
        Calculate annual electricity/heat production
        :param plant_lifetime: plant lifetime
        :param enduse_option: end-use option
        :param HeatExtracted: heat extracted
        :param time_steps_per_year: time steps per year
        :param utilization_factor: utilization factor
        :param PumpingPower: pumping power
        :param ElectricityProduced: electricity produced
        :param NetElectricityProduced: net electricity produced
        :param HeatProduced: heat produced

        """
        # Calculate annual electricity/heat production
        # all end-use options have "heat extracted from reservoir" and pumping kWs
        HeatkWhExtracted = np.zeros(plant_lifetime)
        PumpingkWh = np.zeros(plant_lifetime)
        TotalkWhProduced = np.zeros(plant_lifetime)
        NetkWhProduced = np.zeros(plant_lifetime)
        HeatkWhProduced = np.zeros(plant_lifetime)

        def _integrate_slice(series: np.ndarray, _i: int) -> np.float64:
            return SurfacePlant.integrate_time_series_slice(series, _i, time_steps_per_year, utilization_factor)

        for i in range(0, plant_lifetime):
            HeatkWhExtracted[i] = _integrate_slice(HeatExtracted, i)
            PumpingkWh[i] = _integrate_slice(PumpingPower, i)


        if enduse_option in [EndUseOptions.ELECTRICITY, EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT,
                                        EndUseOptions.COGENERATION_TOPPING_EXTRA_ELECTRICITY,
                                        EndUseOptions.COGENERATION_BOTTOMING_EXTRA_ELECTRICITY,
                                        EndUseOptions.COGENERATION_BOTTOMING_EXTRA_HEAT,
                                        EndUseOptions.COGENERATION_PARALLEL_EXTRA_HEAT,
                                        EndUseOptions.COGENERATION_PARALLEL_EXTRA_ELECTRICITY]:
            # all these end-use options have an electricity generation component
            TotalkWhProduced = np.zeros(plant_lifetime)
            NetkWhProduced = np.zeros(plant_lifetime)
            for i in range(0, plant_lifetime):
                TotalkWhProduced[i] = _integrate_slice(ElectricityProduced, i)
                NetkWhProduced[i] = _integrate_slice(NetElectricityProduced, i)

        if enduse_option is not EndUseOptions.ELECTRICITY:
            # all those end-use options have a direct-use component
            HeatkWhProduced = np.zeros(plant_lifetime)
            for i in range(0, plant_lifetime):
                HeatkWhProduced[i] = _integrate_slice(HeatProduced, i)

        return HeatkWhExtracted, PumpingkWh, TotalkWhProduced, NetkWhProduced, HeatkWhProduced

    def __init__(self, model: Model):
        """
        The __init__ function is called automatically when a class is instantiated.
        It initializes the attributes of an object, and sets default values for certain arguments that can be overridden
         by user input.
        The __init__ function is used to set up all the parameters in the Surfaceplant.
        :param model: The container class of the application, giving access to everything else, including the logger
        :type model: :class:`~geophires_x.Model.Model`
        :return: None
        """
        model.logger.info(f'Init {self.__class__.__name__}: {__name__}')

        self.Tinj = 0.0

        # Set up all the Parameters that will be predefined by this class using the different types of parameter classes.
        # Setting up includes giving it a name, a default value, The Unit Type (length, volume, temperature, etc.) and
        # Unit Name of that value, sets it as required (or not), sets allowable range, the error message if that range
        # is exceeded, the ToolTip Text, and the name of teh class that created it.
        # This includes setting up temporary variables that will be available to all the class but noy read in by user,
        # or used for Output
        # This also includes all Parameters that are calculated and then published using the Printouts function.

        # These dictionaries contain a list of all the parameters set in this object, stored as "Parameter" and
        # "OutputParameter" Objects.  This will allow us later to access them in a user interface and get that list,
        # along with unit type, preferred units, etc.
        self.ParameterDict = {}
        self.OutputParameterDict = {}

        self.enduse_option = self.ParameterDict[self.enduse_option.Name] = intParameter(
            "End-Use Option",
            DefaultValue=EndUseOptions.ELECTRICITY.int_value,
            AllowableRange=[1, 2, 31, 32, 41, 42, 51, 52],
            ValuesEnum=EndUseOptions,
            UnitType=Units.NONE,
            ErrMessage="assume default end-use option (1: electricity only)",
            ToolTipText="Select the end-use application of the geofluid heat: " +
                        '; '.join([f'{it.int_value}: {it.value}' for it in EndUseOptions]),
            UI={
                "tab": "Project",
                "group": "Model controls",
                "order": 1,
                "dependency": None,
            },
        )
        self.plant_type = self.ParameterDict[self.plant_type.Name] = intParameter(
            "Power Plant Type",
            DefaultValue=PlantType.SUB_CRITICAL_ORC.int_value,
            AllowableRange=[plant.int_value for plant in PlantType],
            ValuesEnum=PlantType,
            UnitType=Units.NONE,
            ErrMessage="assume default power plant type (1: subcritical ORC)",
            ToolTipText="Specify the type of physical plant. " +
                        '; '.join([f'{it.int_value}: {it.value}' for it in PlantType]),
            UI={
                "tab": "SurfacePlant",
                "group": "Plant configuration",
                "order": 1,
                "dependency": None,
            },
        )
        self.pump_efficiency = self.ParameterDict[self.pump_efficiency.Name] = floatParameter(
            "Circulation Pump Efficiency",
            DefaultValue=0.75,
            Min=0.1,
            Max=1.0,
            UnitType=Units.PERCENT,
            PreferredUnits=PercentUnit.PERCENT,
            CurrentUnits=PercentUnit.TENTH,
            AllowFormulaInput=True,
            Required=True,
            ErrMessage="assume default circulation pump efficiency (0.75)",
            ToolTipText="Specify the overall efficiency of the injection and production well pumps",
            UI={
                "tab": "SurfacePlant",
                "group": "Common plant operation",
                "order": 30,
                "dependency": None,
            },
        )
        self.utilization_factor = self.ParameterDict[self.utilization_factor.Name] = floatParameter(
            "Utilization Factor",
            DefaultValue=0.9,
            Min=0.1,
            Max=1.0,
            UnitType=Units.PERCENT,
            PreferredUnits=PercentUnit.TENTH,
            CurrentUnits=PercentUnit.TENTH,
            AllowFormulaInput=True,
            Required=True,
            ErrMessage="assume default utilization factor (0.9)",
            ToolTipText="Ratio of the time the plant is running in normal production in a 1-year time period. "
                        "Synonymous with capacity factor.",
            UI={
                "tab": "SurfacePlant",
                "group": "Common plant operation",
                "order": 40,
                "dependency": None,
            },
        )
        self.enduse_efficiency_factor = self.ParameterDict[self.enduse_efficiency_factor.Name] = floatParameter(
            "End-Use Efficiency Factor",
            DefaultValue=0.9,
            Min=0.1,
            Max=1.0,
            UnitType=Units.PERCENT,
            PreferredUnits=PercentUnit.TENTH,
            CurrentUnits=PercentUnit.TENTH,
            AllowFormulaInput=True,
            ErrMessage="assume default end-use efficiency factor (0.9)",
            ToolTipText="Constant thermal efficiency of the direct-use application",
            UI={
                "tab": "SurfacePlant",
                "group": "Common plant operation",
                "order": 50,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'End-Use Option',
                                          'operator': 'in',
                                          'values': [2, 31, 32, 41, 42, 51, 52]}],
                    'reason': 'Used only when the selected end use has a direct-use heat component.'},
            },
        )
        self.chp_fraction = self.ParameterDict[self.chp_fraction.Name] = floatParameter(
            "CHP Fraction",
            DefaultValue=0.5,
            Min=0.0001,
            Max=0.9999,
            UnitType=Units.PERCENT,
            PreferredUnits=PercentUnit.TENTH,
            CurrentUnits=PercentUnit.TENTH,
            AllowFormulaInput=True,
            ErrMessage="assume default CHP fraction (0.5)",
            ToolTipText="Fraction of produced geofluid flow rate going to direct-use heat application in" +
            " CHP parallel cycle",
            UI={
                "tab": "SurfacePlant",
                "group": "Cogeneration configuration",
                "order": 120,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [{'parameter': 'End-Use Option', 'operator': 'in', 'values': [51, 52]}],
                    'reason': 'Used only by parallel-flow cogeneration cycles.'},
            },
        )
        self.T_chp_bottom = self.ParameterDict[self.T_chp_bottom.Name] = floatParameter(
            "CHP Bottoming Entering Temperature",
            DefaultValue=150.0,
            Min=0,
            Max=400,
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS,
            ErrMessage="assume default CHP bottom temperature (150 deg.C)",
            ToolTipText="Power plant entering geofluid temperature used in CHP bottoming cycle",
            UI={
                "tab": "SurfacePlant",
                "group": "Cogeneration configuration",
                "order": 130,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [{'parameter': 'End-Use Option', 'operator': 'in', 'values': [41, 42]}],
                    'reason': 'Used only by bottoming cogeneration cycles.'},
            },
        )
        self.ambient_temperature = self.ParameterDict[self.ambient_temperature.Name] = floatParameter(
            "Ambient Temperature",
            DefaultValue=15.0,
            Min=-50,
            Max=50,
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS,
            ErrMessage="assume default ambient temperature (15 deg.C)",
            ToolTipText="Ambient (or dead-state) temperature used for calculating power plant utilization efficiency",
            UI={
                "tab": "SurfacePlant",
                "group": "Common plant operation",
                "order": 60,
                "dependency": None,
            },
        )
        self.use_weather_data = self.ParameterDict["Use Weather Data"] = boolParameter(
            "Use Weather Data",
            DefaultValue=True,
            Required=False,
            ErrMessage="assume default Use Weather Data (True)",
            ToolTipText=(
                "Use historical weather when project latitude and longitude are provided. "
                "Set False to retain project coordinates without downloading or applying weather data; "
                "Ambient Temperature and Surface Temperature then use their input or default values."
            ),
            UI={
                "tab": "Project",
                "group": "Optional Calculations",
                "order": 7,
                "dependency": None,
            },
        )
        self.project_latitude = self.ParameterDict["Project Latitude"] = floatParameter(
            "Project Latitude",
            DefaultValue=0.0,
            Min=-90.0,
            Max=90.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default project latitude (0.0)",
            ToolTipText="Project latitude in decimal degrees. Providing both coordinates enables weather data download unless Use Weather Data is False.",
            UI={
                "tab": "Project",
                "group": "Model controls",
                "order": 13,
                "dependency": None,
            },
        )
        self.project_longitude = self.ParameterDict["Project Longitude"] = floatParameter(
            "Project Longitude",
            DefaultValue=0.0,
            Min=-180.0,
            Max=180.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default project longitude (0.0)",
            ToolTipText="Project longitude in decimal degrees. Providing both coordinates enables weather data download unless Use Weather Data is False.",
            UI={
                "tab": "Project",
                "group": "Model controls",
                "order": 14,
                "dependency": None,
            },
        )
        self.weather_data_year = self.ParameterDict["Weather Data Year"] = intParameter(
            "Weather Data Year",
            DefaultValue=2024,
            AllowableRange=list(range(1950, 2036)),
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default weather data year (2024)",
            ToolTipText="Historical weather year to request when project latitude and longitude are provided.",
            UI={
                "tab": "SurfacePlant",
                "group": "Weather data",
                "order": 110,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [{'parameter': 'Use Weather Data', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when weather data are enabled.'},
            },
        )
        self.plant_lifetime = self.ParameterDict[self.plant_lifetime.Name] = intParameter(
            "Plant Lifetime",
            DefaultValue=30,
            AllowableRange=list(range(1, 101, 1)),
            UnitType=Units.TIME,
            PreferredUnits=TimeUnit.YEAR,
            CurrentUnits=TimeUnit.YEAR,
            Required=True,
            ErrMessage="assume default plant lifetime (30 years)",
            ToolTipText="System lifetime",
            UI={
                "tab": "Project",
                "group": "Model controls",
                "order": 5,
                "dependency": None,
            },
        )
        self.piping_length = self.ParameterDict[self.piping_length.Name] = floatParameter(
            "Surface Piping Length",
            DefaultValue=0.0,
            Min=0,
            Max=100,
            UnitType=Units.LENGTH,
            PreferredUnits=LengthUnit.KILOMETERS,
            CurrentUnits=LengthUnit.KILOMETERS,
            ErrMessage="assume default piping length (0km)",
            UI={
                "tab": "SurfacePlant",
                "group": "Common plant operation",
                "order": 70,
                "dependency": None,
            },
        )
        self.plant_outlet_pressure = self.ParameterDict[self.plant_outlet_pressure.Name] = floatParameter(
            "Plant Outlet Pressure",
            DefaultValue=100.0,
            Min=0.01,
            Max=15000.0,
            UnitType=Units.PRESSURE,
            PreferredUnits=PressureUnit.KPASCAL,
            CurrentUnits=PressureUnit.KPASCAL,
            ErrMessage="assume default plant outlet pressure (100 kPa)",
            ToolTipText="Constant plant outlet pressure equal to injection well pump(s) suction pressure",
            UI={
                "tab": "SurfacePlant",
                "group": "Common plant operation",
                "order": 80,
                "dependency": None,
            },
        )
        self.electricity_cost_to_buy = self.ParameterDict[self.electricity_cost_to_buy.Name] = floatParameter(
            "Electricity Rate",
            DefaultValue=0.07,
            Min=0.0,
            Max=1.0,
            UnitType=Units.ENERGYCOST,
            PreferredUnits=EnergyCostUnit.DOLLARSPERKWH,
            CurrentUnits=EnergyCostUnit.DOLLARSPERKWH,
            ErrMessage="assume default electricity rate ($0.07/kWh)",
                        ToolTipText="Price of electricity to calculate pumping costs in direct-use heat only mode or revenue "
                        "from electricity sales in CHP mode.",
            UI={
                "tab": "SurfacePlant",
                "group": "Energy prices",
                "order": 90,
                "dependency": None,
            },
        )
        self.heat_price = self.ParameterDict[self.heat_price.Name] = floatParameter(
            "Heat Rate",
            DefaultValue=0.02,
            Min=0.0,
            Max=1.0,
            UnitType=Units.ENERGYCOST,
            PreferredUnits=EnergyCostUnit.DOLLARSPERKWH,
            CurrentUnits=EnergyCostUnit.DOLLARSPERKWH,
            ErrMessage="deprecated parameter is ignored",
            ToolTipText=(
                "Deprecated compatibility input; ignored. Use Starting Heat Sale Price, Ending Heat Sale Price, "
                "Heat Escalation Rate Per Year, and Heat Escalation Start Year instead."
            ),
            UI={
                "tab": "SurfacePlant",
                "group": "Energy prices",
                "order": 100,
                "dependency": None,
            },
        )
        self.operating_mode = self.ParameterDict["Operating Mode"] = strParameter(
            "Operating Mode",
            DefaultValue=OperatingMode.BASELOAD.value,
            ValuesEnum=OperatingMode,
            Required=False,
            ErrMessage="assume default operating mode (Baseload)",
            ToolTipText="Select the simulation operating mode: Baseload or Dispatchable",
            UI={
                "tab": "Project",
                "group": "Model controls",
                "order": 2,
                "dependency": None,
            },
        )
        self.dispatch_demand_source = self.ParameterDict["Dispatch Demand Source"] = strParameter(
            "Dispatch Demand Source",
            DefaultValue=DispatchDemandSource.ANNUAL_HEAT_DEMAND.value,
            Required=False,
            ErrMessage="assume default dispatch demand source (Annual Heat Demand)",
            ToolTipText="Select the demand profile source used by dispatchable mode.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch configuration",
                "order": 200,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']}],
                    'reason': 'Used only in dispatchable operating mode.'},
            },
        )
        self.dispatch_flow_strategy = self.ParameterDict["Dispatch Flow Strategy"] = strParameter(
            "Dispatch Flow Strategy",
            DefaultValue=DispatchFlowStrategy.DEMAND_FOLLOWING.value,
            Required=False,
            ErrMessage="assume default dispatch flow strategy (Demand Following)",
            ToolTipText="Select the dispatch control strategy used by dispatchable mode.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch configuration",
                "order": 210,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']}],
                    'reason': 'Used only in dispatchable operating mode.'},
            },
        )
        self.maximum_dispatch_flow_fraction = self.ParameterDict["Maximum Dispatch Flow Fraction"] = floatParameter(
            "Maximum Dispatch Flow Fraction",
            DefaultValue=1.0,
            Min=0.0,
            Max=100.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default maximum dispatch flow fraction (1.0)",
            ToolTipText="Maximum production flow multiplier available to dispatchable operation.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch configuration",
                "order": 220,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']}],
                    'reason': 'Used only in dispatchable operating mode.'},
            },
        )
        self.minimum_dispatch_flow_fraction = self.ParameterDict["Minimum Dispatch Flow Fraction"] = floatParameter(
            "Minimum Dispatch Flow Fraction",
            DefaultValue=0.0,
            Min=0.0,
            Max=1.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default minimum dispatch flow fraction (0.0)",
            ToolTipText="Minimum production flow fraction when dispatchable operation is on.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch configuration",
                "order": 230,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']}],
                    'reason': 'Used only in dispatchable operating mode.'},
            },
        )
        self.minimum_dispatch_runtime_fraction = self.ParameterDict["Minimum Dispatch Runtime Fraction"] = floatParameter(
            "Minimum Dispatch Runtime Fraction",
            DefaultValue=0.0,
            Min=0.0,
            Max=1.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default minimum dispatch runtime fraction (0.0)",
            ToolTipText="Minimum on-hour runtime fraction when dispatchable operation is on.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch configuration",
                "order": 240,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']}],
                    'reason': 'Used only in dispatchable operating mode.'},
            },
        )
        self.dispatch_analysis_start_year = self.ParameterDict["Dispatch Analysis Start Year"] = intParameter(
            "Dispatch Analysis Start Year",
            DefaultValue=1,
            AllowableRange=list(range(1, 10_001)),
            UnitType=Units.NONE,
            Required=False,
            ErrMessage="assume default dispatch analysis start year (1)",
            ToolTipText="First operating year included in dispatch analysis output.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch configuration",
                "order": 250,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']}],
                    'reason': 'Used only in dispatchable operating mode.'},
            },
        )
        self.dispatch_analysis_end_year = self.ParameterDict["Dispatch Analysis End Year"] = intParameter(
            "Dispatch Analysis End Year",
            DefaultValue=2,
            AllowableRange=list(range(2, 10_002)),
            UnitType=Units.NONE,
            Required=False,
            ErrMessage="assume default dispatch analysis end year (2)",
            ToolTipText=(
                "Exclusive operating-year end for dispatch analysis output. "
                "For example, start year 1 and end year 2 runs one operating year."
            ),
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch configuration",
                "order": 260,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']}],
                    'reason': 'Used only in dispatchable operating mode.'},
            },
        )
        self.tess_enabled = self.ParameterDict["TESS Enabled"] = boolParameter(
            "TESS Enabled",
            DefaultValue=False,
            Required=False,
            ErrMessage="assume default TESS Enabled (False)",
            ToolTipText="Enable the thermal energy storage system dispatch layer.",
            UI={
                "tab": "SurfacePlant",
                "group": "Thermal energy storage",
                "order": 2,
                "dependency": None,
            },
        )
        self.tess_volume = self.ParameterDict["TESS Volume"] = floatParameter(
            "TESS Volume",
            DefaultValue=1000.0,
            Min=1.0,
            Max=10_000_000.0,
            Required=False,
            UnitType=Units.VOLUME,
            PreferredUnits=VolumeUnit.METERS3,
            CurrentUnits=VolumeUnit.METERS3,
            ErrMessage="assume default TESS volume (1000 m3)",
            ToolTipText="Usable thermal energy storage tank fluid volume.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS design and cost",
                "order": 300,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_cost_per_cubic_meter = self.ParameterDict["TESS Cost per Cubic Meter"] = floatParameter(
            "TESS Cost per Cubic Meter",
            DefaultValue=500.0,
            Min=0.0,
            Max=100_000.0,
            Required=False,
            UnitType=Units.COSTPERVOLUME,
            PreferredUnits=CostPerVolumeUnit.DOLLARSPERMETERS3,
            CurrentUnits=CostPerVolumeUnit.DOLLARSPERMETERS3,
            ErrMessage="assume default TESS installed cost (500 USD/m3)",
            ToolTipText=(
                "Complete installed thermal energy storage system cost per cubic meter, including tank, "
                "foundations, insulation, heat exchangers, controls, and balance-of-plant items included "
                "in the user's estimate."
            ),
            UI={
                "tab": "SurfacePlant",
                "group": "TESS design and cost",
                "order": 310,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_fixed_om_fraction = self.ParameterDict["TESS Fixed O&M Fraction"] = floatParameter(
            "TESS Fixed O&M Fraction",
            DefaultValue=0.01,
            Min=0.0,
            Max=0.20,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS fixed O&M fraction (0.01)",
            ToolTipText="Annual TESS fixed O&M cost as a fraction of TESS capital cost.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS design and cost",
                "order": 320,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_working_fluid = self.ParameterDict["TESS Working Fluid"] = strParameter(
            "TESS Working Fluid",
            DefaultValue=TESSWorkingFluid.WATER.value,
            Required=False,
            ErrMessage="assume default TESS working fluid (Water)",
            ToolTipText="Working fluid used in the TESS tank. The initial implementation supports water only.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS design and cost",
                "order": 330,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_pressure_mode = self.ParameterDict["TESS Pressure Mode"] = strParameter(
            "TESS Pressure Mode",
            DefaultValue=TESSPressureMode.AUTO.value,
            Required=False,
            ErrMessage="assume default TESS pressure mode (Auto)",
            ToolTipText="Select whether TESS pressure is computed automatically or supplied by the user.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS design and cost",
                "order": 340,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_pressure = self.ParameterDict["TESS Pressure"] = floatParameter(
            "TESS Pressure",
            DefaultValue=1.0,
            Min=0.1,
            Max=25.0,
            Required=False,
            UnitType=Units.PRESSURE,
            PreferredUnits=PressureUnit.MPASCAL,
            CurrentUnits=PressureUnit.MPASCAL,
            ErrMessage="assume default TESS pressure (1.0 MPa)",
            ToolTipText="TESS tank pressure. Used directly when TESS Pressure Mode is User Specified.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS design and cost",
                "order": 350,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used as the specified pressure or as the lower bound for automatic pressure sizing.'},
            },
        )
        self.tess_pressure_safety_factor = self.ParameterDict["TESS Pressure Safety Factor"] = floatParameter(
            "TESS Pressure Safety Factor",
            DefaultValue=1.10,
            Min=1.0,
            Max=3.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS pressure safety factor (1.10)",
            ToolTipText="Multiplier applied to water saturation pressure for TESS pressure validation.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS design and cost",
                "order": 360,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_minimum_useful_temperature = self.ParameterDict["TESS Minimum Useful Temperature"] = floatParameter(
            "TESS Minimum Useful Temperature",
            DefaultValue=120.0,
            Min=0.0,
            Max=370.0,
            Required=False,
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS,
            ErrMessage="assume default TESS minimum useful temperature (120 degC)",
            ToolTipText="Lower tank temperature bound for usable stored thermal energy.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS thermal limits",
                "order": 370,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_maximum_temperature = self.ParameterDict["TESS Maximum Temperature"] = floatParameter(
            "TESS Maximum Temperature",
            DefaultValue=160.0,
            Min=1.0,
            Max=370.0,
            Required=False,
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS,
            ErrMessage="assume default TESS maximum temperature (160 degC)",
            ToolTipText="Upper tank operating temperature.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS thermal limits",
                "order": 380,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_target_temperature = self.ParameterDict["TESS Target Temperature"] = floatParameter(
            "TESS Target Temperature",
            DefaultValue=150.0,
            Min=0.0,
            Max=370.0,
            Required=False,
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS,
            ErrMessage="assume default TESS target temperature (150 degC)",
            ToolTipText="Preferred tank control temperature.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS thermal limits",
                "order": 390,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_initial_temperature = self.ParameterDict["TESS Initial Temperature"] = floatParameter(
            "TESS Initial Temperature",
            DefaultValue=150.0,
            Min=0.0,
            Max=370.0,
            Required=False,
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS,
            ErrMessage="assume default TESS initial temperature (150 degC)",
            ToolTipText="Initial tank temperature at the start of dispatch analysis.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS thermal limits",
                "order": 400,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_deadband_range = self.ParameterDict["TESS Deadband Range"] = floatParameter(
            "TESS Deadband Range",
            DefaultValue=10.0,
            Min=0.0,
            Max=100.0,
            Required=False,
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS,
            ErrMessage="assume default TESS deadband range (10 degC)",
            ToolTipText="Total thermostat hysteresis range around the TESS target temperature.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS thermal limits",
                "order": 410,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_charge_efficiency = self.ParameterDict["TESS Charge Efficiency"] = floatParameter(
            "TESS Charge Efficiency",
            DefaultValue=0.98,
            Min=0.0,
            Max=1.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS charge efficiency (0.98)",
            ToolTipText="Fraction of geothermal heat accepted into useful TESS stored energy.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS performance",
                "order": 420,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_discharge_efficiency = self.ParameterDict["TESS Discharge Efficiency"] = floatParameter(
            "TESS Discharge Efficiency",
            DefaultValue=0.98,
            Min=0.0,
            Max=1.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS discharge efficiency (0.98)",
            ToolTipText="Fractional efficiency from useful TESS stored energy to delivered thermal demand.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS performance",
                "order": 430,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_daily_heat_loss_fraction = self.ParameterDict["TESS Daily Heat Loss Fraction"] = floatParameter(
            "TESS Daily Heat Loss Fraction",
            DefaultValue=0.005,
            Min=0.0,
            Max=0.10,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS daily heat loss fraction (0.005)",
            ToolTipText="Fraction of useful stored TESS energy lost per day.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS performance",
                "order": 440,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_maximum_charge_power = self.ParameterDict["TESS Maximum Charge Power"] = floatParameter(
            "TESS Maximum Charge Power",
            DefaultValue=-1.0,
            Min=-1.0,
            Max=100_000.0,
            Required=False,
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW,
            ErrMessage="assume default TESS maximum charge power (-1 means unlimited by TESS)",
            ToolTipText="Maximum tank-side charging power. -1 means no TESS-side limit beyond geothermal production and available storage capacity.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS performance",
                "order": 450,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_maximum_discharge_power = self.ParameterDict["TESS Maximum Discharge Power"] = floatParameter(
            "TESS Maximum Discharge Power",
            DefaultValue=-1.0,
            Min=-1.0,
            Max=100_000.0,
            Required=False,
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW,
            ErrMessage="assume default TESS maximum discharge power (-1 means demand-derived)",
            ToolTipText=(
                "Maximum tank-side discharge power. -1 means auto-size to peak hourly thermal demand times "
                "TESS Subhourly Demand Peak Multiplier."
            ),
            UI={
                "tab": "SurfacePlant",
                "group": "TESS performance",
                "order": 460,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_subhourly_demand_peak_multiplier = self.ParameterDict[
            "TESS Subhourly Demand Peak Multiplier"
        ] = floatParameter(
            "TESS Subhourly Demand Peak Multiplier",
            DefaultValue=1.0,
            Min=1.0,
            Max=10.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS subhourly demand peak multiplier (1.0)",
            ToolTipText="Multiplier used by TESS automatic discharge-power sizing and subhourly peak checks.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS performance",
                "order": 470,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]},
                                      {   'parameter': 'TESS Maximum Discharge Power',
                                          'operator': 'in',
                                          'values': [-1, -1.0]}],
                    'reason': 'Used when TESS maximum discharge power is automatically sized.'},
            },
        )
        self.tess_charge_control_strategy = self.ParameterDict["TESS Charge Control Strategy"] = strParameter(
            "TESS Charge Control Strategy",
            DefaultValue=TESSChargeControlStrategy.TEMPERATURE_BAND.value,
            Required=False,
            ErrMessage="assume default TESS charge control strategy (Temperature Band)",
            ToolTipText="Control strategy used to charge TESS from geothermal output.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS controls",
                "order": 480,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]}],
                    'reason': 'Used only when TESS is enabled for dispatchable operation.'},
            },
        )
        self.tess_charge_flow_fraction = self.ParameterDict["TESS Charge Flow Fraction"] = floatParameter(
            "TESS Charge Flow Fraction",
            DefaultValue=1.0,
            Min=0.0,
            Max=100.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS charge flow fraction (1.0)",
            ToolTipText="Geothermal production flow fraction used while temperature-band TESS charging is active.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS controls",
                "order": 490,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]},
                                      {   'parameter': 'TESS Charge Control Strategy',
                                          'operator': 'in',
                                          'values': [1, 'Temperature Band']}],
                    'reason': 'Used by temperature-band TESS charge control.'},
            },
        )
        self.tess_moving_average_window = self.ParameterDict["TESS Moving Average Window"] = intParameter(
            "TESS Moving Average Window",
            DefaultValue=24,
            AllowableRange=list(range(1, 8761)),
            Required=False,
            UnitType=Units.TIME,
            PreferredUnits=TimeUnit.HOUR,
            CurrentUnits=TimeUnit.HOUR,
            ErrMessage="assume default TESS moving average window (24 hours)",
            ToolTipText="Moving-average window for TESS moving-average charge control.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS controls",
                "order": 500,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]},
                                      {   'parameter': 'TESS Charge Control Strategy',
                                          'operator': 'in',
                                          'values': [2, 'Moving Average']}],
                    'reason': 'Used by moving-average TESS charge control.'},
            },
        )
        self.tess_soc_control_gain = self.ParameterDict["TESS SOC Control Gain"] = floatParameter(
            "TESS SOC Control Gain",
            DefaultValue=0.25,
            Min=0.0,
            Max=10.0,
            Required=False,
            UnitType=Units.NONE,
            ErrMessage="assume default TESS SOC control gain (0.25)",
            ToolTipText="State-of-charge correction gain for TESS moving-average charge control.",
            UI={
                "tab": "SurfacePlant",
                "group": "TESS controls",
                "order": 510,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {'parameter': 'TESS Enabled', 'operator': 'in', 'values': [True]},
                                      {   'parameter': 'TESS Charge Control Strategy',
                                          'operator': 'in',
                                          'values': [2, 'Moving Average']}],
                    'reason': 'Used by moving-average TESS charge control.'},
            },
        )
        # Draft 4 predicate shared by the form's required markers and request validation.
        dual_load_dispatch = {
            "properties": {
                "Operating Mode": {"enum": [2, "Dispatchable"]},
                "Power Plant Type": {"enum": [10]},
                "Dispatch Follow Both Thermal Demands": {"enum": [True]},
            },
            "required": ["Operating Mode", "Power Plant Type", "Dispatch Follow Both Thermal Demands"],
        }
        self.HeatingDemand = self.ParameterDict["Annual Heat Demand"] = TimeSeriesParameter(
            "Annual Heat Demand",
            DefaultValue=[],
            YMin=-1.8e30,
            YMax=1.8e30,
            UnitType=Units.ENERGY,
            PreferredUnits=EnergyUnit.KWH,
            CurrentUnits=EnergyUnit.KWH,
            PreferredXUnits="hr",
            PreferredYUnits="kWh",
            CurrentYUnits=EnergyUnit.KWH,
            ResampleToHourlyYear=True,
            ErrMessage="assume default annual heat demand profile (none)",
            ToolTipText="Annual heating demand profile. Combined DISPATCH plants can meter both loads. Required when following both demands.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch demand profiles",
                "order": 270,
                "dependency": {
                    "effect": "enable", "match": "all",
                    "conditions": [{"parameter": "Operating Mode", "operator": "in", "values": [2, "Dispatchable"]}],
                    "any_conditions": [
                        {"parameter": "Power Plant Type", "operator": "in", "values": [10]},
                        {"parameter": "Dispatch Demand Source", "operator": "in", "values": [1, "Annual Heat Demand"]},
                    ],
                    "reason": "The selected load controls dispatch. Combined plants can also meter the other load.",
                },
                "required_when": dual_load_dispatch,
            },
        )
        self.HeatDemand = self.HeatingDemand
        self.CoolingDemand = self.ParameterDict["Annual Cooling Demand"] = TimeSeriesParameter(
            "Annual Cooling Demand",
            DefaultValue=[],
            YMin=-1.8e30,
            YMax=1.8e30,
            UnitType=Units.ENERGY,
            PreferredUnits=EnergyUnit.KWH,
            CurrentUnits=EnergyUnit.KWH,
            PreferredXUnits="hr",
            PreferredYUnits="kWh",
            CurrentYUnits=EnergyUnit.KWH,
            ResampleToHourlyYear=True,
            ErrMessage="assume default annual cooling demand profile (none)",
            ToolTipText="Annual cooling demand profile. Combined DISPATCH plants can meter both loads. Required when following both demands.",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch demand profiles",
                "order": 290,
                "dependency": {
                    "effect": "enable", "match": "all",
                    "conditions": [{"parameter": "Operating Mode", "operator": "in", "values": [2, "Dispatchable"]}],
                    "any_conditions": [
                        {"parameter": "Power Plant Type", "operator": "in", "values": [10]},
                        {"parameter": "Dispatch Demand Source", "operator": "in", "values": [3, "Annual Cooling Demand"]},
                    ],
                    "reason": "The selected load controls dispatch. Combined plants can also meter the other load.",
                },
                "required_when": dual_load_dispatch,
            },
        )
        self.ElectricityDemand = self.ParameterDict["Annual Electricity Demand"] = TimeSeriesParameter(
            "Annual Electricity Demand",
            DefaultValue=[],
            YMin=-1.8e30,
            YMax=1.8e30,
            UnitType=Units.ENERGY,
            PreferredUnits=EnergyUnit.KWH,
            CurrentUnits=EnergyUnit.KWH,
            PreferredXUnits="hr",
            PreferredYUnits="kWh",
            CurrentYUnits=EnergyUnit.KWH,
            ResampleToHourlyYear=True,
            ErrMessage="assume default annual electricity demand profile (none)",
            ToolTipText="Historical annual electricity demand profile",
            UI={
                "tab": "SurfacePlant",
                "group": "Dispatch demand profiles",
                "order": 280,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {   'parameter': 'Operating Mode',
                                          'operator': 'in',
                                          'values': [2, 'Dispatchable']},
                                      {   'parameter': 'Dispatch Demand Source',
                                          'operator': 'in',
                                          'values': [2, 'Annual Electricity Demand']}],
                    'reason': 'Selected as the dispatch demand profile for electricity demand.'},
            },
        )
        self.electricitydemand = self.ElectricityDemand

        default_construction_years = 1
        self.construction_years = self.ParameterDict[self.construction_years.Name] = intParameter(
            'Construction Years',
            DefaultValue=default_construction_years,
            AllowableRange=list(range(1, MAX_CONSTRUCTION_YEARS + 1, 1)),
            UnitType=Units.TIME,
            PreferredUnits=TimeUnit.YEAR,
            CurrentUnits=TimeUnit.YEAR,
            ErrMessage=f'assume default number of years in construction ({default_construction_years})',
            ToolTipText=f'Number of years spent in construction (assumes whole years, no fractions). '
                        f'By default, capital costs are spread evenly over construction years e.g. if total capital '
                        f'costs are $500M and there are 2 construction years, '
                        f'then $250M will be spent in both the first and second construction years. '
                        f'For SAM Economic Models, provide {CONSTRUCTION_CAPEX_SCHEDULE_PARAMETER_NAME} to use a '
                        f'custom spread instead.',
            UI={
                "tab": "SurfacePlant",
                "group": "Project delivery",
                "order": 140,
                "dependency": None,
            },
        )

        self.cp_fluid = self.ParameterDict[self.cp_fluid.Name] = floatParameter(
            "Working Fluid Heat Capacity",
            UnitType=Units.HEAT_CAPACITY,
            PreferredUnits=HeatCapacityUnit.JPERKGPERK,
            CurrentUnits=HeatCapacityUnit.JPERKGPERK,
            DefaultValue=4200.0,
            Min=0.0,
            Max=10_000.0,
            AllowFormulaInput=True,
            ErrMessage="assume default working fluid heat capacity (4200)",
            ToolTipText="Heat capacity of the working fluid",
            UI={
                "tab": "SurfacePlant",
                "group": "SBT working-fluid properties",
                "order": 600,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [{'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]}],
                    'reason': 'Used only by the SBT reservoir model.'},
            },
        )
        self.rho_fluid = self.ParameterDict[self.rho_fluid.Name] = floatParameter(
            "Working Fluid Density",
            UnitType=Units.DENSITY,
            PreferredUnits=DensityUnit.KGPERMETERS3,
            CurrentUnits=DensityUnit.KGPERMETERS3,
            DefaultValue=1000.0,
            Min=0.0,
            Max=10_000.0,
            AllowFormulaInput=True,
            ErrMessage="assume default working fluid density (1000)",
            ToolTipText="Density of the working fluid",
            UI={
                "tab": "SurfacePlant",
                "group": "SBT working-fluid properties",
                "order": 610,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [{'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]}],
                    'reason': 'Used only by the SBT reservoir model.'},
            },
        )
        self.k_fluid = self.ParameterDict[self.k_fluid.Name] = floatParameter(
            "Working Fluid Thermal Conductivity",
            UnitType=Units.THERMAL_CONDUCTIVITY,
            PreferredUnits=ThermalConductivityUnit.WPERMPERK,
            CurrentUnits=ThermalConductivityUnit.WPERMPERK,
            DefaultValue=0.68,
            Min=0.0,
            Max=10.0,
            AllowFormulaInput=True,
            ErrMessage="assume default working fluid thermal conductivity (0.68)",
            ToolTipText="Thermal conductivity of the working fluid",
            UI={
                "tab": "SurfacePlant",
                "group": "SBT working-fluid properties",
                "order": 620,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [{'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]}],
                    'reason': 'Used only by the SBT reservoir model.'},
            },
        )
        self.mu_fluid = self.ParameterDict[self.mu_fluid.Name] = floatParameter(
            "Working Fluid Dynamic Viscosity",
            UnitType=Units.DYNAMIC_VISCOSITY,
            PreferredUnits=Dynamic_ViscosityUnit.PASCALSEC,
            CurrentUnits=Dynamic_ViscosityUnit.PASCALSEC,
            DefaultValue=600*10**-6,
            Min=0.0,
            Max=1,
            AllowFormulaInput=True,
            ErrMessage="assume default fluid dynamic density (600*10**-6)",
            ToolTipText="Dynamic viscosity of the working fluid",
            UI={
                "tab": "SurfacePlant",
                "group": "SBT working-fluid properties",
                "order": 630,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [{'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]}],
                    'reason': 'Used only by the SBT reservoir model.'},
            },
        )

        # local variable initialization
        self.setinjectionpressurefixed = False
        sclass = str(__class__).replace("<class \'", "")
        self.MyClass = sclass.replace("\'>", "")
        self.MyPath = os.path.abspath(__file__)

        # Results - used by other objects or printed in output downstream

        self.enduse_option_output = self.OutputParameterDict[self.enduse_option_output.Name] = OutputParameter(
            Name=self.enduse_option.Name,
            UnitType=Units.NONE,
            ToolTipText='Five different end-use options are available in GEOPHIRES: '
                        '1: Electricity: All produced geothermal fluid is used to generate electricity with either an '
                        'ORC or flash power plant; '
                        '2: Direct-use heat: All produced geothermal fluid is used to provide heating for a given '
                        'application, e.g., a district-heating system or industrial process; '
                        '3: Cogeneration or combined heat and power (CHP): Both heat and electricity are produced. '
                        'Three different cogeneration configurations are available: '
                        '(1): Cogeneration topping cycle: A power plant is followed by a direct-use heat application '
                        'in series. Heat at high temperatures from the geothermal fluid is first converted into '
                        'electricity. Any remaining heat in the geothermal fluid after leaving the power plant is '
                        'supplied to a low-temperature direct-use heat application; '
                        '(2): Cogeneration bottoming cycle: A direct-use heat application is followed by a power plant '
                        'in series. In this less common configuration, the geothermal fluid first serves a '
                        'high-temperature direct-use heat application. Any remaining heat in the geothermal fluid '
                        'after leaving the direct-use heat process (at a user-specified temperature) is used to '
                        'generate electricity. The heat-to-power conversion typically occurs with an ORC plant '
                        'operating at low conversion efficiencies; '
                        '(3): Cogeneration parallel cycle: A power plant operates in parallel with a direct-use heat '
                        'application. The produced geothermal fluid is split into two streams, providing heat at the '
                        'same temperature to a power plant and direct-use heat application. The user specifies the '
                        'fluid flow fraction going to each process.',
            # TODO this tooltip text (ported from the theoretical basis) is probably better suited to being semantically
            #  associated with the End-Use Option input parameter rather than the corresponding OutputParameter here.
            #  However, the input parameter tooltip text is generated from an enumeration of EndUseOptions enum values
            #  which doesn't cleanly map to the information contained here because each of the CHP configurations has
            #  two EndUseOptions for whether heat or electricity sales are considered as extra income. This mapping
            #  incongruency could possibly eventually be addressed by an additional layer of metadata/indirection for
            #  adding pointers from input parameters to more complete documentation entries/sections. In the meantime,
            #  this output parameter tooltip is a logical-enough place to store the information, where it is reasonably
            #  user-accessible in the UI and parameters reference.
            json_parameter_type='string'
        )
        self.usebuiltinoutletplantcorrelation = self.OutputParameterDict[self.usebuiltinoutletplantcorrelation.Name] = OutputParameter(
            Name="usebuiltinoutletplantcorrelation",
            UnitType=Units.NONE
        )
        self.TenteringPP = self.OutputParameterDict[self.TenteringPP.Name] = OutputParameter(
            Name="TenteringPP",
            UnitType=Units.TEMPERATURE,
            PreferredUnits=TemperatureUnit.CELSIUS,
            CurrentUnits=TemperatureUnit.CELSIUS
        )
        self.HeatkWhExtracted = self.OutputParameterDict[self.HeatkWhExtracted.Name] = OutputParameter(
            Name="annual heat production",
            UnitType=Units.ENERGYFREQUENCY,
            PreferredUnits=EnergyFrequencyUnit.GWPERYEAR,
            CurrentUnits=EnergyFrequencyUnit.GWPERYEAR
        )
        self.PumpingkWh = self.OutputParameterDict[self.PumpingkWh.Name] = OutputParameter(
            Name="Annual Electricity Use for Pumping",
            UnitType=Units.ENERGYFREQUENCY,
            PreferredUnits=EnergyFrequencyUnit.KWhPERYEAR,
            CurrentUnits=EnergyFrequencyUnit.KWhPERYEAR
        )
        self.ElectricityProduced = self.OutputParameterDict[self.ElectricityProduced.Name] = OutputParameter(
            Name="Total Electricity Production",
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW
            # TODO tooltip text - should reference that this is gross production
        )
        self.NetElectricityProduced = self.OutputParameterDict[self.NetElectricityProduced.Name] = OutputParameter(
            Name="Net Electricity Production",
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW
        )
        self.NetElectricityProducedMax = self.OutputParameterDict[self.NetElectricityProducedMax.Name] = OutputParameter(
            Name="Maximum Net Electricity Generation",
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW
        )

        self.TotalkWhProduced = self.OutputParameterDict[self.TotalkWhProduced.Name] = OutputParameter(
            Name="Total Electricity Generation",
            UnitType=Units.ENERGY,
            PreferredUnits=EnergyUnit.KWH,
            CurrentUnits=EnergyUnit.KWH
        )
        self.NetkWhProduced = self.OutputParameterDict[self.NetkWhProduced.Name] = OutputParameter(
            Name="Net Electricity Generation",
            UnitType=Units.ENERGY,
            PreferredUnits=EnergyUnit.KWH,
            CurrentUnits=EnergyUnit.KWH
        )
        self.FirstLawEfficiency = self.OutputParameterDict[self.FirstLawEfficiency.Name] = OutputParameter(
            Name="First Law Efficiency",
            UnitType=Units.PERCENT,
            PreferredUnits=PercentUnit.PERCENT,
            CurrentUnits=PercentUnit.PERCENT,  # FIXME default values are actually in tenths, not percent.
            ToolTipText='Net electricity produced divided by heat extracted towards electricity'
        )
        self.heat_to_power_conversion_efficiency = self.OutputParameterDict[self.heat_to_power_conversion_efficiency.Name] = OutputParameter(
            Name='Heat to Power Conversion Efficiency',
            value=None,
            UnitType=Units.PERCENT,
            PreferredUnits=PercentUnit.PERCENT,
            CurrentUnits=PercentUnit.PERCENT,
            ToolTipText='First law efficiency average over project lifetime'
        )
        self.HeatExtracted = self.OutputParameterDict[self.HeatExtracted.Name] = OutputParameter(
            Name="Heat Extracted",
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW
        )
        self.HeatProduced = self.OutputParameterDict[self.HeatProduced.Name] = OutputParameter(
            Name="Heat Produced in MW",
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW
        )
        self.HeatProducedMax = self.OutputParameterDict[self.HeatProducedMax.Name] = OutputParameter(
            Name="Maximum Net Heat Production",
            UnitType=Units.POWER,
            PreferredUnits=PowerUnit.MW,
            CurrentUnits=PowerUnit.MW
        )
        self.HeatkWhProduced = self.OutputParameterDict[self.HeatkWhProduced.Name] = OutputParameter(
            Name="Heat Produced in kWh",
            # display_name='Average Annual Heat Production',
            UnitType=Units.ENERGY,
            CurrentUnits=EnergyUnit.KWH,
            # PreferredUnits=EnergyUnit.GWH,
            PreferredUnits=EnergyUnit.KWH
        )
        self.Availability = self.OutputParameterDict[self.Availability.Name] = OutputParameter(
            Name="Geofluid Availability",
            UnitType=Units.AVAILABILITY,
            PreferredUnits=AvailabilityUnit.MWPERKGPERSEC,
            CurrentUnits=AvailabilityUnit.MWPERKGPERSEC
        )
        self.RemainingReservoirHeatContent = self.OutputParameterDict[self.RemainingReservoirHeatContent.Name] = OutputParameter(
            Name="Remaining Reservoir Heat Content",
            UnitType=Units.ENERGY,
            PreferredUnits=EnergyUnit.PJ,
            CurrentUnits=EnergyUnit.PJ
        )
        self.project_location = self.OutputParameterDict[self.project_location.Name] = OutputParameter(
            Name='Project location',
            UnitType=Units.NONE,
            CurrentUnits=Units.NONE,
            PreferredUnits=Units.NONE,
            value=None,
            ToolTipText='Project location (latitude, longitude)'
        )

        model.logger.info(f'Complete {self.__class__.__name__}: {__name__}')

    @staticmethod
    def _series_to_mw(series: np.ndarray, units, time_step_hours: float = 1.0) -> np.ndarray:
        units_value = getattr(units, "value", units)

        if units in [PowerUnit.W, PowerUnit.KW, PowerUnit.MW, PowerUnit.GW] or units_value in [
            it.value for it in PowerUnit
        ]:
            return np.array([quantity(value, units_value).to("MW").magnitude for value in series], dtype=float)

        if units in [EnergyUnit.WH, EnergyUnit.KWH, EnergyUnit.MWH, EnergyUnit.GWH, EnergyUnit.MMBTU] or units_value in [
            it.value for it in EnergyUnit
        ]:
            converted_energy_mwh = np.array(
                [quantity(value, units_value).to("MWh").magnitude for value in series],
                dtype=float,
            )
            return converted_energy_mwh / time_step_hours

        raise ValueError(f"Unsupported TESS demand units `{units_value}`.")

    def _dispatch_demand_mw_series(self) -> np.ndarray:
        source = self.dispatch_demand_source.value
        if not isinstance(source, DispatchDemandSource):
            source = DispatchDemandSource.from_input_string(source)

        if source == DispatchDemandSource.ANNUAL_HEAT_DEMAND:
            parameter = self.HeatingDemand
            parameter_name = "Annual Heat Demand"
        elif source == DispatchDemandSource.ANNUAL_COOLING_DEMAND:
            parameter = self.CoolingDemand
            parameter_name = "Annual Cooling Demand"
        elif source == DispatchDemandSource.ANNUAL_ELECTRICITY_DEMAND:
            parameter = self.ElectricityDemand
            parameter_name = "Annual Electricity Demand"
        else:
            raise ValueError(
                f"`TESS Maximum Discharge Power` auto-sizing does not support dispatch demand source `{source}`."
            )

        series = np.asarray(parameter.value, dtype=float)
        if series.size == 0:
            raise ValueError(
                f"`TESS Maximum Discharge Power` auto-sizing requires `{parameter_name}` to be provided."
            )

        if series.ndim == 2:
            if series.shape[1] < 2:
                raise ValueError(
                    f"`TESS Maximum Discharge Power` auto-sizing requires {parameter_name} time-value pairs."
                )
            series = series[:, 1]
        elif series.ndim != 1:
            raise ValueError(
                f"`TESS Maximum Discharge Power` auto-sizing requires a one-dimensional {parameter_name} profile "
                "or time-value pairs."
            )

        series = series[:self.plant_lifetime.value * 8760]

        units = getattr(parameter, "CurrentYUnits", EnergyUnit.KWH)
        return self._series_to_mw(series, units, time_step_hours=1.0)

    def _resolve_tess_maximum_discharge_power(self) -> None:
        self._tess_maximum_discharge_power_auto_sized = False
        if self.tess_maximum_discharge_power.value != -1.0:
            return

        demand_mw = self._dispatch_demand_mw_series()
        peak_hourly_demand_mw = float(np.max(demand_mw)) if demand_mw.size > 0 else 0.0
        self.tess_maximum_discharge_power.value = (
            peak_hourly_demand_mw * self.tess_subhourly_demand_peak_multiplier.value
        )
        self.tess_maximum_discharge_power.Valid = True
        self._tess_maximum_discharge_power_auto_sized = True

    def _validate_tess_parameters(self, model: Model) -> None:
        if self.operating_mode.value != OperatingMode.DISPATCHABLE:
            raise ValueError("TESS Enabled requires Operating Mode to be Dispatchable.")

        if self.tess_working_fluid.value != TESSWorkingFluid.WATER:
            raise ValueError("TESS dispatch initially supports water as the TESS working fluid only.")

        minimum_temperature = self.tess_minimum_useful_temperature.value
        maximum_temperature = self.tess_maximum_temperature.value
        target_temperature = self.tess_target_temperature.value
        initial_temperature = self.tess_initial_temperature.value

        if maximum_temperature <= minimum_temperature:
            raise ValueError(
                "TESS Maximum Temperature must be greater than TESS Minimum Useful Temperature."
            )

        if not minimum_temperature <= target_temperature <= maximum_temperature:
            raise ValueError(
                "TESS Target Temperature must be between TESS Minimum Useful Temperature and TESS Maximum Temperature."
            )

        if not minimum_temperature <= initial_temperature <= maximum_temperature:
            raise ValueError(
                "TESS Initial Temperature must be between TESS Minimum Useful Temperature and TESS Maximum Temperature."
            )

        lower_threshold = target_temperature - (self.tess_deadband_range.value / 2.0)
        upper_threshold = target_temperature + (self.tess_deadband_range.value / 2.0)
        if lower_threshold < minimum_temperature:
            model.logger.warning(
                "TESS Deadband Range extends below TESS Minimum Useful Temperature; "
                "the lower charge threshold will be clipped during dispatch."
            )
        if upper_threshold > maximum_temperature:
            model.logger.warning(
                "TESS Deadband Range extends above TESS Maximum Temperature; "
                "the upper charge threshold will be clipped during dispatch."
            )

        if self.tess_charge_efficiency.value <= 0.0:
            raise ValueError("TESS Charge Efficiency must be greater than zero when TESS is enabled.")
        if self.tess_discharge_efficiency.value <= 0.0:
            raise ValueError("TESS Discharge Efficiency must be greater than zero when TESS is enabled.")

        self._resolve_tess_maximum_discharge_power()

        required_pressure_mpa = (
            saturation_pressure_water_MPa(maximum_temperature) * self.tess_pressure_safety_factor.value
        )
        if required_pressure_mpa > self.tess_pressure.Max:
            raise ValueError(
                f"TESS Maximum Temperature and TESS Pressure Safety Factor require {required_pressure_mpa:.3f} MPa, "
                f"which exceeds the supported TESS Pressure maximum of {self.tess_pressure.Max:.3f} MPa."
            )

        if self.tess_pressure_mode.value == TESSPressureMode.AUTO:
            self.tess_pressure.value = max(self.tess_pressure.value, required_pressure_mpa)
            self.tess_pressure.Valid = True
        elif self.tess_pressure.value < required_pressure_mpa:
            raise ValueError(
                f"TESS Pressure ({self.tess_pressure.value:.3f} MPa) must be at least "
                f"{required_pressure_mpa:.3f} MPa to keep water liquid at TESS Maximum Temperature."
            )

    def __str__(self):
        return 'SurfacePlant'

    def read_parameters(self, model:Model) -> None:
        """
        The read_parameters function reads in the parameters from a dictionary and stores them in the parameters.
        It also handles special cases that need to be handled after a value has been read in and checked.
        If you choose to subclass this master class, you can also choose to override this method (or not), and if you do
        :param model: The container class of the application, giving access to everything else, including the logger
        :return: None
        """
        model.logger.info(f'Init {self.__class__.__name__}: {__name__}')

        def warn_once(key, message: str, also_print: bool = False) -> None:
            if key in model._runtime_warnings_issued:
                return

            model._runtime_warnings_issued.add(key)
            model.logger.warning(message)
            if also_print:
                print(f'Warning: {message}')

        # Deal with all the parameter values that the user has provided.  They should really only provide values that
        # they want to change from the default values, but they can provide a value that is already set because it is a
        # default value set in __init__.  It will ignore those.
        # This also deals with all the special cases that need to be taken care of after a value has been
        # read in and checked.
        # If you choose to subclass this master class, you can also choose to override this method (or not),
        # and if you do, do it before or after you call you own version of this method.
        # If you do, you can also choose to call this method from you class, which can effectively modify all
        # these superclass parameters in your class.

        if len(model.InputParameters) > 0:
            # loop through all the parameters that the user wishes to set, looking for parameters that match this object
            for item in self.ParameterDict.items():
                ParameterToModify = item[1]
                key = ParameterToModify.Name.strip()
                if key in model.InputParameters:
                    ParameterReadIn = copy.copy(model.InputParameters[key])
                    if key == 'Power Plant Type' and ParameterReadIn.sValue.casefold() == 'cascade':
                        ParameterReadIn.sValue = str(PlantType.CASCADE.int_value)

                    if ParameterToModify.Name == 'Heat Rate':
                        warn_once(
                            ('deprecated_parameter', ParameterToModify.Name),
                            '"Heat Rate" is deprecated and ignored; use "Starting Heat Sale Price", '
                            '"Ending Heat Sale Price", "Heat Escalation Rate Per Year", and '
                            '"Heat Escalation Start Year" instead.',
                        )
                        continue

                    # this should handle all the non-special cases
                    preserve_period = self.operating_mode.value == OperatingMode.DISPATCHABLE and key in (
                        "Annual Heat Demand", "Annual Cooling Demand", "Annual Electricity Demand"
                    )
                    ReadParameter(ParameterReadIn, ParameterToModify, model, preserve_period=preserve_period)

                    # handle special cases
                    if ParameterToModify.Name == 'End-Use Option':
                        end_use_option = EndUseOptions.from_input_string(ParameterReadIn.sValue)
                        ParameterToModify.value = end_use_option
                        if end_use_option == EndUseOptions.HEAT:
                            # TODO https://github.com/NatLabRockies/GEOPHIRES-X/issues/477?title=Validate+surface+application+for+direct-use+heat-only+end+use+(ORC/flash+plants+are+not+applicable)
                            self.plant_type.value = PlantType.INDUSTRIAL
                        elif self.plant_type.Name not in model.InputParameters:
                            self.plant_type.value = PlantType.from_int(self.plant_type.DefaultValue)
                    elif ParameterToModify.Name == 'Operating Mode':
                        ParameterToModify.value = OperatingMode.from_input_string(ParameterReadIn.sValue)
                    elif ParameterToModify.Name == 'Dispatch Demand Source':
                        ParameterToModify.value = DispatchDemandSource.from_input_string(ParameterReadIn.sValue)
                    elif ParameterToModify.Name == 'Dispatch Flow Strategy':
                        ParameterToModify.value = DispatchFlowStrategy.from_input_string(ParameterReadIn.sValue)
                    elif ParameterToModify.Name == 'TESS Working Fluid':
                        ParameterToModify.value = TESSWorkingFluid.from_input_string(ParameterReadIn.sValue)
                    elif ParameterToModify.Name == 'TESS Pressure Mode':
                        ParameterToModify.value = TESSPressureMode.from_input_string(ParameterReadIn.sValue)
                    elif ParameterToModify.Name == 'TESS Charge Control Strategy':
                        ParameterToModify.value = TESSChargeControlStrategy.from_input_string(ParameterReadIn.sValue)
                    elif ParameterToModify.Name == 'Power Plant Type':
                        ParameterToModify.value = PlantType.from_input_string(ParameterReadIn.sValue)
                        if self.enduse_option.value == EndUseOptions.ELECTRICITY:
                            # simple single- or double-flash power plant assumes no production well pumping
                            if ParameterToModify.value in [PlantType.SINGLE_FLASH, PlantType.DOUBLE_FLASH]:
                                model.wellbores.impedancemodelallowed.value = False
                                model.wellbores.productionwellpumping.value = False
                                self.setinjectionpressurefixed = True
                        elif self.enduse_option.value in \
                            [EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT, EndUseOptions.COGENERATION_TOPPING_EXTRA_ELECTRICITY]:
                            # co-generation topping cycle with single- or double-flash power plant assumes no production well pumping
                            if ParameterToModify.value in [PlantType.SINGLE_FLASH, PlantType.DOUBLE_FLASH]:
                                model.wellbores.impedancemodelallowed.value = False
                                model.wellbores.productionwellpumping.value = False
                                self.setinjectionpressurefixed = True
                        elif self.enduse_option.value in \
                            [EndUseOptions.COGENERATION_BOTTOMING_EXTRA_HEAT, EndUseOptions.COGENERATION_BOTTOMING_EXTRA_ELECTRICITY]:
                            # co-generation bottoming cycle with single- or double-flash power plant assumes
                            # production well pumping
                            if ParameterToModify.value in [PlantType.SINGLE_FLASH, PlantType.DOUBLE_FLASH]:
                                model.wellbores.impedancemodelallowed.value = False
                                self.setinjectionpressurefixed = True
                        elif self.enduse_option.value in \
                            [EndUseOptions.COGENERATION_PARALLEL_EXTRA_HEAT, EndUseOptions.COGENERATION_PARALLEL_EXTRA_ELECTRICITY]:
                            # co-generation parallel cycle with single- or double-flash power plant assumes
                            # production well pumping
                            if ParameterToModify.value in [PlantType.SINGLE_FLASH, PlantType.DOUBLE_FLASH]:
                                model.wellbores.impedancemodelallowed.value = False
                                self.setinjectionpressurefixed = True
                        if model.wellbores.impedancemodelused.value and \
                            ParameterToModify.value in [PlantType.SINGLE_FLASH, PlantType.DOUBLE_FLASH]:
                            msg = ('Flash plant is being used with impedance model. When reservoir impedance '
                                   'is specified, no flashing is allowed in production wells or at surface.')
                            print(f'Warning: {msg}')
                            model.logger.warning(msg)
                    elif ParameterToModify.Name == 'Plant Outlet Pressure':
                        if ParameterToModify.value < self.plant_outlet_pressure.Min or ParameterToModify.value > self.plant_outlet_pressure.Max:
                                if self.setinjectionpressurefixed:
                                    ParameterToModify.value = 100
                                    msg = (f'Provided plant outlet pressure outside of range defined valid range. GEOPHIRES will '
                                           f'assume default plant outlet pressure ({ParameterToModify.value} kPa)')
                                    print(f'Warning: {msg}')
                                    model.logger.warning(msg)
                                else:
                                    self.usebuiltinoutletplantcorrelation.value = True
                                    msg = ('Provided plant outlet pressure outside of defined valid range. '
                                           'GEOPHIRES will calculate plant outlet pressure based on production '
                                           'wellhead pressure and surface equipment pressure drop of 10 psi')
                                    print(f'Warning: {msg}')
                                    model.logger.warning(msg)
            if "Plant Outlet Pressure" not in model.InputParameters:
                if self.setinjectionpressurefixed:
                    self.usebuiltinoutletplantcorrelation.value = False
                    self.plant_outlet_pressure.value = 100
                else:
                    self.usebuiltinoutletplantcorrelation.value = True

        else:
            model.logger.info('No parameters read because no content provided')

        if not isinstance(self.operating_mode.value, OperatingMode):
            self.operating_mode.value = OperatingMode.from_input_string(self.operating_mode.value)
        if not isinstance(self.enduse_option.value, EndUseOptions):
            self.enduse_option.value = EndUseOptions.from_int(int(self.enduse_option.value))
        if not isinstance(self.plant_type.value, PlantType):
            self.plant_type.value = PlantType.from_int(int(self.plant_type.value))
        if not isinstance(self.dispatch_demand_source.value, DispatchDemandSource):
            self.dispatch_demand_source.value = DispatchDemandSource.from_input_string(self.dispatch_demand_source.value)
        if not isinstance(self.dispatch_flow_strategy.value, DispatchFlowStrategy):
            self.dispatch_flow_strategy.value = DispatchFlowStrategy.from_input_string(self.dispatch_flow_strategy.value)
        if not isinstance(self.tess_working_fluid.value, TESSWorkingFluid):
            self.tess_working_fluid.value = TESSWorkingFluid.from_input_string(self.tess_working_fluid.value)
        if not isinstance(self.tess_pressure_mode.value, TESSPressureMode):
            self.tess_pressure_mode.value = TESSPressureMode.from_input_string(self.tess_pressure_mode.value)
        if not isinstance(self.tess_charge_control_strategy.value, TESSChargeControlStrategy):
            self.tess_charge_control_strategy.value = TESSChargeControlStrategy.from_input_string(
                self.tess_charge_control_strategy.value
            )

        if self.operating_mode.value == OperatingMode.DISPATCHABLE:
            if self.enduse_option.value == EndUseOptions.HEAT:
                if self.plant_type.value == PlantType.ABSORPTION_CHILLER:
                    allowed_demand_sources = (DispatchDemandSource.ANNUAL_COOLING_DEMAND,)
                elif self.plant_type.value == PlantType.HEATING_AND_COOLING:
                    allowed_demand_sources = (DispatchDemandSource.ANNUAL_HEAT_DEMAND,
                                              DispatchDemandSource.ANNUAL_COOLING_DEMAND)
                else:
                    allowed_demand_sources = (DispatchDemandSource.ANNUAL_HEAT_DEMAND,)
            elif self.enduse_option.value == EndUseOptions.ELECTRICITY:
                allowed_demand_sources = (DispatchDemandSource.ANNUAL_ELECTRICITY_DEMAND,)
            elif self.enduse_option.value in [
                EndUseOptions.COGENERATION_TOPPING_EXTRA_HEAT,
                EndUseOptions.COGENERATION_TOPPING_EXTRA_ELECTRICITY,
                EndUseOptions.COGENERATION_BOTTOMING_EXTRA_HEAT,
                EndUseOptions.COGENERATION_BOTTOMING_EXTRA_ELECTRICITY,
                EndUseOptions.COGENERATION_PARALLEL_EXTRA_HEAT,
                EndUseOptions.COGENERATION_PARALLEL_EXTRA_ELECTRICITY,
            ]:
                allowed_demand_sources = (
                    DispatchDemandSource.ANNUAL_HEAT_DEMAND,
                    DispatchDemandSource.ANNUAL_ELECTRICITY_DEMAND,
                )
            else:
                raise ValueError(
                    'Dispatchable mode currently supports direct-use heat, pure electricity, and CHP cases.'
                )

            if self.dispatch_demand_source.value not in allowed_demand_sources:
                allowed_demand_source_labels = ', '.join(
                    f'`{source.value}`' for source in sorted(allowed_demand_sources, key=lambda item: item.int_value)
                )
                raise ValueError(
                    f'Dispatchable mode for `{self.enduse_option.value.value}` requires '
                    f'{allowed_demand_source_labels} as the dispatch demand source.'
                )
            if self.maximum_dispatch_flow_fraction.value < self.minimum_dispatch_flow_fraction.value:
                raise ValueError(
                    'Maximum Dispatch Flow Fraction must be greater than or equal to Minimum Dispatch Flow Fraction.'
                )
            if self.dispatch_analysis_start_year.value < 1:
                raise ValueError('Dispatch Analysis Start Year must be greater than or equal to 1.')
            if self.dispatch_analysis_end_year.value <= self.dispatch_analysis_start_year.value:
                raise ValueError(
                    'Dispatch Analysis End Year must be greater than Dispatch Analysis Start Year.'
                )
            if self.dispatch_analysis_end_year.value > self.plant_lifetime.value + 1:
                adjusted_lifetime = self.dispatch_analysis_end_year.value
                msg = (
                    'Dispatch analysis operating-year range extends beyond the current plant lifetime. '
                    f'Adjusting Plant Lifetime from {self.plant_lifetime.value} to {adjusted_lifetime} years '
                    f'to accommodate Dispatch Analysis End Year {self.dispatch_analysis_end_year.value}.'
                )
                self.plant_lifetime.value = adjusted_lifetime
                self.plant_lifetime.Provided = True
                self.plant_lifetime.Valid = True
                warning_key = (
                    'dispatch_analysis_end_year_extends_plant_lifetime',
                    self.dispatch_analysis_end_year.value,
                )
                warn_once(warning_key, msg, also_print=True)

        if self.tess_enabled.value:
            self._validate_tess_parameters(model)

        coerce_int_params_to_enum_values(self.ParameterDict)

        model.logger.info(f'Complete {self.__class__.__name__}: {__name__}')

    def Calculate(self, model: Model) -> None:
        """
        The Calculate function is where all the calculations are done.
        This function can be called multiple times, and will only recalculate what has changed each time it is called.
        :param model: The container class of the application, giving access to everything else, including the logger
        :type model: :class:`~geophires_x.Model.Model`
        :return: Nothing, but it does make calculations and set values in the model
        """
        model.logger.info(f'Init {self.__class__.__name__}: {__name__}')

        # All calculations are handled in subclasses of this class, so this function is empty.

        # Subclasses should call _calculate_derived_outputs at the end of their Calculate methods.
        self._calculate_derived_outputs(model)

        model.logger.info(f'Complete {self.__class__.__name__}: {__name__}')

    def _calculate_derived_outputs(self, model: Model) -> None:
        """
        Subclasses should call _calculate_derived_outputs at the end of their Calculate methods to populate output
        values that are derived from subclass-calculated outputs.
        """

        if self.FirstLawEfficiency is not None:
            fle_unit = PercentUnit.TENTH  # See FIXME on self.FirstLawEfficiency re: CurrentUnit being incorrect.
            avg_efficiency = quantity(np.average(model.surfaceplant.FirstLawEfficiency.value), fle_unit).to(
                convertible_unit(self.heat_to_power_conversion_efficiency.CurrentUnits)).magnitude
            if avg_efficiency > 0:  # 0 is presumed to mean N/A
                self.heat_to_power_conversion_efficiency.value = avg_efficiency

        self.enduse_option_output.value = self.enduse_option.value.value

        self.NetElectricityProducedMax.value = np.max(self.NetElectricityProduced.quantity()).to(
            self.NetElectricityProducedMax.CurrentUnits).magnitude

        if model.surfaceplant.enduse_option.value.has_direct_use_heat_component or model.surfaceplant.plant_type.value in [
            PlantType.ABSORPTION_CHILLER, PlantType.HEAT_PUMP]:
            self.HeatProducedMax.value = np.max(model.surfaceplant.HeatProduced.value)

        if self.project_latitude.Provided and self.project_longitude.Provided:
            self.project_location.value = f'{self.project_latitude.value}, {self.project_longitude.value}'
