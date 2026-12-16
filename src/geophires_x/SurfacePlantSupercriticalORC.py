import numpy as np

from geophires_x.SurfacePlant import SurfacePlant
import geophires_x.Model as Model


class SurfacePlantSupercriticalOrc(SurfacePlant):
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
        super().__init__(model)  # Initialize all the parameters in the superclass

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

        # local variable initialization
        sclass = self.__class__.__name__
        self.MyClass = sclass
        self.MyPath = __file__
        model.logger.info(f"Complete {self.__class__.__name__}: {__name__}")

    def __str__(self):
        return "SurfacePlantSupercriticalORC"

    def read_parameters(self, model:Model) -> None:
        """
        The read_parameters function reads in the parameters from a dictionary and stores them in the parameters.
        It also handles special cases that need to be handled after a value has been read in and checked.
        If you choose to subclass this master class, you can also choose to override this method (or not), and if you do
        :param model: The container class of the application, giving access to everything else, including the logger
        :return: None
        """
        model.logger.info("Init " + self.__class__.__name__ + ": " + __name__)
        super().read_parameters(model)  # Initialize all the parameters in the superclass
        model.logger.info("complete "+ self.__class__.__name__ + ": " + __name__)

    def Calculate(self, model: Model) -> None:
        """
        The Calculate function is where all the calculations are done.
        This function can be called multiple times, and will only recalculate what has changed each time it is called.
        :param model: The container class of the application, giving access to everything else, including the logger
        :type model: :class:`~geophires_x.Model.Model`
        :return: Nothing, but it does make calculations and set values in the model
        """
        model.logger.info("Init " + self.__class__.__name__ + ": " + __name__)

        # This is where all the calculations are made using all the values that have been set.
        # If you subclass this class, you can choose to run these calculations before (or after) your calculations,
        # but that assumes you have set all the values that are required for these calculations
        # If you choose to subclass this master class, you can also choose to override this method (or not),
        # and if you do, do it before or after you call you own version of this method.  If you do, you can also choose
        # to call this method from you class, which can effectively run the calculations of the superclass, making all
        # the values available to your methods. but you had better have set all the parameters!

        wells, reservoir = model.wellbores, model.reserv
        report_times = reservoir.timevector.value
        times = report_times
        temperature = wells.ProducedTemperature.value
        flow = wells.operating_flow_rate
        injection = wells.operating_injection_temperature
        pump = wells.PumpingPower.value
        ambient_temperature = self.ambient_temperature_profile(model, len(report_times))
        native = getattr(reservoir, 'loop_hydraulics', None)
        if native is not None:
            # Native intervals include every calendar-year boundary. Integrate the
            # nonlinear ORC response within each interval, including startup.
            native_times, head = native
            nodes, weights = np.polynomial.legendre.leggauss(4)
            half_width = np.diff(native_times) / 2
            quadrature = native_times[:-1, None] + half_width[:, None] * (1 + nodes)
            times = np.unique(np.concatenate((report_times, native_times, quadrature.ravel())))
            temperature = np.interp(times, native_times, reservoir.NonLinearTime_temperature.value[:, 1])
            pump = np.interp(times, native_times, head[:, 5]) * wells.nprod.value
            flow_profile, injection_profile = reservoir.operating_profiles
            if flow_profile is not None:
                flow = np.interp(times, native_times, flow_profile)
            if injection_profile is not None:
                injection = np.interp(times, native_times, injection_profile)
            if np.ndim(ambient_temperature):
                ambient_temperature = np.interp(times, report_times, ambient_temperature)

        self.TenteringPP.value = self.power_plant_entering_temperature(
            self.enduse_option.value, times, self.T_chp_bottom.value, temperature)

        # Availability water
        self.Availability.value = SurfacePlant.availability_water(self, ambient_temperature, self.TenteringPP.value, ambient_temperature)

        # Supercritical ORC-specific values
        C01, C11, C21, D01, D11, D21, C02, C12, C22, D02, D12, D22 = (
            SurfacePlant.electricity_temperature_coefficients(
                self,
                ambient_temperature,
                (-3.78E-1, 7.604E-3, -1.55E-5, -3.7915E-1, 7.4268E-3, -1.499E-5, 49.26, 0.02, 0.0, 56.26, 0.02, 0.0),
                (-3.7915E-1, 7.4268E-3, -1.499E-5, -4.041E-1, 7.55136E-3, -1.55E-5, 56.26, 0.02, 0.0, 63.26, 0.02, 0.0),
            )
        )

        reinjection_input, ReinjTemp, etau = SurfacePlant.reinjection_temperature(self, model,
                                                    ambient_temperature, self.TenteringPP.value, model.wellbores.Tinj.value,
                                                    C01, C11, C21, D01, D11, D21, C02, C12, C22, D02, D12, D22)

        if native is None:
            wells.Tinj.value = reinjection_input
            injection = wells.operating_injection_temperature

        # calculate electricity & heat production
        self.ElectricityProduced.value, self.HeatExtracted.value, self.HeatProduced.value, HeatExtractedTowardsElectricity = \
        SurfacePlant.electricity_heat_production(self, self.enduse_option.value, self.Availability.value, etau,
                                                wells.nprod.value, flow,
                                                reservoir.cpwater.value, temperature,
                                                injection, ReinjTemp, self.T_chp_bottom.value,
                                                 self.enduse_efficiency_factor.value, self.chp_fraction.value)

        # subtract pumping power for net electricity and  calculate first law efficiency
        self.NetElectricityProduced.value = self.ElectricityProduced.value - pump
        self.FirstLawEfficiency.value = self.first_law_efficiency(
            self.NetElectricityProduced.value, HeatExtractedTowardsElectricity)

        if native is None:
            (self.HeatkWhExtracted.value, self.PumpingkWh.value, self.TotalkWhProduced.value,
             self.NetkWhProduced.value, self.HeatkWhProduced.value) = self.annual_electricity_pumping_power(
                self.plant_lifetime.value, self.enduse_option.value, self.HeatExtracted.value,
                model.economics.timestepsperyear.value, self.utilization_factor.value, pump,
                self.ElectricityProduced.value, self.NetElectricityProduced.value, self.HeatProduced.value)
        else:
            indices = np.searchsorted(times, quadrature)
            year = np.floor(native_times[:-1] + half_width).astype(int)
            for output, power in ((self.HeatkWhExtracted, self.HeatExtracted.value),
                                  (self.PumpingkWh, pump), (self.TotalkWhProduced, self.ElectricityProduced.value),
                                  (self.NetkWhProduced, self.NetElectricityProduced.value),
                                  (self.HeatkWhProduced, self.HeatProduced.value)):
                annual = np.zeros(self.plant_lifetime.value)
                if np.size(power):
                    interval_mwh = (power[indices] @ weights) * half_width * 8760
                    annual = np.bincount(year, weights=interval_mwh, minlength=len(annual))
                output.value = annual * 1000 * self.utilization_factor.value

            # Capital costs use the design peak, including native startup samples.
            self.design_gross_power_mw = np.max(self.ElectricityProduced.value)
            self.design_inlet_temperature = np.max(self.TenteringPP.value)
            indices = np.searchsorted(times, report_times)
            for output in (self.TenteringPP, self.Availability, self.ElectricityProduced, self.NetElectricityProduced,
                           self.HeatExtracted, self.HeatProduced, self.FirstLawEfficiency):
                if np.size(output.value):
                    output.value = output.value[indices]

        # calculate reservoir heat content
        self.RemainingReservoirHeatContent.value = SurfacePlant.remaining_reservoir_heat_content(
            self, model.reserv.InitialReservoirHeatContent.value, self.HeatkWhExtracted.value)

        self._calculate_derived_outputs(model)
        model.logger.info(f"complete {self.__class__.__name__}: {__name__}")
