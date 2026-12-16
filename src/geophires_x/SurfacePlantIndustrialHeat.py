import os
import numpy as np
from .SurfacePlant import SurfacePlant
from .OptionList import EndUseOptions, PlantType
import geophires_x.Model as Model


class SurfacePlantIndustrialHeat(SurfacePlant):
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
        super().__init__(model)   # Initialize all the parameters in the superclass

        # The default surface-plant instance in Model is industrial direct-use heat.
        self.enduse_option.value = EndUseOptions.HEAT
        self.plant_type.value = PlantType.INDUSTRIAL

        # There are no parameters unique to this class, so we don't need to set any up here.

        # local variable initialization
        sclass = self.__class__.__name__
        self.MyClass = sclass
        self.MyPath = os.path.abspath(__file__)

        model.logger.info(f'Complete {self.__class__.__name__}: {__name__}')

    def __str__(self):
        return "SurfacePlantIndustrialHeat"

    def read_parameters(self, model: Model) -> None:
        """
        The read_parameters function reads in the parameters from a dictionary and stores them in the parameters.
        It also handles special cases that need to be handled after a value has been read in and checked.
        If you choose to subclass this master class, you can also choose to override this method (or not), and if you do
        :param model: The container class of the application, giving access to everything else, including the logger
        :return: None
        """
        model.logger.info(f'Init {self.__class__.__name__}: {__name__}')
        super().read_parameters(model)  # Read in all the parameters from the superclass

        # Since there are no parameters unique to this class, we don't need to read any in here.

        model.logger.info(f'complete {self.__class__.__name__}: {__name__}')

    def Calculate(self, model: Model) -> None:
        """
        The Calculate function is where all the calculations are done.
        This function can be called multiple times, and will only recalculate what has changed each time it is called.
        :param model: The container class of the application, giving access to everything else, including the logger
        :type model: :class:`~geophires_x.Model.Model`
        :return: Nothing, but it does make calculations and set values in the model
        """
        model.logger.info(f'Init {self.__class__.__name__}: {__name__}')

        # This is where all the calculations are made using all the values that have been set.
        # If you subclass this class, you can choose to run these calculations before (or after) your calculations,
        # but that assumes you have set all the values that are required for these calculations
        # If you choose to subclass this master class, you can also choose to override this method (or not),
        # and if you do, do it before or after you call you own version of this method.  If you do, you can also choose
        # to call this method from you class, which can effectively run the calculations of the superclass, making all
        # the values available to your methods. but you had better have set all the parameters!

        # calculate produced direct-use heat
        # heat extracted from geofluid [MWth]
        self.HeatExtracted.value = model.wellbores.nprod.value * model.wellbores.operating_flow_rate * \
                                   model.reserv.cpwater.value * (model.wellbores.ProducedTemperature.value -
                                                                 model.wellbores.operating_injection_temperature) / 1E6

        # useful direct-use heat provided to application [MWth]
        self.HeatProduced.value = self.HeatExtracted.value * self.enduse_efficiency_factor.value

        if getattr(model.reserv, 'loop_hydraulics', None) is not None:
            self._integrate_sbt_heat(model)
        else:
            # Calculate annual electricity/heat production because all end-use options have "heat extracted from reservoir"
            # and pumping kWs
            self.HeatkWhExtracted.value = np.zeros(self.plant_lifetime.value)
            self.PumpingkWh.value = np.zeros(self.plant_lifetime.value)

            def _integrate_slice(series, _i):
                return SurfacePlant.integrate_time_series_slice(
                    series, _i, model.economics.timestepsperyear.value, self.utilization_factor.value
                )

            for i in range(0, self.plant_lifetime.value):
                self.HeatkWhExtracted.value[i] = _integrate_slice(self.HeatExtracted.value, i)
                self.PumpingkWh.value[i] = _integrate_slice(model.wellbores.PumpingPower.value, i)

            self.HeatkWhProduced.value = np.zeros(self.plant_lifetime.value)
            for i in range(0, self.plant_lifetime.value):
                self.HeatkWhProduced.value[i] = _integrate_slice(self.HeatProduced.value, i)

        # calculate reservoir heat content
        self.RemainingReservoirHeatContent.value = SurfacePlant.remaining_reservoir_heat_content(
            self, model.reserv.InitialReservoirHeatContent.value, self.HeatkWhExtracted.value)

        self._calculate_derived_outputs(model)
        model.logger.info(f"complete {self.__class__.__name__}: {__name__}")

    def _integrate_sbt_heat(self, model):
        """Integrate prescribed SBT flow and outlet temperature over calendar years."""
        reservoir, wells = model.reserv, model.wellbores
        time, head = reservoir.loop_hydraulics
        outlet = reservoir.NonLinearTime_temperature.value[:, 1]
        flow, inlet = reservoir.operating_profiles
        flow = np.full_like(time, wells.prodwellflowrate.value) if flow is None else flow
        delta = outlet - (wells.Tinj.value if inlet is None else inlet)
        # Useful heat switches off where the outlet crosses the injection temperature.
        crosses = np.flatnonzero(delta[:-1] * delta[1:] < 0)
        zeros = time[crosses] - np.diff(time)[crosses] * delta[crosses] / np.diff(delta)[crosses]
        knots = np.union1d(time, np.r_[zeros, np.arange(1, self.plant_lifetime.value)])
        dt = np.diff(knots)
        mid = knots[:-1] + dt / 2
        year = np.floor(mid).astype(int)
        scale = wells.nprod.value * reservoir.cpwater.value / 1e6

        def extracted(t):
            return scale * np.interp(t, time, flow) * np.interp(t, time, delta)

        # The product of two linear profiles is quadratic on each interval.
        edges, middle = extracted(knots), extracted(mid)
        year_weights = dt * 8760 * 1000 * self.utilization_factor.value

        def annual(edge, center):
            mean = (edge[:-1] + 4 * center + edge[1:]) / 6
            return np.bincount(year, weights=year_weights * mean, minlength=self.plant_lifetime.value)

        self.HeatkWhExtracted.value = annual(edges, middle)
        self.HeatkWhProduced.value = self.enduse_efficiency_factor.value * annual(
            np.maximum(edges, 0.), np.maximum(middle, 0.))
        self.HeatProduced.value = np.maximum(self.HeatProduced.value, 0.)
        pump = head[:, 5] * wells.nprod.value
        self.PumpingkWh.value = annual(np.interp(knots, time, pump), np.interp(mid, time, pump))

        # A quadratic interval can have an interior design peak with variable flow.
        df, dd = np.diff(flow), np.diff(delta)
        curvature = df * dd
        fraction = np.divide(-(flow[:-1] * dd + delta[:-1] * df), 2 * curvature,
                             out=np.zeros_like(curvature), where=curvature < 0)
        extrema = time[:-1] + np.clip(fraction, 0, 1) * np.diff(time)
        self.design_heat_extracted_mw = max(0., edges.max(), extracted(extrema).max())
