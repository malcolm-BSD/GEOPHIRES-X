import sys

import numpy as np
import pandas as pd
from scipy.special import erf, erfc, exp1, expi
from scipy.interpolate import interp1d
from scipy.integrate import trapezoid
import scipy.io as sio
import matplotlib.pyplot as plt

import CoolProp.CoolProp as CP

import geophires_x.Model as Model
from .CylindricalReservoir import CylindricalReservoir
from .GeoPHIRESUtils import number_of_time_steps
from .input_source_policy import input_file_source
from .MatplotlibUtils import plt_show
from .NumpyUtils import np_trapz
from .OptionList import FlowrateModel, InjectionTemperatureModel, Configuration, WorkingFluid
from .Parameter import intParameter, floatParameter, OutputParameter, SBTProfileParameter, boolParameter
from .Reservoir import Reservoir
from .SBTLinearSolver import NeighbourHistory, bessel_denominator, cylinder_response, solve_step, solver_method
from .SBTHydraulics import WaterPropertyPredictor, balance_loop, solve_coupled_flow, startup_time_points, upstream_weights
from .Units import *
from functools import lru_cache


# The highest requested accuracy also refines the thermal and hydraulic time grid.
_SBT_FINE_LOG_INTERVALS = 296


def interpolator(time_value: float, times: np.ndarray, values: np.ndarray) -> float:
    """
    Interpolates values based on time
    :param time_value: Time value
    :type time_value: float
    :param values: Values
    :type values: float
    :return: Interpolated value
    :rtype: float
    """
    for i in range(1, len(times)):
        if times[i] == time_value:
            return values[i]
        if time_value < times[i]:
            time_diff = times[i] - times[i - 1]
            value_diff = values[i] - values[i - 1]
            ratio = (time_value - times[i - 1]) / time_diff
            return values[i - 1] + ratio * value_diff


def subdivide_pipe_nodes(nodes, subdivisions):
    """Split each straight segment while retaining every vertex of the drilled route."""
    if subdivisions == 1:
        return nodes
    fractions = np.arange(subdivisions) / subdivisions
    coordinates = nodes.reshape(len(nodes), -1)
    new = coordinates[:-1, None] + fractions[None, :, None] * np.diff(coordinates, axis=0)[:, None]
    return np.vstack((new.reshape(-1, coordinates.shape[1]), coordinates[-1])).reshape((-1, *nodes.shape[1:]))


def generate_wireframe_model_ULOOP(lateral_endpoint_depth: float, number_of_laterals: int, lateral_spacing: float, element_length: float,
                             junction_depth:float, vertical_section_depth: float, angle: float,
                             vertical_well_spacing: float, generate_graphics: bool = False) -> tuple:

    # Generate inj well profile
    zinj = np.linspace(0, -vertical_section_depth, round(vertical_section_depth / element_length)).reshape(-1,1)
    yinj = np.zeros(len(zinj)).reshape(-1,1)
    xinj = np.zeros(len(zinj)).reshape(-1,1)

    # Generate prod well profile
    zprod = np.flip(zinj)
    xprod = np.flip(xinj)
    yprod = np.flip(yinj + vertical_well_spacing)

    # (x, y, z)-coordinates of laterals are stored in three matrices (one each for the x, y, and z coordinates).
    # The number of columns in each matrix corresponds to the number of laterals. The number of discretizations
    # should be the same for each lateral. Coordinates are provided in the direction of flow; the first coordinate should match
    # the last coordinate of the injection well, and the last coordinate should match the first coordinate of the
    # production well

    lateral_length = vertical_well_spacing
    n_lat = int(np.round(lateral_length / element_length)) + 1

    laterals = np.linspace(
        number_of_laterals,
        number_of_laterals,
        number_of_laterals
    )

    # containers
    xlat = np.zeros((n_lat, number_of_laterals))
    ylat = np.zeros((n_lat, number_of_laterals))
    zlat = np.zeros((n_lat, number_of_laterals))

    # lateral i = even and i DNE 1
    ylat_base = np.concatenate(
        (np.array([0, element_length, 2*element_length]),
        np.linspace(3*element_length,
                    vertical_well_spacing - 3*element_length,
                    n_lat - 6),
        np.array([vertical_well_spacing - 2*element_length,
                vertical_well_spacing - element_length,
                vertical_well_spacing]))
    )

    xlat_base = np.concatenate((
        lateral_spacing * np.cos(np.linspace(-np.pi/2, 0, int(np.round(n_lat/4)))),
        lateral_spacing * np.ones(n_lat - 2*(int(np.round(n_lat/4)))),
        lateral_spacing * np.cos(np.linspace(0, np.pi/2, int(np.round(n_lat/4))))
    ))
    zlat_base = -vertical_section_depth * np.ones(n_lat)

    # --- populate laterals ---
    for i, lateral in enumerate(laterals):
        if i == 0:
            xlat[:, i] = 0.0
            ylat[:, i] = np.linspace(0, vertical_well_spacing, n_lat)
            zlat[:, i] = -vertical_section_depth

        else:
            k = (i + 1) // 2           # 1, 1, 2, 2, 3, 3, ...
            sign = 1 if i % 2 == 1 else -1

            xlat[:, i] = sign * k * xlat_base
            ylat[:, i] = ylat_base
            zlat[:, i] = zlat_base


    if generate_graphics:
        # Plot profile
        # Make 3D figure of borehole geometry to make sure it looks correct
        plt.close('all') #close all curent figures
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        # Matplotlib 3D plotting expects 1D coordinate vectors here.
        ax.plot(np.ravel(xinj), np.ravel(yinj), np.ravel(zinj), 'b-o', linewidth=2)
        ax.plot(np.ravel(xprod), np.ravel(yprod), np.ravel(zprod), 'r-o', linewidth=2)
        for i in range(number_of_laterals):
            ax.plot(xlat[:, i], ylat[:, i], zlat[:, i], 'k-o', linewidth=2)
        #ax.axis('equal') # Uncomment this line to set the plotted geometry to correct scale with equal axis unit spacing
        ax.set_xlim([np.min(xlat) - 200, np.max(xlat) + 200])
        ax.set_ylim([np.min(ylat) - 200, np.max(ylat) + 200])
        ax.set_zlim([np.min(zlat) - 500, 0])
        ax.set_zlabel('Depth (m)')
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        ax.legend(['Injection Well', 'Production Well', 'Lateral(s)'])
        plt_show(block=False)

    return xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat

def generate_wireframe_model_ULOOP_v2(lateral_endpoint_depth: float, number_of_laterals: int, lateral_spacing: float, element_length: float,
                                     junction_depth: float, vertical_section_depth: float, angle: float,
                                     vertical_well_spacing: float, generate_graphics: bool = False) -> tuple:
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)

    # 1. Wellbores profiles
    # 1.1 Vertical Section
    n_vertical = int(round(vertical_section_depth / element_length)) + 1
    z_vertical = np.linspace(0, -vertical_section_depth, n_vertical)

    # 1.2 Inclined Section
    inclined_length = abs(junction_depth - vertical_section_depth) / cos_angle
    n_inclined = int(round(inclined_length / element_length)) + 1
    z_inclined = np.linspace(-vertical_section_depth, -junction_depth, n_inclined)
    y_inclined = np.linspace(0, inclined_length * sin_angle, n_inclined)

    # 1.3 Injection and Production Wellbores
    zinj = np.concatenate((z_vertical, z_inclined[1:]))
    yinj = np.concatenate((np.zeros(n_vertical), y_inclined[1:]))
    xinj = np.zeros(len(zinj))

    zprod = np.flip(zinj)
    xprod = np.flip(xinj)
    yprod = vertical_well_spacing - np.flip(yinj)

    # 2. Lateral Profile
    num_spread = 1
    n_spread = num_spread + 1
    spread_length = num_spread * element_length
    spread_fracs = np.linspace(0, 1, n_spread)

    lateral_length = vertical_well_spacing - 2 * spread_length - 2 * inclined_length * sin_angle
    num_lateral = int(round(lateral_length / element_length))
    n_lateral = num_lateral + 1
    lateral_fracs = np.linspace(0, 1, n_lateral)

    x_offsets = np.arange(number_of_laterals) * lateral_spacing

    # 2.1 Injection spread section
    x_spread_ends_inj = x_offsets
    y_spread_ends_inj = np.full(number_of_laterals, yinj[-1] + spread_length)
    z_spread_ends_inj = np.full(number_of_laterals, zinj[-1])

    x_spread_inj = np.outer(spread_fracs, x_spread_ends_inj - xinj[-1]) + xinj[-1]
    y_spread_inj = np.outer(spread_fracs, y_spread_ends_inj - yinj[-1]) + yinj[-1]
    z_spread_inj = np.outer(spread_fracs, z_spread_ends_inj - zinj[-1]) + zinj[-1]

    # 2.2 Lateral section
    x_lateral_ends = x_offsets
    y_lateral_ends = y_spread_ends_inj + lateral_length
    z_lateral_ends = z_spread_ends_inj

    x_lateral = np.outer(np.ones(n_lateral), x_spread_ends_inj)
    y_lateral = np.outer(lateral_fracs, y_lateral_ends - y_spread_ends_inj) + y_spread_ends_inj
    z_lateral = np.outer(np.ones(n_lateral), z_spread_ends_inj)

    # 2.3 Production spread section
    x_spread_prod = np.outer(spread_fracs, xprod[0] - x_lateral_ends) + x_lateral_ends
    y_spread_prod = np.outer(spread_fracs, yprod[0] - y_lateral_ends) + y_lateral_ends
    z_spread_prod = np.outer(spread_fracs, zprod[0] - z_lateral_ends) + z_lateral_ends

    # 2.4 Package all sections into xlat, ylat, zlat
    # Flow: inj spread -> lateral -> prod spread
    xlat = np.vstack((
        x_spread_inj,
        x_lateral[1:, :],      # Skip first point (duplicate of spread end)
        x_spread_prod[1:, :]   # Skip first point (duplicate of lateral end)
    ))

    ylat = np.vstack((
        y_spread_inj,
        y_lateral[1:, :],
        y_spread_prod[1:, :]
    ))

    zlat = np.vstack((
        z_spread_inj,
        z_lateral[1:, :],
        z_spread_prod[1:, :]
    ))

    if generate_graphics:
        # Plot profile
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(xinj, yinj, zinj, 'b-o', linewidth=2, label='Injection Well')
        ax.plot(xprod, yprod, zprod, 'r-o', linewidth=2, label='Production Well')

        for i in range(number_of_laterals):
            ax.plot(xlat[:, i], ylat[:, i], zlat[:, i], 'k-o', linewidth=2)

        ax.set_facecolor('white')
        ax.tick_params(axis='both', which='major', labelsize=22)
        ax.set_xlabel('x (m)', fontsize=22)
        ax.set_ylabel('y (m)', fontsize=22)
        ax.set_zlabel('Depth (m)', fontsize=22)
        # ax.legend(['Injection Well', 'Production Well', 'Lateral(s)'], fontsize=22)

        az, el = 71.5676, 10.4739
        ax.view_init(az, el)
        plt_show(block=False)

    return xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat

def generate_wireframe_model_EAVOR(lateral_endpoint_depth: float, number_of_laterals: int, lateral_spacing: float, element_length: float,
                             junction_depth:float, vertical_section_depth: float, angle: float,
                             vertical_well_spacing: float, generate_graphics: bool = False) -> tuple:
    # Generate inj well profile
    zinj = np.linspace(0, -vertical_section_depth, round(vertical_section_depth / element_length))
    yinj = np.zeros(len(zinj))
    xinj = np.zeros(len(zinj))

    inclined_length = abs(-junction_depth - zinj[-1]) / np.cos(angle)
    number_of_elements_inclined_length = round(inclined_length / element_length)

    zinj_inclined_length = np.linspace(zinj[-1], -junction_depth, number_of_elements_inclined_length)
    yinj_inclined_length = np.linspace(yinj[-1], yinj[-1], number_of_elements_inclined_length)
    xinj_inclined_length = np.linspace(xinj[-1], inclined_length * np.sin(angle), number_of_elements_inclined_length)

    zinj = np.concatenate((zinj, zinj_inclined_length[1:]))
    xinj = np.concatenate((xinj, xinj_inclined_length[1:]))
    yinj = np.concatenate((yinj, yinj_inclined_length[1:]))

    # Generate prod well profile
    zprod = np.flip(zinj)
    xprod = np.flip(xinj)
    yprod = np.flip(yinj + vertical_well_spacing)

    # Generate laterals
    x_laterals_inj = np.zeros(number_of_laterals)
    y_laterals_inj = np.zeros(number_of_laterals)
    z_laterals_inj = np.zeros(number_of_laterals)

    for i in range(number_of_laterals):
        y_laterals_inj[i] = yinj[-1] - (lateral_spacing * (number_of_laterals - 1)) / 2 + i * lateral_spacing - (
                yinj[-1] - yprod[0]) / 2
        x_laterals_inj[i] = xinj[-1] + element_length * 3 * np.sin(angle)
        z_laterals_inj[i] = zinj[-1] - element_length * 3 * np.cos(angle)

    # Generate template
    lateral_length = (lateral_endpoint_depth - abs(z_laterals_inj[0])) / np.cos(angle)
    number_of_elements_lateral = round(lateral_length / element_length)
    z_template_lateral = np.linspace(z_laterals_inj[-1], -lateral_endpoint_depth, number_of_elements_lateral)
    x_template_lateral = np.linspace(x_laterals_inj[-1], x_laterals_inj[-1] + lateral_length * np.sin(angle),
                                    number_of_elements_lateral)
    y_template_lateral = np.full(number_of_elements_lateral, y_laterals_inj[-1])

    # Add section upwards
    z_template_lateral = np.concatenate((z_template_lateral, [z_template_lateral[-1] + element_length, z_template_lateral[-1] + element_length * 2]))
    x_template_lateral = np.concatenate((x_template_lateral, [x_template_lateral[-1], x_template_lateral[-1]]))
    y_template_lateral = np.concatenate((y_template_lateral, [y_template_lateral[-1], y_template_lateral[-1]]))

    # Add loop back
    z_template_lateral = np.concatenate((z_template_lateral, np.flip(z_template_lateral[1:-3]) + element_length * 2))
    x_template_lateral = np.concatenate((x_template_lateral, np.flip(x_template_lateral[1:-3])))
    y_template_lateral = np.concatenate((y_template_lateral, np.flip(y_template_lateral[1:-3])))

    # Generate feedways
    xlat = np.zeros((3, number_of_laterals))
    ylat = np.zeros((3, number_of_laterals))
    zlat = np.zeros((3, number_of_laterals))

    for i in range(number_of_laterals):
        xlat[0:3, i] = np.linspace(xinj[-1], x_laterals_inj[i], 3)
        ylat[0:3, i] = np.linspace(yinj[-1], y_laterals_inj[i], 3)
        zlat[0:3, i] = np.linspace(zinj[-1], z_laterals_inj[i], 3)

    xlat = np.vstack((xlat, np.zeros((len(x_template_lateral) - 1, number_of_laterals))))
    ylat = np.vstack((ylat, np.zeros((len(x_template_lateral) - 1, number_of_laterals))))
    zlat = np.vstack((zlat, np.zeros((len(x_template_lateral) - 1, number_of_laterals))))

    # Add template
    for i in range(number_of_laterals):
        adjusted_template = np.vstack((x_template_lateral, y_template_lateral, z_template_lateral)).T + np.array(
            [x_laterals_inj[i], y_laterals_inj[i], z_laterals_inj[i]]) - np.array(
            [x_template_lateral[0], y_template_lateral[0], z_template_lateral[0]])
        xlat[3:, i] = adjusted_template[1:, 0]
        ylat[3:, i] = adjusted_template[1:, 1]
        zlat[3:, i] = adjusted_template[1:, 2]

    # Add sections back to production point
    xreturn = np.zeros((3, number_of_laterals))
    yreturn = np.zeros((3, number_of_laterals))
    zreturn = np.zeros((3, number_of_laterals))

    for i in range(number_of_laterals):
        xreturn[:, i] = np.linspace(xlat[-1, i], xprod[0], 3)
        yreturn[:, i] = np.linspace(ylat[-1, i], yprod[0], 3)
        zreturn[:, i] = np.linspace(zlat[-1, i], zprod[0], 3)

    xlat = np.vstack((xlat, xreturn[1:, :]))
    ylat = np.vstack((ylat, yreturn[1:, :]))
    zlat = np.vstack((zlat, zreturn[1:, :]))

    if generate_graphics:
        # Plot profile
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(xinj, yinj, zinj, 'b-o', linewidth=2)
        ax.plot(xprod, yprod, zprod, 'r-o', linewidth=2)

        for i in range(number_of_laterals):
            ax.plot(xlat[:, i], ylat[:, i], zlat[:, i], 'k-o', linewidth=2)

        ax.set_facecolor('white')
        ax.tick_params(axis='both', which='major', labelsize=22)
        ax.set_xlabel('x (m)', fontsize=22)
        ax.set_ylabel('y (m)', fontsize=22)
        ax.set_zlabel('Depth (m)', fontsize=22)
        # ax.legend(['Injection Well', 'Production Well', 'Lateral(s)'], fontsize=22)  # Uncomment to add legend

        az, el = 71.5676, 10.4739
        ax.view_init(az, el)
        plt_show(block=False)

    return xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat


def generate_wireframe_model_EAVOR_v2(lateral_endpoint_depth: float, number_of_laterals: int, lateral_spacing: float, element_length: float,
                                            junction_depth: float, vertical_section_depth: float, angle: float,
                                            vertical_well_spacing: float, generate_graphics: bool = False) -> tuple:
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)

    # 1. Wellbore profile - vertical + inclined sections
    # 1.1 Vertical section
    n_vertical = int(round(vertical_section_depth / element_length)) + 1
    z_vertical = np.linspace(0, -vertical_section_depth, n_vertical)

    # 1.2 Inclined section
    inclined_length = abs(junction_depth - vertical_section_depth) / cos_angle
    n_inclined = int(round(inclined_length / element_length)) + 1

    z_inclined = np.linspace(-vertical_section_depth, -junction_depth, n_inclined)
    x_inclined = np.linspace(0, inclined_length * sin_angle, n_inclined)

    # 1.3 Wellbore Profile - Injection
    zinj = np.concatenate((z_vertical, z_inclined[1:])) # Duplicate vertical depth
    xinj = np.concatenate((np.zeros(n_vertical), x_inclined[1:]))
    yinj = np.zeros(len(zinj))

    # Wellbore Profile - Production
    zprod = np.flip(zinj)
    xprod = np.flip(xinj)
    yprod = np.flip(yinj + vertical_well_spacing)

    # 2. Lateral Profile: Spread + Lateral + Intersection
    num_spread = 3
    num_intersection = 2

    # Lateral Offsets
    y_lateral_offset = lateral_spacing * (number_of_laterals - 1) / 2
    y_well_offset = (yprod[0] - yinj[-1]) / 2

    # 2.1 Spread section (n_spread x number_of_laterals)
    n_spread = num_spread + 1
    spread_fracs = np.linspace(0, 1, n_spread)

    # Spread Ends / Lateral Branch-off points
    spread_length = element_length * num_spread
    x_spread_ends_inj = np.full(number_of_laterals, xinj[-1] + spread_length * sin_angle)
    y_spread_ends_inj = yinj[-1] + (np.arange(number_of_laterals) * lateral_spacing - y_lateral_offset) + y_well_offset
    z_spread_ends_inj = np.full(number_of_laterals, zinj[-1] - spread_length * cos_angle)

    x_spread_inj = np.outer(spread_fracs, x_spread_ends_inj - xinj[-1]) + xinj[-1]
    y_spread_inj = np.outer(spread_fracs, y_spread_ends_inj - yinj[-1]) + yinj[-1]
    z_spread_inj = np.outer(spread_fracs, z_spread_ends_inj - zinj[-1]) + zinj[-1]

    # 2.2 Injection Well Lateral section (n_lateral x number_of_laterals)
    lateral_length = abs(-lateral_endpoint_depth - z_spread_ends_inj[0]) / cos_angle
    num_lateral = int(round(lateral_length / element_length))
    n_lateral = num_lateral + 1
    lateral_fracs = np.linspace(0, 1, n_lateral)

    # Lateral Ends
    x_lateral_ends_inj = x_spread_ends_inj + lateral_length * sin_angle
    y_lateral_ends_inj = y_spread_ends_inj
    z_lateral_ends_inj = np.full(number_of_laterals, -lateral_endpoint_depth)

    x_lateral_inj = np.outer(lateral_fracs, x_lateral_ends_inj - x_spread_ends_inj) + x_spread_ends_inj
    y_lateral_inj = np.outer(lateral_fracs, y_lateral_ends_inj - y_spread_ends_inj) + y_spread_ends_inj
    z_lateral_inj = np.outer(lateral_fracs, z_lateral_ends_inj - z_spread_ends_inj) + z_spread_ends_inj

    # 2.3 Intersection Section (n_intersection x number_of_laterals)
    n_intersection = num_intersection + 1
    intersection_length = num_intersection * element_length

    # Intersection endpoints
    x_intersection_ends = x_lateral_ends_inj
    y_intersection_ends = y_lateral_ends_inj
    z_intersection_ends = z_lateral_ends_inj + intersection_length

    intersection_fracs = np.linspace(0, 1, n_intersection)
    x_intersection_inj = np.outer(intersection_fracs, x_intersection_ends - x_lateral_ends_inj) + x_lateral_ends_inj
    y_intersection_inj = np.outer(intersection_fracs, y_intersection_ends - y_lateral_ends_inj) + y_lateral_ends_inj
    z_intersection_inj = np.outer(intersection_fracs, z_intersection_ends - z_lateral_ends_inj) + z_lateral_ends_inj

    # 2.4 Production Well Lateral Sections
    x_lateral_prod = np.flip(x_lateral_inj, axis=0)
    y_lateral_prod = np.flip(y_lateral_inj, axis=0)
    z_lateral_prod = np.flip(z_lateral_inj, axis=0) + intersection_length

    # 2.5 Spread Section (Production Well)
    x_spread_prod = np.outer(spread_fracs, xprod[0] - x_lateral_prod[-1, :]) + x_lateral_prod[-1, :]
    y_spread_prod = np.outer(spread_fracs, yprod[0] - y_lateral_prod[-1, :]) + y_lateral_prod[-1, :]
    z_spread_prod = np.outer(spread_fracs, zprod[0] - z_lateral_prod[-1, :]) + z_lateral_prod[-1, :]

    # 2.6 Complete Laterals
    # Flow: inj spread -> inj lateral -> intersection -> prod lateral -> prod spread
    xlat = np.vstack((
        x_spread_inj,
        x_lateral_inj[1:, :],
        x_intersection_inj[1:, :],
        x_lateral_prod[1:, :],
        x_spread_prod[1:, :]
    ))

    ylat = np.vstack((
        y_spread_inj,
        y_lateral_inj[1:, :],
        y_intersection_inj[1:, :],
        y_lateral_prod[1:, :],
        y_spread_prod[1:, :]
    ))

    zlat = np.vstack((
        z_spread_inj,
        z_lateral_inj[1:, :],
        z_intersection_inj[1:, :],
        z_lateral_prod[1:, :],
        z_spread_prod[1:, :]
    ))

    if generate_graphics:
        # Plot profile
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot(xinj, yinj, zinj, 'b-o', linewidth=2, label='Injection Well')
        ax.plot(xprod, yprod, zprod, 'r-o', linewidth=2, label='Production Well')

        for i in range(number_of_laterals):
            ax.plot(xlat[:, i], ylat[:, i], zlat[:, i], 'k-o', linewidth=2)

        ax.set_facecolor('white')
        ax.tick_params(axis='both', which='major', labelsize=22)
        ax.set_xlabel('x (m)', fontsize=22)
        ax.set_ylabel('y (m)', fontsize=22)
        ax.set_zlabel('Depth (m)', fontsize=22)
        # ax.legend(['Injection Well', 'Production Well', 'Lateral(s)'], fontsize=22)

        az, el = 71.5676, 10.4739
        ax.view_init(az, el)
        plt_show(block=False)

    return xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat


class SBTReservoir(CylindricalReservoir):
    """
     The following code calculates the temperature profile in a U-shaped geothermal well using the SBT algorithm.
    """

    def __init__(self, model: Model):
        """
        The __init__ function is called automatically when a class is instantiated.
        It initializes the attributes of an object, and sets default values for certain arguments that can be overridden by user input.
        The __init__ function is used to set up all the parameters in the Reservoir.
        :param model: The container class of the application, giving access to everything else, including the logger
        :type model: :class:`~geophires_x.Model.Model`
        :return: None
        """
        model.logger.info(f'Init {str(__class__)}: {sys._getframe().f_code.co_name}')
        super().__init__(model)

        # Set up all the Parameters that will be predefined by this class using the different types of parameter classes
        # Setting up includes giving it a name, a default value, The Unit Type (length, volume, temperature, etc) and
        # Unit Name of that value, sets it as required (or not), sets allowable range, the error message if that range
        # is exceeded, the ToolTip Text, and the name of the class that created it.
        # This includes setting up temporary variables that will be available to all the class but noy read in by user,
        # or used for Output
        # This also includes all Parameters that are calculated and then published using the Printouts function.
        # If you choose to subclass this master class, you can do so before or after you create your own parameters.
        # If you do, you can also choose to call this method from you class, which will effectively add and set all
        # these parameters to your class.

        # These dictionaries contain a list of all the parameters set in this object, stored as "Parameter" and
        # OutputParameter Objects.  This will allow us later to access them in a user interface and get that list,
        # along with unit type, preferred units, etc.

        self.flow_rate_model = self.ParameterDict[self.flow_rate_model.Name] = intParameter(
            "Flowrate Model",
            DefaultValue=FlowrateModel.USER_SUPPLIED.int_value,
            ValuesEnum=FlowrateModel,
            AllowableRange=[1, 2],
            UnitType=Units.NONE,
            ErrMessage="assume constant user-provided flowrate (1)",
            ToolTipText="1 uses the constant Production Flow Rate per Well. "
                        "2 reads the mass flow rate profile from the Excel workbook selected in Flowrate File.",
            UI={
                "tab": "WellBores",
                "group": "Multilateral wells",
                "order": 420,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]},
                                      {'parameter': 'Well Geometry Configuration', 'operator': 'in', 'values': [1, 5]}],
                    'reason': 'Used by implemented SBT U-loop and EavorLoop configurations.'},
            },
        )
        self.flow_rate_file = self.ParameterDict[self.flow_rate_file.Name] = SBTProfileParameter(
            "Flowrate File",
            DefaultValue="",
            UnitType=Units.NONE,
            ErrMessage="assume no flowrate file",
            ToolTipText="Excel file with a mass flow rate profile",
            UI={
                "tab": "Reservoir",
                "group": "SBT model",
                "order": 600,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]},
                                      {'parameter': 'Well Geometry Configuration', 'operator': 'in', 'values': [1, 5]},
                                      {'parameter': 'Flowrate Model', 'operator': 'in', 'values': [2]}],
                    'reason': 'Used only when U-loop or EavorLoop SBT flow rates are read from a file.'},
            },
        )
        self.injection_temperature_model = self.ParameterDict[self.injection_temperature_model.Name] = intParameter(
            "Injection Temperature Model",
            DefaultValue=InjectionTemperatureModel.USER_SUPPLIED,
            AllowableRange=[1, 2],
            UnitType=Units.NONE,
            ErrMessage="assume constant user-provided injection temperature (1)",
            ToolTipText="Must be 1 or 2. '1' means the user provides a constant injection temperature. "
                        "'2' means the user provides an Excel file with an injection temperature profile.",
            UI={
                "tab": "SurfacePlant",
                "group": "Injection conditions",
                "order": 10,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]},
                                      {'parameter': 'Well Geometry Configuration', 'operator': 'in', 'values': [1, 5]}],
                    'reason': 'Used by implemented SBT U-loop and EavorLoop configurations.'},
            },
        )
        self.injection_temperature_file = self.ParameterDict[self.injection_temperature_file.Name] = SBTProfileParameter(
            "Injection Temperature File",
            DefaultValue="",
            UnitType=Units.NONE,
            ErrMessage="assume no injection temperature file",
            ToolTipText="Excel file with an injection temperature profile",
            UI={
                "tab": "Reservoir",
                "group": "SBT model",
                "order": 610,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]},
                                      {'parameter': 'Well Geometry Configuration', 'operator': 'in', 'values': [1, 5]},
                                      {   'parameter': 'Injection Temperature Model',
                                          'operator': 'in',
                                          'values': [2]}],
                    'reason': 'Used only when U-loop or EavorLoop SBT injection temperatures are read from a file.'},
            },
        )
        self.SBTAccuracyDesired = self.ParameterDict[self.SBTAccuracyDesired.Name] = intParameter(
            "SBT Accuracy Desired",
            DefaultValue=1,
            AllowableRange=[1, 2, 3, 4, 5],
            UnitType=Units.NONE,
            ErrMessage="assume default SBT accuracy desired (1)",
            ToolTipText="Must be 1, 2, 3, 4 or 5 with 1 lowest accuracy and 5 highest accuracy. "
                        "Lowest accuracy runs fastest. Accuracy level impacts number of discretizations for "
                        "numerical integration and decision tree thresholds in SBT algorithm.",
            UI={
                "tab": "Reservoir",
                "group": "SBT model",
                "order": 620,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]},
                                      {'parameter': 'Well Geometry Configuration', 'operator': 'in', 'values': [1, 2, 5]}],
                    'reason': 'Used by implemented SBT U-loop, coaxial, and EavorLoop configurations.'},
            },
        )
        self.pipe_subdivisions = self.ParameterDict[self.pipe_subdivisions.Name] = intParameter(
            "SBT Pipe Segment Subdivisions",
            DefaultValue=1,
            AllowableRange=list(range(1, 101)),
            UnitType=Units.NONE,
            ToolTipText="Number of thermal and hydraulic cells per straight segment of the drilled route. "
                        "Increasing this setting refines the numerical solution while preserving all well coordinates.",
            UI={
                "tab": "Reservoir", "group": "SBT model", "order": 625,
                "dependency": {
                    "effect": "enable", "match": "all",
                    "conditions": [
                        {"parameter": "Reservoir Model", "operator": "in", "values": [8]},
                        {"parameter": "Well Geometry Configuration", "operator": "in", "values": [1, 5]}],
                    "reason": "Controls the computational mesh for SBT U-loop and EavorLoop wells.",
                },
            },
        )
        self.percent_implicit = self.ParameterDict[self.percent_implicit.Name] = floatParameter(
            "SBT Percent Implicit Euler Scheme",
            DefaultValue=1.0,
            Min=0.0,
            Max=1.0,
            UnitType=Units.PERCENT,
            PreferredUnits=PercentUnit.TENTH,
            CurrentUnits=PercentUnit.TENTH,
            ErrMessage="assume default percent implicit (1.0)",
            ToolTipText="Should be between 0 and 1. Most stable is setting it to 1 which results in "
                        "a fully implicit Euler scheme when calculating the fluid temperature at each time step. "
                        "With a value of 0, the convective term is modelled using explicit Euler. "
                        "A value of 0.5 would model the convective term 50% explicit and 50% implicit, "
                        "which may be slightly more accurate than fully implicit.",
            UI={
                "tab": "Reservoir",
                "group": "SBT model",
                "order": 630,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]},
                                      {'parameter': 'Well Geometry Configuration', 'operator': 'in', 'values': [1, 5]}],
                    'reason': 'Used by implemented SBT U-loop and EavorLoop configurations.'},
            },
        )
        self.initial_timestep_count = self.ParameterDict[self.initial_timestep_count.Name] = intParameter(
            'SBT Initial Timestep Count',
            DefaultValue=5,
            AllowableRange = [1,150],
            UnitType=Units.NONE,
            ErrMessage='deprecated parameter is ignored',
            ToolTipText='Deprecated compatibility input; ignored because the SBT solver uses an internal time grid.',
            IncludeInGeneratedSchema=False,
        )
        self.final_timestep_count = self.ParameterDict[self.final_timestep_count.Name] = floatParameter(
            'SBT Final Timestep Count',
            DefaultValue=70,
            Min=5,
            Max=1000,
            UnitType=Units.NONE,
            ErrMessage='deprecated parameter is ignored',
            ToolTipText='Deprecated compatibility input; ignored because the SBT solver uses an internal time grid.',
            IncludeInGeneratedSchema=False,
        )
        self.initial_final_timestep_transition = self.ParameterDict[
            self.initial_final_timestep_transition.Name
        ] = floatParameter(
            'SBT Initial to Final Timestep Transition',
            DefaultValue=9900,
            Min=1,
            Max=40_000_000,
            UnitType=Units.TIME,
            PreferredUnits=TimeUnit.SECOND,
            CurrentUnits=TimeUnit.SECOND,
            ErrMessage='deprecated parameter is ignored',
            ToolTipText='Deprecated compatibility input; ignored because the SBT solver uses an internal time grid.',
            IncludeInGeneratedSchema=False,
        )
        self.generate_wireframe_graphics = self.ParameterDict[self.generate_wireframe_graphics.Name] = boolParameter(
            'SBT Generate Wireframe Graphics',
            DefaultValue=False,
            UnitType=Units.NONE,
            ErrMessage='assume default for SBT Generate Wireframe Graphics (False)',
            ToolTipText='Switch to control the generation of a wireframe drawing of a SBT wells configuration',
            UI={
                "tab": "Reservoir",
                "group": "SBT model",
                "order": 640,
                "dependency": {   'effect': 'enable',
                    'match': 'all',
                    'conditions': [   {'parameter': 'Reservoir Model', 'operator': 'in', 'values': [8]},
                                      {'parameter': 'Well Geometry Configuration', 'operator': 'in', 'values': [1, 5]}],
                    'reason': 'Used by implemented SBT U-loop and EavorLoop configurations.'},
            },
        )

        sclass = str(__class__).replace("<class \'", "")
        self.MyClass = sclass.replace("\'>", "")
        self.MyPath = os.path.abspath(__file__)

        # Saved Outputs

        self.NonLinearTime_temperature = self.OutputParameterDict[self.NonLinearTime_temperature.Name] = OutputParameter(
            "NonLinear Time vs Temperature",
            UnitType=Units.NONE
        )

        model.logger.info(f'Complete {str(__class__)}: {sys._getframe().f_code.co_name}')

    @property
    def uses_injection_temperature_profile(self) -> bool:
        """Return whether injection temperature is supplied as a time-series file."""
        value = self.injection_temperature_model.value
        return getattr(value, "int_value", value) == InjectionTemperatureModel.FILE_SUPPLIED.int_value

    def __str__(self):
        return "SBTReservoir"

    def read_parameters(self, model: Model) -> None:
        """
        The read_parameters function reads in the parameters from a dictionary created by reading the user-provided file
        and updates the parameter values for this object.
        The function reads in all the parameters that relate to this object, including those that are inherited from
        other objects. It then updates any of these parameter values that have been changed by the user.
        It also handles any special cases.
        :param model: The container class of the application, giving access to everything else, including the logger
        :type model: :class:`~geophires_x.Model.Model`
        :return: None
        """
        model.logger.info(f'Init {str(__class__)}: {sys._getframe().f_code.co_name}')

        deprecated_timestep_parameter_names = (
            self.initial_timestep_count.Name,
            self.final_timestep_count.Name,
            self.initial_final_timestep_transition.Name,
        )
        deprecated_inputs = {
            name: model.InputParameters.pop(name)
            for name in deprecated_timestep_parameter_names
            if name in model.InputParameters
        }
        try:
            # Reservoir.read_parameters iterates over the subclass's complete ParameterDict, so temporarily remove
            # deprecated inputs to prevent the inherited reader from applying values that the solver never uses.
            super().read_parameters(model)
        finally:
            model.InputParameters.update(deprecated_inputs)

        for parameter_name in deprecated_inputs:
            model.logger.warning(
                f'"{parameter_name}" is deprecated and ignored because the SBT solver uses an internal time grid.'
            )

        # The base reader has already applied legacy aliases and converted gradients
        # and layer thicknesses to SI. Re-reading raw inputs here undoes those conversions.
        for parameter, enum in ((self.flow_rate_model, FlowrateModel),
                                (self.injection_temperature_model, InjectionTemperatureModel)):
            if not isinstance(parameter.value, enum):
                parameter.value = enum.from_input_string(str(parameter.value))

        model.logger.info(f'complete {str(__class__)}: {sys._getframe().f_code.co_name}')

    def Calculate(self, model):
        """
        The Calculate function is the main function that is called to run the calculations for this object.
        In this case, it just calls the appropriate function based on the configuration of the wellbores.
        """
        model.logger.info(f'Init {str(__class__)}: {sys._getframe().f_code.co_name}')

        wells = model.wellbores
        if wells.Configuration.value == Configuration.ULOOP:
            # The U-loop laterals are horizontal at the foot of the two vertical wells.
            self.depth.value = wells.vertical_section_length.quantity().to(self.depth.CurrentUnits.value).magnitude
        else:
            depth = (wells.junction_depth.quantity() + wells.lateral_endpoint_depth.quantity()) / 2
            self.depth.value = depth.to(self.depth.CurrentUnits.value).magnitude

        if model.wellbores.Configuration.value in [Configuration.ULOOP, Configuration.EAVORLOOP]:
            self.Calculate_Uloop(model)
        elif model.wellbores.Configuration.value == Configuration.COAXIAL:
            self.Calculate_Coaxial(model)
        else:
            raise ValueError(f'Unsupported SBT well geometry: {model.wellbores.Configuration.value}')
        model.logger.info(f'complete {str(__class__)}: {sys._getframe().f_code.co_name}')


    @lru_cache(maxsize=256)
    #@profile
    def Calculate_Coaxial(self, model):
        """
        Calculate the coaxial version of the SBT model
        """
        model.logger.info(f'Init {str(__class__)}: {sys._getframe().f_code.co_name}')

        raise NotImplementedError('SBT with coaxial configuration is not implemented at this time.')

        # Clear all equivalent: Initialize variables and import necessary libraries

        # SBT v2 for co-axial heat exchanger with high-temperature capability
        # last update: January 14th, 2024

        # 1. Input
        # Generally, the user should only make changes to this section

        fluid = 1  # Heat transfer fluid selection: 1 = H2O; 2 = CO2
        m = 20  # Total fluid mass flow rate [kg/s]
        Tin = 50  # Fluid input temperature [°C]
        Pin = 100  # Fluid input pressure [bar]
        Tsurf = 20  # Surface temperature [°C]
        GeoGradient = 100 / 1000  # Geothermal gradient [°C/m]
        self.krock.value = 2.83  # Rock thermal conductivity [W/m·K]
        k_m_boiler = self.krock.value * 6  # Thermal conductivity in boiler [W/m·K]
        self.cprock.value = 825  # Rock specific heat capacity [J/kg·K]
        self.rhorock.value = 2875  # Rock density [kg/m³]
        radius = 0.2286 / 2  # Wellbore radius [m]
        radiuscenterpipe = 0.127 / 2  # Inner radius of inner pipe [m]
        thicknesscenterpipe = 0.0127  # Thickness of inner pipe [m]
        k_center_pipe = 0.01  # Thermal conductivity of insulation of center pipe wall [W/m·K]
        perform_interpipe_heat_exchange_iteration = 0  # Perform additional iteration loop if problem with converging heat exchange
        coaxialflowtype = 1  # 1 = CXA (fluid injection in annulus); 2 = CXC (fluid injection in center pipe)
        piperoughness = 10 ** -6  # Pipe roughness to calculate friction pressure drop [m]
        times = np.concatenate(
            (np.arange(0, 1000, 100), np.logspace(np.log10(100 * 100), np.log10(20 * 365 * 24 * 3600), 75)))
        reltolerance = 1e-5  # Target maximum acceptable relative tolerance each time step
        maxnumberofiterations = 25  # Maximum number of iterations each time step
        variablefluidproperties = 1  # 0 means constant fluid properties, 1 means properties vary with temperature and pressure

        # Constant fluid properties if variablefluidproperties is 0
        if variablefluidproperties == 0:
            rho_f = 996  # Density of the fluid [kg/m³]
            cp_f = 4177  # Specific heat capacity of the fluid [J/kg·K]
            k_f = 0.615  # Thermal conductivity of the fluid [W/m·K]
            mu_f = 7.97 * 10 ** -4  # Dynamic viscosity of the fluid [Pa·s]

        initialtemperatureprofile = 1  # 0 to calculate initial temperature using Tsurf and GeoGradient, 1 to provide array initialtemperaturedata
        initialtemperaturedata = np.array([
            [0, 20],
            [-1499.9, 600],
            [-1500, 1000],
            [-2000, 1000]
        ])

        # Coordinates of the centerline of the co-axial heat exchanger
        # MIR z = np.arange(0, -2050, -50)
        z = np.arange(0, -2050, -50)
        x = np.zeros(len(z))
        y = np.zeros(len(z))

        # Specify boiler elements
        boilerelements = np.arange(31, 41)

        # Make 3D figure of borehole geometry to make sure it looks correct
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot3D(x, y, z, 'k-o', linewidth=2)
        ax.set_xlabel('x (m)')
        ax.set_ylabel('y (m)')
        plt.grid()
        plt_show(block=False)

        # 2. Pre-Processing
        print('Start pre-processing ...')
        g = 9.81  # Gravitational acceleration [m/s²]
        gamma = 0.577215665  # Euler's constant
        alpha_m = self.krock.value / (self.rhorock.value * self.cprock.value)  # Rock thermal diffusivity [m²/s]
        alpha_m_boiler = self.krock.value / (self.rhorock.value * self.cprock.value)  # Boiler rock thermal diffusivity [m²/s]

        outerradiuscenterpipe = radiuscenterpipe + thicknesscenterpipe  # Outer radius of inner pipe [m]
        A_flow_annulus = np.pi * (radius ** 2 - outerradiuscenterpipe ** 2)  # Flow area of annulus pipe [m²]
        A_flow_centerpipe = np.pi * radiuscenterpipe ** 2  # Flow area of center pipe [m²]
        Dh_annulus = 2 * (radius - outerradiuscenterpipe)  # Hydraulic diameter of annulus [m]
        eps_annulus = Dh_annulus * piperoughness  # Relative roughness annulus [-]
        eps_centerpipe = 2 * radiuscenterpipe * piperoughness  # Relative roughness inner pipe [-]

        # These variables are set but never used, and sio.loadmat is causing a "No such file" error.
        # (see https://github.com/NREL/GEOPHIRES-X/issues/373)
        # Variable fluid properties logic
        #if variablefluidproperties == 0:
        #    Pvector = [1, 1e9]
        #    Tvector = [1, 1e4]
        #    density = np.full((2, 2), rho_f)
        #    heatcapacity = np.full((2, 2), cp_f)
        #    thermalconductivity = np.full((2, 2), k_f)
        #    viscosity = np.full((2, 2), mu_f)
        #    thermalexpansion = np.zeros((2, 2))
        #else:
        #    print('Loading fluid properties ...')
        #    if fluid == 1:
        #        # Load properties for water from pre-generated CoolProp data
        #        properties = sio.loadmat('properties_H2O_HT_v3.mat')
        #        print('Fluid properties for water loaded successfully')
        #    elif fluid == 2:
        #        # Load properties for CO2 from pre-generated CoolProp data
        #        properties = sio.loadmat('properties_CO2.mat')
        #        print('Fluid properties for CO2 loaded successfully')
        #    else:
        #        print('No valid fluid selected')
        #        exit()

        # Length of each segment [m]
        Deltaz = np.sqrt(np.diff(x) ** 2 + np.diff(y) ** 2 + np.diff(z) ** 2)
        TotalLength = np.sum(Deltaz)  # Total length of co-axial heat exchanger [m]

        # Geometry Quality Control
        LoverR = Deltaz / radius
        smallestLoverR = np.min(LoverR)
        if smallestLoverR < 10:
            print(
                'Warning: smallest ratio of segment length over radius is less than 10. Good practice is to keep this ratio larger than 10.')

        RelativeLengthChanges = np.diff(Deltaz) / Deltaz[:-1]
        if np.max(np.abs(RelativeLengthChanges)) > 0.5:
            print(
                'Warning: abrupt change(s) in segment length detected, which may cause numerical instabilities. Good practice is to avoid abrupt length changes to obtain smooth results.')

        if self.SBTAccuracyDesired.value == 1:
            NoArgumentsFinitePipeCorrection = 25
            NoDiscrFinitePipeCorrection = 200
            NoArgumentsInfCylIntegration = 25
            NoDiscrInfCylIntegration = 200
            LimitPointSourceModel = 1.5
            LimitCylinderModelRequired = 25
            LimitInfiniteModel = 0.05
            LimitNPSpacingTime = 0.1
            LimitSoverL = 1.5
            M = 3
        elif self.SBTAccuracyDesired.value == 2:
            NoArgumentsFinitePipeCorrection = 50
            NoDiscrFinitePipeCorrection = 400
            NoArgumentsInfCylIntegration = 50
            NoDiscrInfCylIntegration = 400
            LimitPointSourceModel = 2.5
            LimitCylinderModelRequired = 50
            LimitInfiniteModel = 0.01
            LimitNPSpacingTime = 0.04
            LimitSoverL = 2
            M = 4
        elif self.SBTAccuracyDesired.value == 3:
            NoArgumentsFinitePipeCorrection = 100
            NoDiscrFinitePipeCorrection = 500
            NoArgumentsInfCylIntegration = 100
            NoDiscrInfCylIntegration = 500
            LimitPointSourceModel = 5
            LimitCylinderModelRequired = 100
            LimitInfiniteModel = 0.004
            LimitNPSpacingTime = 0.02
            LimitSoverL = 3
            M = 5
        elif self.SBTAccuracyDesired.value == 4:
            NoArgumentsFinitePipeCorrection = 200
            NoDiscrFinitePipeCorrection = 1000
            NoArgumentsInfCylIntegration = 200
            NoDiscrInfCylIntegration = 1000
            LimitPointSourceModel = 10
            LimitCylinderModelRequired = 200
            LimitInfiniteModel = 0.002
            LimitNPSpacingTime = 0.01
            LimitSoverL = 5
            M = 10
        elif self.SBTAccuracyDesired.value == 5:
            NoArgumentsFinitePipeCorrection = 400
            NoDiscrFinitePipeCorrection = 2000
            NoArgumentsInfCylIntegration = 400
            NoDiscrInfCylIntegration = 2000
            LimitPointSourceModel = 20
            LimitCylinderModelRequired = 400
            LimitInfiniteModel = 0.001
            LimitNPSpacingTime = 0.005
            LimitSoverL = 9
            M = 20

        # Use alpha_m instead of alpha_m_boiler for more conservative estimates
        timeforpointssource = np.max(
            Deltaz) ** 2 / alpha_m * LimitPointSourceModel  # Minimum time step size when point source model becomes applicable [s]
        timeforlinesource = radius ** 2 / alpha_m * LimitCylinderModelRequired  # Minimum time step size when line source model becomes applicable [s]
        timeforfinitelinesource = np.max(
            Deltaz) ** 2 / alpha_m * LimitInfiniteModel  # Minimum time step size when finite line source model should be considered [s]

        print('Precalculate SBT distributions ...')
        # Precalculate the thermal response with a line and cylindrical heat source
        # Precalculate finite pipe correction
        fpcminarg = min(Deltaz) ** 2 / (4 * alpha_m * times[-1])
        fpcmaxarg = max(Deltaz) ** 2 / (4 * alpha_m * min(np.diff(times)))
        Amin1vector = np.logspace(np.log10(fpcminarg) - 0.1, np.log10(fpcmaxarg) + 0.1, NoArgumentsFinitePipeCorrection)
        finitecorrectiony = np.zeros(NoArgumentsFinitePipeCorrection)

        for i in range(len(Amin1vector)):
            Amin1 = Amin1vector[i]
            Amax1 = 16 ** 2
            if Amin1 > Amax1:
                Amax1 = 10 * Amin1
            Adomain1 = np.logspace(np.log10(Amin1), np.log10(Amax1), NoDiscrFinitePipeCorrection)
            finitecorrectiony[i] = trapezoid(-1. / (Adomain1 * 4 * np.pi * self.krock.value) * (erfc(0.5 * Adomain1 ** 0.5)),
                                             Adomain1)

        # Precalculate Bessel integration for infinite cylinder
        # MIR besselminarg = alpha_m * min(np.diff(times)) / max(radius)**2
        # MIR besselmaxarg = alpha_m * timeforlinesource / min(radius)**2
        besselminarg = alpha_m * min(np.diff(times)) / radius ** 2
        besselmaxarg = alpha_m * timeforlinesource / radius ** 2
        deltazbessel = np.logspace(-10, 8, NoDiscrInfCylIntegration)
        argumentbesselvec = np.logspace(np.log10(besselminarg) - 0.5, np.log10(besselmaxarg) + 0.5,
                                        NoArgumentsInfCylIntegration)
        besselcylinderresult = np.zeros(NoArgumentsInfCylIntegration)

        denominator = bessel_denominator(deltazbessel)
        for i in range(len(argumentbesselvec)):
            argumentbessel = argumentbesselvec[i]
            besselcylinderresult[i] = (2 / self.krock.value / np.pi ** 3 *
                                       trapezoid((1 - np.exp(-deltazbessel ** 2 * argumentbessel)) /
                                                 denominator,
                                                 deltazbessel))

        # Optional: Uncomment the lines below to plot the results
        # import matplotlib.pyplot as plt
        # plt.loglog(Amin1vector, finitecorrectiony, 'k-')
        # plt.loglog(argumentbesselvec, besselcylinderresult, 'r-')
        # plt_show(block=False)

        # Precalculate finite pipe correction for boiler
        fpcminarg = min(Deltaz) ** 2 / (4 * alpha_m_boiler * times[-1])
        fpcmaxarg = max(Deltaz) ** 2 / (4 * alpha_m_boiler * min(np.diff(times)))
        Amin1vector_boiler = np.logspace(np.log10(fpcminarg) - 0.1, np.log10(fpcmaxarg) + 0.1,
                                         NoArgumentsFinitePipeCorrection)
        finitecorrectiony_boiler = np.zeros(NoArgumentsFinitePipeCorrection)

        for i in range(len(Amin1vector_boiler)):
            Amin1 = Amin1vector_boiler[i]
            Amax1 = 16 ** 2
            if Amin1 > Amax1:
                Amax1 = 10 * Amin1
            Adomain1 = np.logspace(np.log10(Amin1), np.log10(Amax1), NoDiscrFinitePipeCorrection)
            finitecorrectiony_boiler[i] = trapezoid(
                -1. / (Adomain1 * 4 * np.pi * k_m_boiler) * (erfc(0.5 * Adomain1 ** 0.5)), Adomain1)

        # Precalculate Bessel integration for infinite cylinder for boiler
        # MIR besselminarg = alpha_m_boiler * min(np.diff(times)) / max(radius)**2
        # MIR besselmaxarg = alpha_m_boiler * timeforlinesource / min(radius)**2
        besselminarg = alpha_m_boiler * min(np.diff(times)) / radius ** 2
        besselmaxarg = alpha_m_boiler * timeforlinesource / radius ** 2
        deltazbessel = np.logspace(-10, 8, NoDiscrInfCylIntegration)
        argumentbesselvec_boiler = np.logspace(np.log10(besselminarg) - 0.5, np.log10(besselmaxarg) + 0.5,
                                               NoArgumentsInfCylIntegration)
        besselcylinderresult_boiler = np.zeros(NoArgumentsInfCylIntegration)

        denominator = bessel_denominator(deltazbessel)
        for i in range(len(argumentbesselvec_boiler)):
            argumentbessel = argumentbesselvec_boiler[i]
            besselcylinderresult_boiler[i] = (2 / k_m_boiler / np.pi ** 3 *
                                              trapezoid((1 - np.exp(-deltazbessel ** 2 * argumentbessel)) /
                                                        denominator,
                                                        deltazbessel))

        # Optional: Uncomment the lines below to plot the results
        # import matplotlib.pyplot as plt
        # plt.loglog(Amin1vector_boiler, finitecorrectiony_boiler, 'k-')
        # plt.loglog(argumentbesselvec_boiler, besselcylinderresult_boiler, 'r-')
        # plt_show(block=False)
        print('SBT distributions calculated successfully')

        # MIR N = len(x) - 1
        N = len(x) - 1
        Nboiler = len(boilerelements)
        Nreg = N - Nboiler
        #Nreg = 1 + N - Nboiler
        self.krock.value_vector = np.full(N, self.krock.value)
        k_m_vector = np.zeros(N)
        k_m_vector[Nreg:] = k_m_boiler
        alpha_m_vector = k_m_vector / self.rhorock.value / self.cprock.value

        SMatrix = np.zeros((N, N))
        for i in range(N):
            SMatrix[i, :] = np.sqrt((0.5 * x[i] + 0.5 * x[i + 1] - 0.5 * x[:-1] - 0.5 * x[1:]) ** 2 +
                                    (0.5 * y[i] + 0.5 * y[i + 1] - 0.5 * y[:-1] - 0.5 * y[1:]) ** 2 +
                                    (0.5 * z[i] + 0.5 * z[i + 1] - 0.5 * z[:-1] - 0.5 * z[1:]) ** 2)
        SoverL = SMatrix / (np.ones((N, 1)) * Deltaz)
        SMatrixSorted = np.sort(SMatrix, axis=1)
        SortedIndices = np.argsort(SMatrix, axis=1)
        SoverLSorted = SMatrixSorted / (np.ones((N, 1)) * Deltaz)
        mindexNPCP = np.argmax(np.min(SoverLSorted, axis=1) < LimitSoverL)

        midpointsx = 0.5 * x[1:] + 0.5 * x[:-1]
        midpointsy = 0.5 * y[1:] + 0.5 * y[:-1]
        midpointsz = 0.5 * z[1:] + 0.5 * z[:-1]
        #midpointsx = 0.5 * x + 0.5 * x
        #midpointsy = 0.5 * y + 0.5 * y
        #midpointsz = 0.5 * z + 0.5 * z
        verticalchange = np.diff(z)
        # MIR
        #verticalchange = np.append(verticalchange, verticalchange[-1])

        if initialtemperatureprofile == 0:
            BBinitial = Tsurf - GeoGradient * midpointsz
            Tfluidupnodes = Tsurf - GeoGradient * z
            Tfluiddownnodes = Tsurf - GeoGradient * z
        elif initialtemperatureprofile == 1:
            BBinitial = np.interp(midpointsz, initialtemperaturedata[:, 0], initialtemperaturedata[:, 1])
            #Tfluidupnodes = np.interp(z, initialtemperaturedata[:, 0], initialtemperaturedata[:, 1])
            #Tfluiddownnodes = np.interp(z, initialtemperaturedata[:, 0], initialtemperaturedata[:, 1])
            Tfluidupnodes = np.interp(z[:-1], initialtemperaturedata[:, 0], initialtemperaturedata[:, 1])
            Tfluiddownnodes = np.interp(z[:-1], initialtemperaturedata[:, 0], initialtemperaturedata[:, 1])

        # MIR Tfluiddownmidpoints = 0.5 * Tfluiddownnodes[1:] + 0.5 * Tfluiddownnodes[:-1]
        # MIR Tfluidupmidpoints = 0.5 * Tfluidupnodes[1:] + 0.5 * Tfluidupnodes[:-1]
        Tfluiddownmidpoints = 0.5 * Tfluiddownnodes + 0.5 * Tfluiddownnodes
        Tfluidupmidpoints = 0.5 * Tfluidupnodes + 0.5 * Tfluidupnodes

        MaxSMatrixSorted = np.max(SMatrixSorted, axis=1)
        indicesyoucanneglectupfront = alpha_m * np.outer(np.ones(N - 1), times) / (
                MaxSMatrixSorted[1:, np.newaxis] * np.ones((1, len(times)))) ** 2 / LimitNPSpacingTime
        indicesyoucanneglectupfront[indicesyoucanneglectupfront > 1] = 1

        lastneighbourtoconsider = np.zeros(len(times), dtype=int)
        for i in range(len(times)):
            lntc = np.where(indicesyoucanneglectupfront[:, i] == 1)[0]
            if len(lntc) == 0:
                lastneighbourtoconsider[i] = 1
            else:
                lastneighbourtoconsider[i] = max(2, lntc[-1])

        distributionx = np.array([np.linspace(x[i], x[i + 1], M + 1) for i in range(N)])
        distributiony = np.array([np.linspace(y[i], y[i + 1], M + 1) for i in range(N)])
        distributionz = np.array([np.linspace(z[i], z[i + 1], M + 1) for i in range(N)])

        # Calculate initial pressure distribution
        if fluid == 1:  # H2O
            Pfluidupnodes = Pin * 1e5 - 1000 * g * z
            Pfluiddownnodes = Pfluidupnodes
            Pfluidupmidpoints = Pin * 1e5 - 1000 * g * midpointsz
            Pfluiddownmidpoints = Pfluidupmidpoints
        elif fluid == 2:  # CO2
            Pfluidupnodes = Pin * 1e5 - 500 * g * z
            Pfluiddownnodes = Pfluidupnodes
            Pfluidupmidpoints = Pin * 1e5 - 500 * g * midpointsz
            Pfluiddownmidpoints = Pfluidupmidpoints

        kk = 1
        maxrelativechange = 1
        print(f'Calculating initial pressure field ... | Iteration = 1')
        while kk < maxnumberofiterations and maxrelativechange > reltolerance:
            Pfluidupmidpointsold = Pfluidupmidpoints.copy()
            Pfluiddownmidpointsold = Pfluiddownmidpoints.copy()
            densityfluidupmidpoints = CP.PropsSI('D', 'P', Pfluidupmidpoints, 'T', Tin + 273.15, 'Water')
            densityfluiddownmidpoints = densityfluidupmidpoints
            Pfluiddownnodes = Pin * 1e5 - np.cumsum([0] + g * verticalchange * densityfluiddownmidpoints)
            Pfluidupnodes = Pfluiddownnodes
            # MIR    Pfluiddownmidpoints = 0.5 * Pfluiddownnodes[1:] + 0.5 * Pfluiddownnodes[:-1]
            Pfluiddownmidpoints = 0.5 * Pfluiddownnodes + 0.5 * Pfluiddownnodes
            Pfluidupmidpoints = Pfluiddownmidpoints
            maxrelativechange = np.max(np.abs((Pfluiddownmidpointsold - Pfluiddownmidpoints) / Pfluiddownmidpointsold))
            kk += 1
            print(
                f'Calculating initial pressure field ... | Iteration = {kk} | Max. Rel. change = {maxrelativechange:.5f}')

        densityfluiddownnodes = CP.PropsSI('D', 'P', Pfluiddownnodes, 'T', Tfluiddownnodes + 273.15, 'Water')
        densityfluidupnodes = densityfluiddownnodes

        # HT Contribution
        Phasefluiddownnodes = CP.PropsSI('Phase', 'P', Pfluiddownnodes, 'T', Tfluiddownnodes + 273.15, 'Water')
        Phasefluidupnodes = CP.PropsSI('Phase', 'P', Pfluidupnodes, 'T', Tfluidupnodes + 273.15, 'Water')
        Qfluiddownnodes = np.where(Phasefluiddownnodes == 0, 0, 1)
        Qfluidupnodes = np.where(Phasefluidupnodes == 0, 0, 1)

        if maxrelativechange < reltolerance:
            print('Initial pressure field calculated successfully')
        else:
            print('Initial pressure field calculated but maximum relative tolerance not met')

        # Calculate velocity field right at start-up using initial density distribution
        if coaxialflowtype == 1:  # CXA
            velocityfluiddownmidpoints = m / A_flow_annulus / densityfluiddownmidpoints
            velocityfluidupmidpoints = m / A_flow_centerpipe / densityfluidupmidpoints
            velocityfluiddownnodes = m / A_flow_annulus / densityfluiddownnodes
            velocityfluidupnodes = m / A_flow_centerpipe / densityfluidupnodes
        elif coaxialflowtype == 2:  # CXC
            velocityfluiddownmidpoints = m / A_flow_centerpipe / densityfluiddownmidpoints
            velocityfluidupmidpoints = m / A_flow_annulus / densityfluidupmidpoints
            velocityfluiddownnodes = m / A_flow_centerpipe / densityfluiddownnodes
            velocityfluidupnodes = m / A_flow_annulus / densityfluidupnodes

        # Obtain initial viscosity distribution of fluid [Pa·s]
        viscosityfluiddownmidpoints = CP.PropsSI('V', 'P', Pfluiddownmidpoints, 'T', Tfluiddownmidpoints + 273.15,
                                                 'Water')
        viscosityfluidupmidpoints = CP.PropsSI('V', 'P', Pfluidupmidpoints, 'T', Tfluidupmidpoints + 273.15, 'Water')

        # Obtain initial specific heat capacity distribution of fluid [J/kg·K]
        heatcapacityfluiddownmidpoints = CP.PropsSI('C', 'P', Pfluiddownmidpoints, 'T', Tfluiddownmidpoints + 273.15,
                                                    'Water')
        heatcapacityfluidupmidpoints = CP.PropsSI('C', 'P', Pfluidupmidpoints, 'T', Tfluidupmidpoints + 273.15, 'Water')

        # Obtain initial thermal conductivity distribution of fluid [W/m·K]
        thermalconductivityfluiddownmidpoints = CP.PropsSI('L', 'P', Pfluiddownmidpoints, 'T',
                                                           Tfluiddownmidpoints + 273.15, 'Water')
        thermalconductivityfluidupmidpoints = CP.PropsSI('L', 'P', Pfluidupmidpoints, 'T', Tfluidupmidpoints + 273.15,
                                                         'Water')

        # Obtain initial thermal diffusivity distribution of fluid [m²/s]
        alphafluiddownmidpoints = thermalconductivityfluiddownmidpoints / densityfluiddownmidpoints / heatcapacityfluiddownmidpoints
        alphafluidupmidpoints = thermalconductivityfluidupmidpoints / densityfluidupmidpoints / heatcapacityfluidupmidpoints

        # Obtain initial thermal expansion coefficient distribution of fluid [1/K]
        thermalexpansionfluiddownmidpoints = CP.PropsSI('ISOBARIC_EXPANSION_COEFFICIENT', 'P', Pfluiddownmidpoints, 'T',
                                                        Tfluiddownmidpoints + 273.15, 'Water')
        thermalexpansionfluidupmidpoints = CP.PropsSI('ISOBARIC_EXPANSION_COEFFICIENT', 'P', Pfluidupmidpoints, 'T',
                                                      Tfluidupmidpoints + 273.15, 'Water')

        # Obtain initial Prandtl number distribution of fluid [-]
        Prandtlfluiddownmidpoints = viscosityfluiddownmidpoints / densityfluiddownmidpoints / alphafluiddownmidpoints
        Prandtlfluidupmidpoints = viscosityfluidupmidpoints / densityfluidupmidpoints / alphafluidupmidpoints

        # Obtain initial Reynolds number distribution of fluid [-]
        if coaxialflowtype == 1:  # CXA (injection in annulus)
            Refluiddownmidpoints = densityfluiddownmidpoints * velocityfluiddownmidpoints * Dh_annulus / viscosityfluiddownmidpoints
            Refluidupmidpoints = densityfluidupmidpoints * velocityfluidupmidpoints * 2 * radiuscenterpipe / viscosityfluidupmidpoints
        elif coaxialflowtype == 2:  # CXC (injection in center pipe)
            Refluiddownmidpoints = densityfluiddownmidpoints * velocityfluiddownmidpoints * 2 * radiuscenterpipe / viscosityfluiddownmidpoints
            Refluidupmidpoints = densityfluidupmidpoints * velocityfluidupmidpoints * Dh_annulus / viscosityfluidupmidpoints

        # Initialize SBT algorithm linear system of equation matrices
        L = np.zeros((4 * N, 4 * N))
        R = np.zeros((4 * N, 1))
        Q = np.zeros((N, len(times)))
        self.Tresoutput.value = np.zeros(len(times))
        Poutput = np.zeros(len(times))
        self.Tresoutput.value[0] = Tsurf
        Poutput[0] = Pin * 1e5

        #Tfluidupnodesstore = np.zeros((N + 1, len(times)))
        #Tfluiddownnodesstore = np.zeros((N + 1, len(times)))
        Tfluidupnodesstore = np.zeros((N, len(times)))
        Tfluiddownnodesstore = np.zeros((N, len(times)))
        Tfluidupmidpointsstore = np.zeros((N, len(times)))
        #Tfluidupmidpointsstore = np.zeros((N + 1, len(times)))
        Tfluiddownmidpointsstore = np.zeros((N, len(times)))
        #Tfluiddownmidpointsstore = np.zeros((N + 1, len(times)))
        #Pfluidupnodesstore = np.zeros((N + 1, len(times)))
        #Pfluiddownnodesstore = np.zeros((N + 1, len(times)))
        Pfluidupnodesstore = np.zeros((N, len(times)))
        Pfluiddownnodesstore = np.zeros((N, len(times)))
        Pfluidupmidpointsstore = np.zeros((N, len(times)))
        Pfluiddownmidpointsstore = np.zeros((N, len(times)))
        #Pfluidupmidpointsstore = np.zeros((N + 1, len(times)))
        #Pfluiddownmidpointsstore = np.zeros((N + 1, len(times)))
        #Qfluidupnodesstore = np.zeros((N + 1, len(times)))
        #Qfluiddownnodesstore = np.zeros((N + 1, len(times)))
        #Phasefluidupnodesstore = np.zeros((N + 1, len(times)))
        #Phasefluiddownnodesstore = np.zeros((N + 1, len(times)))
        #Hfluidupnodesstore = np.zeros((N + 1, len(times)))
        #Hfluiddownnodesstore = np.zeros((N + 1, len(times)))
        Qfluidupnodesstore = np.zeros((N, len(times)))
        Qfluiddownnodesstore = np.zeros((N, len(times)))
        Phasefluidupnodesstore = np.zeros((N, len(times)))
        Phasefluiddownnodesstore = np.zeros((N, len(times)))
        Hfluidupnodesstore = np.zeros((N, len(times)))
        Hfluiddownnodesstore = np.zeros((N, len(times)))
        Qinterexchangestore = np.zeros((N, len(times)))
        QinterexchangeUp = np.zeros(N)
        velocityfluiddownmidpointsstore = np.zeros((N, len(times)))
        heatcapacityfluidupmidpointsstore = np.zeros((N, len(times)))

        # Store initial values
        Tfluidupnodesstore[:, 0] = Tfluidupnodes
        Tfluiddownnodesstore[:, 0] = Tfluiddownnodes
        Tfluidupmidpointsstore[:, 0] = BBinitial
        Tfluiddownmidpointsstore[:, 0] = BBinitial
        Pfluidupnodesstore[:, 0] = Pfluidupnodes
        Pfluiddownnodesstore[:, 0] = Pfluiddownnodes
        Pfluidupmidpointsstore[:, 0] = Pfluidupmidpoints
        Pfluiddownmidpointsstore[:, 0] = Pfluiddownmidpoints
        Qfluiddownnodesstore[:, 0] = Qfluiddownnodes
        Qfluidupnodesstore[:, 0] = Qfluidupnodes
        Phasefluidupnodesstore[:, 0] = Phasefluidupnodes
        Phasefluiddownnodesstore[:, 0] = Phasefluiddownnodes
        Qinterexchangestore[:, 0] = np.zeros(N)
        velocityfluiddownmidpointsstore[:, 0] = velocityfluiddownmidpoints
        heatcapacityfluidupmidpointsstore[:, 0] = heatcapacityfluidupmidpoints

        print('Pre-processing completed successfully. Starting simulation ...')

        # 3. Calculating
        import time
        start_time = time.time()

        for i in range(1, len(times)):
            Deltat = times[i] - times[i - 1]

            if k_center_pipe > 1:
                if times[i] < 1000:
                    k_center_pipe_corr = 1
                elif times[i] < 10000:
                    k_center_pipe_corr = max(1, 0.25 * k_center_pipe)
                else:
                    k_center_pipe_corr = k_center_pipe
            else:
                k_center_pipe_corr = k_center_pipe

            if alpha_m * Deltat / radius ** 2 > LimitCylinderModelRequired:
                CPCP = np.full(N, 1 / (4 * np.pi * self.krock.value) * expi(radius ** 2 / (4 * alpha_m * Deltat)))
            else:
                # MIR   CPCP = np.interp(alpha_m * Deltat / radius ** 2, argumentbesselvec, besselcylinderresult)
                # Calculate the interpolated values
                interp_cylinder = interp1d(argumentbesselvec, besselcylinderresult, kind='linear',
                                           fill_value="extrapolate")
                interp_cylinder_boiler = interp1d(argumentbesselvec_boiler, besselcylinderresult_boiler, kind='linear',
                                                  fill_value="extrapolate")

                # Interpolation results
                interp_value_cylinder = interp_cylinder(alpha_m * Deltat / radius ** 2)
                interp_value_cylinder_boiler = interp_cylinder_boiler(alpha_m_boiler * Deltat / radius ** 2)

                # Create arrays filled with the interpolated values
                ones_cylinder = np.ones(Nreg) * interp_value_cylinder
                ones_cylinder_boiler = np.ones(Nboiler) * interp_value_cylinder_boiler

                # Combine the two arrays
                CPCP = np.concatenate((ones_cylinder, ones_cylinder_boiler))

            if Deltat > timeforfinitelinesource:
                CPCP += np.interp(Deltaz ** 2 / (4 * alpha_m * Deltat), Amin1vector, finitecorrectiony)

            if i > 1:
                CPOP = np.zeros((N, i - 1))
                for j in range(i - 1):
                    t1 = times[i] - times[j]
                    t2 = times[i] - times[j + 1]
                    CPOP[:, j] = Deltaz / (4 * np.pi * np.sqrt(alpha_m * np.pi) * self.krock.value) * (
                            1 / np.sqrt(t1) - 1 / np.sqrt(t2))

                indexpsstart = 1
                indexpsend = np.where(timeforpointssource < (times[i] - times[:i]))[0]
                if len(indexpsend) == 0:
                    indexpsend = indexpsstart - 1
                else:
                    indexpsend = indexpsend[-1] - 1

                indexlsstart = indexpsend + 1
                indexlsend = np.where(timeforlinesource < (times[i] - times[:i]))[0]
                if len(indexlsend) == 0:
                    indexlsend = indexlsstart - 1
                else:
                    indexlsend = indexlsend[-1] - 1

                indexcsstart = max(indexpsend, indexlsend) + 1
                indexcsend = i - 2

                if indexcsstart <= indexcsend:
                    CPOP[:, indexcsstart:indexcsend] = np.interp(
                        alpha_m * (times[i] - times[indexcsstart:indexcsend]) / radius ** 2, argumentbesselvec,
                        besselcylinderresult)

                indexflsstart = indexpsend + 1
                indexflsend = np.where(timeforfinitelinesource < (times[i] - times[:i]))[0]
                if len(indexflsend) == 0:
                    indexflsend = indexflsstart - 1
                else:
                    indexflsend = indexflsend[-1] - 1

                if indexflsend >= indexflsstart:
                    CPOP[:, indexflsstart:indexflsend] += np.interp(
                        Deltaz ** 2 / (4 * alpha_m * (times[i] - times[indexflsstart:indexflsend])), Amin1vector,
                        finitecorrectiony)

            NPCP = np.zeros((N, N))
            NPCP += np.diag(CPCP)

            spacingtest = alpha_m * Deltat / SMatrixSorted[:, 1:] ** 2 / LimitNPSpacingTime
            maxspacingtest = np.max(spacingtest, axis=1)
            if maxspacingtest[0] < 1:
                maxindextoconsider = 0
            else:
                maxindextoconsider = np.where(maxspacingtest > 1)[0][-1]

            #if mindexNPCP < maxindextoconsider + 1:
            if mindexNPCP < maxindextoconsider:
                indicestocalculate = SortedIndices[:, mindexNPCP + 1:maxindextoconsider + 1]
                NPCP[range(N), indicestocalculate] = Deltaz[indicestocalculate] / (
                        4 * np.pi * k_m_vector[indicestocalculate] * SMatrix[range(N), indicestocalculate]) * erfc(
                    SMatrix[range(N), indicestocalculate] / np.sqrt(4 * alpha_m_vector[indicestocalculate] * Deltat))

            BB = np.zeros(N)
            if i > 1 and lastneighbourtoconsider[i] > 0:
                SMatrixRelevant = SMatrixSorted[:, 1:lastneighbourtoconsider[i] + 1]
                SoverLRelevant = SoverLSorted[:, 1:lastneighbourtoconsider[i] + 1]
                SortedIndicesRelevant = SortedIndices[:, 1:lastneighbourtoconsider[i] + 1]

                maxtimeindexmatrix = alpha_m * (times[i] - times[1:i]) / (SMatrixRelevant.flatten()[:, None] ** 2)
                allindices = np.arange(N * lastneighbourtoconsider[i] * (i - 1))
                pipeheatcomesfrom = SortedIndicesRelevant.flatten()[:, None]
                pipeheatgoesto = np.tile(np.arange(N), (lastneighbourtoconsider[i], 1)).flatten()[:, None]
                indicestoneglect = np.where(maxtimeindexmatrix.flatten() < LimitNPSpacingTime)[0]
                maxtimeindexmatrix = np.delete(maxtimeindexmatrix, indicestoneglect, axis=0)
                allindices = np.delete(allindices, indicestoneglect)

                indicesFoSlargerthan = np.where(maxtimeindexmatrix.flatten() > 10)[0]
                indicestotakeforpsFoS = allindices[indicesFoSlargerthan]

                allindices2 = np.delete(allindices, indicesFoSlargerthan)
                SoverLinearized = SoverLRelevant.flatten()[:, None]
                indicestotakeforpsSoverL = np.where(SoverLinearized.flatten() > LimitSoverL)[0]
                overallindicestotake = np.unique(np.concatenate((indicestotakeforpsSoverL, indicestotakeforpsFoS)))

                npipesheatsource = pipeheatcomesfrom[overallindicestotake]
                npipesheatreceiving = pipeheatgoesto[overallindicestotake]
                BB += np.bincount(npipesheatreceiving.flatten(),
                                  weights=Q[pipeheatcomesfrom[overallindicestotake], :-1].flatten() * Deltaz[
                                      npipesheatsource.flatten()] / (
                                                  4 * np.pi * k_m_vector[npipesheatsource.flatten()] * SMatrix[
                                                  pipeheatgoesto[overallindicestotake], pipeheatcomesfrom[
                                                      overallindicestotake]].flatten()) * erfc(SMatrix[pipeheatgoesto[
                                      overallindicestotake], pipeheatcomesfrom[
                                      overallindicestotake]].flatten() / np.sqrt(
                                      4 * alpha_m_vector[npipesheatsource.flatten()] * (times[i] - times[:-1]))),
                                  minlength=N)

            if i > 1:
                maxindextocalculate = lastneighbourtoconsider[i]
                maxindex = lastneighbourtoconsider[i] * (i - 1)
                maxtimeindexmatrix = alpha_m * (times[i] - times[1:i]) / (
                        SMatrixSorted[:, 1:maxindextocalculate + 1].flatten()[:, None] ** 2)
                allindices = np.arange(N * lastneighbourtoconsider[i] * (i - 1))
                allindices = np.delete(allindices, np.where(maxtimeindexmatrix.flatten() < LimitNPSpacingTime)[0])
                pipeheatcomesfrom = SortedIndices[:, 1:maxindextocalculate + 1].flatten()[:, None]
                pipeheatgoesto = np.tile(np.arange(N), (lastneighbourtoconsider[i], 1)).flatten()[:, None]
                NPCP[pipeheatgoesto.flatten()[allindices], pipeheatcomesfrom.flatten()[allindices]] += Deltaz[
                                                                                                           pipeheatcomesfrom.flatten()[
                                                                                                               allindices]] / (
                                                                                                               4 * np.pi *
                                                                                                               k_m_vector[
                                                                                                                   pipeheatcomesfrom.flatten()[
                                                                                                                       allindices]] *
                                                                                                               SMatrix[
                                                                                                                   pipeheatgoesto.flatten()[
                                                                                                                       allindices],
                                                                                                                   pipeheatcomesfrom.flatten()[
                                                                                                                       allindices]]) * erfc(
                    SMatrix[pipeheatgoesto.flatten()[allindices], pipeheatcomesfrom.flatten()[allindices]] / np.sqrt(
                        4 * alpha_m_vector[pipeheatcomesfrom.flatten()[allindices]] * Deltat))

            Vvector = 2 * np.pi * radius ** 2 * self.rhorock.value * self.cprock.value

            L[0:N, 0:N] = np.diag(Vvector / Deltat + np.sum(NPCP, axis=1))
            L[0:N, 3 * N:4 * N] = -1 * np.eye(N)

            L[N:2 * N, N:2 * N] = np.diag(Vvector / Deltat + np.sum(NPCP, axis=1))
            L[N:2 * N, 3 * N:4 * N] = -1 * np.eye(N)

            L[2 * N:3 * N, 0:N] = -1 * np.eye(N)
            L[2 * N:3 * N, 3 * N:4 * N] = np.diag(velocityfluidupmidpoints)
            L[2 * N:3 * N, 3 * N:4 * N] -= np.diag(velocityfluiddownmidpoints)
            L[2 * N:3 * N, 2 * N:3 * N] = np.diag(densityfluidupmidpoints) - np.diag(densityfluiddownmidpoints)

            L[3 * N:4 * N, 2 * N:3 * N] = np.diag(heatcapacityfluidupmidpoints)
            L[3 * N:4 * N, 0:N] = np.diag(densityfluidupmidpoints * heatcapacityfluidupmidpoints)
            L[3 * N:4 * N, 3 * N:4 * N] = np.diag(np.pi * (
                    2 * radiuscenterpipe) ** 2 * thermalconductivityfluidupmidpoints * velocityfluidupmidpoints * Deltat)

            Q[:, i] = BB

            #R[0:N] = Vvector * Tfluiddownmidpointsstore[:, i - 1] / Deltat
            #R[0:N] += Q[:, i]
            #R[N:2 * N] = Vvector * Tfluidupmidpointsstore[:, i - 1] / Deltat
            #R[N:2 * N] += Q[:, i]
            R[0:N, 0] = Vvector * Tfluiddownmidpointsstore[:, i - 1] / Deltat
            R[0:N, 0] += Q[:, i]
            R[N:2 * N, 0] = Vvector * Tfluidupmidpointsstore[:, i - 1] / Deltat
            R[N:2 * N, 0] += Q[:, i]

            #R[2 * N:3 * N] = Pfluidupmidpointsstore[:, i - 1] - Pfluiddownmidpointsstore[:,
            #                                                    i - 1] + velocityfluiddownmidpointsstore[:,
            #                                                             i - 1] * Pfluiddownmidpointsstore[:,
            #                                                                      i - 1] * Deltat
            R[2 * N:3 * N, 0] = Pfluidupmidpointsstore[:, i - 1] - Pfluiddownmidpointsstore[:,
                                                                i - 1] + velocityfluiddownmidpointsstore[:,
                                                                         i - 1] * Pfluiddownmidpointsstore[:,
                                                                                  i - 1] * Deltat

            #R[3 * N:4 * N] = heatcapacityfluidupmidpointsstore[:, i - 1] * Tfluidupmidpointsstore[:, i - 1]
            R[3 * N:4 * N, 0] = heatcapacityfluidupmidpointsstore[:, i - 1] * Tfluidupmidpointsstore[:, i - 1]

            try:
                solutions = np.linalg.solve(L, R)
            except np.linalg.LinAlgError:
                print(f'Simulation terminated prematurely due to linear algebra error at time step {i}.')
                break

            #BB = solutions[0:N]
            BB = solutions[0:N, 0]
            Tfluidupmidpointsstore[:, i] = BB
            Tfluidupmidpoints = BB
            Tfluidupmidpoints = Tfluidupmidpoints

            #BB = solutions[N:2 * N]
            BB = solutions[N:2 * N, 0]
            Tfluiddownmidpointsstore[:, i] = BB
            Tfluiddownmidpoints = BB
            Tfluiddownmidpoints = Tfluiddownmidpoints

            #BB = solutions[2 * N:3 * N]
            BB = solutions[2 * N:3 * N, 0]
            Pfluidupmidpointsstore[:, i] = BB
            Pfluidupmidpoints = BB
            Pfluidupmidpoints = Pfluidupmidpoints

            #BB = solutions[3 * N:4 * N]
            BB = solutions[3 * N:4 * N, 0]
            Pfluiddownmidpointsstore[:, i] = BB
            Pfluiddownmidpoints = BB
            Pfluiddownmidpoints = Pfluiddownmidpoints

            Pfluidupmidpoints = Pfluidupmidpointsstore[:, i - 1] + velocityfluidupmidpoints * Deltat
            Pfluiddownmidpoints = Pfluiddownmidpointsstore[:, i - 1] + velocityfluiddownmidpoints * Deltat

            Pfluidupnodes = np.append(Pfluidupnodesstore[0, i], np.diff(Pfluidupmidpoints))
            Pfluiddownnodes = np.append(Pfluiddownnodesstore[0, i], np.diff(Pfluiddownmidpoints))

            Pfluidupnodesstore[:, i] = Pfluidupnodes
            Pfluiddownnodesstore[:, i] = Pfluiddownnodes

            Qinterexchangestore[:, i] = QinterexchangeUp

            if Tfluidupmidpointsstore[-1, i] >= 100:
                print(f'Warning: fluid temperature exceeds boiling point at time step {i}. Simulation may be invalid.')

            if Tfluiddownmidpointsstore[-1, i] >= 100:
                print(f'Warning: fluid temperature exceeds boiling point at time step {i}. Simulation may be invalid.')

        end_time = time.time()
        print(f'Simulation completed successfully in {end_time - start_time:.2f} seconds.')

        # plt.figure()
        # plt.plot(times / (24 * 3600), Tfluiddownmidpointsstore[-1, :], label='Tfluiddownmidpoints')
        # plt.plot(times / (24 * 3600), Tfluidupmidpointsstore[-1, :], label='Tfluidupmidpoints')
        # plt.xlabel('Time (days)')
        # plt.ylabel('Temperature (°C)')
        # lt.legend()
        # plt.title('Temperature vs Time')
        # plt.grid()
        # plt_show(block=False)

        model.logger.info(f'complete {str(__class__)}: {sys._getframe().f_code.co_name}')

    def Calculate_Uloop(self, model, *, on_accepted_step=None):
        """
        Calculate the U-loop version of the SBT model. An optional observer receives
        (time in seconds, solution vector) once per accepted step, including subdivisions.
        """
        model.logger.info(f'Init {str(__class__)}: {sys._getframe().f_code.co_name}')
        wells = model.wellbores
        if wells.nprod.value != wells.ninj.value:
            raise ValueError('SBT closed loops require one injection well per production well')
        if wells.Fluid.value not in (WorkingFluid.WATER, WorkingFluid.WATER.int_value):
            raise ValueError('SBT closed-loop hydraulics require water as the heat transfer fluid')
        n_branches = wells.numnonverticalsections.value

        # interpolate time steps - but consider ignoring the first step.
        # simulation times [s] (must start with 0; to obtain smooth results,
        # abrupt changes in time step size should be avoided. logarithmic spacing is recommended)
        #the code had abrupt changes, updated to reflect log scale in MATLAB - ag
        seconds_per_year = 365 * 24 * 3600
        end_time = model.surfaceplant.plant_lifetime.value * seconds_per_year
        times_1 = np.arange(0, 1000, 100)
        times_2 = np.arange(1000, 10000, 1000)
        log_intervals = _SBT_FINE_LOG_INTERVALS if self.SBTAccuracyDesired.value == 5 else 74
        times_3 = np.logspace(4, np.log10(end_time), log_intervals + 1)
        times_3[-1] = end_time
        year_times = np.arange(
            1,
            model.surfaceplant.plant_lifetime.value + 1
        ) * seconds_per_year
        times = np.unique(
            np.concatenate([times_1, times_2, times_3, year_times])
        )
        # print("Total steps:", len(times))
        # initial_time_interval = initial_times[1] - initial_times[0]
        # final_start = self.initial_final_timestep_transition.value + initial_time_interval
        # final_times = np.logspace(np.log10(final_start), np.log10(model.surfaceplant.plant_lifetime.value * 365 * 24 * 3600), int(self.final_timestep_count.value))
        # print(final_times)
        # times = np.concatenate([initial_times, final_times])
        # print(times)
        # Note 1: When providing a variable injection temperature or flow rate, a finer time grid should be considered.
        # Below is one with long term time steps of about 36 days.
        # times = [0] + list(range(100, 10000, 100)) + list(np.logspace(np.log10(100*100), np.log10(0.1*365*24*3600), 40)) + list(np.arange(0.2*365*24*3600, 20*365*24*3600, 0.1*365*24*3600))
        # Note 2: To capture the start-up effects, several small time steps need to be taken during
        # the first 99000 seconds in the time vector considered.
        # To speed up the simulation, this can be avoided with limited impact on the long-term results.
        # For example, an alternative time vector would be:
        # times = [0] + list(range(100, 1000, 100)) + list(range(1000, 10000, 1000)) + list(np.logspace(np.log10(100*100), np.log10(20*365*24*3600), 75))

        # (x,y,z)-coordinates of centerline of injection well, production well and laterals
        # The vectors storing the x-, y- and z-coordinates should be column vectors
        # To obtain smooth results, abrupt changes in segment lengths should be avoided.
        # Coordinates of injection well (coordinates are provided from top to bottom in the direction of flow)


        if model.wellbores.Configuration.value == Configuration.EAVORLOOP:
            xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat = generate_wireframe_model_EAVOR(model.wellbores.lateral_endpoint_depth.value,
                                                                                    model.wellbores.numnonverticalsections.value,
                                                                                    model.wellbores.lateral_spacing.value,
                                                                                    model.wellbores.element_length.value,
                                                                                    model.wellbores.junction_depth.value,
                                                                                    model.wellbores.vertical_section_length.value,
                                                                                    model.wellbores.lateral_inclination_angle.value * np.pi / 180.0,
                                                                                    model.wellbores.vertical_wellbore_spacing.value,
                                                                                    self.generate_wireframe_graphics.value)
            plt_show(block=False)
        elif model.wellbores.Configuration.value == Configuration.ULOOP:
            xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat = wells.uloop_wireframe(
                self.generate_wireframe_graphics.value)
            plt_show(block=False)

        if self.pipe_subdivisions.value > 1:
            xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat = (
                subdivide_pipe_nodes(nodes, self.pipe_subdivisions.value)
                for nodes in (xinj, yinj, zinj, xprod, yprod, zprod, xlat, ylat, zlat))

        # Merge x-, y-, and z-coordinates
        x = np.concatenate((xinj.ravel(), xprod.ravel()))
        y = np.concatenate((yinj.ravel(), yprod.ravel()))
        z = np.concatenate((zinj.ravel(), zprod.ravel()))

        for i in range(model.wellbores.numnonverticalsections.value):
            x = np.concatenate((x, xlat[:, i]))
            y = np.concatenate((y, ylat[:, i]))
            z = np.concatenate((z, zlat[:, i]))


        gamma = 0.577215665  # Euler's constant
        alpha_f = model.surfaceplant.k_fluid.value / model.surfaceplant.rho_fluid.value / model.surfaceplant.cp_fluid.value  # Fluid thermal diffusivity [m2/s]
        Pr_f = model.surfaceplant.mu_fluid.value / model.surfaceplant.rho_fluid.value / alpha_f  # Fluid Prandtl number [-]
        alpha_m = self.krock.value / self.rhorock.value / self.cprock.value  # Thermal diffusivity medium [m2/s]

        # interconnections lists the indices of interconnections between inj, prod, and laterals
        # (this will be used to take care of the duplicate coordinates of the start and end points of the laterals)
        interconnections = np.concatenate((np.array([len(xinj)],dtype=int), np.array([len(xprod)],dtype=int), (np.ones(model.wellbores.numnonverticalsections.value - 1, dtype=int) * len(xlat))))
        interconnections = np.cumsum(interconnections)

        # radiusvector stores radius of each element in a vector [m]
        n_inj, n_prod, n_lateral = len(xinj) - 1, len(xprod) - 1, len(xlat) - 1
        Dvector = np.repeat([wells.injwelldiam.quantity().to('m').magnitude,
                             wells.prodwelldiam.quantity().to('m').magnitude,
                             wells.nonverticalwellborediameter.quantity().to('m').magnitude],
                            [n_inj, n_prod, n_branches * n_lateral])
        radiusvector = Dvector / 2
        elevation_change = np.delete(np.diff(z), interconnections - 1)

        Deltaz = np.sqrt((x[1:] - x[:-1]) ** 2 + (y[1:] - y[:-1]) ** 2 + (z[1:] - z[:-1]) ** 2)  # Length of each segment [m]
        Deltaz = np.delete(Deltaz, interconnections - 1)  # Removes the phantom elements due to duplicate coordinates
        TotalLength = np.sum(Deltaz)  # Total length of all elements (for informational purposes only) [m]

        # Quality Control
        LoverR = Deltaz / radiusvector  # Ratio of pipe segment length to radius along the wellbore [-]
        smallestLoverR = np.min(LoverR)  # Smallest ratio of pipe segment length to pipe radius. This ratio should be larger than 10. [-]
        largestLoverR = np.max(LoverR) #largest
        # print(f'{smallestLoverR}, {largestLoverR}')

        if smallestLoverR < 10:
            msg = 'Warning: smallest ratio of segment length over radius is less than 10. Good practice is to keep this ratio larger than 10.'
            print(f'{msg}')
            model.logger.warning(msg)

        if largestLoverR > 1000:
            msg = 'Warning: largest ratio of segment length over radius is greater than 1000. Good practice is to keep this ratio smaller than 1000.'
            print(f'{msg}')
            model.logger.warning(msg)

        if model.wellbores.numnonverticalsections.value > 1:
           DeltazOrdered = np.concatenate((Deltaz[0:(interconnections[0]-1)], Deltaz[(interconnections[1]-2):(interconnections[2]-3)], Deltaz[(interconnections[0]-1):(interconnections[1]-2)]))
        else:
            DeltazOrdered = np.concatenate((Deltaz[0:interconnections[0] - 1], Deltaz[interconnections[1] - 1:-1], Deltaz[interconnections[0]:interconnections[1] - 2]))

        RelativeLengthChanges = (DeltazOrdered[1:] - DeltazOrdered[:-1]) / DeltazOrdered[:-1]

        if max(abs(RelativeLengthChanges)) > 0.6:
            msg = 'Warning: abrupt change(s) in segment length detected, which may cause numerical instabilities. Good practice is to avoid abrupt length changes to obtain smooth results.'
            print(f'{msg}')
            model.logger.warning(msg)

        for dd in range(1, model.wellbores.numnonverticalsections.value + 1):
            if abs(xinj[-1] - xlat[0][dd - 1]) > 1e-12 or abs(yinj[-1] - ylat[0][dd - 1]) > 1e-12 or abs(zinj[-1] - zlat[0][dd - 1]) > 1e-12:
                msg = f'Error: Coordinate mismatch between bottom of injection well and start of lateral #{dd}'
                print(f'{msg}')
                model.logger.fatal(msg)
                model.logger.info(f'Complete {str(__name__)}: {sys._getframe().f_code.co_name}')
                raise ValueError(msg)

            if abs(xprod[0] - xlat[-1][dd - 1]) > 1e-12 or abs(yprod[0] - ylat[-1][dd - 1]) > 1e-12 or abs(zprod[0] - zlat[-1][dd - 1]) > 1e-12:
                msg = f'Error: Coordinate mismatch between bottom of production well and end of lateral #{dd}'
                print(f'{msg}')
                model.logger.fatal(msg)
                model.logger.info(f'Complete {str(__name__)}: {sys._getframe().f_code.co_name}')
                raise ValueError(msg)

        def formation_temperature(depth):
            temperature = np.full_like(depth, self.Tsurf.value, dtype=float)
            top = 0.0
            for layer in range(self.numseg.value):
                span = np.maximum(depth - top, 0.0)
                if layer < self.numseg.value - 1:
                    thickness = self.layerthickness.value[layer]
                    span = np.minimum(span, thickness)
                    top += thickness
                temperature += self.gradient.value[layer] * span
            return temperature

        # Include operating profile breakpoints so a shut-in or restart occurs at its specified time.
        def read_profile(filename):
            data = pd.read_excel(input_file_source(filename)).iloc[:, :2].to_numpy(dtype=float)
            if (len(data) < 2 or not np.all(np.isfinite(data)) or data[0, 0] != 0
                    or abs(data[-1, 0] - end_time) > 1e-5 or np.any(np.diff(data[:, 0]) <= 0)):
                raise ValueError('SBT operating profiles require increasing times from 0 to plant lifetime in seconds')
            data[-1, 0] = end_time
            return data.T

        flow_profile = temperature_profile = None
        if self.flow_rate_model.value == FlowrateModel.FILE_SUPPLIED:
            flow_profile = read_profile(self.flow_rate_file.value)
            if np.any(flow_profile[1] < 0):
                raise ValueError('SBT prescribed circulation flow must be nonnegative')
            times = np.union1d(times, flow_profile[0])
        if self.injection_temperature_model.value == InjectionTemperatureModel.FILE_SUPPLIED:
            temperature_profile = read_profile(self.injection_temperature_file.value)
            times = np.union1d(times, temperature_profile[0])
        if self.SBTAccuracyDesired.value == 5:
            startup_flow = wells.prodwellflowrate.value if flow_profile is None else flow_profile[1, 0]
            lateral_lengths = Deltaz[n_inj + n_prod:].reshape(n_branches, n_lateral).T
            production_cell_volume = np.min(Deltaz[n_inj:n_inj + n_prod]) * np.pi * Dvector[n_inj]**2 / 4
            extra_times = startup_time_points(
                startup_flow, Dvector[-1], lateral_lengths, zlat, formation_temperature(-zlat),
                wells.loop_charge_pressure.quantity().to('Pa').magnitude, model.surfaceplant.rho_fluid.value,
                production_cell_volume)
            times = np.union1d(times, extra_times[extra_times < end_time])
        mstore = (np.full_like(times, wells.prodwellflowrate.value) if flow_profile is None
                  else np.interp(times, *flow_profile))
        Tinstore = (np.full_like(times, wells.Tinj.value) if temperature_profile is None
                    else np.interp(times, *temperature_profile))

        # assume default values
        NoArgumentsFinitePipeCorrection = 25
        NoDiscrFinitePipeCorrection = 200
        NoArgumentsInfCylIntegration = 25
        NoDiscrInfCylIntegration = 200
        LimitPointSourceModel = 1.5
        LimitCylinderModelRequired = 25
        LimitInfiniteModel = 0.05
        LimitNPSpacingTime = 0.1
        LimitSoverL = 1.5
        M = 3
        if self.SBTAccuracyDesired.value == 2:
            NoArgumentsFinitePipeCorrection = 50
            NoDiscrFinitePipeCorrection = 400
            NoArgumentsInfCylIntegration = 50
            NoDiscrInfCylIntegration = 400
            LimitPointSourceModel = 2.5
            LimitCylinderModelRequired = 50
            LimitInfiniteModel = 0.01
            LimitNPSpacingTime = 0.04
            LimitSoverL = 2
            M = 4
        elif self.SBTAccuracyDesired.value == 3:
            NoArgumentsFinitePipeCorrection = 100
            NoDiscrFinitePipeCorrection = 500
            NoArgumentsInfCylIntegration = 100
            NoDiscrInfCylIntegration = 500
            LimitPointSourceModel = 5
            LimitCylinderModelRequired = 100
            LimitInfiniteModel = 0.004
            LimitNPSpacingTime = 0.02
            LimitSoverL = 3
            M = 5
        elif self.SBTAccuracyDesired.value == 4:
            NoArgumentsFinitePipeCorrection = 200
            NoDiscrFinitePipeCorrection = 1000
            NoArgumentsInfCylIntegration = 200
            NoDiscrInfCylIntegration = 1000
            LimitPointSourceModel = 10
            LimitCylinderModelRequired = 200
            LimitInfiniteModel = 0.002
            LimitNPSpacingTime = 0.01
            LimitSoverL = 5
            M = 10
        elif self.SBTAccuracyDesired.value == 5:
            NoArgumentsFinitePipeCorrection = 400
            NoDiscrFinitePipeCorrection = 2000
            NoArgumentsInfCylIntegration = 400
            NoDiscrInfCylIntegration = 2000
            LimitPointSourceModel = 20
            LimitCylinderModelRequired = 400
            LimitInfiniteModel = 0.001
            LimitNPSpacingTime = 0.005
            LimitSoverL = 9
            M = 20

        timeforpointssource = max(Deltaz)**2 / alpha_m * LimitPointSourceModel  # Calculates minimum time step size when point source model becomes applicable [s]
        timeforlinesource = max(radiusvector)**2 / alpha_m * LimitCylinderModelRequired  # Calculates minimum time step size when line source model becomes applicable [s]
        timeforfinitelinesource = max(Deltaz)**2 / alpha_m * LimitInfiniteModel  # Calculates minimum time step size when finite line source model should be considered [s]

        fpcminarg = min(Deltaz)**2 / (4 * alpha_m * times[-1])
        fpcmaxarg = max(Deltaz)**2 / (4 * alpha_m * (min(times[1:] - times[:-1])))
        Amin1vector = np.logspace(np.log10(fpcminarg) - 0.1, np.log10(fpcmaxarg) + 0.1, NoArgumentsFinitePipeCorrection)
        finitecorrectiony = np.zeros(NoArgumentsFinitePipeCorrection)

        for i, Amin1 in enumerate(Amin1vector):
            Amax1 = (16)**2
            if Amin1 > Amax1:
                Amax1 = 10 * Amin1
            Adomain1 = np.logspace(np.log10(Amin1), np.log10(Amax1), NoDiscrFinitePipeCorrection)
            finitecorrectiony[i] = np_trapz(-1 / (Adomain1 * 4 * np.pi * self.krock.value) * erfc(1/2 * np.power(Adomain1, 1/2)), Adomain1)

        besselminarg = alpha_m * (min(times[1:] - times[:-1])) / max(radiusvector)**2
        besselmaxarg = alpha_m * timeforlinesource / min(radiusvector)**2
        deltazbessel = np.logspace(-10, 8, NoDiscrInfCylIntegration)
        argumentbesselvec = np.logspace(np.log10(besselminarg) - 0.5, np.log10(besselmaxarg) + 0.5, NoArgumentsInfCylIntegration)
        besselcylinderresult = cylinder_response(argumentbesselvec, deltazbessel, self.krock.value)

        N = len(Deltaz)  # Number of elements
        elementcenters = 0.5 * np.column_stack((x[1:], y[1:], z[1:])) + 0.5 * np.column_stack((x[:-1], y[:-1], z[:-1]))  # Matrix that stores the mid point coordinates of each element
        interconnections = interconnections - 1
        elementcenters = np.delete(elementcenters, interconnections.reshape(-1,1), axis=0)  # Remove duplicate coordinates
        SMatrix = np.zeros((N, N))  # Initializes the spacing matrix, which holds the distance between center points of each element [m]

        for i in range(N):
            SMatrix[i, :] = np.sqrt((elementcenters[i, 0] - elementcenters[:, 0])**2 + (elementcenters[i, 1] - elementcenters[:, 1])**2 + (elementcenters[i, 2] - elementcenters[:, 2])**2)

        # Use the same depth profile for the element initial conditions and reported BHT.
        # The final geothermal layer extends to the deepest point of the actual wireframe.
        BBinitial = formation_temperature(-elementcenters[:, 2])
        bottom = -np.min(z)
        self.Trock.value = float(formation_temperature(bottom))
        self.averagegradient.value = (self.Trock.value - self.Tsurf.value) / bottom
        if self.Trock.value > self.Tmax.value:
            model.logger.warning(
                f"SBT wireframe reaches {self.Trock.value:.1f} degC at {bottom:.0f} m, "
                f"above Maximum Temperature ({self.Tmax.value:g} degC).")

        # Sort receiver/source pairs together. Older pulses reach more distant pairs.
        np.fill_diagonal(SMatrix, np.inf)
        max_spacing = np.sqrt(alpha_m * times[-1] / LimitNPSpacingTime)
        receivers, sources = np.nonzero(SMatrix <= max_spacing)
        spacing = SMatrix[receivers, sources]
        order = np.argsort(spacing, kind="stable")
        receivers, sources, spacing = receivers[order], sources[order], spacing[order]
        if np.any(spacing == 0):
            raise ValueError("SBT wireframe has overlapping segment midpoints.")
        del SMatrix

        # A finite line integral depends on centre distance, length and the projection
        # onto the source axis. Parallel laterals often share exactly the same integral.
        # Reuse identical geometries without binning distances or temperatures.
        directions = np.delete(np.diff(np.column_stack((x, y, z)), axis=0), interconnections, axis=0)
        near = spacing <= LimitSoverL * Deltaz[sources]
        separation = elementcenters[receivers[near]] - elementcenters[sources[near]]
        projection = np.abs(np.einsum("ij,ij->i", separation, directions[sources[near]]))
        geometry, inverse = np.unique(
            np.column_stack((spacing[near], Deltaz[sources[near]], projection)), axis=0, return_inverse=True)
        geometry_id = np.full(len(spacing), -1, dtype=int)
        geometry_id[near] = inverse
        offsets = np.linspace(-0.5, 0.5, M + 1)
        weights = np.ones(M + 1) / M
        weights[[0, -1]] *= 0.5

        def quadrature_distances(rows):
            centre, length, projection = rows.T
            return np.sqrt(centre[:, None]**2 + (length[:, None] * offsets)**2
                           + 2 * projection[:, None] * offsets)

        radii = None
        if len(geometry) * (M + 1) * spacing.itemsize <= 8 * 1024**2:
            radii = quadrature_distances(geometry)

        def neighbour_step(age, support_age=None):
            """Temperature response to a unit step in heat flux at the source."""
            limit = np.sqrt(alpha_m * (age if support_age is None else support_age) / LimitNPSpacingTime)
            count = np.searchsorted(spacing, limit, side="right")
            distance = spacing[:count]
            # Even at steady state the near-field integral depends on the
            # source length. Only geometrically distant segments act as points.
            point = geometry_id[:count] < 0

            def kernel(r):
                return erfc(r / np.sqrt(4 * alpha_m * age)) / r

            values = np.empty(count)
            values[point] = kernel(distance[point])
            stop = np.searchsorted(geometry[:, 0], limit, side="right")
            distances = radii[:stop] if radii is not None else quadrature_distances(geometry[:stop])
            line_response = np.sum(kernel(distances) * weights, axis=1)
            values[~point] = line_response[geometry_id[:count][~point]]
            values *= Deltaz[sources[:count]] / (4 * np.pi * self.krock.value)
            return receivers[:count], sources[:count], values

        neighbours = NeighbourHistory(neighbour_step, spacing, receivers, sources, alpha_m, LimitNPSpacingTime)
        radial, radial_index = np.unique(radiusvector**2 / (4 * alpha_m), return_inverse=True)

        def pipe_step(ages):
            """One continuous step response for both current and historical heat pulses."""
            ages = np.asarray(ages)
            line_factor = 1 / (4 * np.pi * self.krock.value)
            switch = timeforlinesource
            radial_time = radial[:, None]
            at_switch = np.interp(switch / (4 * radial_time), argumentbesselvec, besselcylinderresult)
            line_age = np.minimum(ages, timeforpointssource)
            result = np.where(
                ages <= switch,
                np.interp(ages / (4 * radial_time), argumentbesselvec, besselcylinderresult),
                at_switch + line_factor * (exp1(radial_time / line_age) - exp1(radial_time / switch)))[radial_index]
            length_time = Deltaz[:, None]**2 / (4 * alpha_m)
            finite = line_age > timeforfinitelinesource
            if np.any(finite):
                result[:, finite] += (np.interp(length_time / line_age[finite], Amin1vector, finitecorrectiony)
                                      - np.interp(length_time / timeforfinitelinesource, Amin1vector, finitecorrectiony))
            point = ages > timeforpointssource
            if np.any(point):
                result[:, point] += (Deltaz[:, None] * line_factor / np.sqrt(np.pi * alpha_m)
                                     * (1 / np.sqrt(timeforpointssource) - 1 / np.sqrt(ages[point])))
            return result

        # Initialize SBT algorithm linear system of equation matrices
        method = solver_method()
        heat_coefficient = -4 / np.pi / Dvector**2 / model.surfaceplant.rho_fluid.value / model.surfaceplant.cp_fluid.value
        Q = np.zeros((N, len(times)))               # Initializes the heat pulse matrix, i.e., the heat pulse emitted by each element at each time step
        self.Tresoutput.value = np.zeros(len(times))              # Initializes the production temperatures array
        Twprevious = BBinitial                       # At time zero, the initial fluid temperature corresponds to the initial local rock temperature
        self.Tresoutput.value[0] = self.Tsurf.value                           # At time zero, the outlet temperature is the initial local fluid temperature at the surface, which corresponds to the surface temperature
        charge_pa = wells.loop_charge_pressure.quantity().to('Pa').magnitude
        property_pressure = charge_pa - 1000 * 9.81 * elementcenters[:, 2]
        surface_loss_kpa = wells.surface_equipment_drop.quantity().to('kPa').magnitude
        inlet_density = CP.PropsSI('D', 'T', Tinstore + 273.15, 'P', charge_pa, 'Water')

        if not np.all(np.isfinite(inlet_density)) or np.any(inlet_density <= 0):
            raise ValueError('Invalid SBT pump inlet water density')

        predictor = None
        if n_branches > 1:
            temperature_range = np.array([min(Tinstore.min(), BBinitial.min()),
                                          max(Tinstore.max(), BBinitial.max())]) + 273.15
            predictor = WaterPropertyPredictor(property_pressure, temperature_range)

        def hydraulics(temperatures, flow, predict=False, trial_flows=None):
            kelvin = temperatures + 273.15
            props = (predictor(kelvin) if predict else
                     CP.PropsSI(['D', 'V'], 'T', kelvin, 'P', property_pressure, 'Water'))
            if not np.all(np.isfinite(props)) or np.any(props <= 0):
                raise ValueError('Invalid SBT circulating water properties at the specified temperature and pressure')
            surface_loss = surface_loss_kpa * (flow / wells.prodwellflowrate.value) ** 2
            return balance_loop(flow, Deltaz, elevation_change, Dvector, props[:, 0], props[:, 1],
                                n_inj, n_prod, n_branches, surface_loss, trial_flows)

        history = np.empty((len(times), 6))

        def record_balance(index, balance):
            history[index] = (balance.injection_kpa, balance.production_kpa, balance.lateral_kpa,
                              balance.gravity_kpa, balance.total_kpa,
                              balance.pumping_mw(mstore[index], inlet_density[index], model.surfaceplant.pump_efficiency.value))

        balance = hydraulics(Twprevious, mstore[0])
        record_balance(0, balance)
        fluid = model.surfaceplant
        i = 1
        while i < len(times):
            previous_balance = balance
            Deltat = times[i] - times[i - 1]
            # Superpose changes in line heat rate. Evaluating the same unit step at
            # every age makes a constant heat pulse invariant to interval subdivision.
            ages = times[i] - times[:i]
            response = pipe_step(ages)
            NPCP = np.diag(response[:, -1])
            BBCPOP = np.sum((response[:, :-1] - response[:, 1:]) * Q[:, 1:i], axis=1)
            pulse_receivers, pulse_sources, current = neighbour_step(Deltat)
            NPCP[pulse_receivers, pulse_sources] = current
            BB = np.zeros(N)
            np.add.at(BB, pulse_receivers, -current * Q[pulse_sources, i-1])
            BB += neighbours.sum(ages[:-1], np.diff(Q[:, :i], axis=1))

            rock_rhs = BBinitial - self.Tsurf.value - BBCPOP - BB
            previous = Twprevious - self.Tsurf.value
            flow = mstore[i]

            def thermal_step(branch_flows):
                element_flow = np.concatenate((np.full(n_inj + n_prod, mstore[i]),
                                               np.repeat(np.abs(branch_flows), n_lateral)))
                uvector = element_flow / (fluid.rho_fluid.value * np.pi * radiusvector**2)
                reynolds = fluid.rho_fluid.value * uvector * Dvector / fluid.mu_fluid.value
                nusselt = np.where(reynolds > 0, np.maximum(1., 0.023 * reynolds**0.8 * Pr_f**0.4), 1.)
                Rtvector = 1 / (np.pi * nusselt * fluid.k_fluid.value)
                upstream = upstream_weights(n_inj, n_prod, n_lateral, branch_flows, mstore[i])
                return solve_step(Deltat, self.percent_implicit.value, uvector / Deltaz, upstream,
                                  heat_coefficient, Rtvector, NPCP, previous, Tinstore[i] - self.Tsurf.value,
                                  rock_rhs, method).ravel()

            # Enforce pressure balance on the temperatures produced by this very step.
            # The last branch carries the remainder so mass is conserved at every trial.
            use_predictor = predictor is not None and predictor.table is not None and flow > 0

            def evaluate(independent):
                flows = np.append(independent, flow - sum(independent))
                solution = thermal_step(flows)
                temperatures = solution[0::3] + self.Tsurf.value
                balanced = hydraulics(temperatures, flow, use_predictor, flows if use_predictor else None)
                return flows[:-1] - balanced.branch_flows[:-1], solution, balanced

            guess = balance.branch_flows[:-1] if flow == mstore[i - 1] else np.full(n_branches - 1, flow / n_branches)
            tolerance = 1e-8 * max(1., flow)
            certified = False
            if use_predictor:
                try:
                    residual, solution, balance = solve_coupled_flow(evaluate, guess, tolerance)
                    if np.all(np.abs(residual) <= tolerance):
                        # Certify the same thermal trial with direct properties and
                        # an independently initialized hydraulic balance.
                        trial = residual + balance.branch_flows[:-1]
                        balance = hydraulics(solution[0::3] + self.Tsurf.value, flow)
                        guess = trial
                        residual = guess - balance.branch_flows[:-1]
                        certified = np.all(np.abs(residual) <= tolerance)
                except (ValueError, ArithmeticError):
                    # A stencil can cross a property-domain limit even when the
                    # actual state is valid. Retry that interval with direct properties.
                    pass
                use_predictor = False
            if not certified:
                residual, solution, balance = solve_coupled_flow(evaluate, guess, tolerance)
            if residual.size and (not np.all(np.isfinite(residual)) or np.max(np.abs(residual)) > tolerance):
                # Resolve the transition in time, keeping only accepted heat
                # pulses in the convolution. Retain all scheduled profile knots.
                if Deltat <= 1.0:
                    raise RuntimeError(f'SBT thermal/hydraulic balance at {times[i]:g} s failed: '
                                       f'mass flow residual {np.max(np.abs(residual)):g} kg/s')
                midpoint = (times[i-1] + times[i]) / 2
                min_argument = alpha_m * (midpoint - times[i-1]) / max(radiusvector)**2
                if min_argument < argumentbesselvec[0]:
                    # Extend the cylinder table down to the smallest accepted
                    # retry step, retaining the precomputed response at larger ages.
                    min_argument = alpha_m * 0.5 / max(radiusvector)**2
                    extra = np.geomspace(min_argument, argumentbesselvec[0],
                                         NoArgumentsInfCylIntegration)[:-1]
                    argumentbesselvec = np.concatenate((extra, argumentbesselvec))
                    besselcylinderresult = np.concatenate((
                        cylinder_response(extra, deltazbessel, self.krock.value), besselcylinderresult))
                times = np.insert(times, i, midpoint)
                mstore = np.insert(mstore, i, (mstore[i-1] + mstore[i]) / 2)
                Tinstore = np.insert(Tinstore, i, (Tinstore[i-1] + Tinstore[i]) / 2)
                density = CP.PropsSI('D', 'T', Tinstore[i] + 273.15, 'P', charge_pa, 'Water')
                inlet_density = np.insert(inlet_density, i, density)
                Q = np.insert(Q, i, 0., axis=1)
                self.Tresoutput.value = np.insert(self.Tresoutput.value, i, 0.)
                history = np.insert(history, i, 0., axis=0)
                balance = previous_balance
                continue

            Q[:, i] = solution[2::3]
            Twprevious = solution[0::3] + self.Tsurf.value
            record_balance(i, balance)
            if on_accepted_step is not None:
                on_accepted_step(times[i], solution)

            # Calculating the fluid outlet temperature at the top of the first element
            top_element_index = len(xinj) + len(xprod) - 3
            self.Tresoutput.value[i] = Twprevious[top_element_index] + (Twprevious[top_element_index] - Twprevious[top_element_index - 1]) * 0.5
            i += 1

        # Save the nonlinear Time results as 2D array Output Parameter
        self.NonLinearTime_temperature.value = np.column_stack((times, self.Tresoutput.value))

        # TRES=[]
        # for x in self.Tresoutput.value:
        #     if isinstance(x, np.float64):
        #         TRES.append(float(x))
        # print(TRES)
        # define the linear time array, in years
        self.timevector.value = np.linspace(0, model.surfaceplant.plant_lifetime.value, number_of_time_steps(model))

        # Now interpolate that non-linear time array into a linear array in time with associated values.
        # times locally are in seconds, so convert to years to match the linear time array, which is in years
        times_years = times / seconds_per_year
        self.loop_hydraulics = times_years, history
        self.operating_profiles = (mstore if flow_profile is not None else None,
                                   Tinstore if temperature_profile is not None else None)
        self.Tresoutput.value = np.interp(self.timevector.value, times_years, self.Tresoutput.value)

        # Bulk sensible heat above injection temperature, using the specified reservoir
        # volume and undisturbed formation temperature at the midpoint of the target interval.
        target_depth = self.depth.quantity().to('m').magnitude
        rock_delta = formation_temperature(target_depth) - Tinstore[0]
        self.InitialReservoirHeatContent.value = self.resvol.value * self.rhorock.value * self.cprock.value * rock_delta / 1e15

        model.logger.info(f'complete {str(__class__)}: {sys._getframe().f_code.co_name}')
