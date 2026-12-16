"""Hydraulics of one sealed SBT water loop, with parallel pipes between two junctions."""
from dataclasses import dataclass

import numpy as np
from CoolProp.CoolProp import PropsSI
from scipy.optimize import least_squares, root


def friction_drop_pa(flow, length, diameter, density, viscosity):
    """Signed Darcy-Weisbach drop. Inputs use SI units, including mass flow in kg/s."""
    reynolds = 4 * np.abs(flow) / (np.pi * viscosity * diameter)
    # Blend laminar and Haaland turbulent factors through the transition region.
    turbulent_re = np.maximum(reynolds, 2300)
    roughness_m = 1e-4  # Same absolute pipe roughness as WellBores.WellPressureDrop
    turbulent = (-1.8 * np.log10((roughness_m / (3.7 * diameter)) ** 1.11 + 6.9 / turbulent_re)) ** -2
    blend = np.clip((reynolds - 2300) / 1700, 0, 1)
    # Poiseuille form avoids division by zero at shut-in.
    laminar_drop = 128 * viscosity * length * flow / (np.pi * density * diameter ** 4)
    turbulent_drop = turbulent * 8 * length * flow * np.abs(flow) / (np.pi ** 2 * density * diameter ** 5)
    return (1 - blend) * laminar_drop + blend * turbulent_drop


def startup_time_points(flow, diameter, lengths, elevations, formation, charge_pa, thermal_density, production_cell_volume):
    """Resolve startup advection and buoyancy feedback before logarithmic time stepping."""
    if flow <= 0:
        return np.empty(0)
    # The longest legacy startup interval is 1000 s. Resolve the displacement
    # of the initial hot fluid column by at most one production cell per step.
    cell_time = production_cell_volume * thermal_density / flow
    tau = np.inf
    dz = np.diff(elevations, axis=0)
    dtemp = np.diff(formation, axis=0)
    branches = lengths.shape[1]
    if branches > 1 and np.any(dz * dtemp):
        pressure = charge_pa - 9810 * (elevations[1:] + elevations[:-1]) / 2
        temperature = (formation[1:] + formation[:-1]) / 2 + 273.15
        properties = PropsSI(['D', 'V', 'd(D)/d(T)|P'], 'T', temperature.ravel(),
                             'P', pressure.ravel(), 'Water').reshape(*lengths.shape, 3)
        density, viscosity, density_slope = np.moveaxis(properties, -1, 0)
        rate = flow / branches
        h = rate * 1e-4
        friction_slope = (friction_drop_pa(rate + h, lengths, diameter, density, viscosity)
                          - friction_drop_pa(rate - h, lengths, diameter, density, viscosity)).sum(axis=0) / (2 * h)
        # An increment of mass flow changes the fluid temperature at rate
        # -dT/ds /(rho*A). Its effect on hydrostatic head competes with friction.
        area = np.pi * diameter**2 / 4
        feedback = (9.81 * density_slope * dz * dtemp / lengths).sum(axis=0) / (thermal_density * area)
        positive = feedback > 0
        if np.any(positive):
            tau = np.min(friction_slope[positive] / feedback[positive])

    # Four steps per initial buoyancy feedback time (first legacy step 100 s).
    # Bound the duration in characteristic times to handle very fast transients.
    refinements = max(1., 1000 / cell_time, 400 / tau)
    subdivisions = 2 ** int(np.ceil(np.log2(refinements)))
    if subdivisions == 1:
        return np.empty(0)
    dt = 100 / subdivisions
    span = min(1000., 64 * tau, 64 * cell_time)
    return np.concatenate((np.arange(0, span, dt), np.arange(span, 10 * span, 10 * dt)))


@dataclass
class LoopBalance:
    branch_flows: np.ndarray
    injection_kpa: float
    production_kpa: float
    lateral_kpa: float
    gravity_kpa: float
    surface_kpa: float

    @property
    def total_kpa(self):
        return self.injection_kpa + self.production_kpa + self.lateral_kpa + self.gravity_kpa + self.surface_kpa

    def pumping_mw(self, mass_flow, inlet_density, efficiency):
        return max(0., self.total_kpa) * mass_flow / (1000 * inlet_density * efficiency)


def balance_loop(flow, length, dz, diameter, density, viscosity, n_inj, n_prod, n_branches, surface_kpa,
                 trial_flows=None):
    """Solve equal signed branch pressure differences and conserve total prescribed flow."""
    if not np.isfinite(flow) or flow < 0:
        raise ValueError('SBT loop mass flow must be finite and nonnegative')
    stems = n_inj + n_prod
    gravity = density * 9.81 * dz
    stem_friction = friction_drop_pa(flow, length[:stems], diameter[:stems], density[:stems], viscosity[:stems])
    branch_geometry = [a[stems:].reshape(n_branches, -1) for a in (length, diameter, density, viscosity)]
    branch_gravity = gravity[stems:].reshape(n_branches, -1).sum(axis=1)

    def branch_friction(flows):
        return friction_drop_pa(flows[:, None], *branch_geometry).sum(axis=1)

    branch_flows = np.full(n_branches, flow / n_branches) if trial_flows is None else trial_flows.copy()
    if flow > 0 and n_branches > 1:
        def pressure_residual(independent_flows):
            flows = np.append(independent_flows, flow - independent_flows.sum())
            head = branch_friction(flows) + branch_gravity
            return head[:-1] - head[-1]

        if np.max(np.abs(pressure_residual(branch_flows[:-1]))) > 1e-5:
            solution = root(pressure_residual, branch_flows[:-1], tol=1e-10)
            if not np.all(np.isfinite(solution.fun)) or np.max(np.abs(solution.fun)) > 0.01:
                raise ValueError('SBT parallel lateral pressure balance failed to converge within 0.01 Pa')
            branch_flows = np.append(solution.x, flow - solution.x.sum())

    # Any flowing branch gives the same total head. Report friction and gravity
    # along the highest-flow branch, including its junction connections.
    path = np.argmax(branch_flows)
    return LoopBalance(branch_flows, stem_friction[:n_inj].sum() / 1000,
                       stem_friction[n_inj:].sum() / 1000, branch_friction(branch_flows)[path] / 1000,
                       (gravity[:stems].sum() + branch_gravity[path]) / 1000, surface_kpa)


class WaterPropertyPredictor:
    """Cache cubic isobar stencils for trial iterates. Accepted states use CoolProp directly."""

    def __init__(self, pressures, temperature_range):
        self.pressure = pressures
        self.pressures, self.rows = np.unique(pressures, return_inverse=True)
        self.cell_width = 0.25  # K
        self.first = int(np.floor(min(temperature_range) / self.cell_width)) - 1
        count = int(np.ceil(max(temperature_range) / self.cell_width)) - self.first + 3
        # Very large models can use the exact solver without a property table.
        self.table = (np.full((len(self.pressures), count, 2), np.nan)
                      if len(self.pressures) * count <= 2_000_000 else None)

    def __call__(self, temperature):
        coordinates = temperature / self.cell_width
        cells = np.floor(coordinates).astype(int)
        columns = (cells - self.first)[:, None] + np.arange(-1, 3)
        inside = (columns[:, 0] >= 0) & (columns[:, -1] < self.table.shape[1])
        rows, cols = self.rows[inside, None], columns[inside]
        missing = np.isnan(self.table[rows, cols, 0])
        if missing.any():
            indices = np.unique((rows * self.table.shape[1] + cols)[missing])
            r, c = np.divmod(indices, self.table.shape[1])
            self.table[r, c] = PropsSI(['D', 'V'], 'P', self.pressures[r],
                                       'T', (self.first + c) * self.cell_width, 'Water')
        values = self.table[rows, cols]
        f = (coordinates - cells)[inside]
        weights = np.column_stack((-f*(f-1)*(f-2), 3*(f+1)*(f-1)*(f-2),
                                   -3*(f+1)*f*(f-2), (f+1)*f*(f-1))) / 6
        result = np.empty((len(temperature), 2))
        valid = np.all(np.isfinite(values) & (values > 0), axis=(1, 2))
        # Use direct properties across a phase boundary and outside the stencil domain.
        valid &= values[:, :, 0].max(axis=1) < 1.15 * values[:, :, 0].min(axis=1)
        result[np.flatnonzero(inside)[valid]] = np.einsum('ij,ijk->ik', weights[valid], values[valid])
        inside[inside] = valid
        if not inside.all():
            result[~inside] = PropsSI(['D', 'V'], 'T', temperature[~inside], 'P', self.pressure[~inside], 'Water')
        return result


def solve_coupled_flow(evaluate, guess, tolerance):
    """Balance the flow split with the thermal solution at the same time level.

    Return the last evaluated residual and state so the caller can subdivide an
    unresolved interval without committing its heat pulse.
    """
    residual, solution, balance = evaluate(guess)
    if not residual.size or np.max(np.abs(residual)) <= tolerance:
        return residual, solution, balance

    # A damped fixed-point step is cheap for many laterals and can stay on the
    # previous flow branch when a full pressure correction overshoots.
    if len(guess) > 1:
        damping = 1.
        for _ in range(12):
            trial = guess - damping * residual
            updated, trial_solution, trial_balance = evaluate(trial)
            if np.max(np.abs(updated)) >= np.max(np.abs(residual)):
                damping *= 0.5
                if damping < 1/16:
                    break
                continue
            guess, residual = trial, updated
            if np.max(np.abs(residual)) <= tolerance:
                return residual, trial_solution, trial_balance

    def mismatch(q):
        return evaluate(q)[0]

    coupled = root(mismatch, guess, tol=1e-9, options={"eps": 1e-12, "maxfev": 6 * (len(guess) + 1)} if len(guess) > 1 else {})
    residual, solution, balance = evaluate(coupled.x)
    if np.all(np.isfinite(residual)) and np.max(np.abs(residual)) <= tolerance:
        return residual, solution, balance

    if len(guess) > 1:
        # Subdivide a stiff network step instead of repeatedly differencing a
        # full thermal solution for every lateral in a failed Newton iteration.
        return residual, solution, balance
    coupled = least_squares(mismatch, guess, jac="3-point", ftol=1e-12, gtol=1e-12, xtol=1e-12)
    return evaluate(coupled.x)


def upstream_weights(n_inj, n_prod, n_lateral, branch_flows, flow):
    """Upwind thermal mixing at both junctions, including lateral cross-flow."""
    n_stem = n_inj + n_prod
    starts = n_stem + np.arange(len(branch_flows)) * n_lateral
    ends = starts + n_lateral - 1
    n = n_stem + len(branch_flows) * n_lateral
    weights = np.eye(n, k=-1)
    forward = branch_flows >= 0
    # When the loop is shut in all velocities vanish.
    if flow == 0:
        return weights
    total_forward = branch_flows[forward].sum()
    downstream_mix = np.zeros(n)
    downstream_mix[ends[forward]] = branch_flows[forward] / total_forward
    upstream_mix = np.zeros(n)
    upstream_mix[n_inj - 1] = flow / total_forward
    upstream_mix[starts[~forward]] = -branch_flows[~forward] / total_forward
    weights[n_inj] = downstream_mix
    weights[starts[forward]] = upstream_mix
    for start, end in zip(starts[~forward], ends[~forward]):
        rows = np.arange(start, end)
        weights[rows, rows - 1] = 0
        weights[rows, rows + 1] = 1
        weights[end] = downstream_mix
    return weights
