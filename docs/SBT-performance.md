# SBT closed-loop validation and performance

Measurements use one representative 12-lateral Rice module, 60 kg/s, constant operation and a 30-year lifetime. The input deck contains the dimensions, diameters, mesh and fluid properties. Field pumping for five independently circulated modules is five times the module pumping demand. Parallel laterals within one module share a junction-to-junction pressure difference. Multiplying that pressure difference by twelve would double-count the parallel paths. [Rice input](../benchmarks/rice_sbt.txt)

## Baseline and review order

Work started on `analysis/sbt-closed-loop-hydraulics` at `5dd5ce30`. That commit contains the sealed-loop hydraulics and uses mass-weighted production mixing. Its parent `8803ac02` reproduces the reported thermal failure. The historical fork revisions `6ca3ef2` and `73c716c` were research references. This branch uses the reservoir directly for thermal validation and the existing power, heat and absorption-chiller plants for downstream checks. Combined plant type 10 was absent.

| Change | Commit |
| --- | --- |
| Signed closed-loop pressure, pumping and field scaling | `5dd5ce30` |
| Junction equilibrium, independent mixing example and Rice deck | `54e22884` |
| Sparse timestep assembly and table/history optimization | `ab3a05ee` |
| Small-system dense fallback | `1ab3ff4c` |
| Spawn workers, seeded draws, thermal reuse and CI | `c5349469` |
| Grid reuse, cooling, cache key and numerical validation | `4ffd47f6`, `f20f7130` |

Local baseline used Windows x64, Python 3.11.9, NumPy 2.4.6 and SciPy 1.17.1. NumPy reported OpenBLAS 0.3.31.188.0 and SciPy reported OpenBLAS 0.3.30, both pthreads, Haswell kernels and 12 threads by default. Single-run benchmarks requested one BLAS thread. Timings below are wall seconds.

## Thermal and hydraulic checks

For incoming mass rates `m_i`, conservation gives `sum(m_i) = m_out` and `sum(m_i cp T_i) = m_out cp T_mix`. Thus each upstream coefficient is `m_i / m_out`. For example, 15 kg/s at 40 °C and 45 kg/s at 100 °C mix to 85 °C. The downstream cell's advection rate is its own velocity divided by its length. Its implicit inflow term uses the weighted incoming temperatures at the new time level. The explicit term uses the same weights at the previous time level. Both junctions account for reversed branch flow. A uniform temperature and zero gradient can be represented by zero fluid and wall temperature offsets and zero heat pulse at every step, including both Euler endpoints.

The standalone implementation includes an area ratio in the implicit velocity coefficient. Its explicit junction RHS is assigned inside the lateral loop, so a later iteration replaces the previous contribution. Using mass rates directly avoids this ambiguity when stem and lateral diameters differ. [Standalone SBT, lines 1328–1333](https://github.com/NatLabRockies/SBT/blob/1e3e0ff6/SBT.py#L1328-L1333)

| Full Rice run | Historical year 30 | Corrected year 30 |
| --- | ---: | ---: |
| Uniform 22 °C, unequal diameters | 81.158383 °C | 22.000000 °C |
| Uniform 22 °C, equal diameters | 22.000000 °C | 22.000000 °C |
| Surface 22 °C, 30 °C/km, injection 70 °C | 428.122646 °C | 109.199852 °C |

The corrected gradient trajectory spans 22.0000–129.9786 °C. The deepest initial rock is 187 °C. For every native step the independent energy check integrates pulse times element length, fluid storage change and the enthalpy difference between inlet and outlet cell. It uses the inlet half-cell from the boundary equation. Maximum module imbalance was 4.49 × 10⁻⁷ W. The surface-reported extrapolated outlet and the control-volume outlet have different locations.

Pumping tests cover laminar and turbulent friction, signed gravity, a naturally circulating loop, lateral reversal, parallel pressure balance, a prescribed shut-in/restart, paired independent modules and annual net electricity. Pressure head includes the two stems, junction connections, one parallel path and the specified surface equipment drop. Pump demand clips the signed loop head at zero and converts module volumetric flow and head to MW using pump efficiency. [Hydraulic tests](../tests/geophires_x_tests/test_sbt_hydraulics.py)

## Solver performance and equivalence

With 330 Rice elements there are 990 unknowns. The first measured matrix had 2,650 nonzeros. Four later samples had 2,698 each. The active thermal neighbours and upwind connections determine the count. The solver constructs coefficient indices and values, converts COO to CSC, orders and factors with SciPy SuperLU, solves, and checks a componentwise backward residual. Timings include these operations and fresh numeric factors for each step. The dense option uses NumPy LU. Auto selects sparse at 96 or more elements (288 unknowns) and less than 20% coefficient density. The low-temperature example has 104 elements and benefits from this choice with the default threaded BLAS. The size crossover was measured on one host. A Windows sweep at 0.1%, 10%, 50% and 100% thermal-response-block density favoured dense at 64 elements for the first three densities. Sparse won all four at 128 and 330 elements. For a fully populated response block at 330 elements, the full assembly, solve and residual took median 87.62 ms dense and 39.09 ms sparse. The 20% guard refers to the entire three-equation matrix.

| Environment | Full model dense → sparse, s | All linear steps dense → sparse, s |
| --- | ---: | ---: |
| Local Windows x64 | 6.169 → 2.941 | 3.409 → 0.243 |
| Hosted Windows x64 | 3.267 → 1.429 | 1.952 → 0.146 |
| Hosted Linux x64 | 4.524 → 2.128 | 2.589 → 0.216 |
| Hosted macOS arm64 | 4.956 → 1.718 | 3.513 → 0.210 |

Hosted values are single runs, including the full 30-year trajectory on each platform. The local sparse/dense maximum differences were 9.81 × 10⁻¹³ °C at the outlet, 1.01 × 10⁻¹⁰ °C across native element temperatures, 1.48 × 10⁻⁹ W/m in pulses and 2.40 × 10⁻¹⁰ kPa in pressure. Annual pumping electricity matched exactly. Maximum annual heat difference was 3.87 × 10⁻⁷ kWh. NPV differed by 1.42 × 10⁻¹⁴ MUSD. The hot bundled example's outlet differed by at most 1.18 × 10⁻¹¹ °C and annual extracted heat by 4.71 × 10⁻⁶ kWh. [Hosted validation](https://github.com/malcolm-BSD/GEOPHIRES-X/actions/runs/47718665714)

The low-temperature EavorLoop now balances the branch pressure differences on the fluid temperatures solved for each timestep. Its current pulse and historical pulses use the same unit-step response. The supercritical ORC computes annual electricity and pumping on elapsed native time, including startup. At the highest accuracy setting the logarithmic grid has 296 intervals, with additional startup and calendar-year boundaries. The standard example regression compares the entire parsed report with a frozen file. The independent regression also checks pump work from pressure head, gross output from water availability, net kWh, BICYCLE cost recovery, and four versus eight reporting samples per year. [Independent low-temperature checks](../tests/geophires_x_tests/test_sbt_low_temperature.py)

On the low-temperature deck's original 250 m spatial discretization, the 345-, 641- and 1,233-point time grids produced 558,719.78, 559,286.91 and 559,640.79 lifetime net kWh. Their BICYCLE prices were 18,274.06, 18,251.97 and 18,238.47 cents/kWh. Across these refinements, the acceptance limits were 0.5% for lifetime energy and price, 1% for each calendar year's net energy and 0.05 °C for each year-end outlet temperature. The original upstream report gave 546,205.73 kWh and 18,368.74 cents/kWh. Replaying its code and deck reproduced the original parsed report. [Original upstream reference](https://github.com/NatLabRockies/GEOPHIRES-X/blob/8803ac0250e763fa504e21a88a7ab1a4ea58e082/tests/examples/example_SBT_Lo_T.out)

At accuracy level 5 the startup grid resolves advection of the initial fluid column and changes in branch buoyancy. The hot example's estimated buoyancy feedback time is 28.6 s. The first time step is 6.25 s on the original mesh and 1.5625 s with four cells per segment. On the horizontal U-loop there is no lateral buoyancy gradient, and the production-cell transit time sets the early grid. Tests of time resolution must refine the initial 10,000 s as well as the subsequent logarithmic intervals. Spatial checks subdivide the existing centerlines so they preserve well depths, bends and drilling lengths.

Run the independent energy and price checks on either example with the benchmark below. Each command starts from the checked-in input deck. The refinement flags subdivide its solver time grid and existing pipe segments. The JSON includes annual energy, pumping, year-end outlet temperatures, discounted cost, discounted energy and reconstructed price. A full high-temperature mesh study can take hours. The `--compare` command checks every simulated year as well as lifetime energy and price.

```shell
python benchmarks/sbt_example_convergence.py Hi_T --output hot-default.json
python benchmarks/sbt_example_convergence.py Hi_T --temporal 2 --compare hot-default.json --output hot-time.json
python benchmarks/sbt_example_convergence.py ULoop --output uloop-default.json
python benchmarks/sbt_example_convergence.py ULoop --spatial 2 --compare uloop-default.json --output uloop-space.json
```

To reproduce the original numerical mesh, pass `--cells-per-segment 1` on either example. This changes the benchmark run without editing its input file.

The industrial heat plant integrates delivered heat and pumping over native calendar-year intervals and uses the native peak for plant sizing. Heat extracted from the circulating fluid is signed. Delivered heat is zero while the outlet is colder than the inlet. Nearby source elements retain the finite-line integral throughout the simulation, including after the diffusion front has passed the neighboring pipe.

`SBT Pipe Segment Subdivisions` controls how many cells represent each straight pipe segment in the U-loop and EavorLoop solvers. The default is one. Increasing the subdivision count preserves the physical route, drilled lengths and junctions. This permits spatial convergence checks on the same project even when changing the wireframe's `Discretization Length` would move a bend.

The upstream control at `8803ac02` reproduced $50.81/MMBtu for U-loop heat and 17.92 cents/kWh for high-temperature electricity. With one, two and four cells per drawn pipe segment, the corrected U-loop produced $65.43, $65.65 and $65.75/MMBtu. Across these runs the largest annual energy difference was 0.126%. An eight-cell startup check gave a peak of 87.55 °C, compared with 84.80, 86.28 and 87.10 °C on the three coarser meshes. The short peak affects capacity cost. The example uses two cells per segment.

With one cell per segment the high-temperature example produced 24.60 cents/kWh. With two cells the production run gave 24.69 cents/kWh and changed a year-end outlet temperature by 0.192 °C. Holding startup times fixed during the next spatial refinement gave 24.72 cents/kWh at four cells and a maximum 0.074 °C difference from two cells. Both temperature differences exceed the 0.05 °C year-end criterion. The example retains its original spatial resolution. The finer meshes can be run separately with `--cells-per-segment`. Produced fluid also exceeds the temperature range of the built-in ORC utilization correlation.

For the SBT loop the reported reservoir heat content is a bulk heat-in-place estimate in PJ. It uses the specified rock volume, density and heat capacity, the undisturbed formation temperature at the representative lateral depth, and the initial injection temperature as the reference. The U-loop uses the depth of its horizontal laterals. The EavorLoop uses the midpoint between junction and endpoint depths. Annual net extracted heat reduces that inventory.

Step replay for 8, 32, 64, 128 and 330 elements gave dense/sparse milliseconds of 0.082/0.284, 0.154/0.319, 0.416/0.374, 2.637/0.574 and 24.623/1.867. Accuracy-5 cylinder table replay on Windows took a median 1,178 ms before and 28.3 ms after, with identical values. Full tables are tested at all five accuracy levels. A 330-element, four-neighbour history-index replay reduced median lookup time from 5.63 to 0.78 ms and traced peak allocations from 3.93 to 1.21 MiB. The optimized geometry setup also removes a duplicate pairwise distance calculation and retains stable distance ordering. Finite line-source history now gathers precomputed quadrature distances by neighbour rank and historical timestep. Distance reuse has an 8 MiB limit with an on-demand fallback for large grids. The Rice and hot-example native histories and downstream results matched exactly before and after this change. The low-temperature case matched its independently captured corrected dense trajectory. A local profiled dense Rice run spent 6.11 s in dense solving and 4.61 s in water property calls. Profiled and uninstrumented times are separate measurements.

### Coupled solver on the ordinary example decks

The example regression accepts a high-temperature electricity breakeven price from 23.15 through 24.60 cents/kWh at the report's two-decimal precision. The ordinary calculation of 24.59645 cents/kWh falls inside this interval. The mesh benchmark separately measures how outlet temperature, annual energy and price change under refinement.

During the first 30 steps of the high-temperature example, the coupled solver evaluated 441 trial flow splits. Direct CoolProp density and viscosity evaluations took 15.2 of the 21.2 profiled seconds. The solver now interpolates trial values on each pipe cell's pressure isobar using four temperatures spaced 0.25 K apart. It checks the accepted flow split against direct CoolProp properties at the calculated fluid temperatures and repeats the solve with direct properties when the mass-flow residual exceeds the original tolerance.

For historical heat pulses, the solver evaluates the finite-line and point-source responses at knots spaced 0.005 apart in log age. It combines signed heat-rate changes with cubic interpolation weights when they share the same knots and interacting pipe pairs. Each pulse retains its individual diffusion cutoff. The current timestep uses the direct response. Tests compare the grouped history with direct summation across cutoff crossings and exercise the hydraulic correction with deliberately inaccurate trial properties.

Fresh public-client runs on Windows with the workstation's default OpenBLAS settings recorded these calculation times. The input decks use their normal spatial resolution and startup time grids.

| Example | Native time points | Calculation time | Breakeven price |
| --- | ---: | ---: | ---: |
| High temperature, 30 years | 631 | 156.4 s | 24.59645 cents/kWh |
| U-loop, 40 years | 640 | 38.6 s | $65.64548/MMBtu |
| Low temperature, 30 years | 345 | 21.7 s | 18,274.06120 cents/kWh |

On the ordinary high-temperature and U-loop decks, every parsed report field matched the saved direct-property, direct-history run after excluding runtime metadata. The maximum native outlet-temperature differences were 2.4e-10 °C and 1.3e-11 °C respectively. The largest annual net-electricity difference was 0.000062 kWh. The largest annual delivered-heat difference was 0.0000026 kWh. The low-temperature run matched all parsed fields in its frozen report. Its text includes the same SBT wellbore description, 59.0 °C native peak and reporting-time label seen before optimization. The high-temperature full-report reference is the independently verified ordinary run on the original mesh (631 time points). Its reported price is 24.60 cents/kWh. The separate mesh-refinement benchmark retains its 0.05 °C year-end criterion.

### Bundled examples

Initial Windows baseline, median of three with min–max in parentheses. Cold time starts a new CLI process. Warm time starts after imports and initialization and calls the reservoir on a fresh model.

| Input | Baseline cold, s | Baseline warm, s |
| --- | ---: | ---: |
| Conventional example1 | 5.59 (5.52–5.66) | 1.64 (1.59–1.68) |
| SBT Lo T | 9.33 (8.18–9.61) | 5.07 (4.79–5.26) |
| SBT Hi T | 27.57 (24.90–32.08) | 24.06 (22.02–24.84) |

The last paired measurement alternated the starting revision and final solver after the local full suite had finished. Each entry is a median of three with min?max wall seconds. The conventional control also improved, so the SBT numbers include machine timing variability. With overlapping benchmarks an earlier series measured Hi T warm at 27.15 s before and 33.11 s after. Neither series should be treated as a platform-wide speed guarantee.

| Input | Cold before | Cold after | Warm before | Warm after |
| --- | ---: | ---: | ---: | ---: |
| Conventional example1 | 13.03 (12.99?14.50) | 11.08 (10.48?11.08) | 3.26 (3.07?3.44) | 2.96 (2.36?3.25) |
| SBT Lo T | 19.57 (18.15?20.81) | 12.75 (12.31?15.16) | 10.19 (9.92?15.50) | 4.91 (4.61?6.45) |
| SBT Hi T | 63.85 (56.58?76.09) | 34.61 (28.08?35.64) | 51.12 (46.82?55.74) | 26.02 (21.55?28.79) |

On the final code, single hosted Rice runs took 5.706/2.670 s dense/sparse on Windows x64, 3.431/1.500 s on Linux x64 and 3.343/1.261 s on macOS arm64. Each runner passed 18 targeted tests and 10 subtests. [Final three-platform validation](https://github.com/malcolm-BSD/GEOPHIRES-X/actions/runs/47723703861) · [Full repository build at 5f426837](https://github.com/malcolm-BSD/GEOPHIRES-X/actions/runs/47723703821)

## Monte Carlo

Each spawned worker calls the built-in GEOPHIRES model in process, using a fresh model, private files and restored process state for each draw. External scripts still execute as child processes. The collector consumes completed output and writes case rows in ID order. A draw's RNG uses the batch seed and case ID. Retries repeat the same draw. `SEED`, `RETRIES` and `MC_DIAGNOSTICS_FILE` are optional settings. Diagnostics record IDs, validity, errors, actual reservoir solves and completed economic evaluations.

Within a batch, eligible fixed-operation SBT cases key the cache on resolved geometry, reservoir and well inputs, fluid and rock properties, surface pump efficiency, lifetime, reporting grid, and prescribed profile contents. A formula linking price to flow changes the key. Unknown dependencies, dispatch/weather configurations and unsupported plant types bypass reuse. Each restored case owns its arrays. Workers claim each missing physical key before solving. Distinct keys that hash to the same slot can solve concurrently. A slot condition protects lookup and publication and wakes workers waiting for a matching key. At most 32 slots hold 8 MiB each. `GEOPHIRES_MC_THERMAL_CACHE=0` disables reuse. `GEOPHIRES_MONTE_CARLO_MAX_WORKERS` controls processes independently of explicit BLAS thread settings.

Windows measurements used seed 25993. Price-only sampled starting heat sale price. Mixed sampled price and flow. Geometry sampled junction depth. The benchmark sampled summed process-tree RSS every 100 ms, which can count shared pages more than once. Range is min–max. Some studies overlapped other work.

| Ensemble | Workers × BLAS | Valid | Thermal solves | Wall median (range), s | Valid cases/h at median | Peak tree RSS range, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Price, cached, 3 runs | 4 × 1 | 500 | 1 | 33.90 (33.25–38.34) | 53,090 | 1,294–1,309 |
| Price, cached after finite-line change, 3 runs under load | 4 ? 1 | 500 | 1 | 58.32 (49.65?61.22) | 30,865 | 1,295?1,319 |
| Price, uncached, 1 run | 4 × 1 | 500 | 500 | 946.08 | 1,903 | 1,301 |
| Mixed, cached, 3 runs | 2 × 1 | 8 | 8 | 48.50 (48.18–60.55) | 594 | 756–758 |
| Geometry, cached, 3 runs | 2 × 1 | 8 | 8 | 76.76 (64.83–76.76) | 375 | 752–770 |

All 500 ordered output rows and inputs matched between cached and uncached runs, SHA-256 `7671233a700fae2e297c44c35f17b972ae7acc33cd2e50b4aa7b99e59dcde098`. A separate instrumented run recorded one solve, 500 economic evaluations and the same hash in 38.95 s. All three final cached runs also recorded 500 economic evaluations and the same hash. A separate fresh wheel installation reproduced that hash through the public Python client, recording one solve and 500 economic evaluations. Independent uncached mixed and geometry runs took 34.44 and 29.23 s respectively. Both had eight solves, eight economic evaluations and identical case rows to their cached counterparts. Thus these studies demonstrate correct misses, with no measured reuse benefit. Eight price-only draws at 1 × 1, 2 × 1 and 2 × 2 gave median times of 26.01, 26.44 and 26.35 s respectively and identical rows. The 500-case throughput measurements are local Windows measurements.

## Reproduction

Run from the repository root in a writable checkout. Python 3.11 is used in the three-platform validation job. `psutil` is needed only by the process-tree benchmark. Use an absolute path for a normal CLI input/output deck because GEOPHIRES changes the working directory during execution.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install -e . pytest psutil Jinja2
$env:MPLBACKEND='Agg'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:CI='true'
$out = Join-Path $env:TEMP 'geophires-sbt-study'
New-Item -ItemType Directory -Force $out | Out-Null
$env:GEOPHIRES_SBT_SOLVER='dense'
python benchmarks/sbt_compare.py benchmarks/rice_sbt.txt "$out/dense.npz" --rice-energy
python benchmarks/sbt_compare.py benchmarks/rice_sbt.txt "$out/equilibrium.npz" --rice-equilibrium
$env:GEOPHIRES_SBT_SOLVER='sparse'
python benchmarks/sbt_compare.py benchmarks/rice_sbt.txt "$out/sparse.npz" --compare "$out/dense.npz" --rice-energy --matrix-stats
$env:GEOPHIRES_SBT_SOLVER='auto'
python -m geophires_x (Resolve-Path benchmarks/rice_sbt.txt).Path "$out/rice.out"
python benchmarks/sbt_times.py tests/examples/example1.txt tests/examples/example_SBT_Lo_T.txt tests/examples/example_SBT_Hi_T.txt --repeat 3
python benchmarks/sbt_kernels.py
python benchmarks/sbt_batch.py "$out/price" --cases 500 --workers 4 --blas 1 --repeat 3
python benchmarks/sbt_batch.py "$out/price-independent" --cases 500 --workers 4 --blas 1 --repeat 1 --uncached
foreach ($study in @('mixed','geometry')) {
    python benchmarks/sbt_batch.py "$out/$study" --ensemble $study --cases 8 --workers 2 --blas 1 --repeat 3
    python benchmarks/sbt_batch.py "$out/$study-independent" --ensemble $study --cases 8 --workers 2 --blas 1 --repeat 1 --uncached
}
python -m pytest -q tests
```

**Linux or macOS**

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -e . pytest psutil Jinja2
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 CI=true
out="$(mktemp -d)"
GEOPHIRES_SBT_SOLVER=dense python benchmarks/sbt_compare.py benchmarks/rice_sbt.txt "$out/dense.npz" --rice-energy
GEOPHIRES_SBT_SOLVER=dense python benchmarks/sbt_compare.py benchmarks/rice_sbt.txt "$out/equilibrium.npz" --rice-equilibrium
GEOPHIRES_SBT_SOLVER=sparse python benchmarks/sbt_compare.py benchmarks/rice_sbt.txt "$out/sparse.npz" --compare "$out/dense.npz" --rice-energy --matrix-stats
export GEOPHIRES_SBT_SOLVER=auto
python -m geophires_x "$PWD/benchmarks/rice_sbt.txt" "$out/rice.out"
python benchmarks/sbt_times.py tests/examples/example1.txt tests/examples/example_SBT_Lo_T.txt tests/examples/example_SBT_Hi_T.txt --repeat 3
python benchmarks/sbt_kernels.py
python benchmarks/sbt_batch.py "$out/price" --cases 500 --workers 4 --blas 1 --repeat 3
python benchmarks/sbt_batch.py "$out/price-independent" --cases 500 --workers 4 --blas 1 --repeat 1 --uncached
for study in mixed geometry; do
    python benchmarks/sbt_batch.py "$out/$study" --ensemble "$study" --cases 8 --workers 2 --blas 1 --repeat 3
    python benchmarks/sbt_batch.py "$out/$study-independent" --ensemble "$study" --cases 8 --workers 2 --blas 1 --repeat 1 --uncached
done
python -m pytest -q tests
```

The batch benchmark creates a settings file, per-case diagnostics, regular text/JSON reports and a metrics JSON for each run. To invoke the Python entry point against those same files, save the following as a script in the repository root and run `python run_batch.py PATH_TO_PRICE_RUN_DIRECTORY`, for example with the directory ending in `price/0`. Set `GEOPHIRES_MONTE_CARLO_MAX_WORKERS` in the environment for the desired process count.

```python
import sys
from pathlib import Path
from geophires_monte_carlo import GeophiresMonteCarloClient, MonteCarloRequest, SimulationProgram

if __name__ == '__main__':
    run = Path(sys.argv[1]).resolve()
    request = MonteCarloRequest(SimulationProgram.GEOPHIRES, Path('benchmarks/rice_sbt.txt').resolve(),
                                run / 'settings.txt', run / 'python-report.txt')
    result = GeophiresMonteCarloClient().get_monte_carlo_result(request)
    print(result.output_file_path)
```

To time the baseline with the same interpreter, create a second checkout with `git worktree add --detach ../sbt-baseline 5dd5ce30`. Set `$env:PYTHONPATH=(Resolve-Path ../sbt-baseline/src).Path` in PowerShell or `export PYTHONPATH="$(cd ../sbt-baseline/src && pwd)"` in a POSIX shell, then rerun the same `sbt_times.py` command. Use `54e22884` for the corrected dense reference. With the source at `8803ac02`, the same `--rice-equilibrium` command prints both historical year-30 outlets and fails the 22 ?C assertion as expected. Record machine and libraries with `python -c "import platform, numpy, scipy; from threadpoolctl import threadpool_info; print(platform.platform(), platform.python_version(), numpy.__version__, scipy.__version__, threadpool_info())"`.

Water-property evaluations and long pulse histories remain candidates for profiling. JIT compilation or GPU kernels would warrant experiments only where profiles show sufficient compute time relative to compilation and transfers. Surrogates, time-grid changes and inverse-Laplace substitutions would require new accuracy and physical validation against the corrected dense trajectories.
