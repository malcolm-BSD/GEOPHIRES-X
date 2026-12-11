# Campus heating and absorption cooling

Use End-Use Option 2 and Power Plant Type 10 with the native project economics. Heat Allocation to Chiller accepts 0 to 100 percent and defaults to 50. The allocation stays constant unless hourly dispatch is configured to follow both thermal demands.

At each modeled time point, the chiller receives the specified share of extracted heat and direct heating receives the remainder. Direct delivery equals its allocation times End-Use Efficiency Factor. Cooling equals the chiller allocation times Absorption Chiller COP times End-Use Efficiency Factor. In BASELOAD, both annual deliveries use the existing time-series integration and Utilization Factor. The production profiles show extraction, both allocations, and both useful products in MW and GWh/year.

Set Starting and Ending Heat Sale Price and Starting and Ending Cooling Sale Price in dollars per kWh. Use the same starting and ending price for a fixed tariff or avoided purchase cost. Each operating year earns the two tariffs on useful deliveries. The cash flow charges common exploration, wells, gathering, and pumping once. The existing thermal equipment correlation applies to the peak heat handled by both branches, including heat supplied to the chiller. Incremental chiller capital and maintenance costs follow the installed cooling capacity unless entered explicitly. For the reported product levelized costs, project costs are allocated in proportion to each branch's share of geothermal heat. Select Economic Model 5 to finance both products through SAM Single Owner.

The single-lateral tabulated AGS surface plant supports heat or electricity as its product. Select a reservoir and surface plant that support the combined split when modeling a heating and cooling project. S-DAC-GT requires on-site electricity generation for its capture process, so thermal-only inputs with capture enabled raise an input error.

In the campus example, 60% of the heat drives a chiller with a COP of 0.70. Year one supplies 32.3328 GWh of heating and 33.9494 GWh of cooling. At $40/MWh and $60/MWh the combined gross value is approximately $3.33 million. The revenue and cash flow profile lists the two revenue streams and project expenses.

Run the example from the repository root with GEOPHIRES-X installed. Supply absolute paths to the simulator module. In PowerShell:

~~~powershell
python -m geophires_x.GEOPHIRESv3 (Resolve-Path tests/examples/example_campus_heating_cooling.txt) "$PWD/campus.out"
~~~

## Hourly dispatch

Set `Operating Mode` to `Dispatchable`. Choose `Annual Heat Demand` or `Annual Cooling Demand` as the `Dispatch Demand Source`. With the default fixed allocation, that load controls well flow. Supply the other profile to limit sales of the coproduct to the hourly demand for it. Without the second profile, the model assumes the entire coproduct can be sold. Heat allocated to the chiller earns cooling revenue only. Pumping is charged once on actual operation.

For all dispatch plants, demand is an hourly cycle. Each supplied profile repeats independently, in chronological order, up to the last hour of the project. A two-year file used in a five-year project supplies years 1, 2, 1, 2, 1. A seven-hour cycle continues across year boundaries. Longer files are truncated. GEOPHIRES uses 8,760 hours per operating year. For time-value inputs sampled less frequently, the hourly interpolation starts at the first sample and holds the last value for one typical sampling interval (the median timestamp spacing).

In a combined DISPATCH project, both demand inputs are enabled. With fixed allocation, supply the priority profile and optionally the other profile to cap coproduct sales. Turning on `Dispatch Follow Both Thermal Demands` requires both profiles and disables `Heat Allocation to Chiller`. Select heating or cooling in `Dispatch Demand Source` to choose which load gets served first during a shortage.

A campus paying production royalties on both products should select `Royalty Revenue Basis, All energy sales`. The default electricity basis yields zero production royalties on this thermal-only plant, even with a positive royalty rate.

The hourly report covers the selected analysis years. Reservoir operation and project economics cover the full lifetime. Hourly deliveries determine revenue and production royalties at the applicable operating-year prices and royalty rates. With a fixed allocation, the geothermal heat split allocates shared costs. Each product's metered deliveries determine its levelized cost. Combined dispatch supports the native FCR, Standardized Levelized Cost, and BICYCLE models, as well as SAM Single Owner.

The [dispatch campus input](../tests/examples/example_campus_heating_cooling_dispatch.txt) follows both loads and pays a 4% royalty on both sales streams. Nine production and nine injection wells cover the coincident hourly peaks. The example preserves the Houston heat profile and scales the Houston cooling profile by 659600/657756. Each of the three operating years delivers 96.655 GWh of heating and 193.310 GWh of cooling. Run it from the repository root in PowerShell.

~~~powershell
python -m geophires_x.GEOPHIRESv3 (Resolve-Path tests/examples/example_campus_heating_cooling_dispatch.txt) "$PWD/campus-dispatch.out"
~~~

### Following both loads

Set `Dispatch Follow Both Thermal Demands, True` and supply both demand profiles. The controller requests enough thermal power for both hourly loads. During a shortage, the load selected by `Dispatch Demand Source` receives heat first. The other load can still run in hours when the priority load is zero. With this control enabled, the hourly split replaces `Heat Allocation to Chiller`. The chiller is sized for peak cooling demand up to the wellfield's design capacity for cooling. Levelized costs use the two branches' actual thermal inputs, weighted using the selected economic model.

### Storage and advanced absorption cooling

`TESS Enabled, True` places the hot-water tank between the wellfield and the two campus loads. The temperature-band or moving-average controller charges the tank. Each hour the model discharges available heat to the plant, applies the configured split or load priority, then accounts for geothermal charging and tank losses. Under moving-average control, the charge schedule uses the thermal load estimated at the tank target temperature. Deliveries use the actual tank temperature at the start of the hour. Charging never generates campus sales.

`Use Advanced Absorption Chiller, True` enables the existing catalog-based hourly chiller calculation, with or without storage. It uses the available generator heat, temperatures, part-load limits, and a bank sized at design. A supplied generator temperature profile overrides the well or tank temperature. Chiller pump electricity uses the configured chilled-water temperature difference, pump head, and pump efficiency. It is included once in purchased pumping electricity. Fixed COP remains the default.

The hourly dispatch profile for these configurations includes the well heat extracted, heat allocated to direct heating, chiller driving heat, and each product's deliveries. Advanced runs also report chiller pump power. In the [two-year storage example](../tests/examples/campus_dispatch/heat_priority_storage.txt), one year of each demand series repeats, heating takes priority, and the hourly report covers operating year 2.

~~~powershell
python -m geophires_x.GEOPHIRESv3 (Resolve-Path tests/examples/campus_dispatch/heat_priority_storage.txt) "$PWD/campus-storage.out"
~~~

### Dispatch royalties and energy purchases

Native dispatch economics apply production royalties to metered sales. CHP earns heat and electricity royalties according to the contract election. When electricity controls a CHP cycle fed by storage, recoverable heat is produced when the tank discharges. A standalone chiller earns cooling revenue, and a heat pump earns heat revenue. For direct-use projects the project cash flow includes well pumping and, where applicable, heat-pump electricity, chilled-water pumping, and district boiler fuel. Electric plants and CHP deduct on-site pumping before metering exports and pay for grid imports at the purchase tariff. A royalty schedule applies the rate for the operating year in which the energy is sold.

### SAM financing with thermal storage

Select `Economic Model, 5` for combined projects in BASELOAD or DISPATCH. SAM Single Owner receives separate annual heat and cooling sales, their production royalties, and electricity purchases for pumping. Elected production credits are separate from sale prices. Both products share one financed project cash flow. With fixed allocation, the geothermal heat split assigns the present value of project costs to heating and cooling. With hourly allocation, the split uses the nominally discounted heat actually sent to each use. Each allocated cost is divided by the discounted deliveries of its product.

The [cooling-priority SAM campus](../tests/examples/campus_dispatch/cooling_priority_storage_sam.txt) uses a temperature-controlled hot-water tank, an advanced absorption chiller, two construction years, and two operating years. Its year-two report covers 8,760 hours. Charging the tank earns no thermal sales revenue.

~~~powershell
python -m geophires_x.GEOPHIRESv3 (Resolve-Path tests/examples/campus_dispatch/cooling_priority_storage_sam.txt) "$PWD/campus-storage-sam.out"
~~~
