#! python
# -*- coding: utf-8 -*-

import logging
import logging.config
import math
import os
import sys
from pathlib import Path

from geophires_x.Dispatch import build_dispatch_summary_json
from geophires_x.DispatchReporting import build_dispatch_profile_json
from geophires_x.OutputsUtils import HEAT_PRICE_UNAVAILABLE_REASON
import geophires_x.Model as Model
import geophires_x.OptionList as OptionList


def main(enable_geophires_logging_config=True):
    """
    This is the main function for the GEOPHIRESv3 model.  It is called when the user runs the model from the command
    line.  It is also called by the GUI when the user clicks the "Run Model" button.
    :param enable_geophires_logging_config: If True, the logging.conf file will be used to configure logging.  If False,
    logging will be configured in the Model class.
    :return: None
    """
    original_cwd: Path = Path.cwd().absolute()
    default_outputfile = Path(original_cwd, 'HDR.out')

    # Resolve the default output path before changing directories so all subsequent
    # reads and writes refer to the same file regardless of the process cwd.
    if len(sys.argv) <= 2:
        sys.argv.append(str(default_outputfile))

    # set the starting directory to be the directory that this file is in
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if enable_geophires_logging_config:
        # set up logging.
        logging.config.fileConfig('logging.conf')

    logger = logging.getLogger('root')
    logger.info(f'Init {str(__name__)}')

    # initiate the entire model
    model = Model.Model(enable_geophires_logging_config=enable_geophires_logging_config)

    # read the parameters that apply to the model
    model.read_parameters(default_output_path=original_cwd)

    # Calculate the entire model
    model.Calculate()

    # write the outputs, if requested
    model.outputs.PrintOutputs(model)
    # Keep using the path captured by the Outputs instance. sys.argv is process-global
    # and may be restored or changed by an embedding client while a run is finishing.
    outputfile = Path(model.outputs.output_file)

    # write the outputs as JSON
    import jsons, json

    jsons.suppress_warnings(True)
    json_resrv = jsons.dumps(model.reserv.OutputParameterDict, indent=4, sort_keys=True, supress_warnings=True)
    json_wells = jsons.dumps(model.wellbores.OutputParameterDict, indent=4, sort_keys=True, supress_warnings=True)
    json_surfaceplant = jsons.dumps(
        model.surfaceplant.OutputParameterDict, indent=4, sort_keys=True, supress_warnings=True
    )
    json_economics = jsons.dumps(model.economics.OutputParameterDict, indent=4, sort_keys=True, supress_warnings=True)
    economics_output = json.loads(json_economics)
    if math.isnan(model.economics.LCOH.value):
        for name in (
            "LCOH", "XLCOH_Market", "XLCOH_MarketSocial", "VALCOH",
            "VALCOH_EnergyAdjustment", "VALCOH_CapacityAdjustment", "VALCOH_FlexibilityAdjustment",
        ):
            output = economics_output.get(name)
            if output is not None and isinstance(output.get("value"), float) and math.isnan(output["value"]):
                output["value"] = None
                output["availability"] = HEAT_PRICE_UNAVAILABLE_REASON
        # S-DAC's legacy flat JSON also uses LCOH for its separate geothermal
        # supply cost. Keep an unambiguous project-price entry through that merge.
        economics_output["Project Heat Price"] = {
            "value": None,
            "unit": model.economics.LCOH.CurrentUnits.value,
            "status": "unavailable",
            "reason": "net heat output is nonpositive",
        }
    json_merged = {
        **json.loads(json_resrv),
        **json.loads(json_wells),
        **economics_output,
        **json.loads(json_surfaceplant),
    }
    if model.economics.DoAddOnCalculations.value:
        json_addons = jsons.dumps(
            model.addeconomics.OutputParameterDict, indent=4, sort_keys=True, supress_warnings=True
        )
        json_merged = {**json_merged, **json.loads(json_addons)}
    if model.economics.DoSDACGTCalculations.value:
        json_sdacgt = jsons.dumps(
            model.sdacgteconomics.OutputParameterDict, indent=4, sort_keys=True, supress_warnings=True
        )
        json_merged = {**json_merged, **json.loads(json_sdacgt)}
    dispatch_summary = build_dispatch_summary_json(model)
    if dispatch_summary is not None:
        json_merged["Dispatch Summary"] = dispatch_summary
    dispatch_profile = build_dispatch_profile_json(model)
    if dispatch_profile is not None:
        json_merged["Dispatch Profile"] = dispatch_profile

    # Extensions inherit the main economics outputs. Keep the project royalty ledger
    # when merging their separate results into the flat CLI JSON report.
    if (
        model.economics.DoAddOnCalculations.value or model.economics.DoSDACGTCalculations.value
    ) and model.economics.has_royalties:
        project_results = json.loads(json_economics)
        for output in model.economics.royalty_outputs:
            json_merged[output.Name] = project_results[output.Name]

    json_outputfile = outputfile.with_suffix('.json')
    with open(json_outputfile, 'w', encoding='UTF-8') as f:
        f.write(json.dumps(json_merged))

    # if the user has asked for it, copy the output file to the screen
    if model.outputs.printoutput.value:
        with open(outputfile, 'r', encoding='UTF-8') as f:
            content = f.readlines()  # store all output in one long list

            # Now write each line to the screen
            for line in content:
                sys.stdout.write(line)

    logger.info(f'Complete {str(__name__)}: {sys._getframe().f_code.co_name}')


if __name__ == '__main__':
    main()
