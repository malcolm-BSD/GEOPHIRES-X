"""Compare GEOPHIRES calculation times for the generic EGS case at two Stehfest precisions."""

from pathlib import Path
from statistics import median

from geophires_x_client import GeophiresXClient
from geophires_x_client import ImmutableGeophiresInputParameters


def main():
    example = Path(__file__).resolve().parents[1] / "tests" / "geophires_x_tests" / "generic-egs-case.txt"
    client = GeophiresXClient(enable_caching=False)

    def calculation_seconds(precision):
        result = client.get_geophires_result(
            ImmutableGeophiresInputParameters(
                from_file_path=example, params={"Gringarten-Stehfest Precision": precision}
            )
        )
        return result.result["Simulation Metadata"]["Calculation Time"]["value"]

    samples = {8: [], 15: []}
    for precision in samples:
        calculation_seconds(precision)
    for order in [(8, 15), (15, 8)] * 3:
        for precision in order:
            samples[precision].append(calculation_seconds(precision))

    for precision, times in samples.items():
        print(f"Precision {precision}: median {median(times):.3f} s, range {min(times):.3f}–{max(times):.3f} s")
    fast = median(samples[8])
    baseline = median(samples[15])
    speedup_pct = 100 * (baseline - fast) / baseline
    print(f"Precision 8 calculation time reduction: {speedup_pct:.1f}%")
    if fast > 1.0:
        print("WARNING: Median calculation time at precision 8 exceeded 1 second.")
    if speedup_pct < 25.0:
        print("WARNING: Median calculation time reduction was below the 25% target.")


if __name__ == "__main__":
    main()
