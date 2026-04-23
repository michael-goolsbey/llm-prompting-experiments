# Runs the full experiment pipeline, prints the final report, and saves it
# to the results file.

from config import RESULTS_FILE
from results import format_report
from runner import run_all

EXPECTED_RESULTS = 24   # 2 tasks × 4 techniques × 3 prompts.


def main() -> None:
    # Runs all experiment combinations and verifies the expected number of
    # results were collected.
    results = run_all()

    if len(results) != EXPECTED_RESULTS:
        raise RuntimeError(
            f"Expected {EXPECTED_RESULTS} results, got {len(results)}"
        )

    # Formats the report, prints it, and saves a copy to disk.
    report = format_report(results)

    print(report)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\nReport saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
