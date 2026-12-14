"""Check the public aggregate replay against frozen tables and figures."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures" / "camera_ready"
TOLERANCE = 1e-10


def verify_hashes():
    lines = (ROOT / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, file = line.split("  ", 1)
        path = ROOT / file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, file
    return len(lines)


def compare_csv(reference, reproduced):
    expected = pd.read_csv(reference, float_precision="round_trip")
    actual = pd.read_csv(reproduced, float_precision="round_trip")
    assert list(expected.columns) == list(actual.columns), reference.name
    assert len(expected) == len(actual), reference.name
    keys = expected.select_dtypes(exclude="number").columns.tolist()
    expected = expected.sort_values(keys).reset_index(drop=True)
    actual = actual.sort_values(keys).reset_index(drop=True)
    assert expected[keys].equals(actual[keys]), reference.name
    numeric = expected.select_dtypes(include="number").columns
    np.testing.assert_allclose(
        expected[numeric].to_numpy(), actual[numeric].to_numpy(),
        atol=TOLERANCE, rtol=1e-12, equal_nan=True, err_msg=reference.name,
    )
    finite = np.isfinite(expected[numeric]) & np.isfinite(actual[numeric])
    differences = (expected[numeric] - actual[numeric]).abs().where(finite)
    return len(expected), float(differences.max().max())


def main():
    files = verify_hashes()
    tables = sorted((ROOT / "results").glob("*.csv"))
    assert len(tables) == 14
    counts = [compare_csv(path, ROOT / "generated" / "tables" / path.name) for path in tables]
    plot_rows, plot_error = compare_csv(
        FIGURES / "PLOTTED_VALUES.csv",
        ROOT / "generated" / "camera_ready_figures" / "PLOTTED_VALUES.csv",
    )
    assert plot_rows == 136
    print(json.dumps({
        "status": "PASS",
        "files": files,
        "tables": len(tables),
        "table_rows": sum(n for n, _ in counts),
        "max_numeric_error": max(error for _, error in counts),
        "figure_plot_rows": plot_rows,
        "max_plot_error": plot_error,
    }, indent=2))


if __name__ == "__main__":
    main()
