"""Build the method-by-period table used by create_heatmap.py.

Reads the classified publication table produced by
ai_method_classification/classify_ai_methods.py and writes a workbook with
two sheets:

- "Data":    the classified publication table (unchanged);
- "Heatmap": number of publications per AI method and publication period
             (2005-2009, 2010-2014, 2015-2019, 2020-2025), limited to the
             25 methods with the highest total within these periods.

Records from 2026 are not included because the database was accessed before
the end of that publication year.
"""
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "output"
    / "ai_method_classification"
    / "WoS_ai_methods_classified.xlsx"
)

OUTPUT_FILE = Path(__file__).resolve().parent / "input" / "WoS_ai_methods_classified.xlsx"

PERIODS = {
    "2005-2009": (2005, 2009),
    "2010-2014": (2010, 2014),
    "2015-2019": (2015, 2019),
    "2020-2025": (2020, 2025),
}

TOP_N = 25


def main() -> None:
    df = pd.read_excel(INPUT_FILE)
    detected = df[df["AI Method Detected"] == 1]

    rows = []
    for _, record in detected.iterrows():
        year = int(record["Publication Year"])
        for method in str(record["AI Methods"]).split(";"):
            method = method.strip()
            if method:
                rows.append((method, year))

    long = pd.DataFrame(rows, columns=["AI Method", "Publication Year"])

    table = {}
    for label, (start, end) in PERIODS.items():
        mask = (long["Publication Year"] >= start) & (long["Publication Year"] <= end)
        table[label] = long[mask].groupby("AI Method").size()

    table = pd.DataFrame(table).fillna(0).astype(int)
    table["Total"] = table.sum(axis=1)
    table = table.sort_values("Total", ascending=False).head(TOP_N)
    table = table.drop(columns="Total").reset_index().rename(columns={"AI Method": "Row Labels"})

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Data", index=False)
        table.to_excel(writer, sheet_name="Heatmap", index=False)

    print(f"Saved: {OUTPUT_FILE}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
