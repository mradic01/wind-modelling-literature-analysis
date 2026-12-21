from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "WoS_classified.xlsx"

INPUT_SHEET = 0

DICTIONARY_FILE = Path(__file__).resolve().parent / "validation_metrics.json"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "output" / "tables"

CLASSIFIED_OUTPUT = (
    PROCESSED_DIR
    / "WoS_validation_metrics_classified.xlsx"
)

ANALYSIS_OUTPUT = (
    TABLES_DIR
    / "validation_metrics_analysis.xlsx"
)


# ---------------------------------------------------------------------
# COLUMN NAMES
# ---------------------------------------------------------------------

TITLE_COLUMN = "Article Title"
ABSTRACT_COLUMN = "Abstract"
AUTHOR_KEYWORDS_COLUMN = "Author Keywords"
KEYWORDS_PLUS_COLUMN = "Keywords Plus"
YEAR_COLUMN = "Publication Year"
CATEGORY_COLUMN = "Final Category"

CATEGORY_ORDER = [
    "Physics-based",
    "Statistical",
    "Machine Learning",
    "Hybrid",
    "Unclassified",
]

# Excluded records are reported but not counted in totals or shares.
EXCLUDED_CATEGORY = "Excluded"


# ---------------------------------------------------------------------
# TEXT PROCESSING
# ---------------------------------------------------------------------

def normalize_text(value: Any) -> str:
    """
    Normalize text before dictionary matching.
    """
    if pd.isna(value):
        return ""

    text = str(value).casefold()

    text = text.replace("–", "-")
    text = text.replace("—", "-")
    text = text.replace("−", "-")

    text = re.sub(r"\s+", " ", text)

    return text.strip()


def compile_phrase(phrase: str) -> re.Pattern[str]:
    """
    Compile a pattern matching a complete word or phrase.

    Word boundaries avoid matching short abbreviations such as MSE
    or MAE inside unrelated longer words. An optional trailing "s" or
    "es" accepts plural forms such as "root mean square errors",
    "RMSEs" or "positive biases".
    """
    normalized_phrase = normalize_text(phrase)

    pattern = (
        r"(?<![a-z0-9])"
        + re.escape(normalized_phrase)
        + r"(?:s|es)?(?![a-z0-9])"
    )

    return re.compile(pattern)


def combine_text_fields(row: pd.Series) -> str:
    """
    Combine all bibliographic fields used for classification.
    """
    values = [
        row.get(TITLE_COLUMN, ""),
        row.get(ABSTRACT_COLUMN, ""),
        row.get(AUTHOR_KEYWORDS_COLUMN, ""),
        row.get(KEYWORDS_PLUS_COLUMN, ""),
    ]

    return " ".join(
        normalize_text(value)
        for value in values
        if not pd.isna(value) and str(value).strip()
    )


# ---------------------------------------------------------------------
# DICTIONARY
# ---------------------------------------------------------------------

def load_dictionary() -> dict[str, dict[str, Any]]:
    """
    Load and validate the validation-metric dictionary.
    """
    if not DICTIONARY_FILE.exists():
        raise FileNotFoundError(
            "Validation metric dictionary was not found:\n"
            f"{DICTIONARY_FILE}"
        )

    try:
        with DICTIONARY_FILE.open(
            "r",
            encoding="utf-8-sig",
        ) as file:
            dictionary = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            "The validation metric dictionary is not valid JSON.\n"
            f"Line: {error.lineno}, column: {error.colno}\n"
            f"Error: {error.msg}"
        ) from error

    for metric_key, metric_data in dictionary.items():
        if "label" not in metric_data:
            raise ValueError(
                f"Metric '{metric_key}' is missing 'label'."
            )

        if "terms" not in metric_data:
            raise ValueError(
                f"Metric '{metric_key}' is missing 'terms'."
            )

        if not isinstance(metric_data["terms"], list):
            raise ValueError(
                f"Metric '{metric_key}' must contain a list of terms."
            )

        if not isinstance(metric_data.get("exclude", []), list):
            raise ValueError(
                f"Metric '{metric_key}' must contain a list of "
                "exclude phrases."
            )

    return dictionary


# ---------------------------------------------------------------------
# CLASSIFICATION
# ---------------------------------------------------------------------

def compile_term_patterns(
    dictionary: dict[str, dict[str, Any]],
) -> list[tuple[str | None, str, re.Pattern[str]]]:
    """
    Compile (metric key, term, pattern) for every dictionary term.

    Terms are ordered from longest to shortest so that longer metric
    names are matched before the shorter names they contain, e.g.
    "root mean square error" before "mean square error".

    Exclude phrases get the metric key None: they are masked like
    terms but not recorded, so "weights and biases" blocks "biases".
    """
    term_patterns = [
        (metric_key, term, compile_phrase(term))
        for metric_key, metric_data in dictionary.items()
        for term in metric_data["terms"]
    ]

    term_patterns.extend(
        (None, phrase, compile_phrase(phrase))
        for metric_data in dictionary.values()
        for phrase in metric_data.get("exclude", [])
    )

    return sorted(
        term_patterns,
        key=lambda item: len(normalize_text(item[1])),
        reverse=True,
    )


def find_matches(
    text: str,
    term_patterns: list[tuple[str | None, str, re.Pattern[str]]],
) -> dict[str, list[str]]:
    """
    Return the dictionary terms found in one publication, per metric.

    Each matched span is masked before shorter terms are searched, so
    "root mean square error" is not also counted as MSE and
    "normalized mean absolute error" is not also counted as MAE.
    """
    matches: dict[str, set[str]] = {}

    for metric_key, term, pattern in term_patterns:
        found = False

        for match in pattern.finditer(text):
            found = True
            start, end = match.span()
            text = text[:start] + "#" * (end - start) + text[end:]

        if found and metric_key is not None:
            matches.setdefault(metric_key, set()).add(term)

    return {
        metric_key: sorted(terms)
        for metric_key, terms in matches.items()
    }


def classify_publication(
    text: str,
    dictionary: dict[str, dict[str, Any]],
    term_patterns: list[tuple[str | None, str, re.Pattern[str]]],
) -> dict[str, Any]:
    """
    Detect all validation metrics mentioned in one publication.

    Classification is multi-label: one publication may contain
    RMSE, MAE and R² simultaneously.
    """
    detected_labels: list[str] = []
    detected_keys: list[str] = []
    all_matched_terms: list[str] = []

    result: dict[str, Any] = {}

    metric_matches = find_matches(
        text=text,
        term_patterns=term_patterns,
    )

    for metric_key, metric_data in dictionary.items():
        label = metric_data["label"]
        matches = metric_matches.get(metric_key, [])

        detected = bool(matches)

        if detected:
            detected_keys.append(metric_key)
            detected_labels.append(label)
            all_matched_terms.extend(matches)

        result[f"{label} Detected"] = detected
        result[f"{label} Matched Terms"] = "; ".join(matches)

    result.update(
        {
            "Validation Metric Detected": bool(detected_labels),
            "Validation Metrics": "; ".join(detected_labels),
            "Validation Metric Keys": "; ".join(detected_keys),
            "Validation Matched Terms": "; ".join(
                sorted(set(all_matched_terms))
            ),
            "Validation Metric Count": len(detected_labels),
        }
    )

    return result


# ---------------------------------------------------------------------
# DATASET VALIDATION
# ---------------------------------------------------------------------

def validate_dataset(df: pd.DataFrame) -> None:
    """
    Verify that required columns are present.
    """
    required_columns = {
        TITLE_COLUMN,
        ABSTRACT_COLUMN,
        YEAR_COLUMN,
        CATEGORY_COLUMN,
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "The input dataset is missing these columns:\n"
            f"{sorted(missing_columns)}"
        )


# ---------------------------------------------------------------------
# OUTPUT TABLES
# ---------------------------------------------------------------------

def create_overall_counts(
    classified_df: pd.DataFrame,
    dictionary: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """
    Count how many publications contain each validation metric.
    """
    rows: list[dict[str, Any]] = []

    total_publications = len(classified_df)

    for metric_data in dictionary.values():
        label = metric_data["label"]
        detected_column = f"{label} Detected"

        count = int(
            classified_df[detected_column]
            .fillna(False)
            .astype(bool)
            .sum()
        )

        rows.append(
            {
                "Validation Metric": label,
                "Document Count": count,
                "Percentage of All Publications": round(
                    100 * count / total_publications,
                    3,
                ),
            }
        )

    result = pd.DataFrame(rows)

    result = result.sort_values(
        "Document Count",
        ascending=False,
    )


    return result


def create_counts_matrix(
    classified_df: pd.DataFrame,
    dictionary: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """
    Create the Metric × Modelling Category count matrix.

    The Excluded column is shown for reference and is not part of Total.
    """
    rows: list[dict[str, Any]] = []

    for metric_data in dictionary.values():
        label = metric_data["label"]
        detected_column = f"{label} Detected"

        row: dict[str, Any] = {
            "Validation Metric": label
        }

        for category in CATEGORY_ORDER:
            category_mask = (
                classified_df[CATEGORY_COLUMN]
                .fillna("Unclassified")
                .eq(category)
            )

            metric_mask = (
                classified_df[detected_column]
                .fillna(False)
                .astype(bool)
            )

            row[category] = int(
                (category_mask & metric_mask).sum()
            )

        row["Total"] = sum(
            row[category]
            for category in CATEGORY_ORDER
        )

        row[EXCLUDED_CATEGORY] = int(
            (
                classified_df[CATEGORY_COLUMN].eq(EXCLUDED_CATEGORY)
                & classified_df[detected_column].fillna(False).astype(bool)
            ).sum()
        )

        rows.append(row)

    result = pd.DataFrame(rows)

    result = result.sort_values(
        "Total",
        ascending=False,
    )


    return result


def create_percentage_matrix(
    counts_matrix: pd.DataFrame,
    classified_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert metric counts into within-category percentages.

    Example:
    RMSE Physics-based (%) =
    Physics-based papers using RMSE /
    total Physics-based papers.
    """
    category_totals = (
        classified_df[CATEGORY_COLUMN]
        .fillna("Unclassified")
        .value_counts()
        .to_dict()
    )

    rows: list[dict[str, Any]] = []

    for _, metric_row in counts_matrix.iterrows():
        row: dict[str, Any] = {
            "Validation Metric": metric_row["Validation Metric"]
        }

        for category in CATEGORY_ORDER:
            total_in_category = int(
                category_totals.get(category, 0)
            )

            metric_count = int(metric_row[category])

            if total_in_category > 0:
                percentage = (
                    100 * metric_count / total_in_category
                )
            else:
                percentage = 0

            row[category] = round(percentage, 3)

        total_documents = len(classified_df)
        total_metric_count = int(metric_row["Total"])

        row["Overall Percentage"] = round(
            100 * total_metric_count / total_documents,
            3,
        )

        rows.append(row)

    result = pd.DataFrame(rows)


    return result


def create_unmatched_publications(
    classified_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Return publications for which no metric was detected.
    """
    unmatched_df = classified_df.loc[
        ~classified_df["Validation Metric Detected"]
        .fillna(False)
        .astype(bool)
    ].copy()

    preferred_columns = [
        YEAR_COLUMN,
        TITLE_COLUMN,
        ABSTRACT_COLUMN,
        CATEGORY_COLUMN,
    ]

    available_columns = [
        column
        for column in preferred_columns
        if column in unmatched_df.columns
    ]

    return unmatched_df[available_columns]


# ---------------------------------------------------------------------
# EXCEL OUTPUT
# ---------------------------------------------------------------------

def autosize_worksheet_columns(
    worksheet: Any,
    max_width: int = 60,
) -> None:
    """
    Set practical Excel column widths based on cell contents.
    """
    for column_cells in worksheet.columns:
        column_letter = column_cells[0].column_letter
        longest_value = 0

        for cell in column_cells:
            value = "" if cell.value is None else str(cell.value)
            longest_value = max(longest_value, len(value))

        worksheet.column_dimensions[column_letter].width = min(
            longest_value + 2,
            max_width,
        )


def save_analysis_workbook(
    overall_counts: pd.DataFrame,
    counts_matrix: pd.DataFrame,
    percentage_matrix: pd.DataFrame,
    unmatched_df: pd.DataFrame,
) -> None:
    """
    Save all summary outputs to one Excel workbook, one table per sheet.
    """
    with pd.ExcelWriter(
        ANALYSIS_OUTPUT,
        engine="openpyxl",
    ) as writer:
        overall_counts.to_excel(
            writer,
            sheet_name="Overall Counts",
            index=False,
        )

        counts_matrix.to_excel(
            writer,
            sheet_name="Counts Matrix",
            index=False,
        )

        percentage_matrix.to_excel(
            writer,
            sheet_name="Percentages",
            index=False,
        )

        unmatched_df.to_excel(
            writer,
            sheet_name="Unmatched Publications",
            index=False,
        )

        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = worksheet.dimensions
            autosize_worksheet_columns(worksheet)


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Input Excel file was not found:\n"
            f"{INPUT_FILE}\n\n"
            "Change INPUT_FILE at the top of the script if your file "
            "is located somewhere else."
        )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dictionary = load_dictionary()

    print(f"Reading input file:\n{INPUT_FILE}")
    print(f"Reading sheet:\n{INPUT_SHEET}\n")

    df = pd.read_excel(
        INPUT_FILE,
        sheet_name=INPUT_SHEET,
        engine="openpyxl",
    )

    validate_dataset(df)

    for optional_column in [
        AUTHOR_KEYWORDS_COLUMN,
        KEYWORDS_PLUS_COLUMN,
    ]:
        if optional_column not in df.columns:
            df[optional_column] = ""

    df[CATEGORY_COLUMN] = (
        df[CATEGORY_COLUMN]
        .fillna("Unclassified")
        .astype(str)
        .str.strip()
    )

    print(f"Publications loaded: {len(df):,}")

    df["Validation Analysis Text"] = df.apply(
        combine_text_fields,
        axis=1,
    )

    term_patterns = compile_term_patterns(dictionary)

    classification_results = df[
        "Validation Analysis Text"
    ].apply(
        lambda text: pd.Series(
            classify_publication(
                text=text,
                dictionary=dictionary,
                term_patterns=term_patterns,
            )
        )
    )

    classified_df = pd.concat(
        [
            df.reset_index(drop=True),
            classification_results.reset_index(drop=True),
        ],
        axis=1,
    )

    classified_df.to_excel(
        CLASSIFIED_OUTPUT,
        index=False,
        engine="openpyxl",
    )

    included_df = classified_df.loc[
        classified_df[CATEGORY_COLUMN].ne(EXCLUDED_CATEGORY)
    ]

    print(
        "Publications analysed (excluding "
        f"'{EXCLUDED_CATEGORY}'): {len(included_df):,}"
    )

    overall_counts = create_overall_counts(
        classified_df=included_df,
        dictionary=dictionary,
    )

    counts_matrix = create_counts_matrix(
        classified_df=classified_df,
        dictionary=dictionary,
    )

    percentage_matrix = create_percentage_matrix(
        counts_matrix=counts_matrix,
        classified_df=included_df,
    )

    unmatched_df = create_unmatched_publications(included_df)

    save_analysis_workbook(
        overall_counts=overall_counts,
        counts_matrix=counts_matrix,
        percentage_matrix=percentage_matrix,
        unmatched_df=unmatched_df,
    )

    detected_count = int(
        included_df[
            "Validation Metric Detected"
        ].sum()
    )

    print("\nValidation-metric classification completed.")

    print(
        "\nPublications with at least one metric detected: "
        f"{detected_count:,} "
        f"({100 * detected_count / len(included_df):.2f}%)"
    )

    print(
        "Publications without a detected metric: "
        f"{len(included_df) - detected_count:,}"
    )

    print("\nMetric distribution:")

    print(
        overall_counts[
            [
                "Validation Metric",
                "Document Count",
                "Percentage of All Publications",
            ]
        ].to_string(index=False)
    )

    print("\nSaved classified dataset:")
    print(CLASSIFIED_OUTPUT)

    print("\nSaved Excel analysis workbook:")
    print(ANALYSIS_OUTPUT)

    print(
        "Sheets: Overall Counts, Counts Matrix, "
        "Percentages, Unmatched Publications"
    )


if __name__ == "__main__":
    main()