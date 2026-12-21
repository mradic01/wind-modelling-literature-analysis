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

# The measurement-source output is used so that the review workbook can
# show the measurement categories next to the alternative-source terms.
INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "WoS_measurement_sources_classified.xlsx"
)

DICTIONARY_FILE = Path(__file__).resolve().parent / "alternative_source_screening.json"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_FILE = OUTPUT_DIR / "WoS_alternative_source_candidates.xlsx"


# ---------------------------------------------------------------------
# COLUMN NAMES
# ---------------------------------------------------------------------

TITLE_COLUMN = "Article Title"
ABSTRACT_COLUMN = "Abstract"
AUTHOR_KEYWORDS_COLUMN = "Author Keywords"
KEYWORDS_PLUS_COLUMN = "Keywords Plus"
YEAR_COLUMN = "Publication Year"
DOI_COLUMN = "DOI"
FINAL_CATEGORY_COLUMN = "Final Category"

# Prefixed so they cannot collide with "Matched Terms" from the
# modelling-category classification already present in the input.
SELECTED_COLUMN = "Selected for Manual Review"
CATEGORIES_COLUMN = "Alternative Source Categories"
KEYS_COLUMN = "Alternative Source Keys"
MATCHED_TERMS_COLUMN = "Alternative Source Matched Terms"
TERM_COUNT_COLUMN = "Alternative Source Term Count"

DECISION_COLUMN = "Final Decision"
NOTES_COLUMN = "Manual Review Notes"
MANUAL_COLUMNS = [DECISION_COLUMN, NOTES_COLUMN]

# Excluded records are screened but sorted after all other candidates.
EXCLUDED_CATEGORY = "Excluded"


# ---------------------------------------------------------------------
# TEXT PROCESSING
# ---------------------------------------------------------------------


def normalize_text(value: Any) -> str:
    """
    Normalize publication text before matching.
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
    Compile a pattern matching a complete term or phrase.

    Word boundaries prevent short terms such as IoT, WSN or LoRa from
    matching inside unrelated longer words. An optional trailing "s" or
    "es" accepts plural forms, so only singular terms are listed.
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
    Combine the bibliographic text fields used for screening.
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


def record_key(doi: Any, title: Any) -> str:
    """
    Identify a publication across runs: DOI when present, else title.
    """
    normalized_doi = normalize_text(doi)

    if normalized_doi:
        return f"doi:{normalized_doi}"

    return f"title:{normalize_text(title)}"


# ---------------------------------------------------------------------
# INPUT LOADING
# ---------------------------------------------------------------------


def load_dictionary() -> dict[str, dict[str, Any]]:
    """
    Load and validate the alternative-source screening dictionary.
    """
    if not DICTIONARY_FILE.exists():
        raise FileNotFoundError("Dictionary file was not found:\n" f"{DICTIONARY_FILE}")

    try:
        with DICTIONARY_FILE.open(
            "r",
            encoding="utf-8-sig",
        ) as file:
            dictionary = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            "The dictionary is not valid JSON.\n"
            f"File: {DICTIONARY_FILE}\n"
            f"Line: {error.lineno}\n"
            f"Column: {error.colno}\n"
            f"Error: {error.msg}"
        ) from error

    if not dictionary:
        raise ValueError("The alternative-source dictionary contains no categories.")

    for category_key, category_data in dictionary.items():
        if "label" not in category_data:
            raise ValueError(f"Category '{category_key}' is missing 'label'.")

        if not isinstance(category_data.get("terms"), list):
            raise ValueError(
                f"Category '{category_key}' must contain a list of terms."
            )

        if not isinstance(category_data.get("exclude", []), list):
            raise ValueError(
                f"Category '{category_key}' must contain a list of exclude phrases."
            )

    return dictionary


def validate_dataset(df: pd.DataFrame) -> None:
    """
    Verify essential input columns.
    """
    required_columns = {
        TITLE_COLUMN,
        ABSTRACT_COLUMN,
        YEAR_COLUMN,
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(
            "The input dataset is missing these columns:\n" f"{sorted(missing_columns)}"
        )


def load_previous_review() -> pd.DataFrame:
    """
    Load manual decisions from an earlier run of this script.

    Only rows with a decision or a note are kept, keyed by DOI or title.
    """
    if not OUTPUT_FILE.exists():
        return pd.DataFrame()

    previous_df = pd.read_excel(
        OUTPUT_FILE,
        sheet_name=0,
        engine="openpyxl",
    )

    if not set(MANUAL_COLUMNS).issubset(previous_df.columns):
        return pd.DataFrame()

    has_manual_input = (
        previous_df[MANUAL_COLUMNS]
        .fillna("")
        .astype(str)
        .apply(lambda column: column.str.strip().ne(""))
        .any(axis=1)
    )

    previous_df = previous_df.loc[has_manual_input].copy()

    previous_df["_record_key"] = [
        record_key(doi, title)
        for doi, title in zip(
            previous_df.get(DOI_COLUMN, pd.Series("", index=previous_df.index)),
            previous_df[TITLE_COLUMN],
        )
    ]

    return previous_df.drop_duplicates("_record_key")


# ---------------------------------------------------------------------
# SCREENING
# ---------------------------------------------------------------------


def compile_term_patterns(
    dictionary: dict[str, dict[str, Any]],
) -> list[tuple[str | None, str, re.Pattern[str]]]:
    """
    Compile (category key, term, pattern) for every dictionary term.

    Terms are ordered from longest to shortest so that each matched span
    is reported under its most specific term. Exclude phrases get the
    category key None: they are masked but not recorded, so
    "deployment of mobile sensors" blocks "mobile sensors".
    """
    term_patterns: list[tuple[str | None, str, re.Pattern[str]]] = [
        (category_key, term, compile_phrase(term))
        for category_key, category_data in dictionary.items()
        for term in category_data["terms"]
    ]

    term_patterns.extend(
        (None, phrase, compile_phrase(phrase))
        for category_data in dictionary.values()
        for phrase in category_data.get("exclude", [])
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
    Return the dictionary terms found in one publication, per category.
    """
    matches: dict[str, set[str]] = {}

    for category_key, term, pattern in term_patterns:
        found = False

        for match in pattern.finditer(text):
            found = True
            start, end = match.span()
            text = text[:start] + "#" * (end - start) + text[end:]

        if found and category_key is not None:
            matches.setdefault(category_key, set()).add(term)

    return {
        category_key: sorted(terms)
        for category_key, terms in matches.items()
    }


def screen_publication(
    text: str,
    dictionary: dict[str, dict[str, Any]],
    term_patterns: list[tuple[str | None, str, re.Pattern[str]]],
) -> dict[str, Any]:
    """
    Screen one publication for possible alternative data-source terms.
    """
    category_matches = find_matches(
        text=text,
        term_patterns=term_patterns,
    )

    detected_keys = [key for key in dictionary if key in category_matches]

    matched_terms = sorted(
        {term for terms in category_matches.values() for term in terms}
    )

    return {
        SELECTED_COLUMN: bool(detected_keys),
        CATEGORIES_COLUMN: "; ".join(
            dictionary[key]["label"] for key in detected_keys
        ),
        KEYS_COLUMN: "; ".join(detected_keys),
        MATCHED_TERMS_COLUMN: "; ".join(matched_terms),
        TERM_COUNT_COLUMN: len(matched_terms),
    }


# ---------------------------------------------------------------------
# OUTPUT TABLES
# ---------------------------------------------------------------------


def create_summary(
    review_df: pd.DataFrame,
    dictionary: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """
    Count candidates and reviewed candidates per source category.
    """
    keys = review_df[KEYS_COLUMN].fillna("").str.split("; ")

    not_excluded = review_df[FINAL_CATEGORY_COLUMN].ne(EXCLUDED_CATEGORY)

    reviewed = review_df[DECISION_COLUMN].fillna("").astype(str).str.strip().ne("")

    rows: list[dict[str, Any]] = []

    for category_key, category_data in dictionary.items():
        in_category = keys.apply(lambda row_keys: category_key in row_keys)

        rows.append(
            {
                "Source Category": category_data["label"],
                "Candidates": int(in_category.sum()),
                "Candidates (excluding Excluded)": int(
                    (in_category & not_excluded).sum()
                ),
                "Reviewed": int((in_category & reviewed).sum()),
            }
        )

    rows.append(
        {
            "Source Category": "All candidates",
            "Candidates": len(review_df),
            "Candidates (excluding Excluded)": int(not_excluded.sum()),
            "Reviewed": int(reviewed.sum()),
        }
    )

    return pd.DataFrame(rows)


def autosize_worksheet_columns(
    worksheet: Any,
    max_width: int = 60,
) -> None:
    """
    Set practical Excel column widths based on cell contents.
    """
    for column_cells in worksheet.columns:
        column_letter = column_cells[0].column_letter
        longest_value = max(
            len("" if cell.value is None else str(cell.value))
            for cell in column_cells
        )

        worksheet.column_dimensions[column_letter].width = min(
            longest_value + 2,
            max_width,
        )


def save_review_workbook(
    review_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    orphaned_df: pd.DataFrame,
) -> None:
    """
    Save the candidates (first sheet), the summary and any earlier
    manual decisions whose publications are no longer selected.
    """
    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl",
    ) as writer:
        review_df.to_excel(
            writer,
            sheet_name="Candidates",
            index=False,
        )

        summary_df.to_excel(
            writer,
            sheet_name="Summary",
            index=False,
        )

        if not orphaned_df.empty:
            orphaned_df.to_excel(
                writer,
                sheet_name="Previously Reviewed",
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
            "Run measurement_sources/classify_measurement_sources.py first, "
            "or change INPUT_FILE at the top of the script."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dictionary = load_dictionary()
    term_patterns = compile_term_patterns(dictionary)

    # Read before the workbook is overwritten.
    previous_df = load_previous_review()

    print(f"Reading input file:\n{INPUT_FILE}\n")

    df = pd.read_excel(
        INPUT_FILE,
        engine="openpyxl",
    )

    validate_dataset(df)

    for optional_column in [
        AUTHOR_KEYWORDS_COLUMN,
        KEYWORDS_PLUS_COLUMN,
        DOI_COLUMN,
        FINAL_CATEGORY_COLUMN,
    ]:
        if optional_column not in df.columns:
            df[optional_column] = ""

    term_count = sum(len(data["terms"]) for data in dictionary.values())

    print(f"Publications loaded: {len(df):,}")
    print(
        f"Dictionary loaded: {len(dictionary)} categories, "
        f"{term_count:,} terms"
    )

    screening_text = df.apply(
        combine_text_fields,
        axis=1,
    )

    screening_results = screening_text.apply(
        lambda text: pd.Series(
            screen_publication(
                text=text,
                dictionary=dictionary,
                term_patterns=term_patterns,
            )
        )
    )

    screened_df = pd.concat(
        [
            df.reset_index(drop=True),
            screening_results.reset_index(drop=True),
        ],
        axis=1,
    )

    review_df = screened_df.loc[
        screened_df[SELECTED_COLUMN].fillna(False).astype(bool)
    ].copy()

    review_df["_record_key"] = [
        record_key(doi, title)
        for doi, title in zip(review_df[DOI_COLUMN], review_df[TITLE_COLUMN])
    ]

    # Carry manual decisions over from the previous run.
    if previous_df.empty:
        for column in MANUAL_COLUMNS:
            review_df[column] = ""

        orphaned_df = pd.DataFrame()

    else:
        previous_manual = previous_df.set_index("_record_key")[MANUAL_COLUMNS]

        for column in MANUAL_COLUMNS:
            review_df[column] = (
                review_df["_record_key"].map(previous_manual[column]).fillna("")
            )

        orphaned_df = previous_df.loc[
            ~previous_df["_record_key"].isin(review_df["_record_key"])
        ].drop(columns="_record_key")

    review_df["_is_excluded"] = review_df[FINAL_CATEGORY_COLUMN].eq(
        EXCLUDED_CATEGORY
    )

    review_df = review_df.sort_values(
        by=["_is_excluded", TERM_COUNT_COLUMN, YEAR_COLUMN],
        ascending=[True, False, False],
    )

    preferred_columns = [
        DECISION_COLUMN,
        NOTES_COLUMN,
        CATEGORIES_COLUMN,
        MATCHED_TERMS_COLUMN,
        TERM_COUNT_COLUMN,
        YEAR_COLUMN,
        TITLE_COLUMN,
        ABSTRACT_COLUMN,
        AUTHOR_KEYWORDS_COLUMN,
        KEYWORDS_PLUS_COLUMN,
        DOI_COLUMN,
        FINAL_CATEGORY_COLUMN,
        "Measurement Source Categories",
        "Measurement Matched Terms",
        KEYS_COLUMN,
    ]

    available_columns = [
        column for column in preferred_columns if column in review_df.columns
    ]

    review_df = review_df[available_columns]

    summary_df = create_summary(
        review_df=review_df,
        dictionary=dictionary,
    )

    save_review_workbook(
        review_df=review_df,
        summary_df=summary_df,
        orphaned_df=orphaned_df,
    )

    carried_over = int(
        review_df[DECISION_COLUMN].fillna("").astype(str).str.strip().ne("").sum()
    )

    print("\nScreening completed.")

    print("Publications selected for manual review: " f"{len(review_df):,}")
    print(f"Manual decisions carried over: {carried_over:,}")

    if not orphaned_df.empty:
        print(
            "Earlier decisions for publications no longer selected: "
            f"{len(orphaned_df):,} (sheet 'Previously Reviewed')"
        )

    print("\nCandidates per source category:")
    print(summary_df.to_string(index=False))

    if not review_df.empty:
        preview_columns = [
            column
            for column in [
                YEAR_COLUMN,
                FINAL_CATEGORY_COLUMN,
                TITLE_COLUMN,
                MATCHED_TERMS_COLUMN,
            ]
            if column in review_df.columns
        ]

        print("\nSelected publications:")
        print(review_df[preview_columns].to_string(index=False, max_colwidth=70))

    print("\nSaved review workbook:")
    print(OUTPUT_FILE)

    print("Sheets: Candidates, Summary" + (", Previously Reviewed" if not orphaned_df.empty else ""))


if __name__ == "__main__":
    main()
