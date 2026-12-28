# Wind Modelling Literature Analysis

Source code and supporting material for the analyses presented in the qualification exam thesis.

# AI Method Classification and Evolution

This branch contains the script, the method dictionary and the outputs used
for the analysis of Artificial Intelligence and Machine Learning methods
presented in Chapter 6 of the qualification exam thesis _Artificial
Intelligence and Machine Learning for Wind Modelling and Prediction: Data
Sources, Methods, and Research Gaps_ and in Sections 2.2.3 and 3.5 of the
manuscript _Evolution of Wind-Modelling Research: A Systematic Analysis Using
a Reproducible Rule-Based Classification Framework_.

The analysis is divided into two parts:

- classification of AI and ML methods reported in the literature;
- analysis of the temporal evolution of individual AI methods.

## Repository layout

```
config/ai_methods.json                      method dictionary (4 families, 56 methods)
ai_method_classification/classify_ai_methods.py
ai_method_classification/input/             record identifiers of the refined corpus (6,467 records)
ai_method_evolution/build_heatmap_table.py  builds the method-by-period table
ai_method_evolution/create_heatmap.py       draws the temporal heatmap
ai_method_evolution/input/                  table produced by build_heatmap_table.py
output/ai_method_classification/            classified records, method and family counts
output/ai_method_evolution/                 temporal heatmap
```

## Data

The input records (title and abstract of the 6,467 publications, with the
modelling-paradigm category assigned on the `literature-analysis` branch) are
not redistributed, in line with the Clarivate terms of use.
`ai_method_classification/input/WoS_record_ids.xlsx` lists the accession
number (UT), DOI, title, publication year, source and document type of every
record. The classified table in `output/ai_method_classification/` contains
the same identifiers together with all AI-method columns, but no abstracts
and no modelling-paradigm columns; the paradigm classification is kept on
the `literature-analysis` branch and can be joined on the UT column.

To re-run the classification, first run `modelling_categories/classify.py`
on the `literature-analysis` branch with your own Web of Science export; it
writes `data/processed/WoS_classified.xlsx`, which still contains the
abstracts (the copy committed under `output/` on that branch does not). Save
that file as `ai_method_classification/input/WoS_classified.xlsx`; this path
is ignored by Git.

## Method

The classification uses rule-based term matching applied to the title and
abstract of each record. The `Author Keywords` and `Keywords Plus` columns are
read when present, but these fields are empty in the exported dataset and
therefore contribute no evidence. Matching is case-insensitive and restricted
to whole terms bounded by non-alphanumeric characters, so that abbreviations
such as ANN, GRU or SVM cannot be matched inside longer words.

`config/ai_methods.json` lists, for each of the 56 methods, the full name,
abbreviations and spelling variants used for matching, grouped into four
families: Classical Machine Learning, Artificial Neural Networks, Deep
Learning, and Physics-Informed and Hybrid AI. The standalone abbreviation
`GPR` is not used as evidence for Gaussian Process Regression because the
same abbreviation denotes ground-penetrating radar. The classification is
multi-label: one publication can contain several methods and contribute to
several families.

## Results

Running the classification on the 6,467-record corpus detects at least one
AI method in 653 publications, giving 1,127 method-publication occurrences
across 52 methods (4 of the 56 dictionary methods have no occurrence).
Family-level counts: Deep Learning 323, Classical Machine Learning 243,
Artificial Neural Networks 184, Physics-Informed and Hybrid AI 18
publications.

The heatmap in `output/ai_method_evolution/` shows the 25 most frequent
methods per publication period (2005-2009, 2010-2014, 2015-2019, 2020-2025);
records from 2026 are not included.

## Running the analysis

```bash
pip install pandas openpyxl matplotlib
python ai_method_classification/classify_ai_methods.py
python ai_method_evolution/build_heatmap_table.py
cd ai_method_evolution/input && python ../create_heatmap.py
```
