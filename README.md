# Wind Modelling Literature Analysis

Source code, classification dictionaries and processed outputs for the
bibliometric analyses presented in the qualification exam thesis
_Artificial Intelligence and Machine Learning for Wind Modelling and
Prediction: Data Sources, Methods, and Research Gaps_ and in the manuscript
_Evolution of Wind-Modelling Research: A Systematic Analysis Using a
Reproducible Rule-Based Classification Framework_.

The analyses are based on bibliographic records retrieved from the Web of
Science Core Collection. Each analysis is kept on its own branch:

| Branch | Content |
|---|---|
| [`literature-analysis`](../../tree/literature-analysis) | Classification of wind-modelling paradigms, meteorological data sources and validation metrics (scripts, dictionaries, classified records, summary tables). Used in Sections 2.2.1, 2.2.2 and 2.2.4 of the manuscript. |
| [`ai-method-classification`](../../tree/ai-method-classification) | Classification of artificial-intelligence and machine-learning methods and their temporal evolution. Used in Section 2.2.3 of the manuscript. |
| [`meteostat-station-coverage`](../../tree/meteostat-station-coverage) | Coverage analysis of meteorological stations. |
| [`coastline-analysis`](../../tree/coastline-analysis) | Coastline-related analysis. |

Each branch contains its own README with details on the scripts, inputs and
outputs. The scripts require Python 3 with `pandas`, `openpyxl` and
`matplotlib`.
