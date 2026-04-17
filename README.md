# PUBG Data Pipeline — Automated Test Suite

A **QA-focused project** demonstrating automated unit testing of a real data cleaning and feature engineering pipeline built from a PUBG match dataset.

This project was developed as part of a software quality assurance portfolio to demonstrate skills in test design, edge case analysis, and Python testing frameworks.

---

## What this project demonstrates

| Skill | Where |
|---|---|
| Unit test design with pytest | `test_pipeline.py` — 60 tests across 7 test classes |
| Happy path + edge case + error case testing | Each function has all three categories covered |
| Test isolation (no side effects) | Every test verifies the pipeline does not mutate inputs |
| Schema validation testing | `TestValidateSchema` — missing columns, extra columns |
| Boundary value analysis | `winPlacePerc` at 0, 1, >1; `kills` at 0 and positive |
| Data contract enforcement | `KeyError` raised when required columns are absent |
| Integration testing | `TestRunPipeline` verifies the full end-to-end pipeline |

---

## Project structure

```
pubg-pipeline-test-suite/
├── data_pipeline.py      # The pipeline being tested (6 functions + 1 orchestrator)
├── test_pipeline.py      # 60 pytest unit tests
├── requirements.txt      # Dependencies
└── README.md
```

---

## Pipeline functions tested

| Function | What it does |
|---|---|
| `validate_schema` | Checks all required columns are present |
| `enforce_numeric_types` | Coerces string/object columns to float, bad values → NaN |
| `standardise_match_type` | Normalises matchType (lowercase, strips whitespace, merges FPP variants) |
| `remove_impossible_values` | Nulls negative rankPoints, caps winPlacePerc at 1.0 |
| `impute_missing_values` | Fills rankPoints → 0, winPlacePerc → column median |
| `engineer_features` | Creates totalDistance, headshotRate, itemsUsed |
| `run_pipeline` | Applies all steps in order |

---

## Installation

```bash
# Clone the repository
git clone https://github.com/MahnoorAhmed999/pubg-pipeline-test-suite.git
cd pubg-pipeline-test-suite

# Install dependencies
pip install -r requirements.txt
```

---

## Running the tests

```bash
# Run all 60 tests with verbose output
pytest test_pipeline.py -v

# Run a specific test class
pytest test_pipeline.py -v -k "TestEngineerFeatures"

# Run with a summary report
pytest test_pipeline.py -v --tb=short
```

**Expected output:**

```
60 passed in 1.32s
```

---

## Test categories

Each pipeline function has tests covering:

- **Happy path** — normal, valid input produces correct output
- **Edge cases** — empty dataframe, single row, boundary values (0, 1, NaN)
- **Error cases** — missing columns raise the correct exception
- **Immutability** — original dataframe is never modified in place
- **Integration** — full pipeline produces consistent, expected results

---

## Dataset context

The pipeline was originally built for the **PUBG Player Behaviour Analysis** project (`24I2540_A2_Polished.ipynb`), which performs exploratory data analysis on over 4 million PUBG match records.

Key insight from that analysis: survival-oriented behaviour (mobility, item usage) predicts winning more reliably than raw kill count — a finding this pipeline's clean data makes possible.

---

## Tech stack

- Python 3.10+
- pandas, numpy
- pytest

---

*Author: Mahnoor Ahmed Khan | 24I-2540 | FAST-NU Islamabad*
