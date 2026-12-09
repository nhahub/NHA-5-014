# Retail Intelligence System

Turns about 1 million retail transaction lines (UCI **Online Retail II**, 2009-2011) into decisions:
who the best customers are, what sells, what revenue to expect, and who is about to be lost.

Dataset: https://archive.ics.uci.edu/dataset/502/online+retail+ii

## Notebooks (run in order)

| # | Notebook | Content |
|---|---|---|
| 01 | data_understanding | Shape, missing values, data problems |
| 02 | cleaning | Cleaning decisions and reasons |
| 03 | eda | Sales analysis and 8-week forecast |
| 04 | features | Customer features and target, no leakage |
| 05 | segmentation | RFM + K-Means |
| 06 | baseline | Train/test split, feature selection, baselines |
| 07 | two_stage_model | Who returns, and how much they spend |
| 08 | evaluation | Model comparison on cross-validation |
| 09 | tuning | GridSearch, final test, customer scoring |

Shared code is in `notebooks/common.py`.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python run_all.py               # runs the 9 notebooks and writes ./outputs
streamlit run app.py            # dashboard
```

## Limitations
* One time cutoff; the target window (Sep-Dec) is the Christmas season, so probabilities may be optimistic for other seasons.
* Revenue is gross (before returns).
* Guest checkouts have no Customer ID and are not in customer models.
* Two years of data limits forecast accuracy.

`reference/` holds the earlier single-notebook version of the analysis; its numbers can differ.
