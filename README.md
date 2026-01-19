# Social Media Sentiment & Short-Horizon Stock Market Reactions

This project builds **firm-level sentiment signals** from Twitter/X-style text and tests whether **sentiment shocks** are associated with **short-horizon stock returns** using:
- **Event-study methodology** (abnormal returns, CAR)
- **Multivariate regression** (robust standard errors)

> Note on data access: the official X API has paid tiers and limits; this repo supports both:
> 1) **API-based collection** (if you have access), and
> 2) **dataset-based runs** (recommended for recruiters) using a local CSV.

## Repository structure
- `src/` core code (fetch/clean/sentiment/event-study/regression)
- `data/` (ignored by git except sample files)
- `reports/` saved tables/figures

## Quickstart (runs end-to-end on included sample data)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/run_pipeline.py --use_sample_data
```

Outputs are written to `reports/`:
- `event_study_summary.csv` (CAR by firm and window)
- `regression_summary.txt` (OLS results)
- `fig_event_window_returns.png`

## Using your own dataset (recommended)
Prepare a CSV at `data/tweets.csv` with columns:
- `created_at` (ISO datetime)
- `ticker` (e.g., AAPL)
- `text` (tweet content)

Then run:
```bash
python src/run_pipeline.py --tweets_csv data/tweets.csv --tickers AAPL MSFT TSLA --market_ticker ^GSPC
```

## Optional: collecting data via the X API
If you have API access, set:
- `X_BEARER_TOKEN` in your environment
and use `src/fetch_tweets_x_api.py` to collect recent tweets.

## Method overview (what you can say in interviews)
1. **Ingest + clean text**: de-duplicate, normalize casing/URLs/mentions, tokenize
2. **Sentiment scoring**: VADER compound score + optional TF-IDF features
3. **Aggregate signal**: sentiment per firm per time bucket (e.g., 30m / 1h / daily)
4. **Detect shocks**: z-score vs trailing window (e.g., 7–14 days) to flag extreme sentiment moves
5. **Event study**:
   - estimation window: fit market model (stock returns ~ market returns)
   - event window: compute abnormal returns and CAR
6. **Regression**: returns ~ shock + controls (volume proxy, lagged returns), robust SE

## Suggested extensions (if you want to make it “top-tier”)
- Add topic modeling (BERTopic/LDA) to separate “product” vs “macro” sentiment
- Compare sentiment sources: X vs Reddit vs headlines
- Intraday alignment with market hours and microstructure controls
