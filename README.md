# Restock

**Order what you'll actually sell.**

Restock reads a small shop's own sales history and tells the owner, every morning, what to order today: per item, per day, with shelf life taken into account.

Built for Rack It Up 2026, Local Business & Commerce theme.

---

## Who it is for

Kirana and small grocery owners in India who order stock from habit: look at the shelf, remember what sold last week, add a bit. That habit costs them twice. They over-order what spoils and it goes in the bin, and they under-order what moves and the customer walks next door.

Restock is not a billing app. It does not record the past. It makes tomorrow's ordering decision, and it treats spoilage as a constraint in the model rather than a footnote.

## What it does

- **One answer per item, per day.** Order 40 packets of milk. Do not reorder curd today. No dashboard to interpret.
- **7-day forecast per item**, built from the shop's own sales history.
- **Shelf-life aware ordering.** There is no point forecasting seven days of curd when curd lasts five. The order quantity is the forecast over the item's shelf-life window, minus what is already on the shelf.
- **A risk view.** Which items will expire before they sell, and which will run out this week.
- **A plain-language reason** on every row, so the owner can sanity-check the model instead of trusting it blindly.

## How it works

1. Sales history goes in, one row per item per day.
2. Features are built per item: weekday, weekend lift, festival flags, day of month (payday effect), and the item's shelf life.
3. A gradient-boosted tree model forecasts the next 7 days, one day at a time.
4. The order rule turns the forecast into a quantity: sum the forecast over `min(7, shelf_days)` days, subtract stock on hand.
5. The app renders the result as a list the owner can act on in one glance.

## Results

Held out on the last 7 days of the dataset:

| | Restock | Weekly-pattern baseline |
|---|---|---|
| MAE (units per item per day) | **1.21** | 2.00 |
| WAPE (weekly totals) | **16.6%** | 27.4% |

## Tech stack

- **App:** one `index.html` file, plain CSS and JavaScript. No framework, no build step, no npm install. It opens on any phone browser.
- **Model:** Python, scikit-learn gradient-boosted trees with pandas feature engineering.
- **Hosting:** Vercel, static.

## Repository layout

```
index.html      the app (forecast data is embedded so it works with no server)
build.py        the model: reads the sales CSV, writes forecast.json
seed_sales.csv  84 days of shop-style transactions
forecast.json   model output: per-item history, 7-day forecast, order quantity
metrics.json    holdout scores
```

## Run it locally

No install needed for the app:

```
git clone <this repo>
cd <repo>
open index.html
```

Or serve it:

```
python3 -m http.server 8000
```

Then open http://localhost:8000

## Rebuild the forecast

```
pip install pandas scikit-learn numpy
python3 build.py
```

This reads `seed_sales.csv` and rewrites `forecast.json`. To refresh the app, paste the new JSON into the `var D = {...}` line near the bottom of `index.html`.

## About the data

This build runs on **84 days of simulated shop-style transactions**, not a real shop's records. It is a working model on realistic-shaped data, and the numbers above are measured on that data, not on a field trial.

The model code is the real one. Point `build.py` at a real shop's billing export and the same pipeline runs.

## What's next

- Read the bill photo directly instead of a CSV export.
- Order straight through the distributor, so the owner never retypes the list.
- One-tap corrections ("I sold more than that") that feed back into the model.
