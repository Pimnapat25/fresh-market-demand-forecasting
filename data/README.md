# Data

The data was provided by Axons – CPF to hackathon participants. It is not redistributable and is
not in this repo. Only the expected layout and schema are described here (no rows).

## Layout

```
data/
  calendar.parquet          # one row per day, covers the history and the forecast days
  problem1/
    history.parquet         # past orders
    test.csv                # rows to forecast
  problem2/
    history.parquet
    test.csv
```

Paths are set in `configs/problem*.yaml` (`paths:`). Raw column names are mapped in `columns:`,
so files with other column names work after editing the config.

## history

| column | type | meaning |
|---|---|---|
| `customer_id` | string | customer key (leading zeros are stripped during prep) |
| `product_id` | string | product key (leading zeros are stripped during prep) |
| `order_date` | date | order day |
| `order_weight` | float | ordered quantity in weight units (the target) |
| categorical attributes | string | Problem 1 only: per-pair attributes used as static features (see `prep.static_columns`) |

One (customer, product) pair is one time series. A pair can have several rows on one day.

## test

| column | type | meaning |
|---|---|---|
| `customer_id` | string | customer key |
| `product_id` | string | product key |
| `order_date` | date | day to forecast (21 consecutive days after the history) |

## calendar

| column | type | meaning |
|---|---|---|
| `date` | date | calendar day |
| `general_event`, `chinese_event`, `holiday`, `buddhist_event` | string or null | event name on that day, null if none |
