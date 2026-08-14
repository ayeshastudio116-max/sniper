# DATA SOURCE AUDIT - What data is actually available

Generated: 2026-08-14

Purpose: determine whether the **actual competition dataset** exists in the
project/environment, and whether any result produced so far is based on real
competition data.

## Search performed

- Recursive inventory of the entire project for `csv / parquet / json / jsonl /
  sqlite / sqlite3 / db / db3 / feather / h5 / hdf5 / xlsx / pkl / arrow / npy
  / npz` files: **only the 4 fixture parquet files under `data/` and derived
  pipeline outputs under `outputs/` were found.**
- Common Kaggle locations checked: `C:\kaggle`, `~/.kaggle`, `~/kaggle`,
  `~/Downloads\kaggle`, `~/Documents\kaggle`, `~/OneDrive\Desktop\kaggle`,
  `C:\data`, `C:\datasets` — **none exist.**
- `~/.kaggle/kaggle.json`: **absent**. `KAGGLE_USERNAME` / `KAGGLE_KEY`: **not
  set**. `kaggle` CLI: **not installed** (so
  `scripts/download_kaggle_data.py` exits with code 2 by design).
- Downloads / Documents / Desktop (2 levels deep, files > 5 MB): **no
  Solana/competition data; only personal archives and installers.**

## DATA SOURCE

There is exactly one data source in the project: the `data/` directory. Every
table below is the **synthetic fixture** supplied for this session. No real
competition files exist anywhere in the project or environment.

### data/deployments.parquet

DATA SOURCE: data/deployments.parquet
PATH: data/deployments.parquet
FILE SIZE: 81,398 bytes
ROW COUNT: 500
COLUMNS: mint, deployer, deploy_time, deploy_slot, tx_index, signature,
          dev_buy_amount, fee, priority_fee, bundle, name, symbol
DATE RANGE: 2025-06-01 00:40:04+00:00 .. 2025-06-29 21:32:30+00:00
REAL / FIXTURE / UNKNOWN: **FIXTURE** (synthetic)

### data/bot_trades.parquet

DATA SOURCE: data/bot_trades.parquet
PATH: data/bot_trades.parquet
FILE SIZE: 57,418 bytes
ROW COUNT: 462 (all rows belong to the single target wallet)
COLUMNS: signature, wallet, mint, slot, timestamp, tx_index, side, amount,
          sol_spent, fee
DATE RANGE: 2025-06-01 00:40:04+00:00 .. 2025-06-29 21:32:30+00:00
REAL / FIXTURE / UNKNOWN: **FIXTURE** (synthetic)

### data/mcap_candles.parquet

DATA SOURCE: data/mcap_candles.parquet
PATH: data/mcap_candles.parquet
FILE SIZE: 313,316 bytes
ROW COUNT: 12,000 (exactly 24 hourly candles per mint for all 500 mints)
COLUMNS: mint, time, price, mcap
DATE RANGE: 2025-06 (hourly)
REAL / FIXTURE / UNKNOWN: **FIXTURE** (synthetic; exactly 24 candles per mint
is a synthetic regularity - real data has variable candle counts per token)

### data/token_metadata.parquet

DATA SOURCE: data/token_metadata.parquet
PATH: data/token_metadata.parquet
FILE SIZE: 51,550 bytes
ROW COUNT: 500
COLUMNS: mint, name, symbol, website, twitter, telegram, image
DATE RANGE: n/a (metadata)
REAL / FIXTURE / UNKNOWN: **FIXTURE** (synthetic)

## Why these are FIXTURE, not real competition data

1. Size: the competition expects ~16,000 bot buys and ~5,000,000 non-buys
   (`src/config.py` expectations). The fixture has 500 deployments / 462
   trades / 500 metadata rows.
2. Regularity: exactly 24 hourly candles per mint for every token, with a
   uniform 3600 s interval - synthetic structure, not observed market data.
3. Only 50 unique deployers for 500 tokens (10 tokens per deployer on average)
   - unrealistic concentration.
4. No parquet `attrs` provenance metadata exists on any file, so they cannot
   be traced to a Kaggle source; the project documentation (README, all
   reports, `scripts/download_kaggle_data.py`, tests) uniformly refers to the
   `data/` tables as the "synthetic fixture dataset".

## Conclusion

DATA SOURCE: synthetic fixture in `data/` (4 parquet files, ~550 KB total)
PATH: data/*.parquet
FILE SIZE: 503,682 bytes total
ROW COUNT: deployments 500 | bot_trades 462 | mcap_candles 12,000 |
           token_metadata 500
COLUMNS: see per-file listings above
DATE RANGE: 2025-06-01 .. 2025-06-29 (UTC)
REAL / FIXTURE / UNKNOWN: **FIXTURE**

**No real competition data exists in this project or environment.**
