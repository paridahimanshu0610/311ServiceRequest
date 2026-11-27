"""Download NYC 311 history month by month into Parquet files.

Two modes:
  daily   Server-side aggregation. Daily counts by agency, complaint type, borough.
          Small and fast. This is all you need for EDA and forecasting.
  events  One row per request (selected columns only). Large. Needed later for the
          Kafka replay stream and the resolution-time module.

Examples (run from the repo root):
    python -m src.ingestion.bulk_download --mode daily
    python -m src.ingestion.bulk_download --mode events --start 2024-01 --end 2024-03
"""
from __future__ import annotations

import argparse
from datetime import date

import pandas as pd
from tqdm import tqdm

from src.ingestion.socrata_client import SocrataClient
from src.utils.config import load_config, resolve_path
from src.utils.logging import get_logger

log = get_logger(__name__)

# Server-side aggregation: the API returns a few thousand rows per month, not 250k+.
DAILY_SELECT = "date_trunc_ymd(created_date) AS day, agency, complaint_type, borough, count(*) AS n"
DAILY_GROUP = "date_trunc_ymd(created_date), agency, complaint_type, borough"
DAILY_ORDER = DAILY_GROUP  # stable order so paging is safe


# ---------------------------------------------------------------------- months
def month_label(d: date) -> str:
    return f"{d.year}-{d.month:02d}"


def month_list(start: str, end: str) -> list[str]:
    """Inclusive list of 'YYYY-MM' labels."""
    sy, sm = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out, y, m = [], sy, sm
    while (y, m) <= (ey, em):
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def month_where(label: str) -> str:
    y, m = map(int, label.split("-"))
    ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"created_date >= '{y}-{m:02d}-01T00:00:00' AND created_date < '{ny}-{nm:02d}-01T00:00:00'"


# ---------------------------------------------------------------------- tidy
def tidy_daily(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["day"] = pd.to_datetime(df["day"])
    df["n"] = pd.to_numeric(df["n"]).astype("int64")
    for col, fill in [("agency", "Unknown"), ("complaint_type", "Unknown"), ("borough", "Unspecified")]:
        if col not in df:
            df[col] = None
        df[col] = df[col].fillna(fill)
    return df[["day", "agency", "complaint_type", "borough", "n"]]


def tidy_events(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame(rows).reindex(columns=columns)  # Socrata omits null fields
    for col in ("created_date", "closed_date"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    for col in ("latitude", "longitude"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------- pull
def pull_month(client: SocrataClient, label: str, mode: str, cfg: dict) -> pd.DataFrame:
    page_size = cfg["socrata"]["page_size"]
    where = month_where(label)
    if mode == "daily":
        pages = client.iter_pages(select=DAILY_SELECT, where=where, group=DAILY_GROUP,
                                  order=DAILY_ORDER, page_size=page_size)
        frames = [tidy_daily(p) for p in pages]
    else:
        cols = cfg["ingestion"]["event_columns"]
        pages = client.iter_pages(select=", ".join(cols), where=where,
                                  order="created_date, unique_key", page_size=page_size)
        frames = [tidy_events(p, cols) for p in pages]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["daily", "events"], default="daily")
    parser.add_argument("--start", default=cfg["data"]["start_month"], help="YYYY-MM")
    parser.add_argument("--end", default=month_label(date.today()), help="YYYY-MM (default: current month)")
    parser.add_argument("--refresh-last", type=int, default=2,
                        help="Always re-download the last N months (recent data can still change)")
    parser.add_argument("--force", action="store_true", help="Re-download every month")
    args = parser.parse_args()

    client = SocrataClient.from_config()
    out_dir = resolve_path(cfg["data"]["raw_dir"]) / ("daily_counts" if args.mode == "daily" else "events")
    out_dir.mkdir(parents=True, exist_ok=True)

    months = month_list(args.start, args.end)
    refresh = set(months[-args.refresh_last:]) if args.refresh_last > 0 else set()
    log.info("Mode=%s | %d months (%s to %s) | output: %s", args.mode, len(months), months[0], months[-1], out_dir)

    for label in tqdm(months, desc="months"):
        path = out_dir / f"{label}.parquet"
        if path.exists() and not args.force and label not in refresh:
            continue
        df = pull_month(client, label, args.mode, cfg)
        if df.empty:
            log.info("%s: no rows returned, skipping", label)
            continue
        tmp = path.with_suffix(".parquet.tmp")  # write then rename, so a crash never leaves a broken file
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        log.info("%s: %s rows -> %s", label, f"{len(df):,}", path.name)

    log.info("Done.")


if __name__ == "__main__":
    main()