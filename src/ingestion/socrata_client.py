"""Small client for the Socrata (SODA) API used by NYC Open Data.

Smoke test (run from the repo root):
    python -m src.ingestion.socrata_client
"""
from __future__ import annotations

import time
from typing import Iterator

import pandas as pd
import requests

from src.utils.config import get_app_token, load_config
from src.utils.logging import get_logger

log = get_logger(__name__)
RETRY_STATUS = {429, 500, 502, 503, 504}


class SocrataClient:
    def __init__(
        self,
        domain: str,
        dataset_id: str,
        app_token: str | None = None,
        timeout: int = 120,
        max_retries: int = 5,
    ):
        self.base_url = f"https://{domain}/resource/{dataset_id}.json"
        self.metadata_url = f"https://{domain}/api/views/{dataset_id}.json"
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        if app_token:
            self.session.headers["X-App-Token"] = app_token
        else:
            log.warning("No SOCRATA_APP_TOKEN found. Requests may be throttled.")

    @classmethod
    def from_config(cls) -> "SocrataClient":
        cfg = load_config()["socrata"]
        return cls(
            domain=cfg["domain"],
            dataset_id=cfg["dataset_id"],
            app_token=get_app_token(),
            timeout=cfg.get("timeout_seconds", 120),
            max_retries=cfg.get("max_retries", 5),
        )

    # ------------------------------------------------------------------ HTTP
    def _get(self, url: str, params: dict | None = None) -> requests.Response:
        """GET with retries and exponential backoff on temporary errors."""
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code in RETRY_STATUS:
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()
                return resp
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as err:
                response = getattr(err, "response", None)
                if response is not None and response.status_code not in RETRY_STATUS:
                    raise  # real client error (bad query, bad token, ...). Do not retry.
                last_err = err
                wait = min(2**attempt, 60)
                log.warning("Request failed (%s). Retry %d/%d in %ds", err, attempt + 1, self.max_retries, wait)
                time.sleep(wait)
        raise RuntimeError(f"Request failed after {self.max_retries} attempts") from last_err

    # ------------------------------------------------------------------ Queries
    def iter_pages(
        self,
        select: str | None = None,
        where: str | None = None,
        order: str | None = None,
        group: str | None = None,
        page_size: int = 50_000,
        max_rows: int | None = None,
    ) -> Iterator[list[dict]]:
        """Yield pages (lists of dict rows). Always pass `order` for stable paging."""
        if order is None:
            log.warning("No $order given. Paging can skip or repeat rows.")
        offset, fetched = 0, 0
        while True:
            limit = page_size if max_rows is None else min(page_size, max_rows - fetched)
            if limit <= 0:
                break
            params: dict = {"$limit": limit, "$offset": offset}
            if select:
                params["$select"] = select
            if where:
                params["$where"] = where
            if order:
                params["$order"] = order
            if group:
                params["$group"] = group
            rows = self._get(self.base_url, params).json()
            if not rows:
                break
            yield rows
            fetched += len(rows)
            offset += len(rows)
            if len(rows) < limit:
                break

    def fetch_dataframe(self, **kwargs) -> pd.DataFrame:
        frames = [pd.DataFrame(page) for page in self.iter_pages(**kwargs)]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def count(self, where: str | None = None) -> int:
        params = {"$select": "count(*) AS n"}
        if where:
            params["$where"] = where
        return int(self._get(self.base_url, params).json()[0]["n"])

    def columns(self) -> list[tuple[str, str]]:
        """List of (field_name, data_type) from the dataset metadata."""
        meta = self._get(self.metadata_url).json()
        return [(c["fieldName"], c.get("dataTypeName", "?")) for c in meta.get("columns", [])]


if __name__ == "__main__":
    client = SocrataClient.from_config()
    print("Token loaded:", bool(get_app_token()))
    print("Total rows:", f"{client.count():,}")
    since_2020 = client.count(where="created_date >= '2020-01-01T00:00:00'")
    print("Rows since 2020-01-01:", f"{since_2020:,}")
    cols = client.columns()
    print(f"\n{len(cols)} columns:")
    for name, dtype in cols:
        print(f"  {name:40s} {dtype}")
    sample = client.fetch_dataframe(order="created_date DESC", max_rows=5)
    print("\nLatest 5 records (transposed):")
    print(sample.T)