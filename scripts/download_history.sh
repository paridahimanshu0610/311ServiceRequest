#!/usr/bin/env bash
# Downloads daily aggregated counts (small, fast) from 2020 onward.
# Re-run any time. Finished months are skipped and the latest months are refreshed.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m src.ingestion.bulk_download --mode daily --start 2020-01 "$@"