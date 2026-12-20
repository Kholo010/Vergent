"""Chunk records into PostgreSQL, then embed the chunks and upsert them into Pinecone."""

import argparse
import logging
import sys

from vergent.config import MissingSettingError
from vergent.errors import describe_api_error
from vergent.ingestion.pipeline import index_pinecone, index_postgres


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-pinecone", action="store_true", help="only build Postgres chunks (no API keys)"
    )
    parser.add_argument(
        "--rebuild", action="store_true", help="delete all Pinecone vectors before upserting"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    n = index_postgres()
    print(f"Postgres: {n} chunks written.")
    if args.skip_pinecone:
        print("Pinecone: skipped (--skip-pinecone).")
        return
    try:
        upserted = index_pinecone(rebuild=args.rebuild)
    except MissingSettingError as exc:
        sys.exit(f"Pinecone: not indexed. {exc} Or run with --skip-pinecone.")
    except Exception as exc:
        message = describe_api_error(exc)
        if message is None:
            raise  # unexpected: keep the full traceback
        sys.exit(
            f"Pinecone: indexing stopped. {message}\n"
            "Postgres chunks are up to date; rerun this script to finish (upserts are idempotent)."
        )
    print(f"Pinecone: {upserted} vectors upserted.")


if __name__ == "__main__":
    main()
