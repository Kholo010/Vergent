"""Create the PostgreSQL schema. Use --reset to drop all Vergent tables first."""

import argparse

from vergent.db.repositories import apply_schema


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop all tables before creating")
    args = parser.parse_args()
    apply_schema(reset=args.reset)
    print("Schema applied" + (" (tables reset)" if args.reset else "") + ".")


if __name__ == "__main__":
    main()
