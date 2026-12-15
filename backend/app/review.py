"""Inspect one quarantined result on the machine that owns the journal."""
import argparse
import json
from .runtime import journal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_id")
    event = journal().quarantined(parser.parse_args().event_id)
    if event is None:
        parser.exit(1, "No retained quarantine entry with this ID.\n")
    print(json.dumps(event, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
