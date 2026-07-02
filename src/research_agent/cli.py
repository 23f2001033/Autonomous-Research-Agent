"""Command-line entry point: run a research query and print/save the report."""

from __future__ import annotations

import argparse
import logging
import sys

from research_agent.agents.graph import run_research
from research_agent.report.renderer import to_json, to_markdown


def main() -> None:
    parser = argparse.ArgumentParser(prog="research-agent", description=__doc__)
    parser.add_argument("query", help="Natural-language research question")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of Markdown")
    parser.add_argument("-o", "--output", help="Write report to this file instead of stdout")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr)

    final_state = run_research(args.query)
    report = final_state.get("report")
    if report is None:
        print("Research failed to produce a report.", file=sys.stderr)
        sys.exit(1)

    rendered = to_json(report) if args.json else to_markdown(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(rendered)
        print(f"Report written to {args.output}", file=sys.stderr)
    else:
        print(rendered)


if __name__ == "__main__":
    main()
