"""Print the spans of one request as an indented tree.

    uv run python scripts/show_spans.py demo-1
"""

import sys

from sqlalchemy import select

from docylsis.db.models import Span
from docylsis.db.session import get_sessionmaker


def main(request_id: str) -> int:
    with get_sessionmaker()() as s:
        rows = list(s.scalars(select(Span).where(Span.request_id == request_id)))
    if not rows:
        print(f"no spans for request_id={request_id!r}")
        return 1
    children: dict[str | None, list[Span]] = {}
    for r in rows:
        children.setdefault(r.parent_id, []).append(r)

    def show(parent: str | None, depth: int) -> None:
        for r in sorted(children.get(parent, []), key=lambda r: r.start_ts):
            print(f"{'  ' * depth}{r.step:<20} {r.status:<6} {r.duration_ms:8.2f} ms  {r.attributes}")
            show(r.span_id, depth + 1)

    show(None, 0)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: show_spans.py <request_id>")
    sys.exit(main(sys.argv[1]))
