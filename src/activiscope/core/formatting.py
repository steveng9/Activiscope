"""Plain-text formatting helpers for printing results in a terminal or notebook."""

from collections.abc import Iterable, Sequence


def format_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Lay out rows as left-aligned columns under the given headers.

    Example::

        >>> print(format_table(("step", "kind"), [(0, "Linear"), (1, "ReLU")]))
        step  kind
        0     Linear
        1     ReLU
    """
    cells = [list(map(str, headers)), *([str(value) for value in row] for row in rows)]
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    render = lambda row: "  ".join(  # noqa: E731
        cell.ljust(width) for cell, width in zip(row, widths, strict=True)
    )
    return "\n".join(render(row).rstrip() for row in cells)
