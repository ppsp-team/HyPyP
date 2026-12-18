"""Small helpers to build Jupyter rich displays (``_repr_html_``) for HyPyP objects.

The layout mimics the one of ``mne.Info``: collapsible sections containing key/value tables.
Values passed to ``html_section`` are expected to be already HTML-safe; use ``html_text``,
``html_yes_no`` or ``html_list`` to build them.
"""

from html import escape
from typing import Iterable


def html_text(value) -> str:
    return escape(str(value))


def html_yes_no(flag: bool, detail: str = "") -> str:
    text = "✔ yes" if flag else "✘ no"
    return f"{text} {escape(detail)}".strip()


def html_list(items: Iterable) -> str:
    items = list(items)
    if not items:
        return "<em>none</em>"
    return "<br>".join(escape(str(item)) for item in items)


def html_missing(text: str = "unknown") -> str:
    return f"<em>{escape(text)}</em>"


def html_section(title: str, rows: list[tuple[str, str]], open_: bool = True) -> str:
    body = "".join(
        f'<tr><th style="text-align:left;padding-right:1em;font-weight:normal">{escape(key)}</th>'
        f'<td style="text-align:left">{value}</td></tr>'
        for key, value in rows
    )
    return (
        f"<details{' open' if open_ else ''}>"
        f'<summary style="font-weight:bold;cursor:pointer">{escape(title)}</summary>'
        f'<table style="margin-left:1em">{body}</table></details>'
    )


def html_object(class_name: str, sections: list[str]) -> str:
    return f"<div><strong>{escape(class_name)}</strong>{''.join(sections)}</div>"
