"""Player-sum x dealer-card tables, separated by the usable-ace flag."""
DEALER = range(1, 11)
SUMS = {0: range(4, 22), 1: range(12, 22)}  # possible decision sums without / with a usable ace
ACE_TITLE = {0: "no usable ace", 1: "usable ace"}


def all_states():
    return [(p, d, ace) for ace in (0, 1) for p in SUMS[ace] for d in DEALER]


def grid(cell, ace, title):
    """Markdown table; `cell(state)` returns the text for one state."""
    lines = [f"**{title} — {ACE_TITLE[ace]}**", "",
             "| sum \\ dealer | " + " | ".join("A" if d == 1 else str(d) for d in DEALER) + " |",
             "| --- |" + " ---: |" * len(DEALER)]
    for p in reversed(SUMS[ace]):
        lines.append(f"| {p} | " + " | ".join(cell((p, d, ace)) for d in DEALER) + " |")
    return "\n".join(lines) + "\n"


def num(x, digits=3):
    return "·" if x is None else f"{x:+.{digits}f}"
