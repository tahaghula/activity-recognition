"""Fails when the README says something else than results/results.json, or links to a file that isn't there."""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROWS = {
    "Always say the most common activity": "Most common activity",
    "Random forest, default settings": "Random forest, defaults",
    "Neural network, default settings": "Neural network, defaults",
    "Logistic regression, C 0.1 (chosen)": "Logistic regression, C 0.1",
}


def problems(readme: str, r: dict) -> list[str]:
    chosen, leak = r["test"][r["chosen"]], r["leak"].values()
    low, high = chosen["range_95"]
    people = r["per_person"].values()
    neural, best = r["test"]["Neural network, defaults"], r["chosen"]
    more = {4: "four"}.get(neural["right"] - r["test"][best]["right"], "?")
    expected = [
        f"About {chosen['accuracy']:.0%} of the time",
        f"that way score about {min(m['mixed'] for m in leak):.0%}",
        f"Three models score about {min(m['mixed'] for m in leak):.0%} when people are mixed",
        f"The neural network did {more} readings better",
        f"each of the nine people runs from {min(people):.0%} to nearly 100%",
        f"{chosen['right']:,} of {chosen['windows']:,} readings",
        f"from {low:.0%} to {high:.0%}",
        f"score {min(m['by_person'] for m in leak):.0%} to {max(m['by_person'] for m in leak):.0%}".replace("% to", " to"),
        f"({r['sitting_standing_errors']} of {r['errors']})",
        f"gap of {100 * min(m['mixed'] - m['by_person'] for m in leak):.0f} to {100 * max(m['mixed'] - m['by_person'] for m in leak):.0f} points",
        f"it was right {min(people):.0%} of the time",
    ]
    flat = " ".join(readme.split())
    found = [f"README doesn't say: {text}" for text in expected if text not in flat]
    table = {re.sub(r"\*", "", a).strip(): (b, c) for a, b, c in re.findall(r"^\| (.+?) \| [^\d\n|]*([\d.]+)%[^\n|]*\| [^\d\n|]*([\d.]+)%", readme, re.M)}
    for label, name in ROWS.items():
        want = (f"{100 * r['cross_validation'][name]['mean']:.1f}", f"{100 * r['test'][name]['accuracy']:.1f}")
        if table.get(label) != want:
            found.append(f"README table, {label}: {table.get(label)}, results: {want}")
    return found


def dead_links() -> list[str]:
    found = []
    for page in [HERE / "README.md", *sorted((HERE / "docs").glob("*.md"))]:
        for link in re.findall(r"\]\((?!https?:)([^)#\s]+)", page.read_text(encoding="utf-8")):
            if not (page.parent / link).exists():
                found.append(f"{page.name}: no such file: {link}")
    return found


if __name__ == "__main__":
    wrong = problems((HERE / "README.md").read_text(encoding="utf-8"), json.loads((HERE / "results/results.json").read_text())) + dead_links()
    print("\n".join(wrong) or "The README matches the results")
    sys.exit(bool(wrong))
