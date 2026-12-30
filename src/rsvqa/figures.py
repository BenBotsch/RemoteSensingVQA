"""The figures of the README, drawn from ``results/`` and the images."""

import argparse
import json
import textwrap
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import figkit
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from figkit import Theme
from matplotlib.figure import Figure

from rsvqa.analyze import COUNT_CLASSES, NAMES, TYPES
from rsvqa.dataset import DATA, Example, load_split
from rsvqa.metrics import is_correct
from rsvqa.model import read_image
from rsvqa.report import RESULTS, SPLITS, select

# The default backend opens a window per figure on a desktop.
matplotlib.use("Agg")

FIGURES = Path("docs/figures")
KINDS = {
    "presence": "Presence\n(yes or no)",
    "comp": "Comparison\n(yes or no)",
    "count": "Count\n(five classes)",
    "rural_urban": "Rural or urban",
}
MARKERS = ("s", "^", "D", "o")


def accuracy_figure(analysis: dict[str, Any]) -> figkit.Draw:
    """Accuracy per question type, one marker per run."""
    runs = analysis["runs"]
    rows = ["all", *TYPES]

    def draw(theme: Theme) -> Figure:
        figure, ax = plt.subplots(figsize=(6.4, 3.8))
        for index, run in enumerate(runs):
            values = [run["accuracy"], *(run["accuracy_by_type"][k] for k in TYPES)]
            ax.plot(
                [100 * v for v in values],
                range(len(rows)),
                linestyle="none",
                marker=MARKERS[index],
                markersize=8,
                color=theme.series[index],
                label=NAMES[run["name"]],
            )
        ax.set_yticks(range(len(rows)), ["All questions", *(KINDS[k] for k in TYPES)])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel(f"accuracy on the {analysis['split']} split in %")
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        figkit.category_axis(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.2), ncols=2)
        return figure

    return draw


def count_figure(analysis: dict[str, Any]) -> figkit.Draw:
    """Which class the focus run answers for each true class of a count."""
    counts = {(r["true"], r["predicted"]): r["questions"] for r in analysis["answers"]["count"]}
    table = np.array([[counts.get((t, p), 0) for p in COUNT_CLASSES] for t in COUNT_CLASSES])
    shares = 100 * table / table.sum(axis=1, keepdims=True).clip(1)

    def draw(theme: Theme) -> Figure:
        figure, ax = plt.subplots(figsize=(6.4, 3.8))
        figkit.heatmap(
            ax,
            shares,
            theme,
            rows=COUNT_CLASSES,
            columns=COUNT_CLASSES,
            fmt="{:.0f}",
            limits=(0, 100),
        )
        # Square cells would leave a third of the canvas empty.
        ax.set_aspect("auto")
        ax.set_xlabel("answered")
        ax.set_ylabel("true number")
        return figure

    return draw


def first_errors(examples: Sequence[Example], predictions: Sequence[str]) -> list[int]:
    """The first wrong answer of each question type, so nobody picks the images."""
    found = {}
    for index, (example, prediction) in enumerate(zip(examples, predictions, strict=True)):
        kind = example.question_type
        if kind not in found and not is_correct(kind, prediction, example.answer):
            found[kind] = index
    return [found[k] for k in TYPES if k in found]


def errors_figure(examples: Sequence[Example], predictions: Sequence[str]) -> figkit.Draw:
    """One wrong answer per question type with its image."""
    chosen = first_errors(examples, predictions)
    with zipfile.ZipFile(DATA / "Images_LR.zip") as archive:
        images = [np.asarray(read_image(archive, examples[i].image_id)) for i in chosen]

    def draw(theme: Theme) -> Figure:
        figure, axes = plt.subplots(1, len(chosen), figsize=(6.4, 3.0), squeeze=False)
        for ax, index, image in zip(axes[0], chosen, images, strict=True):
            example = examples[index]
            ax.imshow(image)
            ax.set_axis_off()
            words = textwrap.fill(example.question, 20)
            answers = f"true: {example.answer}\nanswered: {predictions[index].strip()}"
            ax.text(
                0,
                -0.06,
                f"{words}\n\n{answers}",
                transform=ax.transAxes,
                va="top",
                fontsize=theme.type.annotation,
                color=theme.ink,
            )
        figure.subplots_adjust(left=0, right=1, top=1, bottom=0.45, wspace=0.12)
        return figure

    return draw


def main() -> None:
    """Write ``docs/figures/``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, default="test")
    args = parser.parse_args()
    analysis = json.loads((RESULTS / f"{args.split}.json").read_text(encoding="utf-8"))
    analysis["split"] = args.split
    run = json.loads(
        (RESULTS / args.split / f"{analysis['focus']}.json").read_text(encoding="utf-8")
    )
    examples = select(load_split(DATA, args.split), args.split)
    figures = {
        "accuracy": (accuracy_figure(analysis), figkit.WEB),
        "count": (count_figure(analysis), figkit.WEB),
        "errors": (errors_figure(examples, run["predictions"]), figkit.PHOTO),
    }
    for name, (draw, outputs) in figures.items():
        for path in figkit.render(FIGURES, name, draw, outputs):
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
