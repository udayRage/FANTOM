"""Draws all pictures of this folder: ``python docs/multimedia/build.py [framework] [images] [gifs]``.

The numbers in the pictures and the output in the animations come from running ATFPM. Needs matplotlib and Pillow."""

import contextlib
import io
import sys
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image, ImageDraw, ImageFont

from atfpm import FuzzyDatabase, Neighbours
from atfpm.patterns import (correlated, coverage, frequent, georeferenced, georeferencedPeriodic, partiallyPeriodic, periodic,
                            segmentPeriodic)

HERE = Path(__file__).parent
INK, SOFT, LINE, GREEN, DARK, PINK, PALE, RED = ("#0a1511", "#48564f", "#c3cfc9", "#00a86b", "#007a4e", "#ffd6e0", "#f3f6f4",
                                                "#c4003d")
matplotlib.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "text.color": INK})

NAMES = ["A.Unhealthy", "B.Unhealthy", "C.Unhealthy"]
DEGREES = np.array([[.9, .8, 0, .7, .9, 0, 0, .8], [.7, .9, 0, .6, .8, 0, 0, .9], [0, .4, .8, 0, .3, .9, .7, 0]])
SETUP = '''import atfpm

# PM2.5 at the stations A, B and C, hour by hour: how "Unhealthy" is it?
A, B, C = "A.Unhealthy", "B.Unhealthy", "C.Unhealthy"
rows = [[A, B], [A, B, C], [C], [A, B], [A, B, C], [C], [C], [A, B]]
degrees = [[.9, .7], [.8, .9, .4], [.8], [.7, .6],
           [.9, .8, .3], [.9], [.7], [.8, .9]]
database = atfpm.FuzzyDatabase.fromRows(rows, degrees,
                                        stamps=[1, 2, 3, 4, 5, 6, 7, 8])
'''
CALLS = {
    "frequent": "found = atfpm.patterns.frequent(database, minSup=3)",
    "correlated": "found = atfpm.patterns.correlated(database, minSup=0.05,\n                                  minAllConf=0.5)",
    "periodic": "found = atfpm.patterns.periodic(database, minSup=3, maxPer=3)",
    "partiallyPeriodic": "found = atfpm.patterns.partiallyPeriodic(database, minSup=3,\n                                         maxIAT=2, minPS=3)",
    "segmentPeriodic": "days = database.segments(4)          # two segments of four hours\nfound = atfpm.patterns.segmentPeriodic(days, minSup=1)",
    "georeferenced": 'near = atfpm.Neighbours({"A": ["B"], "B": ["A"], "C": []})\nfound = atfpm.patterns.georeferenced(database, near, minSup=0.05)',
    "georeferencedPeriodic": 'near = atfpm.Neighbours({"A": ["B"], "B": ["A"], "C": []})\nfound = atfpm.patterns.georeferencedPeriodic(database, near,\n                                             minSup=3, maxPer=3)',
    "coverage": "found = atfpm.patterns.coverage(database, minRF=0.3, minCS=0.8,\n                                maxOR=0.3)"}
SHOW = "\nprint(found)\nfor labels, measures in found.top(4):\n    print(*labels, measures)"


def example() -> FuzzyDatabase:
    rows = [[NAMES[i] for i in range(3) if DEGREES[i, t]] for t in range(8)]
    return FuzzyDatabase.fromRows(rows, [[float(DEGREES[i, t]) for i in range(3) if DEGREES[i, t]] for t in range(8)],
                                  stamps=list(range(1, 9)))


# -- drawing -------------------------------------------------------------------------------------------------------------
def canvas(width, height):
    figure = plt.figure(figsize=(width / 100, height / 100), dpi=150, facecolor="white")
    axes = figure.add_axes([0, 0, 1, 1])
    axes.set(xlim=(0, width), ylim=(height, 0))
    axes.axis("off")
    return figure, axes


def box(axes, x, y, w, h, fill="white", edge=LINE, line=1.5, radius=10):
    axes.add_patch(FancyBboxPatch((x + radius, y + radius), w - 2 * radius, h - 2 * radius, facecolor=fill, edgecolor=edge,
                                  linewidth=line, boxstyle=f"round,pad={radius},rounding_size={radius}"))


def text(axes, x, y, words, size=13, bold=False, color=INK, wrap=None, center=False, mono=False):
    words = "\n".join(textwrap.fill(part, wrap) if wrap else part for part in words.split("\n"))
    axes.text(x, y, words, fontsize=size * .72, fontweight="bold" if bold else "normal", color=color, va="top", linespacing=1.3,
              ha="center" if center else "left", **({"family": "DejaVu Sans Mono"} if mono else {}))


def arrow(axes, start, end, label=None, at=None, dashed=False, color=INK, center=True):
    axes.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=16, linewidth=2, color=color, shrinkA=0,
                                   shrinkB=0, linestyle="--" if dashed else "-"))
    if label:
        text(axes, *at, label, 12, color=color if color != INK else SOFT, center=center)


def store(figure, name):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor="white")
    plt.close(figure)
    Image.open(buffer).convert("RGB").save(HERE / name, quality=88, optimize=True, progressive=True)


# -- the framework ---------------------------------------------------------------------------------------------------------
def framework():
    figure, axes = canvas(1600, 1130)
    text(axes, 30, 22, "ATFPM: Agentic Transfer Learning based Fuzzy Pattern Mining", 29, True)

    def panel(x, y, w, h, title, fill=PALE, edge=LINE):
        box(axes, x, y, w, h, fill, edge)
        text(axes, x + 18, y + 14, title, 18, True)

    def item(x, y, w, h, title, words, wrap, fill="white", edge=LINE, size=13.5):
        box(axes, x, y, w, h, fill, edge)
        text(axes, x + 12, y + 11, title, 15.5, True)
        text(axes, x + 12, y + 35, words, size, wrap=wrap)

    panel(30, 85, 240, 485, "Input")
    for i, (title, words) in enumerate((("Fuzzy database", "labels with degrees between 0 and 1, with time or segments"),
                                        ("Table of numbers", "becomes fuzzy through membership functions"),
                                        ("Neighbours", "optional: places, or a distance in km"),
                                        ("Request", "in words, or as parameters"))):
        item(45, 128 + i * 108, 210, 98, title, words, 29)

    panel(330, 85, 930, 485, "Agents plan, run, check and learn")
    agents = [("1  Dataset", "profiles the data and proposes membership functions"),
              ("2  Requirement", "turns the request into a mining task"),
              ("3  Configuration", "transfers thresholds and settings from past runs"),
              ("4  Optimization", "adapts the settings by short trial runs"),
              ("5  You", "approve the plan, change it, or reject it"),
              ("6  Execution", "runs the search in its own process, within limits"),
              ("7  Monitoring", "classifies a failure and decides on a retry"),
              ("8  Validation", "recomputes the result without the engine"),
              ("9  Reporting", "writes a report in which every number has a source"),
              ("10  Learning", "records the run and your decision")]
    for i, (title, words) in enumerate(agents):
        x, y = 348 + (i % 5) * 181, 135 + (i // 5) * 218
        person = title.endswith("You")
        item(x, y, 166, 158, title, words, 18, PINK if person else "white", RED if person else DARK, 15.5)
        if i % 5 < 4:
            arrow(axes, (x + 166, y + 79), (x + 181, y + 79))
    axes.plot([348 + 4 * 181 + 83] * 2, [293, 323], color=INK, linewidth=2)
    axes.plot([348 + 4 * 181 + 83, 431], [323, 323], color=INK, linewidth=2)
    arrow(axes, (431, 323), (431, 353))
    text(axes, 348, 526, "Only execution settings are tuned. Thresholds and membership functions define the result, so a person "
         "approves them.", 13, color=SOFT)

    panel(1320, 85, 250, 485, "Output")
    for i, (title, words) in enumerate((("Patterns", "with their measures"),
                                        ("Report", "plan, costs, explanation, and a log that shows any change"),
                                        ("Certificate", "exact, partial or refuted"),
                                        ("Optional features", "which ones were on and which were off"))):
        item(1335, 128 + i * 108, 220, 98, title, words, 30)
    arrow(axes, (270, 325), (330, 325))
    arrow(axes, (1260, 325), (1320, 325))

    panel(330, 640, 450, 460, "Mining engine")
    item(348, 685, 414, 190, "Co-occurrence search", "Multithreaded depth-first search with exact arithmetic. "
         "Constraints can be combined:", 58)
    for i, name in enumerate(("frequent", "correlated", "periodic", "partially periodic", "segment-periodic", "georeferenced",
                              "georef. periodic")):
        x, y = 360 + (i % 3) * 132, 770 + (i // 3) * 33
        box(axes, x, y, 126, 27, "#d5f0e4", "#d5f0e4", 1, 6)
        text(axes, x + 63, y + 6, name, 12, center=True)
    item(348, 887, 414, 86, "Coverage search", "A few items that reach many rows and rarely repeat each other", 58)
    item(348, 985, 414, 100, "Techniques that change only the cost", "threads, adaptive join, galloping, resting bound, order "
         "of the labels: each can be on or off", 60)
    panel(810, 640, 450, 460, "Knowledge on this computer")
    item(828, 685, 414, 160, "experience.sqlite: every run", "features of the data, hardware, thresholds, settings, runtime, "
         "memory, energy if measurable, success, verdict of the check, who chose what, and whether you agreed. For one or many "
         "users.", 60)
    item(828, 857, 414, 76, "partitions.json", "the membership functions that a person approved", 60)
    item(828, 945, 414, 140, "Models", "predict the number of patterns, the runtime and the memory. They learn from new runs, "
         "are stored, and can be retrained every night. They abstain if no earlier dataset is similar.", 60, "#d5f0e4", DARK)
    arrow(axes, (480, 570), (480, 640), "task and\nsettings", (438, 588))
    arrow(axes, (640, 640), (640, 570), "patterns\nand costs", (686, 588))
    arrow(axes, (960, 640), (960, 570), "advice for 1, 3, 4", (890, 596))
    arrow(axes, (1130, 570), (1130, 640), "runs, from 10", (1186, 596))

    panel(1320, 640, 250, 460, "Server (optional)", PINK, RED)
    item(1335, 685, 220, 120, "Encrypted pool", "runs of all clients, without rows, labels or names", 30)
    item(1335, 817, 220, 96, "Pooled model", "clients train on it together with their own runs", 30)
    item(1335, 925, 220, 160, "Four modes", "isolated\ndownload only\nupload only\nboth directions", 30)
    arrow(axes, (1260, 745), (1320, 745), "runs", (1290, 722), True, RED)
    arrow(axes, (1320, 865), (1260, 865), "model", (1290, 842), False, RED)

    panel(30, 640, 240, 460, "Also possible")
    item(45, 685, 210, 128, "Without agents", "atfpm.mine(...) calls the engine directly and stores nothing", 29)
    item(45, 825, 210, 128, "Language model", "may read the request (2) and word the explanation (9); never sees rows", 29)
    item(45, 965, 210, 120, "Feedback", "a form on GitHub, sent only by you", 29)
    arrow(axes, (270, 750), (330, 750))
    store(figure, "framework.jpg")


# -- one picture for each algorithm --------------------------------------------------------------------------------------------
def grid(axes, x, y, values, rows, columns, cell=(66, 46), marked=(), color=None):
    """Degrees as shaded cells; ``marked`` rows are drawn in pink."""
    w, h = cell
    for j, name in enumerate(columns):
        text(axes, x + j * w + w / 2, y - 24, str(name), 13, color=SOFT, center=True)
    for i, name in enumerate(rows):
        text(axes, x - 14 - len(name) * 7.2, y + i * h + h / 2 - 9, name, 14, True)
        for j, value in enumerate(values[i]):
            shade = matplotlib.colors.to_rgba(RED if i in marked else color or GREEN, .75 * value)
            axes.add_patch(Rectangle((x + j * w, y + i * h), w - 3, h - 3, facecolor=shade if value else PALE, edgecolor="none"))
            text(axes, x + j * w + w / 2 - 1, y + i * h + h / 2 - 10, f"{value:g}" if value else "·", 14, center=True)


def timeline(axes, x, y, stamps, gaps, width=66, limit=3):
    """Occurrences on a line, with the gaps above; a gap over the limit is pink."""
    axes.plot([x - width / 2, x + 7.5 * width], [y, y], color=INK, linewidth=2)
    for t in stamps:
        axes.add_patch(Circle((x + (t - 1) * width + width / 2, y), 8, facecolor=DARK, edgecolor="white", zorder=3))
    for a, b in gaps:
        good = b - a <= limit
        left, right = x + (a - 1) * width + width / 2, x + (b - 1) * width + width / 2
        axes.add_patch(FancyArrowPatch((left, y + 10), (right, y + 10), arrowstyle="-", linewidth=2, color=DARK if good else RED,
                                       connectionstyle="arc3,rad=0.35"))
        text(axes, (left + right) / 2, y + 16 + 14 * (b - a), str(b - a), 14, True, DARK if good else RED, center=True)


def places(axes, x, y):
    for (a, b), name in (((60, 70), "A"), ((150, 120), "B"), ((330, 40), "C")):
        near = name != "C"
        axes.add_patch(Circle((x + a, y + b), 24, facecolor=RED if near else GREEN, alpha=.75, edgecolor="none", zorder=3))
        text(axes, x + a, y + b - 10, name, 15, True, "white", center=True)
    axes.plot([x + 60, x + 150], [y + 70, y + 120], color=INK, linewidth=2.5)
    text(axes, x + 105, y + 152, "neighbours", 13, color=SOFT, center=True)
    text(axes, x + 330, y + 74, "too far away", 13, color=SOFT, center=True)


def images():
    database, (a, b, c) = example(), NAMES
    pair = np.minimum(DEGREES[0], DEGREES[1])
    near = Neighbours({"A": ["B"], "B": ["A"], "C": []})
    both = frequent(database, 3)[a, b]["support"]
    loose = frequent(database, .05)[a, c]["support"]
    conf = correlated(database, .05, .5)[a, b]["allConf"]
    gap = periodic(database, 3, 3)[a, b]["periodicity"]
    back = partiallyPeriodic(database, 3, 2, 3)[a, b]["periodicSupport"]
    fold = segmentPeriodic(database.segments(4), 1)
    segment = next(m["support"] for labels, m in fold if len(labels) == 2 and all("A" in x for x in labels))
    near1, near2 = georeferenced(database, near, .05), georeferencedPeriodic(database, near, 3, 3)
    assert (a, b) in dict(near1) and (a, c) not in dict(near1) and (a, b) in dict(near2)
    covered = coverage(database, .3, .8, .3)[a, c]["coverage"]
    overlap = np.minimum(DEGREES[0], DEGREES[2]).sum() / DEGREES[2].sum()
    stamps = [t + 1 for t in range(8) if pair[t]]
    inner = list(zip(stamps, stamps[1:]))
    AB, hours = "{A, B}", [f"{t} h" for t in range(1, 9)]
    base = lambda axes: grid(axes, 110, 200, [*DEGREES, pair], ["A", "B", "C", AB], hours, marked=(3,))

    def draw(name, title, question, steps, picture):
        figure, axes = canvas(1200, 660)
        axes.add_patch(Rectangle((0, 0), 1200, 112, facecolor=DARK))
        text(axes, 40, 20, title, 30, True, "white")
        text(axes, 40, 68, question, 18, color="white")
        picture(axes)
        text(axes, 720, 150, "How it works", 18, True)
        y = 188
        for i, step in enumerate(steps, 1):
            lines = textwrap.wrap(step, 47)
            axes.add_patch(Circle((733, y + 11), 13, facecolor=DARK, edgecolor="none"))
            text(axes, 733, y + 2, str(i), 13.5, True, "white", center=True)
            text(axes, 758, y, "\n".join(lines), 15.5)
            y += 24 * len(lines) + 16
        box(axes, 30, 552, 1140, 58, PALE, PALE)
        text(axes, 50, 570, " ".join(CALLS[name].split("found = ")[-1].split()), 16, mono=True)
        store(figure, f"{name}.jpg")

    def times(axes, gaps, limit):
        base(axes)
        timeline(axes, 110, 420, stamps, gaps, limit=limit)

    draw("frequent", "Frequent patterns", "Which items occur together often?", [
        "Every station is unhealthy only to a degree, between 0 and 1, in each hour.",
        "The degree of {A, B} in an hour is the smaller one of its two degrees.",
        f"The support is their sum: {both:g}. It reaches minSup = 3, so {{A, B}} is frequent.",
        "A longer pattern never has a larger support, so that whole branches of the search can be skipped."], base)
    draw("correlated", "Correlated patterns", "Which items belong together, also if they are rare?", [
        f"The support of {{A, B}} is {both:g}. Its most common label occurs in 5 hours.",
        f"The all-confidence is {both:g} / 5 = {conf:.2f}. It reaches minAllConf = 0.5.",
        f"{{A, C}} has the support {loose:g} and the all-confidence {loose:g} / 5 = {loose / 5:.2f}: together by chance, so it is dropped.",
        "minSup can be low, here 5% of the rows, without a flood of patterns."], base)
    draw("periodic", "Periodic patterns", "Which items occur together regularly?", [
        "The support of a pattern is counted as for frequent patterns.",
        "The gaps between its hours are measured, also the one before the first and after the last hour.",
        f"The longest gap is the periodicity: {gap}. It is within maxPer = 3, so {{A, B}} is periodic.",
        "One gap that is too long is enough to drop a pattern and all its extensions."],
        lambda axes: times(axes, inner, 3))
    draw("partiallyPeriodic", "Partially periodic patterns", "Which are regular for some time, even if absent for long at others?", [
        "Only the times between two occurrences count.",
        f"{back} of them are at most maxIAT = 2 hours (green). One is longer (red) and is tolerated.",
        f"The periodic support is {back}. It reaches minPS = 3, so {{A, B}} is partially periodic.",
        "A long pause, such as a holiday, does not hide the pattern."], lambda axes: times(axes, inner, 2))
    folded = DEGREES[0].reshape(2, 4)

    def segments(axes):
        text(axes, 110, 140, "Station A, cut into segments of four hours", 15, color=SOFT)
        grid(axes, 190, 200, folded, ["segment 1", "segment 2"], ["1st h", "2nd h", "3rd h", "4th h"], (100, 60))
        grid(axes, 190, 390, [[min(r[0], r[3])] for r in folded], ["segment 1", "segment 2"], ["1st and 4th hour"], (180, 50),
             (0, 1))

    draw("segmentPeriodic", "Segment-periodic patterns", "Which events happen at the same time of the day, day after day?", [
        "The rows are cut into segments of equal length, such as days.",
        "An event is an item at a position in the segment: A in the 1st hour, A in the 4th hour.",
        f"In both segments A is unhealthy in the 1st and in the 4th hour. The smaller degrees add up to {segment:g}.",
        "This reaches minSup = 1, so the two events form a pattern."], segments)

    def geography(axes):
        places(axes, 110, 128)
        grid(axes, 110, 350, [pair, np.minimum(DEGREES[0], DEGREES[2])], [AB, "{A, C}"], hours, marked=(0,))

    draw("georeferenced", "Georeferenced patterns", "Which nearby places behave alike at the same time?", [
        "Neighbours come from a file, or from coordinates and a distance in km.",
        "Only items that are all neighbours of each other are combined.",
        f"A and B are neighbours, and their support is {both:g}: a pattern.",
        f"{{A, C}} has the support {loose:g} and reaches minSup = 5% of the rows, but the places are not neighbours. It is never counted."],
        geography)

    def geographyInTime(axes):
        places(axes, 110, 128)
        grid(axes, 110, 350, [pair], [AB], hours, marked=(0,))
        timeline(axes, 110, 430, stamps, inner)

    draw("georeferencedPeriodic", "Georeferenced periodic patterns", "Which nearby places behave alike regularly?", [
        "Only neighbours are combined, as for georeferenced patterns.",
        f"The support of {{A, B}} is {both:g} and reaches minSup = 3.",
        f"Its longest gap is {gap} hours and stays within maxPer = 3.",
        "Both tests are made in one search, which stops a branch as soon as one of them fails."], geographyInTime)
    draw("coverage", "Coverage patterns", "Which few items reach many rows without repeating each other?", [
        "Here the degree of {A, C} in an hour is the larger one of its two degrees.",
        f"The sum is {covered:g} of 8 hours, or {covered / 8:.0%}. It reaches minCS = 0.8.",
        f"C repeats {overlap:.0%} of its own support in the hours of A, within maxOR = 0.3.",
        "B would only repeat A, so that {A, B} is dropped: two stations are enough to watch most hours."],
        lambda axes: grid(axes, 110, 200, [*DEGREES, np.maximum(DEGREES[0], DEGREES[2])], ["A", "B", "C", "{A, C}"], hours,
                          marked=(3,)))


# -- animations ------------------------------------------------------------------------------------------------------------
def run(code) -> list[str]:
    """What the code prints. The runtime differs from run to run and is left out."""
    import re
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(code, {})
    return re.sub(r", \d+\.\d+ s\)", ")", out.getvalue()).rstrip().split("\n")


def animate(name, title, parts):
    """``parts`` is a list of (typed lines, printed lines)."""
    find = lambda file, size: ImageFont.truetype(matplotlib.font_manager.findfont(file), size)
    mono, bold = find("DejaVu Sans Mono", 17), find(matplotlib.font_manager.FontProperties(family="Liberation Sans", weight="bold"), 22)
    height = 86 + 25 * (sum(len(t) + len(o) + 1 for t, o in parts))
    frames, waits, shown = [], [], []

    def frame(wait):
        image = Image.new("RGB", (940, height), "#04140d")
        pen = ImageDraw.Draw(image)
        pen.rectangle((0, 0, 940, 52), fill=DARK)
        pen.text((24, 12), title, font=bold, fill="white")
        for i, (line, kind) in enumerate(shown):
            comment = line.strip().startswith("#")
            pen.text((24, 68 + 25 * i), line, font=mono, fill="#ffd6e0" if kind else "#8fb3a3" if comment else "#eaf5ef")
        frames.append(image.quantize(24))
        waits.append(wait)

    frame(600)
    for typed, printed in parts:
        for line in typed:
            shown.append((line, False))
            frame(450 if line.strip() else 150)
        waits[-1] = 1200
        for line in printed:
            shown.append((line, True))
        frame(3000)
        shown.append(("", False))
    waits[-1] = 7000
    assert max(mono.getlength(line) for line, _ in shown) < 900, (name, max((line for line, _ in shown), key=len))
    frames[0].save(HERE / f"{name}.gif", save_all=True, append_images=frames[1:], duration=waits, loop=0, optimize=True)


def gifs():
    titles = {"frequent": "Frequent patterns", "correlated": "Correlated patterns", "periodic": "Periodic patterns",
              "partiallyPeriodic": "Partially periodic patterns", "segmentPeriodic": "Segment-periodic patterns",
              "georeferenced": "Georeferenced patterns", "georeferencedPeriodic": "Georeferenced periodic patterns",
              "coverage": "Coverage patterns"}
    for name, title in titles.items():
        code = CALLS[name] + SHOW
        animate(name, title + " in Python", [(SETUP.rstrip().split("\n"), []), (code.split("\n"), run(SETUP + "\n" + code))])


if __name__ == "__main__":
    for what in sys.argv[1:] or ("framework", "images", "gifs"):
        {"framework": framework, "images": images, "gifs": gifs}[what]()
