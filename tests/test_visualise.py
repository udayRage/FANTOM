"""The figures: they hold every pattern, and they refuse what they cannot show."""

import pytest

from fantom import FuzzyDatabase, Partition, mine, visualise

pytest.importorskip("matplotlib").use("Agg")
import matplotlib.pyplot as plt

POINTS = ["Point(139.7 35.6)", "Point(139.8 35.6)", "Point(135.5 34.7)"]


@pytest.fixture
def database():
    yield FuzzyDatabase.fromRows([[f"{p}.High" for p in POINTS]] * 3, [[0.9, 0.8, 0.3], [0.5, 0.6, 1], [0.2, 0.9, 1]],
                                 [1, 2, 4])
    plt.close("all")


def test_every_pattern_has_its_own_bar(database):
    found = mine(database, 0.1)
    ax = visualise.plotPatterns(found, 10, minLength=1, rename=lambda label: "same").axes[0]
    assert sorted(round(bar.get_width(), 6) for bar in ax.patches) == sorted(round(p.support, 6) for p in found)
    assert len({bar.get_y() for bar in ax.patches}) == len(ax.get_yticklabels()) == len(found) == 7
    long = mine(FuzzyDatabase.fromRows([["x" * 90 + ".High", "y" * 90 + ".Low"]], [[1, 1]]), 1)
    text = visualise.plotPatterns(long).axes[0].get_yticklabels()[0].get_text()
    assert len(text) < 100 and "High" in text and "Low" in text
    with pytest.raises(ValueError):
        visualise.plotPatterns(found, minLength=9)


def test_other_figures(database):
    found = mine(database, 0.1)
    lines = visualise.plotPartition(Partition(("Low", "High"), (5,), (2,)), 0, 10, "unit").axes[0].lines
    assert len(lines) == 2 and lines[1].get_ydata()[-1] == 1
    axes = visualise.plotSweep("minSup", [0.1, 0.9], [found, mine(database, 0.9)]).axes
    assert list(axes[0].lines[0].get_ydata()) == [7, 0]
    assert len(visualise.plotTimeline(database, [p.labels for p in found.top(2)]).axes) == 2
    pairs = [p.labels for p in found.top(3, 2)]
    assert len(visualise.plotMap(database.itemNames, pairs).axes[0].collections) == 4
    with pytest.raises(ValueError, match="three"):
        visualise.plotMap(database.itemNames, pairs + pairs)


def test_interactive_map(database):
    pytest.importorskip("plotly")
    figure = visualise.patternMap(mine(database, 0.1), count=2)
    assert len(figure.data) == 2 and set(figure.data[0].lat) <= {35.6, 34.7}
    with pytest.raises(ValueError):
        visualise.patternMap(mine(FuzzyDatabase.fromRows([["a.High", "b.High"]], [[1, 1]]), 1))
