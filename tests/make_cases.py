"""Write the test cases in ``tests/cases``: python tests/make_cases.py

The expected results come from ``tests/reference.py``, which enumerates the definitions with exact fractions and shares
no code with FATHOM. Every case is small enough to be checked by hand.
"""

import json
from pathlib import Path

import reference

FOLDER = Path(__file__).with_name("cases")

HOURS = ["1\tPM.High\tNO2.High\tWind.Low:0.8\t0.6\t0.9", "2\tPM.High\tPM.Low\tNO2.High\tWind.Low:0.7\t0.3\t0.5\t1",
         "3\tPM.Low\tNO2.Low\tWind.High:1\t0.8\t0.7", "5\tPM.High\tNO2.High\tNO2.Low\tWind.Low:0.9\t0.4\t0.6\t0.2",
         "6\tPM.High\tNO2.High\tWind.High:0.5\t0.5\t0.5", "9\tPM.Low\tNO2.High\tWind.Low:0.6\t0.1\t0.8"]
BASKETS = [line.split("\t", 1)[1] for line in HOURS]
SENSORS = ["1\tPoint(139.7 35.6).High\tPoint(139.8 35.6).High\tPoint(135.5 34.7).High:0.9\t0.8\t0.7",
           "2\tPoint(139.7 35.6).High\tPoint(139.8 35.6).High\tPoint(139.9 35.6).Low:0.6\t0.6\t1",
           "4\tPoint(139.7 35.6).High\tPoint(139.8 35.6).Low\tPoint(135.5 34.7).High:0.5\t0.5\t0.5",
           "5\tPoint(139.7 35.6).High\tPoint(139.8 35.6).High\tPoint(139.9 35.6).Low\tPoint(135.5 34.7).High:1\t0.4\t0.4\t1"]
# within 12 km of each other along one line of latitude: the first two and the last two of the three points in Tokyo
NEAR = {"Point(139.7 35.6)": ["Point(139.8 35.6)"], "Point(139.8 35.6)": ["Point(139.7 35.6)", "Point(139.9 35.6)"],
        "Point(139.9 35.6)": ["Point(139.8 35.6)"], "Point(135.5 34.7)": []}
DAYS = ["1\t1\t2:PM.High\tNO2.High\tPM.High:0.8\t0.6\t0.5", "1\t2\t2:PM.High\tPM.High\tNO2.Low:0.9\t0.7\t1",
        "1\t1\t2:PM.High\tNO2.High\tPM.High:0.4\t0.9\t0.6"]
RARE = ["a.Low\tb.Low:1\t1", "a.Low:0.5", "b.Low\tc.Low:0.5\t0.000000001"]

CASES = {
    "frequent": [
        ("an int minSup is a sum of degrees", BASKETS, dict(minSup=2)),
        ("a float minSup is a share of the rows", BASKETS, dict(minSup=0.25)),
        ("two terms of one item never form a pattern", BASKETS, dict(minSup=0.01)),
        ("a support equal to minSup is enough: PM.High has 0.8 + 0.7 + 0.9 + 0.5 = 2.9 in 4 rows, or 0.725", BASKETS[:2] + BASKETS[3:5],
         dict(minSup=0.725)),
        ("no pattern reaches the threshold", BASKETS, dict(minSup=6)),
        ("a single row", BASKETS[:1], dict(minSup=0.6)),
        ("only pairs and single labels", BASKETS, dict(minSup=0.1, maxLength=2)),
        ("degrees that nearly vanish", RARE, dict(minSup=0.3))],
    "correlated": [
        ("the support is compared with the most common label of the pattern", BASKETS, dict(minSup=1, minAllConf=0.4)),
        ("a strict correlation leaves few patterns", BASKETS, dict(minSup=1, minAllConf=0.7))],
    "periodic": [
        ("the time before the first and after the last occurrence counts", HOURS, dict(minSup=1, maxPer=3)),
        ("a longer absence is allowed", HOURS, dict(minSup=1, maxPer=5)),
        ("nothing is periodic within one hour, since hours are missing", HOURS, dict(minSup=1, maxPer=1))],
    "partiallyPeriodic": [
        ("long absences are allowed if the pattern often returns quickly", HOURS, dict(minSup=1, maxIAT=2, minPS=2)),
        ("minPS as a share of the rows minus one", HOURS, dict(minSup=1, maxIAT=3, minPS=0.6))],
    "segmentPeriodic": [("the same series at two positions of a day forms a pattern", DAYS, dict(minSup=1)),
                        ("events of every day", DAYS, dict(minSup=0.5))],
    "georeferenced": [("all items of a pattern are neighbours", SENSORS, dict(minSup=0.5)),
                      ("a chain of neighbours is no pattern", SENSORS, dict(minSup=0.1))],
    "georeferencedPeriodic": [("neighbours that never stay away longer than two hours", SENSORS, dict(minSup=0.5, maxPer=2))],
    "coverage": [("labels that cover much and overlap little", BASKETS, dict(minRF=0.1, minCS=0.6, maxOR=0.3)),
                 ("a full overlap is allowed", BASKETS, dict(minRF=0.2, minCS=0.5, maxOR=1.0))]}


def segmented(lines):
    """Rows with the items ``(position,series).term``."""
    rows = []
    for line in lines:
        positions, labels, degrees = (part.split("\t") for part in line.split(":"))
        rows.append("\t".join(f"({p},{x.rpartition('.')[0]}).{x.rpartition('.')[2]}" for p, x in zip(positions, labels))
                    + ":" + "\t".join(degrees))
    return rows


def expect(family, lines, parameters):
    rows, stamps = reference.read("\n".join(segmented(lines) if family == "segmentPeriodic" else lines))
    p, total = dict(parameters), len(rows)
    if family == "coverage":
        found = reference.coverage(rows, *(reference.Fraction(str(p[k])) for k in ("minRF", "minCS", "maxOR")))
    else:
        share = lambda x, n: reference.Fraction(str(x)) * n if isinstance(x, float) else x
        p["minSup"] = share(p["minSup"], total)
        if "minPS" in p:
            p["minPS"] = share(p["minPS"], total - 1)
        if "minAllConf" in p:
            p["minAllConf"] = reference.Fraction(str(p["minAllConf"]))
        near = NEAR if family.startswith("georeferenced") else None
        found = reference.itemsets(rows, stamps, near=near, **p)
    return [{"pattern": list(k), **{name: float(v) for name, v in m.items()}} for k, m in sorted(found.items())]


def main():
    reference.SCALE = 10**9
    FOLDER.mkdir(exist_ok=True)
    for family, cases in CASES.items():
        content = [{"case": text, "database": lines, "parameters": parameters}
                   | ({"neighbours": NEAR} if family.startswith("georeferenced") else {})
                   | {"expected": expect(family, lines, parameters)} for text, lines, parameters in cases]
        (FOLDER / f"{family}.json").write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
        print(family, [len(c["expected"]) for c in content])


if __name__ == "__main__":
    main()
