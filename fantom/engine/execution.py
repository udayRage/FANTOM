"""How a search is executed. These settings change the runtime and the memory, never the patterns."""

from dataclasses import dataclass

JOINS = ("auto", "row", "column")
ORDERS = ("support", "count")


@dataclass(frozen=True, slots=True)
class Execution:
    """
    workers : threads; None chooses one for a small database and one per available CPU otherwise.
    chunksPerWorker : into how many pieces the work of a thread is cut; many pieces balance the load.
    join : how the first join of a branch reads the data: the rows of the branch, the later columns, or (auto)
        whichever is estimated to be cheaper.
    rowCost : with ``auto``, the cost of reading an entry by row relative to reading it by column.
    gallop : skip ahead in the longer of two lists if it is this many times longer than the other; 0 never skips.
    restingBound : skip branches whose bound on the support is below the threshold.
    order : columns by ascending support, or by ascending number of rows.
    """

    workers: int | None = None
    chunksPerWorker: int = 32
    join: str = "auto"
    rowCost: float = 1.0
    gallop: int = 16
    restingBound: bool = True
    order: str = "support"

    def __post_init__(self):
        whole = lambda x: isinstance(x, int) and not isinstance(x, bool)
        for good, message in ((self.workers is None or whole(self.workers) and self.workers >= 1, "workers >= 1 or None"),
                              (whole(self.chunksPerWorker) and self.chunksPerWorker >= 1, "chunksPerWorker >= 1"),
                              (self.join in JOINS, f"join in {JOINS}"), (self.rowCost > 0, "rowCost > 0"),
                              (whole(self.gallop) and self.gallop >= 0, "gallop >= 0"),
                              (isinstance(self.restingBound, bool), "restingBound to be True or False"),
                              (self.order in ORDERS, f"order in {ORDERS}")):
            if not good:
                raise ValueError(f"the execution settings need {message}")
