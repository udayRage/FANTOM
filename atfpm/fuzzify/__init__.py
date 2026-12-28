"""Fuzzification: from quantities to membership degrees."""

from atfpm.fuzzify.convert import fuzzify, fuzzifyFile, fuzzifyTable
from atfpm.fuzzify.partition import CLASSIC, Partition

__all__ = ["CLASSIC", "Partition", "fuzzify", "fuzzifyFile", "fuzzifyTable"]
