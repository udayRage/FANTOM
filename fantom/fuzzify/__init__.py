"""Fuzzification: from quantities to membership degrees."""

from fantom.fuzzify.convert import fuzzify, fuzzifyFile, fuzzifyTable
from fantom.fuzzify.partition import CLASSIC, Partition

__all__ = ["CLASSIC", "Partition", "fuzzify", "fuzzifyFile", "fuzzifyTable"]
