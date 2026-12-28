"""Fuzzification: from quantities to membership degrees."""

from fathom.fuzzify.convert import fuzzify, fuzzifyFile, fuzzifyTable
from fathom.fuzzify.partition import CLASSIC, Partition

__all__ = ["CLASSIC", "Partition", "fuzzify", "fuzzifyFile", "fuzzifyTable"]
