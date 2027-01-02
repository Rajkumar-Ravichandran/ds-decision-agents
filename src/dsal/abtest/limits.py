"""Numeric limits shared by sequential binary design validation.

The exact interval path accepts signed 64-bit counts so Python input validation
matches the range supported by its scientific-computing dependencies.
"""

MAX_BINOMIAL_COUNT = (1 << 63) - 1
