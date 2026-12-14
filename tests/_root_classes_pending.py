"""Pending entries of the root-class scans (K-SAG F25-4 lane KS) too long to keep in the test module.

Every entry is a REAL violation whose fix belongs to another lane of the round; the lists are two-way
(an entry that disappears must leave, a new disagreement fails) and must be EMPTY once the round is merged."""

#: KS-2: sort_product's Koszul exponent and THE type query's degree agree on every swap of the sweep
#: (lane D's one degree source, with lane T5's typed zeros dropped from a sum's degree; MERGE-F25-5).
SIGN_PENDING_LANE = "D"
SIGN_PENDING: dict = {}
