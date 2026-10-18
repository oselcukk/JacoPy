"""Permutation-group machinery behind :mod:`jacopy.algorithms.perm_canon`.

Private.  Standard library only; nothing here imports SymPy or any other
third-party package (the public module's tests assert this).

* :mod:`.arrays` -- array-form permutations and the sign trick.
* :mod:`.bsgs` -- Schreier-Sims stabilizer chains (base, strong generating
  set, transversals, membership).
* :mod:`.double_coset` -- the Butler-Portugal double-coset minimal
  representative with dummy-index symmetry.
"""
