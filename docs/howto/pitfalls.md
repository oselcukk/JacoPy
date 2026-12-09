# Pitfalls and API quirks

This page collects behaviors that commonly surprise new users. Each item describes the
current behavior of the library and how to work with it.

## One `prove`, and it returns a `ProofResult`

There is one proof entry: {py:func}`jacopy.prove` (the same function as
`jacopy.proof.result.prove`) takes `(lhs, rhs, *, engine=…, method=…, prefer=…, oracle=…)`
and always returns a `ProofResult`; the transcript is `result.chain`, and `result.require()`
returns it or raises `ProofFailure`. The old `jacopy.proof.search.prove` (a `ProofChain`) and
the old positional `prove(engine, lhs, rhs)` are gone. `prefer=` needs `method="search"`.
See [Running proofs](running-proofs.md).

## A plain number as a side must be exact

`jacopy.prove(lhs, 0, engine=eng)` is the same as `jacopy.prove(lhs, jacopy.Zero, engine=eng)`:
a Python `int` or `fractions.Fraction` side is read as the library's number. A `bool`, a
`float` (not exact) or a string raises `TypeError` ("Goal sides must be Exprs or exact
numbers …"); write an `int`, a `Fraction` or `jacopy.Rational(p, q)`. Omitting the right-hand
side gives zero.

## Some heads are not callable

`omega(X, Y)`, `alpha(X)` and `g(X, Y)` can be called directly, but `d(alpha)(X, Y)` and
`jacopy.wedge(alpha, beta)(X, Y)` raise `TypeError`. Evaluate such heads with
{py:func}`jacopy.multi_eval`: `jacopy.multi_eval(d(alpha), X, Y)`.

## What the tangent engine does not expand by default

- $\iota_{X\wedge Y}\omega$ needs the optional rule
  `MultivectorInteriorDecomposableDefinition`; see [Running proofs](running-proofs.md) for
  how to register it. The tangent engine evaluates $(\alpha\wedge\beta)(X,Y)$ itself (it
  registers `WedgeEvalDefinition`); `jacopy.prove` without `engine=` does not.
- A commutator node applied to a function, `jacopy.Act(commutator(L_X, L_Y), f)`, is left
  as it is. Write $\mathcal L_X\mathcal L_Yf-\mathcal L_Y\mathcal L_Xf$ explicitly (this is
  what `tg.prove_L_L_commutator_on_functions` does).
- Not every registry declaration is read. `Scalar`, `Graded`, the order relations of
  operators (`AntiCommute`, `Commute`) and the slot symmetries of an untyped evaluated head
  (`Symmetric`, `Antisymmetric`, `SlotSymmetries`, `GradedAntisymmetric`) have readers;
  `NonDegenerate` is read by the proof kernel's extensionality step; `Closed` is read by the
  Cartan rules; `Poisson` is an annotation, recorded but not used by the engines. The table of
  readers is `jacopy.core.registry.declaration_readers()`. Declaring `Closed` on
  $\omega$ reduces the de Rham $d\omega$ to zero in every root engine, and the result lists the declaration in
  its `requires`. It is not yet read for forms of other bundles (`forms(..., bundle=A.bundle)`): such a form is
  closed for an algebroid differential, which the bundle alone does not fix; there, add the fact as an
  `ExplicitAssumption` or use the package structure that declares it (for example
  `symplectic_engine(..., declare_closed=True)` on the [Poisson](poisson.md) page). Nothing else is derived
  from `Closed` (no shortcut for $\mathcal L_X\omega$: register Cartan's formula and let $d\omega=0$ do the rest).

## The general bracket Jacobi verifier

`jacopy.proof.verifier.prove_jacobi(SN, X, Y, Z, ...)` does not close the section-level
Schouten–Nijenhuis Jacobi identity for three vector fields: a residual of the form
`[(-[X,Z]),Y]` remains, because the sign inside the outer bracket is not pulled out. The
same call with a function in the first slot, `prove_jacobi(SN, f, X, Y, ...)`, closes. For
vector fields, use `tg.prove_lie_jacobi`.

## Sections are not checked against their algebroid

A theorem builder does not check that the sections it receives belong to the algebroid it
is given; sections of another algebroid are accepted. Always pass sections created with
`E.sections(...)` of the same `E`.

## Auxiliary function names inside builders

Builders that need an auxiliary generic function (`ag.prove_locality_anchor_annihilation`'s `h`,
probe functions) pick a FRESH name: never a symbol of your claim nor one your registry declares
anything about (`jacopy.core.fresh.fresh_unclaimed_name`). Your own `h` is never used as the
auxiliary; pass one explicitly with `h=` to choose it.

## Argument orders and return types vary

- `tg.prove_leibniz_second_slot(X, f, Y, h)` but `tg.prove_first_slot_function_linearity(f, X, Y, h)`.
- On $TM$, `tg.prove_cartan_magic_on_one_forms(alpha, X, Y)`; on an algebroid,
  `ag.prove_algebroid_cartan_magic_on_one_forms(A, u, mu, v)`.
- Builders return a `ProofChain`, `(ProofChain, [Theorem])`, `(ProofChain, Theorem)`,
  `(ProofChain, ProofChain)`, a `Theorem` or `(Theorem, Theorem)`; the tables in this guide
  state the return type of every builder.

## Constructors with several arguments

`derivator(alg, Phi, u, v)` and `predator(alg, psi, u, v)` need a
`section_map("Phi", source_bundle, target_bundle)` first; source and target are **bundles**
(`A.bundle`), not algebroids. `LocalityOperator(R, mu, u, v)` (and every algebroid node:
`AlgebroidBracket`, `AnchoredVF`, `EMetric`, `MetricSharp`, `CoboundaryForm`,
`Jacobiator`, `Derivator`, `Predator`) takes the algebroid itself; the node then carries its
identity — name, bundle and anchor — and only that algebroid's rules act on it. The older
spelling with the **name** string (`LocalityOperator("R", mu, u, v)`) still builds a node,
but without an identity: an engine of `R` resolves the name to `R` (an engine binds one
structure per name) and records the resolution as a step of the proof; outside an engine
(`structurally_zero`, `derivation_signature`, a rule's `matches` called directly) nothing is
decided about it. Two algebroids with the same name and different bundles or anchors are
different structures. See [Algebroids](algebroids.md).

## Names

- `jacobi_combination_theorems` is imported from `jacopy.central.tangent.lie_bracket`; it is
  not exported by `jacopy.central.tangent`.
- `jacopy.central.tangent.prove_jacobi` (Lie bracket) and
  `jacopy.proof.verifier.prove_jacobi` (general bracket) are different functions.
- `d` from `jacopy.central.tangent` is a shortcut that builds $d\omega$; the operator is
  {py:func}`jacopy.exterior_d`.
- {py:func}`jacopy.cite` (theorem as an engine rule) and `jacopy.bibliography.cite`
  (literature citation) are different functions.

## LaTeX output

- `ginv.sharp()(alpha)` renders as `g^{-1}^{\sharp}`, a double superscript that LaTeX does
  not compile; edit the string if you need it in a document.
- The Schouten–Nijenhuis bracket renders as `[P,Q]_{[\cdot,\cdot]_{SN}}` and the derived
  bracket as `[\alpha,\beta]_{{\cdot,\cdot}_{\pi}}`.
- $\mathcal L^E_u$ renders as `L^E_{u}`, without `\mathcal`.
- The same $Df$ has two notations: `E.D(f)` renders as `d_{E}f` and `d_E(E, f)` as
  `d_E\!\left(f\right)`.

## Small differences

- `registry=` is required by {py:func}`jacopy.functions` but not by
  {py:func}`jacopy.vector_fields`, {py:func}`jacopy.forms` or {py:func}`jacopy.tensors`.
- `ExpansionEngine.expand` does not simplify; `0 + Y` stays as it is.
- `reg.declare` of the SAME property (equal value, provenance and proof) twice on the
  same object is a no-op; a conflicting second declaration raises `ValueError` (retract first).
