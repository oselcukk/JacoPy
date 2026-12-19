# Trust model

Why should a computer-generated proof be trusted? This page explains
what a JacoPy result means and which mechanisms keep it honest. The
answer has three parts: every result is presented **together with the
assumptions it rests on**; using a result in another context is
**rejected by default** unless its hypotheses hold there; and an
**independent numerical checker**, the model oracle, tests closed
identities on concrete examples.

This is not the guarantee of a proof assistant with a logical kernel
(such as Lean or Rocq). JacoPy's proofs rest on rewrite rules written in
Python; its position between computer algebra and proof assistants is
discussed in [Related tools](related-tools.md).

## What a result means

The outcome of a proof attempt is one of five states
(`jacopy.proof.result.ProofResult.status`). There is one proof entry,
`jacopy.prove(lhs, rhs, engine=…, method="expand" | "search" | Strategy(...))`,
and it always returns a `ProofResult`; whatever proposed the chain (the
expansion pipeline, the graph search, a strategy — yours included — or a
package's `prove_*` builder), the verdict is built in ONE place, the proof
kernel `jacopy.proof.result.certify`: the typing gate below, then the
replay of the chain against the goal. No other code can build a `CLOSED`
result.

| State | Meaning | Reading for a mathematician |
|---|---|---|
| `CLOSED` | The goal is well typed, and the chain replays from one side to the other (or from their difference to $0$) through steps the library produced, with no unverified record among its requirements. | "$A=B$ under these assumptions." The result is always shown together with its list of assumptions. |
| `UNVERIFIED` | A chain reaches the goal but the kernel cannot replay it: a hand-written or narrative step (a "the two legs combine" step written by a builder, an engine subclass's step), a step that does not follow from the previous one, or a cited record that is itself not replayed (an `allow_legacy=True` citation carries it). `reason` names what. | "Claimed, not checked." It is **not** a proof; several package builders still return it while their arguments are mechanized. |
| `RESIDUAL` | The reduction finished, but the difference is not zero; the remaining term is shown. Also: the goal **cannot be typed** (see below) — then nothing is run and `reason` says what has no type. | "No proof found." This is **not a refutation**: there is no `DISPROVED` state. |
| `BUDGET` | The step budget was exhausted (1,024 steps by default; raised for large proofs), or a search ran out of its label budget (`max_states`) before it found a proof. | The computation stopped before it finished. |
| `INVALID` | The goal is **known to be ill-typed** (see below), or the proof record is inconsistent; nothing is run. | The statement has no meaning as written; `reason` points at the node. |
| `ERROR` | The library's own code raised an exception while the proof ran: a library rule that could not build its result, a library function that failed, or the model oracle's strict refutation of a closure (`OracleDisagreement`). `reason` and `error` (type and message) name it. An exception raised by **your** code (your rule, your strategy, your node class) is a `RESIDUAL` that names it instead; a time limit or `KeyboardInterrupt` is not caught at all. | **No verdict.** Neither "no proof found" nor a step budget: the run did not finish its work. Never cited, never "closes if". |

**Typed goals only.** Before any rule runs, every prove entry point
(`jacopy.prove` and every strategy's `prove`) and the kernel itself ask one gate,
`jacopy.proof.result.goal_gate`, which types EVERY node of both sides
with the one type query (`jacopy.central.objects.kind.kind_of`: a
composite node is typed from its operands — kind, degree, arity, bundle):

* a **known type error** anywhere — a 1-form in a vector slot, a 2-form
  where a 1-form belongs, a section of $E$ where a vector field on $M$
  belongs, three arguments for a 2-form, a sum of a vector and a form
  put in a slot ($\iota_{X+a}$, $(X+a)(f)$) — makes the goal
  **`INVALID`**: there is positive evidence that the statement is
  ill-typed. A bare sum of a vector and a form outside any typed slot
  is not refused: $X + a = a + X$ closes as free algebra;
* an operand with **no shown type** — an undeclared symbol in a typed
  slot ($\rho(T)$, $\langle T, X\rangle$), an undefined value
  ($0^{-1}$, $(0\cdot g)^{-1}$) anywhere — makes the goal **`RESIDUAL`**
  (with `reason`, not run): nothing proves it ill-typed, but an unknown
  type is never taken as fitting, so it cannot close. Declare the type
  (`functions(..., registry=…)`, `forms(..., degree=…)`, the bundle of a
  section) and the goal runs. A value of a class you wrote that states
  its own type (`is_constant`, `degree`, `wedge_degree`) has that type,
  recorded as your declaration (see "Protocol attributes" below).

No value is opaque to the gate. An operator of a class you wrote that
declares no output kind or degree (a `Derivation` subclass stating
nothing) has no shown value: in a typed slot it makes the goal
`RESIDUAL` with a reason; outside any typed slot it is free algebra and
`D(a) - D(a) = 0` still closes. A symbol that declares only a slot
symmetry (`Antisymmetric`, `Symmetric`, `SlotSymmetries`) has no value
type either — a symmetry does not say what the map's values are — so it
is `RESIDUAL` in a typed slot ("declares a slot symmetry but no value
type"); declare the value type (a tensor, a form, `Graded`) and the
symmetry on it. A sum of forms of different degrees ($\alpha + \beta$,
$f + \alpha$) is an inhomogeneous element of $\Omega^\bullet(M)$ (of
$\Lambda^\bullet TM$ for multivectors): typed, of no single degree; in a
slot of one degree it is a known type error, and the reason says so.
A zero is typed like everything else: whether a value is zero is decided
AFTER its type, and the zero is the zero OF that type. A typed zero
$0\cdot x$ has exactly the type of $x$ (kind, degree, bundle), so it fits
exactly the slots $x$ fits: $\langle 0\cdot w, X\rangle$ with a 2-form
$w$, $\pi^\sharp(0\cdot\mu)$ with an $E$-form $\mu$, $0\wedge u + X$
with a section $u$ of $E$, $T(0, u)$, and $u(0)$ (a section acts on
nothing) are known type errors, as the same expressions without the zero
are. The bare numeral $0$ is the zero of the space its slot asks for:
$X(0)$ is the zero function, $\pi^\sharp(0)$ the zero vector field. Under an
operator that fixes the family and bundle of its value but not its degree
($d(0)$, $\iota_X(0)$, a numeral factor of a wedge), it is a zero form of
that bundle of any degree. Two zeros of different degrees are one element
of $\Omega^\bullet(M)$: $0\cdot w = 0\cdot a$ holds. The
values of the library's calculi are typed: the tilde and Lichnerowicz
calculi declare that their forms are multivectors
(`BracketCalculus(cotangent_of=...)`), and a product of form
coefficients with one value is a form with values in that value's bundle
($e^b\cdot e_a = e^b\otimes e_a\in\Omega^1(M;TM)$,
$\alpha\cdot\beta\cdot[u,v]_E\in\Omega^2(M;E)$), with one operator an
operator with form coefficients. A product that denotes no object (two
sections of $E$, two bivectors, $X\cdot\alpha$ with the vector field on
the left of a form) is a known type error.

The same positive typing holds below the gate. A product is read in the
order of its factors: $X\cdot f$ (a vector field with a function behind
it) is the composition $X\circ f$, an operator, never $f\cdot X$, and a
composition $X\cdot Y$ is no vector field. Every library rule fires only
on a site whose operands have a shown type
(`jacopy.proof.kernel.extensionality.typed_site`), so a rule never rewrites
around an untyped or ill-typed operand, and the simplifier cancels
$x - x$ or folds $x^0 = 1$ only for a value the gate would admit
(`jacopy.algorithms.canonicalize.is_value`); a bare undeclared symbol
still cancels. Rules type their sites in the registry the engine was
built with (pass `registry=` to the engine builder).

**Honest failure.** When a proof does not close, JacoPy does not guess
and does not claim falsity; it reports the residual. In the example
below, the term $d\iota_X\omega$ is deliberately left out of Cartan's
formula, and the residual is exactly the missing term
$\langle d\iota_X\omega,Y\rangle=Y(\langle\omega,X\rangle)$:

```python
import jacopy
from jacopy.central.tangent import tangent_engine
from jacopy.proof.result import prove

reg = jacopy.PropertyRegistry()
X, Y = jacopy.vector_fields("X Y")
(omega,) = jacopy.forms("omega", degree=1)
d, L_X, i_X = jacopy.exterior_d(), jacopy.lie_derivative(X), jacopy.interior(X)

lhs = jacopy.pairing(L_X(omega), Y)
wrong = jacopy.pairing(i_X(d(omega)), Y)       # the term d ι_X ω is missing

res = prove(lhs, wrong, engine=tangent_engine(registry=reg), registry=reg)
print(res.status)
print(res.residual)
```

```text
RESIDUAL
Y(⟨omega, X⟩)
```

A large share of the test suite consists of such honest-failure tests:
they check that a claim with a wrong sign or a missing assumption does
**not** close.

**Scope of the proofs.** Proofs work on abstract terms and are
coordinate-free, but they are built for general sections, general forms
and selected concrete degrees (mostly $p=1,2$, sometimes up to 5). They
are not inductive proofs "for every $p$" or "for every dimension"; see
[Limitations](limitations.md).

## Assumption tracking: `requires`

Every result lists what it rests on. Each entry of
`ProofResult.requires` (and of `Theorem.requires`) is an `Assumption`
of one of the kinds in `jacopy.proof.result.ASSUMPTION_KINDS`:

| Kind | Meaning | Mathematical analogy |
|---|---|---|
| `declared` | A declared axiom of a structure that actually fired, licensed by its owner's declaration (owner, number of instances, the rule's structural key). | "we used the Jacobi identity" |
| `hypothesis` | A library premise that fired although its owner does not declare it (a rule with no declaration flag, or whose flag the owner lacks): recorded, citable by key, never `declared`. | "assume $d\omega = 0$" |
| `caller` | The caller's own assumption: an `ExplicitAssumption`, a rule class written outside the library, a protocol attribute of a class written outside the library ("user declaration: D is Leibniz"), or a property the caller's input fixes where the declaration leaves it open ("caller assumption: h is a 1-form" for an `h` declared with a symbolic degree). | "suppose, for this example, $x = y$" |
| `structure` | The structure object those axioms belong to. | "let $E$ be a Lie algebroid" |
| `registry` | A registry answer the steps relied on ("$x$ is `Scalar`", "$p$ has `Graded(0)`", "nothing declared", …). | "let $c$ be constant" |
| `scope` | An instance proof (generality `instance`); never upgraded to a general one. | "for $p=2$" |
| `textual` | A prose entry (`from_axioms`) that no step accounts for: kept visible, but not a verification input. | an assumption in a footnote |
| `legacy` | Recorded but not structurally verified (a step whose rule has no role, an unverified citation, a chain that does not prove its claim). | "the source says it is proved" |
| `unreplayed` | The requirements were derived, but the chain does not replay into $\text{lhs}=\text{rhs}$. | a lemma that cannot be checked line by line |
| `index` | A free index name was taken to be an index of a frame ("c is an index of the frame e"): the free-index convention, stated. It is asked again wherever the result is used: a citation under a sum over that name needs the sum's range to lie inside the frame. The same kind records a position beyond the first of a frame whose rank is not declared ("2 is an index of the frame e: its rank is at least 2"); the first position of a frame, and every position of a frame of declared rank, is decided and nothing is recorded. Two such requirements that no label meets together are named in the result (the statement then holds vacuously). | "for $c = 1,\dots,n$"; "for $n \ge 2$" |
| `accepted` | A theorem the library states as a rewrite rule and accepts without deriving it. The result relies on it; this chain does not prove it. It is listed so that the dependency is never hidden; it is not a verification input and never changes a verdict. Listed only where the rule fired, and carried through a citation. For a theorem the library proves for some cases, the entry names the prover of the case at hand ("this case is proved separately by …"). | a textbook theorem quoted without proof |

An `accepted` entry is not an assumption of the caller: the caller
declared nothing. A `CLOSED` result whose only entries are `accepted`
reads "no assumptions of the caller; rests on N accepted library
theorem(s), not derived in this chain" (not "assumption-free"); one
with other entries reads "under the assumptions below" with the same
addition.

**Rule roles.** A rule's `role` decides how a fired step is classified:
`definition` produces no assumption; `assumption` (a declared axiom)
produces `declared` and `structure` entries; `theorem` (a citation)
folds in the requirements of the cited theorem, transitively. A rule
class written outside the library counts as an assumption by default,
whatever role it claims. The role of each rule class in the library
(200 at commit `0ee257a`: 145 definitions, 49 assumptions, 6 theorems)
is recorded in
`tests/rule_roles_inventory.json` and checked by the test suite.
Ten library rules of role `definition` state a theorem rather than a
definition (the SN evaluations of $[\pi,\pi]$, the graded Leibniz rule of
$d$ over $\wedge$, the SN orientation, the interior and twisted-interior
anticommutation, the $\theta$ evaluation of a contraction interior, and
the cited Cartan theorems: magic formula, $\iota_{[X,Y]}$ commutator,
$d^2=0$). They are marked `accepted_theorem` (the three Cartan ones by
`cited_theorem`); their role, step tag and citation checks are unchanged,
and a result that fires one lists an `accepted` entry naming it. The
marked classes are pinned by `tests/test_contract_accepted_theorems.py`.

**Declarations.** In a general algebroid the bracket is only
$\mathbb{R}$-bilinear; every further property (right or left Leibniz
rule, anchor morphism, Jacobi identity, antisymmetry, metric
invariance, …) must be **declared**. Without a declaration the
corresponding rule does not exist, so the same proof closes with the
declaration and fails without it. Ready-made *levels* (`leibniz`,
`lie`, `courant`, …) bundle declarations and deliberately leave out
axioms that can be derived. For example, the `leibniz` level declares
right Leibniz and Jacobi, but not the anchor morphism, because that is a
theorem:

```python
from jacopy.central.algebroid import algebroid
from jacopy.central.algebroid.theorems import prove_anchor_morphism
from jacopy.central.objects import Bundle, functions

(f,) = jacopy.functions("f", registry=reg)
E_L = algebroid("E", Bundle("E"), declare=("leibniz",))    # right Leibniz + Jacobi
u, v = E_L.sections("u v")
res = prove_anchor_morphism(E_L, u, v, f, registry=reg)
am = res.theorem
print(res.status, "|", am.statement)
print(sorted({a.kind for a in am.requires}))

E0 = algebroid("E0", Bundle("E0"), declare=())             # nothing declared
try:
    prove_anchor_morphism(E0, *E0.sections("a b"), f, registry=reg)
except jacopy.ProofFailure as exc:
    print("ProofFailure:", exc)
```

```text
UNVERIFIED | ρ([u,v]) = [ρ(u), ρ(v)] on E (every Leibniz algebroid is pre-Leibniz)
['declared', 'registry', 'structure', 'unreplayed']
ProofFailure: anchor morphism is not derivable here: the proof needs the declarations ['right-leibniz', 'jacobi'] which Algebroid('E0', bundle=Bundle('E0')) does not make
```

The derivation is still `UNVERIFIED`: it combines its two legs and
concludes by a non-degeneracy step on a generic section, steps the
builder writes by hand rather than the engine deriving them, so the
kernel does not call it a proof yet (the record says why). On the
undeclared $E_0$ the library names the missing declarations instead of
producing anything.

**The Scalar contract.** `Scalar` means a real constant. There is a
single predicate, `jacopy.central.calculus.scalars.is_real_constant`;
the engine, `product_rule`, `sort_product`, `degree_of`, `kind_of`,
`AgreementOnGenerators`, the diagnostics and the model oracle all call
it. A declaration that contradicts the contract (`Scalar` together with
`Graded(k ≠ 0)` or `NonCommuting`) raises
`ScalarContractError`. The registry facts the predicate read become
`registry` requirements of the step.

**Inverses and other non-natural powers.** A power `b**e` whose
exponent is not a natural number (`b**-1`, `b**(1/2)`, `b**k`) is an
operation on scalars only. For a function `b` it is a function. For a
form, a vector field, a section, a tensor or an operator it is not an
object at all, so a goal holding one is `INVALID`. The power is defined
only on part of its domain. The goal gate (`jacopy.proof.result.goal_gate`)
asks this question once for every entry: `prove` with any method and any
engine, the kernel `certify` with any proposed chain, `show_equal`, a
strategy's own `prove`, and a theorem record. All of them get one
verdict. The verdict is a property of the goal (and of the engine it is
proved with, see below), never of the method:

- a negative power of a base the library shows to be zero is `INVALID`,
  and the reason names why the base is zero. The library shows a zero
  structurally (`0`, `0·g`, `ι_X ι_X ω`) or by its own normal form of the
  base (`jacopy.proof.result.inverse_base_zero`). That normal form uses
  the central tangent calculus and a fixed budget, whatever engine the
  caller proves with. The normal form keeps natural powers as written
  (`f**2` next to `f·f`), so it is read by the scalar polynomial judge
  (`jacopy.proof.kernel.scalar_polynomial`): every natural power with an
  exponent up to `EXPONENT_BUDGET` (64) is bound to its product, the
  polynomial is expanded and its monomials collected, with the atoms
  (`X(f)`, `ι_X a`, `f**-1`) as indeterminates. A base whose normal form
  is the zero polynomial is zero (`f**2 - f*f`,
  `(f + h)**2 - f**2 - 2*f*h - h**2`). The judge is complete only within
  its budgets: a power with a larger exponent stays an opaque atom, so
  `f**64 - f**63*f` is read as zero (`prove(..., 0)` is `CLOSED`) but
  `f**65 - f**64*f` is not (`RESIDUAL`), and an expansion with more than
  `MONOMIAL_BUDGET` (4,096) monomials gives no answer. The judge reads
  only a product of defined functions (never an operator composition or
  a wedge), uses the free associative algebra when an atom is
  `NonCommuting`, and never calls a polynomial "nonzero".
  `prove`'s final comparison of two normal forms asks the same judge, so
  a base the zero judgment reads as 0 is also proved 0 (`f**2 = f*f`
  closes by a `scalar polynomial` step);
- otherwise the power's condition becomes a `caller` assumption in
  `requires`: `b is nonzero (invertible)` for a negative integer
  exponent, `b ≥ 0` for a real root (`0**(1/2) = 0` needs nothing),
  `b > 0` for a negative root or a symbolic exponent, and `e > 0` for a
  symbolic power of a zero.

The library zero test has a stated scope: the record names it ("library
zero test: the central tangent calculus found no zero"). A base can be
zero only under a structure's own rules, which a package engine knows and
the central calculus does not (the Leibniz rule of a Poisson bracket:
`{f, h·s} - {f, h}·s - h·{f, s}`), or under a caller's rule of the
engine. So when the gate knows the engine that proves the goal (`prove`,
whatever method, and the kernel `certify` given its `engine`), it also
asks that engine before it records `b is nonzero` or `b > 0`: the
engine's normal form of `b` with a fixed budget, and, when that is zero,
a certified inner proof of `b = 0`. The inner proof runs at no site (no
binder of the goal binds its names), its reads do not enter the result,
and it does not ask an engine again. When it closes, the goal is
`INVALID` and the reason lists what the zero rests on (a structure's
declaration, a caller's rule). An inner proof that rests on the free-index
convention, a restricted validity or an instance scope shows no zero: the
goal may bind the name over a range where the convention fails. The same
goal may therefore get two verdicts with two engines: `INVALID` with the
Poisson engine, `CLOSED` under the recorded condition with the plain
tangent engine, which cannot see the zero. A zero no engine proves with
`prove` (the Jacobi sum of a declared Poisson bracket: `prove` leaves it
`RESIDUAL` on the Poisson engines, and only the builder
`prove_poisson_jacobi` closes it, by citing records) stays an assumption
in `requires`.

## Default reject: citing a theorem elsewhere

A proved result enters another proof only through a citation, and
`jacopy.proof.theorems.check_citation` refuses the citation unless:

* every `declared` / `structure` requirement is met by a structure of
  the same name in the citing engine with the same or stronger
  declarations, and the same licensing rule is registered there;
* every `registry` requirement is answered the same way by the citing
  registry (when the citing registry is unknown, a registry-dependent
  theorem is not citable);
* the record is neither `legacy` nor `unreplayed`; such a record is
  citable only with an explicit `allow_legacy=True`, and the citing
  result then carries the marker.

In case of doubt the answer is "no". This mechanism exists so that a
theorem proved in one context cannot close a false identity in
another. In the following example the Jacobi identity is proved in a
Lie algebroid and then offered to a weaker and to a stronger
structure:

```python
from jacopy.central.algebroid.engine import algebroid_engine
from jacopy.central.algebroid.operators import Jacobiator
from jacopy.proof.theorems import Theorem, check_citation

E = algebroid("E", Bundle("E"), declare=("lie",))
u, v, w = E.sections("u v w")
res = prove(Jacobiator("E", u, v, w), engine=algebroid_engine(E, registry=reg), registry=reg)
thm = Theorem(name="jacobi_E", statement="J^E = 0", lhs=res.goal.lhs, rhs=res.goal.rhs,
              proof=res.chain, owner=E).with_structural_requires(reg)

E_weak = algebroid("E", Bundle("E"), declare=("right-leibniz", "antisymmetric"))
E_strong = E.with_declarations("metric-invariance")
print(check_citation(thm, algebroid_engine(E_weak, registry=reg), registry=reg).ok)
print(check_citation(thm, algebroid_engine(E_strong, registry=reg), registry=reg))
```

```text
False
citable
```

The rejection message (not printed above) names each unmet requirement
and the structure that fails to provide it.

`Jacobiator("E", u, v, w)` is built from the algebroid's name only, so the
node has no identity of its own. The engine of `E` resolves the name to
`E`, because an engine holds one owner per name. Defining a second
structure of the same name is not refused (`algebroid("E", ...)` twice,
with other declarations or another bundle, builds both, and each gets
its own engine). The refusal comes only when two different structures
of one name meet in one context: registering in `E`'s engine a rule of
a same-named structure on another bundle, or with a declaration set
neither contains the other's, raises `AmbiguousOwnerError`
(`jacopy.proof.ownership.check_owners`). A rule of the same structure
with fewer or more declarations is accepted: the larger one becomes the
name's owner. An explicit `OwnerScope.bind` is stricter: it refuses any
second structure under a bound name that is not equal to the first,
even one that only adds declarations. The resolution is recorded as a
step of the chain. `jacobiator(E, u, v, w)` or `Jacobiator(E, u, v, w)`
records `E`'s identity (name, bundle, anchor) in the node directly.
A proof that resolved a name-only node lists the resolution in
`requires` as a `structure` record ("owner resolution: the bare name
'E' resolved to the engine's owner …"): the binding was made by name.
Outside an engine a name-only node is not resolved, and nothing is
decided about it.

**Where a theorem may be used.** A theorem $\text{lhs} = \text{rhs}$
proved as an equality of objects may replace $\text{lhs}$ anywhere. A
theorem proved by `AgreementOnGenerators` is weaker: two derivations
that agree on the generators agree on the subalgebra the generators
produce, so the theorem says $\text{lhs}(a) = \text{rhs}(a)$ for $a$ in
that subalgebra and nothing more. This **validity** is derived from
the chain (`Theorem.validity`, `jacopy.proof.validity`), never supplied
by the caller, and the record carries a `domain` requirement that says
it. A citation of such a theorem rewrites only an application
$\text{lhs}(a)$ with $a$ built from the generators, numerals and
registry-certified constants by sums, negations, products and natural
powers; the bare operator, a pairing, a commutator or a composition is
never rewritten. A chain that combines two such agreements is valid on
the subalgebra of the common generators. An object equality of vector
fields comes only from agreement on a certified generic function
(`jacopy.proof.GenericFunctions`): a vector field killing a generic
function kills every function.

## Minting and replay

* **Minting.** Only the library's own producers (the engine, the
  normalization passes, the strategies) mark a `ProofStep` as minted
  (`jacopy.proof.step.is_minted`). A step built by hand through the
  public API is never minted, whatever metadata it carries; neither is
  a step of an engine SUBCLASS (only the exact `ExpansionEngine` is
  the library's engine). Minting certifies the **origin** of a step,
  not its mathematical correctness.
* **Registry answers.** The answers a step's own rule consulted are its
  hypotheses. A rule that runs a recorded sub-proof inside its decision
  (a modulo citation's normalization, a cited theorem's lazy proof)
  keeps that sub-proof's answers on the sub-proof's record
  (`jacopy.core.registry.evidence_reads`), so an answer that only
  steered it (a candidate that did not fire) is not a requirement of
  the citing proof.
* **Bound variables are not captured.** A rule fires inside the body
  of an indexed sum only when its match does not depend on the name of
  a variable bound there: `ExplicitAssumption(e_a, Y)` rewrites a free
  `e_a`, never the bound one in `Σ_a e^a e_a`, so a proof's closure does
  not change when a bound index is renamed. Every prove entry point
  (`jacopy.prove` with every `method`, the strategies, `show_equal`) uses
  the same rules and the same normalization (expansion, product rule,
  simplifier).
* **Kernel facts granted by a class.** A library class may grant a
  kernel fact (for example "is a tangent vector field") outright, or
  only under a reviewed condition the kernel checks on each node: `π♯α`
  is a vector field only for a bivector on TM and a 1-form on TM.
* **Protocol attributes of your own classes are your declarations.**
  The operator and atom protocol (`leibniz`, `splits_over_product`,
  `is_constant`, `degree`, `wedge_degree`, `apply_degree`,
  `function_valued`, `additive_slots`, `binds_index_label`,
  `section_value`) may be used by a class you write, for example a
  `Symbol` subclass with `leibniz = True` or `degree = Degree.const(1)`.
  On a library class the attribute is a reviewed fact. On your class it
  is used, never silently and never refused: every step whose decision
  read it records a `caller` requirement naming it,
  `user declaration: D — is Leibniz [class LeibnizOp.leibniz = True]`.
  A subclass of a library class is your class, but only what YOUR class
  body (or instance) states is your declaration: an attribute it inherits
  from the library class is the library's fact, read without a record, and
  the subclass has the library class's type (`class MyX(VectorField):
  pass` is a vector field, not "a 1-form by wedge_degree"). A bare
  `ExteriorDerivative(..., skew=True)` flag, or a `BracketCalculus` built
  with `skew=True` / `right_leibniz=True` and no library source, is
  recorded the same way, as a `caller` assumption where a decision uses it.
  A calculus built by the library states why its bracket is skew or
  right-Leibniz: by construction (the Lie bracket of vector fields, the
  Koszul bracket of a bivector; no record), or by a structure's declaration
  (the `d` of `C.with_declarations("antisymmetric")` is alternating because
  `C` declares antisymmetry). A declaration read this way is recorded as
  exactly the requirement the structure's own declared rule records
  (`declared` and `structure`), so `simplify`, an empty engine and the
  structure's own engine give the same `requires`. One channel,
  `jacopy.core.trust.rely_on`, makes that split. A source speaks only for
  what it is about. A by-construction fact is bound to every map its claim
  rests on: skewness to the bracket, right Leibniz
  `[X, fY] = ρ(X)(f)Y + f[X, Y]` to the anchor and the bracket. It holds
  for another calculus only when that calculus computes with the same maps.
  A structure's declaration (`Licence(C, "antisymmetric")`) holds only for
  C's own calculus, the one `algebroid_calculus(C)` builds (every identity
  field equal), and only for the claim its flag names. A source carried to
  another calculus, another anchor or another claim is your claim: it is
  recorded as a `caller` assumption, the same as a bare flag. A calculus is identified
  by what it computes with, never by its name: its bundle, its anchor and
  bracket maps (and grading hooks), and the structure it is the calculus
  of. A library function or a library structure's method is compared by
  value; a function you write (a lambda included) by the object itself.
  Two `BracketCalculus("U", ...)` with different anchors therefore have
  different `d` and `L_X`; two built from the same maps are the same
  calculus. A
  theorem carrying such a
  record is citable only while your class still states the same value.
  A symbol declared `Graded(0)` in the registry is a FUNCTION (as
  `functions(...)` declares it); in operator position a function acts by
  multiplication, `B(f·g) = f·B(g)`, and the record says so:
  `registry declaration: Graded(degree=0) on B (a function; acts by
  multiplication)`. A degree-0 OPERATOR (a derivation that is not a
  multiplier) is a `Derivation` subclass, never a `Graded(0)` symbol.
  Such a declaration also gives the value a type at the prove gate
  (see "Typed goals only"), recorded the same way: the gate's reads are
  the first step of the transcript (`prove gate: the goal is typed by the
  caller's declarations`, a step that rewrites nothing), on every prove
  entry — `prove` and every strategy — so a theorem built from the chain
  carries the record too. A class that states its form degree
  (`wedge_degree`) is read as that degree by the evaluation rules, as
  your declaration, not as a degree read from the arity.
  No degree is ever read from the arity of an evaluation. A form of
  symbolic degree `k` (`h = forms("h", degree=k)[0]`, or a class stating
  `wedge_degree = k`) evaluated on `n` vectors is a `(k - n)`-form; a
  slot whose fit depends on an equation in `k` makes the goal `INVALID`,
  and the reason names the equation: in the Palais expansion of
  `(dh)(X, Y)`, `X(h(Y))` puts a `(k - 1)`-form in a function slot, so the
  goal is well typed only when `k - 1 = 0` ("declare h with degree 1 to
  prove it"). Identities that hold at every degree (slot insertion,
  `(ι_X h)(Y) = h(X, Y)`) close without any record. A plain `Symbol("h")`
  declares nothing: the arity is a use, not a declaration, so `(dh)(X, Y)`
  with an undeclared `h` cannot be typed and is `RESIDUAL` with a
  `reason`. Declare the degree
  (`forms("h", degree=1)`, `Graded(1)`) to make it a library or registry
  fact instead. Every such read goes through one accessor,
  `jacopy.core.trust.declared_attr`.
* **A bracket of your class is your definition.** A bracket is not an
  attribute: it is a definition (its `expand`, and the hooks its Jacobi
  sum and signs are built from). A bracket of your class, a
  `GradedBracket` subclass or a subclass of a library bracket such as
  `SchoutenBracket` (with or without its own `expand`), is your bracket.
  The library's rule for a library bracket (the Schouten-Nijenhuis
  expansion) fires only on the library class itself, never on a
  subclass. `prove_jacobi` and `prove_equivalence` unfold your bracket by
  its own `expand` and record that as a `caller` requirement,
  `user declaration: MySN('[·,·]_SN') — defines the expansion of its
  bracket nodes`; the unfolding step names the class
  (`[caller bracket …MySN]`), as a step of your own rule class does.
* **Replay.** `jacopy.proof.replay.chain_verdict` checks that a
  theorem's chain is connected and runs between the two sides of the
  claim. `Theorem.chain_replayed` is true only when the requirements
  were derived and no `unreplayed` or `legacy` entry remains.

Some library theorems are requirements-derived, but their intermediate
steps are hand-built (for example "agreement on generators" steps), so
the chain cannot be replayed mechanically from left to right. The
algebroid anchor-morphism theorem `am` from above is one of them: its record
carries `unreplayed`, so it is citable only on explicit request, and
every citing result inherits the marker:

```python
eng_L = algebroid_engine(E_L, registry=reg)
print(am.chain_replayed)
print(check_citation(am, eng_L, registry=reg).ok)
print(check_citation(am, eng_L, registry=reg, allow_legacy=True))
```

```text
False
False
citable
```

## What is and is not defended

JacoPy draws one line around its guarantees.

**In scope: everything done through the public API.** An honest user —
building expressions, structures and engines, running proofs, citing
theorems — must never obtain a false `CLOSED` result whose recorded
requirements do not account for it. This includes the documented
extension points:

* subclassing the public classes (defining your own rules as
  `Definition` subclasses, your own declared assumptions as
  `jacopy.proof.declarations.DeclaredRule` subclasses — mixins and
  methods assigned to your own class included);
* defining your own structures and opting them in with
  `jacopy.proof.declarations.DeclaringStructure.register(MyStructure)`
  (or by subclassing it), declaring with `declare=(...)` /
  `with_declarations(...)`;
* stating an assumption for one instance with `ExplicitAssumption` —
  it is recorded as the caller's assumption (requirement kind
  `caller`), never as a structure's declaration;
* copying, deep-copying and pickling public objects (a copied proof step
  is never minted evidence but keeps its licence label; a copied rule is
  checked like the original).

The checks behind this line are structural, not conventions: an
assumption rule fires only while its owner declares its licence (every
`rewrite` of a declared rule checks it, however the method was provided);
an owner must be a library structure or a registered one, with an
immutable declaration set; a class attribute can grant a kernel fact
(non-degeneracy, linearity, being a vector field) only to a library
class, whose identity is verified by import path; identity payloads are
read by one default-reject scanner.

**One invariant behind all of these checks.** Every trust-relevant fact —
a rule's role, its licence owner and citation key, a step's licence
label (`declared` / `hypothesis` / `caller` / `legacy`), whether a
bundle is the tangent bundle, bundle and owner identity, whether a
property is declared, whether a class belongs to the library — is
derived only from

1. the library-verified type (`jacopy.core.trust`: one accessor per
   fact — `rule_role`, `rule_owner`, `rule_key`, `step_label`,
   `owner_of`, `key_of`, `structure_declarations`, `is_tangent_bundle`,
   `bundle_identity` / `same_bundle` / `BundleMap`, `same_structure`,
   `same_value`, `is_library_class`),
2. the owner's declarations, and
3. records the library itself sealed (a rule's owner, key and marker,
   sealed when its construction ends; a minted step and the licence
   label the firing gate computed for it, in the same check, before the
   rule rewrote).

Never from a mutable instance attribute (a rule is constructed once —
what it rewrites and its sealed record are fixed together; its `role`,
licence `owner`, `identity` and "unverified" marker are sealed when its
construction ends and cannot be reassigned; its citation key does not
follow a later `name` change), never from a dunder or property a
subclass can override (a `Bundle` subclass's `__eq__` or `is_tangent`
grants nothing), and never by default: a step without a gate label — a
`ProofStep` built by hand — is never `declared`. A copied or pickled
step keeps the label the gate gave it, so a copied `declared` step is
still `declared`; but the copy is not minted (no producer made it), so
the record re-derived from it also carries a `legacy` entry for the
hand-built step, and is never stronger than the original's. A rule is an
immutable value: the structure it operates on IS its sealed owner,
`copy` / `deepcopy` return the rule itself, and unpickling rebuilds it
through its public constructor (its seal is minted again, never
transported). A rule's public attributes cannot be assigned or deleted
once it is constructed (set them in its constructor; private `_` caches
are internal and are not carried), and its public containers are frozen
when construction ends: a `list` becomes a `FrozenList`, a `set` a
`FrozenSet`, a `dict` a `FrozenDict` (`jacopy.core.frozen`), recursively
and for exact builtin types only. They are still a `list` / `set` /
`dict` for every read — `==` with a plain container, `isinstance`,
`x + [y]` — but every mutator raises, naming the freeze; `copy.copy`
returns the frozen value itself, `copy.deepcopy` a new frozen value of
deep-copied items, and pickling round-trips to the frozen type. So no
public ATTRIBUTE VALUE of a rule — neither the list the caller passed nor
a container reached through the attribute — can change in place, and the
public attribute values of a live rule equal those of its pickle. Private
`_` fields are not frozen: a rule that keeps the caller's object in a
private field (or exposes one through a property) shares it, and a later
change by the caller is seen by the live rule but not by its pickle. A
rule pickles as its constructor call: the builtin
containers among its arguments are snapshotted BEFORE construction (a
constructor that consumes its list still rebuilds the same rule; shared
and self-containing containers are kept), while iterators and
user-defined objects are stored as given and never consumed — pickling
such a rule works or fails on that object's own terms. An engine copies
and pickles by the standard protocol: a new instance, ALL of its state
restored through `__setstate__` (every slot — string `__slots__` and
private, name-mangled slots included — and every `__dict__` entry; a
subclass's own `__getstate__` / `__setstate__` are honoured; a state that
refers back to the engine round-trips), then the same rules re-registered
in order through the base `ExpansionEngine.register`, so a theorem
citation is bound to — and checked against — the copy's own structures.
A subclass's `register` override is not re-run on a copy (its effects are
in the restored state). A shallow copy gets its own TOP-LEVEL mutable
containers — its `assembly_report` and a subclass's own lists, dicts,
sets, deques, `defaultdict`s, `Counter`s, `OrderedDict`s, each copied once
so that two names for one container stay one container — while their
items, and containers nested inside them, are shared as in any Python
shallow copy (use `deepcopy` for independent nested state). In a pickle
each rule is ONE record, rebuilt once from its constructor call, so a rule
held in the engine's state, registered twice, or pickled alongside the
engine is still one object afterwards. A rule the pickle first meets as an
entry of the engine's rule list is rebuilt when its turn comes, after the
engine's state and the rules registered before it. A rule the pickle first
meets elsewhere is rebuilt there, before the engine is restored: a rule
also held in the engine's state is rebuilt when that state is loaded, and a
rule pickled outside the engine where the outer object is loaded. So a rule whose constructor READS the engine (its rule count,
say) is rebuilt against the engine as it stands at that point — which can
differ from the engine it was originally built against (a rule built
before later registrations, then registered): such a rule may decide
differently after a pickle. Library rules do not read an engine in their
constructors (a theorem citation's `modulo` engine is read lazily).
A registry, and an engine with the registry it was built on, saved in one
process work in another: the registry's tables pickle their (expression,
class, declaration) entries and file them again where they are loaded. A
stored chain or theorem is, as above, a hand-built record in the process
that loads it: it is certified or proved again there, not trusted.
Copying a container that holds structures and their rules therefore copies the structures and shares the rules; a rule built for
`A` works with a copy `A2` of `A` because the two are the same structure
(`same_structure`). The test suite checks the invariant
as a class: an AST inventory of the library source asserts that no
module outside `jacopy.core.trust` reads a trust-carrying attribute
except at listed sites (each with its reason), and property tests mutate
roles, owners and labels, round-trip proofs through copy and every
pickle protocol, and use bundles that lie about their equality or
tangency. The inventory guards the library against ACCIDENTAL
regressions by its maintainers; it is not, and cannot be, a complete
defence against deliberately obfuscated code (Python has unboundedly
many spellings of an attribute read) — and changing the library's code is
outside the threat model anyway.

The oracle treats a `hypothesis` like the premise it is: a precondition
of the claim. Its counter-models must satisfy it (as they satisfy a
declared axiom); a hypothesis the models cannot satisfy makes the check
`UNSUPPORTED`, never a `DISAGREE`. Which axiom a hypothesis states is
read from the licensing rule's sealed key, never from its display name,
and an `AGREE` under hypotheses lists them (`assumed_hypotheses`): it is
a conditional verdict. Requirement records handed to `check_equal`
(`requires=`) are the CALLER's statements about a proof: the oracle reads
only library `Assumption` records, and a record built by hand — with a
`key` naming a library rule — only conditions the counter-models, and the
condition is listed in the report. The oracle is a falsifier; no record
passed to it can make anything `PROVED`.

**Out of scope: modifying JacoPy's internals.** No integrity or
tamper-detection layer exists, and none is planned. The following void
every guarantee:

* reading or writing `_`-prefixed attributes, or calling `_`-prefixed
  functions;
* monkeypatching library classes or modules after import, or editing
  `sys.modules`;
* replacing the engine, the minting or the verification code;
* reaching objects through Python internals (`gc`, frame inspection,
  `ctypes`, `object.__setattr__` / `object.__getstate__` on sealed
  library objects, function dunders such as `__closure__`);
* re-initialising a constructed object (calling its `__init__` again, or
  any other dunder on a live object). Rules refuse it anyway: a rule is
  built once, and a second `__init__` raises before any field changes;
* deleting or replacing a rule class's constructor after the class was
  created (`del R.__init__`);
* numeric objects that misreport their own value (a `Fraction` subclass
  whose `numerator` / `denominator` lie, an `__index__` that lies):
  numerals are read through the value the object states.
* calling a builtin base method unbound on a frozen container
  (`dict.__setitem__(rule.table, …)`, `list.append(rule.targets, …)`,
  `super(_Frozen, x).append(…)`), or a C function that mutates a list in
  place (`heapq.heappush(rule.targets, …)`);
* an engine subclass whose `__setstate__` registers rules itself (they are
  registered again by the copy protocol), whose `__getstate__` /
  `__setstate__` skip `super()` (the engine's own slots, such as its proof
  mode, are then not carried), or which replaces `__reduce_ex__` (its
  pickle then carries no rules); calling `__setstate__` on a live engine.

**Modifying library internals voids all guarantees.** If you change the
code, a `CLOSED` result may be wrong; JacoPy does not try to detect it.

## Trust model: caller subclasses

A *caller subclass* is your own subclass of a concrete library class:
`class MyPairing(Pairing)`, `class MySum(Sum)`, `class MyInt(Integer)`.
JacoPy treats such a node as yours, not as the library's.

**What the library does with it.**

* **The type is inherited; the value is not.** `MyPairing(a, X)` is a
  function, like `Pairing(a, X)`, but no value claim the library makes
  about a `Pairing` carries over to it. `MyPairing(a, 0)` is not the zero.
  `MySum()` is not the empty sum `0`. A caller numeral keeps its class, so
  `MyInt(0)` is not the library's `0`.
* **No library rewrite touches it.** This holds for rule firing,
  `simplify`, `canonicalize`, the product sort, like-term collection, the
  wedge normal form, the product rule and the slot-linearity rules. Each of
  them leaves the caller node in its own class, with its slot structure.
  Its library children may still be rewritten, because that preserves
  their value. A node that holds a caller subclass is an opaque operand of
  the rewrite above it: it moves only when the order judgment allows the
  move, and it is never read as the library class it subclasses.
* **Your code does not run unrecorded.** A rebuild never calls your
  `_rebuild`. JacoPy reads your class's protocol attributes (`leibniz`,
  `splits_over_product`, a declared degree) as statements you made, and
  they appear in `requires` with kind `caller`. Every path gives the same
  verdict: expand, search, simplify and certify.
* **Identity is the library's key.** Two caller nodes are equal when the
  library's structural key says they are. Fields you add do not take part:
  `BodySum(body="x")` and `BodySum(body="y")` over the same terms are the
  same expression. To make a field part of the identity, override `_key`.
  The node then has an *opaque identity*: it equals only itself, and the
  library reads none of its edges. A result whose goal holds such a node
  says so in `requires` (kind `caller`): the class overrides the library
  identity protocol, so the node is treated as an opaque operand and its
  own semantics are not checked. The order judgment does not read inside
  such a node: a factor that holds one (not counting an opaque atom such
  as a symbol with its own `_key`) is never moved, passed, signed or
  zeroed, whatever its content declares.
* **A library rule may read its inherited type.** A library rule may fire
  at a site that holds your node below it, when the rule needs only the
  node's inherited type and its order reading: `ι_X ι_X c = 0` for a
  1-form `c = MySum(a, b)`, `[M, Y] = −[Y, M]` for `class MyVF(VectorField)`.
  The engine hands the rule a typed placeholder in place of your node and
  puts your node back in the result, so the rule never sees your class, your
  children or your code. Every such read rests on the inherited type; an
  opaque-identity node keeps its `caller-opaque` record. The node in a head
  position (`MyFlat(g)(X)`, a `MultiEval` head) is never read this way, nor
  a node whose type is a zero, an operator, a tensor, a caller numeral or
  of a symbolic degree.

**What the typing and the reports read.** The typing reads an opaque
node's content to give it a type (a `MySum` with your own `_key` over two
functions is a function), so your `children` property runs. So does your
display (`_repr_inner`) when a reason or a record names the node. Neither
decides a value or a move, and the `caller` record says that the node is
opaque. A record about an honest caller node spells it with the display
it inherits: for `MySum(u, g)` without a display of its own, a condition
such as "is nonzero" reads `(u + g)`, as it would for the library sum.
The condition is about your node all the same. Give the class its own
`_repr_inner` if you want the record to name it.

**In scope.** The library must not claim anything you did not give it,
whether through the objects, declarations and structures you pass through
the API or through honest subclassing. An honest subclass adds fields,
may have its own constructor, and does not override the library's
protocols in a way that lies about them. A false `CLOSED` reached this
way is a soundness bug. The library's own packages (drinfeld, poisson,
generalized, research and others) are library code under the same rule,
even where they subclass core nodes or build their own engines.

**Out of scope (documented, not defended).** These are Python-level
interventions that lie to the library about identity or type:

* an `Expr` subclass whose `__eq__`, `__hash__`, `_key` or `_rebuild`
  lies about the node;
* a metaclass `__eq__` / `__hash__`;
* `ABC.register`, `__instancecheck__` or `__subclasshook__`;
* monkeypatching library classes or modules;
* assigning methods to a class after it is in use;
* faking `__class__`;
* `gc` or `ctypes`.

Some of these are refused anyway: the registry and the trust caches key
classes by identity, and an ABC registration is not membership. A result
that depends on any of them is still not guaranteed.

## Proof search and soundness

`jacopy.prove(..., method="search", prefer=...)` and the strategy classes in `jacopy.proof` (see
[Choosing a proof strategy](../howto/proof-strategies.md)) choose the **order** in which the
rules of an engine fire. They do not add rules. Every move a search makes is one application
of a rule the engine already holds, one product-rule pass or one simplification pass, the
same moves the default strategy uses. The result is an ordinary `ProofChain` of minted steps
that runs from $\text{lhs}-\text{rhs}$ to $0$ and replays like any other chain. Soundness
therefore does not depend on the strategy: two strategies can return different chains for the
same identity, but each chain is checked step by step in the same way, and each records the
assumptions of the rules it actually used.

```python
from jacopy.proof.replay import chain_verdict

s_lhs = jacopy.lie_bracket(X, Y)(f)
s_rhs = -jacopy.lie_bracket(Y, X)(f)
s_eng = tangent_engine(registry=reg)
from jacopy.proof import ExpandAndSimplify

for p in (None, "shortest", "readable"):
    method = ExpandAndSimplify() if p is None else "search"
    s_res = jacopy.prove(s_lhs, s_rhs, registry=reg, engine=s_eng, method=method, prefer=p)
    s_v = chain_verdict(s_lhs, s_rhs, s_res.chain)
    print(p, len(s_res.chain.steps), s_v.replayed, "|", s_v.shape)
```

```text
None 5 True | connected (lhs−rhs→0)
shortest 3 True | connected (lhs−rhs→0)
readable 4 True | connected (lhs−rhs→0)
```

The three chains differ in length, and each is connected and replayed. A strategy that is too
weak or has too small a budget fails with `ProofFailure`; it never turns a failed search into
a proof.

## The model oracle

The oracle is an independent falsifier. When the engine closes
$\text{lhs}=\text{rhs}$, it can evaluate both sides in random concrete
coordinate models and compare them: polynomial vector fields and forms
on $\mathbb{R}^n$ (coefficients derived from a seed), and algebroid
models $E=\mathbb{R}^n\times\mathbb{R}^r$ with a polynomial anchor and a
concrete bracket. It computes $d$, $\mathcal{L}_X$, $\iota_X$ and
$[X,Y]$ through coordinate formulas, independently of the rewrite
rules, and uses [SymPy](https://www.sympy.org) (Meurer et al., 2017)
for the polynomial arithmetic.

**Verdicts** (`jacopy.oracle.report.VERDICTS`):

| Verdict | Meaning |
|---|---|
| `AGREE` | Not refuted on the sampled models. This is **not a proof**: "it holds on these examples". |
| `DISAGREE` | The two sides differ on a concrete model: the claim is refuted. |
| `UNSUPPORTED` | A node the realizers do not cover (for example an abstract structure defined by the user), a dimension above the cap, … |
| `AMBIGUOUS` | The two readings of a `Product` disagree; no decision. |
| `ASSUMPTION_LEAK` | A declared Poisson property that the proof record does not use turns out to be needed: the equation fails in a non-Poisson counter-model. |

The oracle refutes the incomplete Cartan formula from the beginning of
this page and accepts the correct one:

```python
from jacopy.oracle import check_equal

right = jacopy.pairing(i_X(d(omega)), Y) + jacopy.pairing(d(i_X(omega)), Y)
print(check_equal(lhs, right, registry=reg).verdict)
print(check_equal(lhs, wrong, registry=reg).verdict)
```

```text
AGREE
DISAGREE
```

The engine and the oracle reach the same conclusion by independent
routes: the engine shows symbolically *what is missing* (the residual),
the oracle shows numerically *that the claim is false*.

**Modes.** `JACOPY_ORACLE=off|warn|strict` (default `off`: nothing is
imported), the `oracle=` keyword of `show_equal` /
`jacopy.prove`, or `jacopy.oracle.hook.oracle_mode`. The kernel runs the
oracle on every chain that reaches its goal (`CLOSED` and `UNVERIFIED`). In
`warn` mode a refutation emits `OracleWarning`; in `strict` mode it
raises `OracleDisagreement`. The test suite can run with
`pytest --oracle=warn|strict [--oracle-report PATH]`. The oracle needs
the optional `oracle` extra (SymPy).

**Coverage.** When the whole test suite was run with the oracle in
strict mode (commit `8b46a5d`, 2 October 2026), 1,042 closure events occurred: 662
`AGREE`, 374 `UNSUPPORTED`, and 6 deliberately exempted self-tests that
close a false identity on purpose; there were **no `DISAGREE` and no
`ASSUMPTION_LEAK` verdicts**. The oracle can thus test about two thirds
of the closures numerically; for the remaining third the correct
statement is "not tested", not "verified". The most frequent reasons for
`UNSUPPORTED` were an unowned assumption, an abstract derivation, the
Courant operator $\mathcal{D}$, the covariant derivative, and the
dimension cap.

## Quality process

* **Independent audit.** In September 2026 the code underwent an
  independent audit covering code, design and mathematics. Findings,
  including cases in which the engine could close a false identity
  through narrow paths, were fixed and pinned down by regression tests;
  the changes are recorded in the changelog.
* **Citation check.** The paper labels used by the code (equation,
  proposition and definition numbers) were checked against the cited
  works; labels that could not be verified are marked as such. See the
  [bibliography](../reference/bibliography.md).
* **Automated tests.** The test files under `tests/` (307 at commit
  `0ee257a`) run on every change on Python 3.10–3.15, and again with the oracle in strict mode as a separate
  job; slow tests and the example notebooks run weekly.

## References

Meurer, A., Smith, C. P., Paprocki, M., Čertík, O., Kirpichev, S. B.,
Rocklin, M., Kumar, A., Ivanov, S., Moore, J. K., Singh, S.,
Rathnayake, T., Vig, S., Granger, B. E., Muller, R. P., Bonazzi, F.,
Gupta, H., Vats, S., Johansson, F., Pedregosa, F., … Scopatz, A.
(2017). SymPy: Symbolic computing in Python. *PeerJ Computer Science*,
*3*, e103. https://doi.org/10.7717/peerj-cs.103
