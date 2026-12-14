# Defining objects

Every JacoPy computation starts by naming the objects it talks about: functions, vector
fields, forms, tensors, a metric, a connection, a frame, an algebroid. This page shows how
each of them is written and fixes the names that the other pages on the core layer use.

## Reading conventions

- **Objects are defined once.** The names below are reused throughout the guide:
  `f, h` functions, `X, Y, Z` vector fields, `alpha, beta` 1-forms, `omega` a 2-form,
  `eta` a form of symbolic degree $p$, `P, Q, pi` 2-vectors, `T` a $(1,2)$-tensor,
  `g` a metric, `nabla` a connection, `e` a frame, `E` an algebroid and `u, v, w` its sections.
- **Factory functions return tuples**, even for a single name:
  `(omega,) = jacopy.forms("omega", degree=2)`.
- **Operators are constructed first, then applied.** $\mathcal L_X\omega$ is written
  `jacopy.lie_derivative(X)(omega)`: `jacopy.lie_derivative(X)` is the operator $\mathcal L_X$
  and `(omega)` applies it.
- **Expressions are inert.** Writing `X(f)` or `jacopy.lie_bracket(X, Y)` builds an expression
  and performs no computation. Expansion, simplification and proof are done by an engine
  (see [Running proofs](running-proofs.md)).
- Several names are given in one string separated by spaces (`"X Y Z"`). Greek names are
  spelled out (`"alpha"`) and are rendered as $\alpha$ in LaTeX.

## The standard setup

The block below creates every object used on the core-layer pages. Each of those pages repeats
it at the top, so that every page can be run on its own.

```python
import jacopy
from jacopy.core import Degree, Scalar
from jacopy.core import (Closed, NonDegenerate, Poisson, Symmetric, Antisymmetric,
                         GradedAntisymmetric, Graded,
                         AntiCommute, Commute, Vanishes)
from jacopy.central.objects.frame import FrameIndex
from jacopy.central.algebroid import (algebroid, tangent_algebroid, section_map,
                                      locality_projector, DECLARATIONS, LEVELS)

reg = jacopy.PropertyRegistry()
f, h = jacopy.functions("f h", registry=reg)
lam = jacopy.Symbol("lambda"); reg.declare(lam, Scalar())
two, half = jacopy.Integer(2), jacopy.Rational(1, 2)
M3 = jacopy.tangent_bundle(dim=3)
X, Y, Z = jacopy.vector_fields("X Y Z")
alpha, beta = jacopy.forms("alpha beta", degree=1)
(omega,) = jacopy.forms("omega", degree=2)
p = Degree.var("p"); (eta,) = jacopy.forms("eta", degree=p)
P, Q = jacopy.p_vectors("P Q", degree=2)
pi = jacopy.bivector("pi")
(T,) = jacopy.tensors("T", upper=1, lower=2)
g = jacopy.metric("g"); ginv = g.inverse()
g3 = jacopy.metric("g", bundle=M3)
nabla = jacopy.connection()
e = jacopy.frame("e"); ce = jacopy.coframe("e")
ea, eb = e.fields("a b"); ea_up = ce.field("a")
s = FrameIndex("s")
D = jacopy.Derivation("D", degree=1)
```

## Objects

The table lists the same objects one by one.

| Object (mathematics) | In code | What it does | Typical name |
|---|---|---|---|
| Property registry | `reg = jacopy.PropertyRegistry()` | Stores declarations ("$f$ is a function", "$\lambda$ is a constant", "$\omega$ is closed"). Every proof is given `registry=reg`; there is no hidden global registry. | `reg` |
| Functions $f,h\in C^\infty(M)$ | `f, h = jacopy.functions("f h", registry=reg)` | Smooth functions of degree 0, recorded in `reg` as `Graded(0)`. A tuple is returned even for one name: `(f,) = jacopy.functions("f", registry=reg)`. | `f g h` |
| Real constant $\lambda\in\mathbb R$ | `lam = jacopy.Symbol("lambda"); reg.declare(lam, Scalar())` | A constant, not a function: every derivation kills it ($X(\lambda)=0$) and it commutes freely in products. | `lam`, `c` |
| Numbers $2,\ \tfrac12$ | `two, half = jacopy.Integer(2), jacopy.Rational(1, 2)` | Integer and rational coefficients. Python numbers also work directly: `2*X`. | |
| Tangent bundle $TM$ (symbolic dimension $n$) | `jacopy.TM` | The ready-made $TM$; its dimension is a symbolic $n$. Every object created without an explicit bundle lives on it. | `TM` |
| $TM$ of concrete dimension ($\dim M=3$) | `M3 = jacopy.tangent_bundle(dim=3)` | $TM$ of fixed dimension (for example $n=3$ for the Hodge star). | `M3` |
| Vector fields $X,Y,Z\in\mathfrak X(M)$ | `X, Y, Z = jacopy.vector_fields("X Y Z")` | Sections of $TM$; they act on functions as derivations: `X(f)`. No registry is needed. | `X Y Z U V W` |
| 1-forms $\alpha,\beta\in\Omega^1(M)$ | `alpha, beta = jacopy.forms("alpha beta", degree=1)` | Greek names may be spelled out (`"alpha"` gives $\alpha$). | `alpha beta` |
| 2-form $\omega\in\Omega^2(M)$ | `(omega,) = jacopy.forms("omega", degree=2)` | Alternating; evaluated on exactly two vectors. | `omega` |
| Form of symbolic degree $\eta\in\Omega^p(M)$ | `p = Degree.var("p"); (eta,) = jacopy.forms("eta", degree=p)` | Its degree is a symbolic $p$; Koszul signs are resolved through its parity. Do not call the variable `n`: that name is used for the Hodge dimension. | `eta`, `p` |
| 2-vectors $P,Q\in\Gamma(\Lambda^2TM)$ | `P, Q = jacopy.p_vectors("P Q", degree=2)` | Evaluated on covectors: `P(alpha, beta)`. | `P Q` |
| Bivector $\pi$ | `pi = jacopy.bivector("pi")` | Shortcut for a single 2-vector (for example a Poisson bivector). | `pi` |
| $(1,2)$-tensor $T$ | `(T,) = jacopy.tensors("T", upper=1, lower=2)` | `upper` is the number $q$ of covector slots, `lower` the number $r$ of vector slots; covectors come first: `T(alpha, X, Y)`. | `T S` |
| Metric $g$ and its inverse $g^{-1}$ | `g = jacopy.metric("g"); ginv = g.inverse()` | Symmetric $g(X,Y)$; `g.inverse()` gives $g^{-1}(\alpha,\beta)$. Since the metric uses the name `g`, the functions are called `f, h`. | `g`, `ginv` |
| Metric $g$ in dimension 3 | `g3 = jacopy.metric("g", bundle=M3)` | Makes $n=3$ concrete in the Hodge star. | `g3` |
| Connection $\nabla$ | `nabla = jacopy.connection()` | Default name $\nabla$. `nabla(X, T)` is $\nabla_XT$. | `nabla` |
| Frame $(e_a)$ and coframe $(e^a)$ | `e = jacopy.frame("e"); ce = jacopy.coframe("e")` | Context objects, not expressions. A frame and a coframe with the same name are dual to each other (`e.dual() == ce`). | `e`, `ce` |
| Frame fields $e_a,e_b$ and $e^a$ | `ea, eb = e.fields("a b"); ea_up = ce.field("a")` | Indexed vector fields and 1-forms. | `ea eb` |
| Bound (dummy) index $s$ | `s = FrameIndex("s")` | Index used in sums $\sum_s$. | `s` |
| Graded derivation $D$, $\lvert D\rvert=1$ | `D = jacopy.Derivation("D", degree=1)` | A named graded derivation; `D(f)` applies it and the graded Leibniz rule is automatic. | `D` |
| Leibniz algebroid $(E,\rho,[\cdot,\cdot]_E)$ | `E = algebroid("E", declare=("leibniz",))` | `declare` switches axioms on, individually (`DECLARATIONS`) or by level name (`LEVELS`; `leibniz` = right-leibniz + jacobi). See [Algebroids](algebroids.md). | `E` |
| Sections $u,v,w\in\Gamma(E)$ | `u, v, w = E.sections("u v w")` | Sections of the bundle $E$; they act on functions only through the anchor. | `u v w` |
| $E$-1-form $\mu\in\Gamma(E^*)$ | `(mu,) = jacopy.forms("mu", degree=1, bundle=E.bundle)` | The form bundle is selected with `bundle=E.bundle`: a form ON $E$ (a section of $\Lambda E^*$, evaluated on sections of $E$), not an $E$-valued form. An $E$-valued form $\alpha\otimes u\in\Omega(M;E)$ is an ordinary form times a section: `a * u` with `(u,) = E.sections("u")`. | `mu` |
| Algebroid without axioms $A$ and its sections | `A = algebroid("A"); a1, a2, a3 = A.sections("u v w"); (muA,) = jacopy.forms("mu", degree=1, bundle=A.bundle)` | No axioms at all, only definitions. The defect formulas live here. | `A` |
| Lie algebroid with anchor morphism $K$ | `K = algebroid("K", declare=("lie", "anchor-morphism")); k1, k2, k3 = K.sections("u v w"); (muK,) = jacopy.forms("mu", degree=1, bundle=K.bundle)` | `lie` = right-leibniz + antisymmetric + jacobi. | `K` |
| Courant algebroid $C$ (with fibre metric) | `C = algebroid("C", declare=("courant",)); c1, c2, c3 = C.sections("u v w")` | `courant` = symmetric-part + metric-invariance + jacobi; fibre metric $g_C$. | `C` |
| Local, regular algebroid $R$ and locality projector $\mathcal P$ | `R = algebroid("R", declare=("local", "regular")); r1, r2 = R.sections("u v"); (muR,) = jacopy.forms("mu", degree=1, bundle=R.bundle); Pr = locality_projector(R)` | `locality_projector` can only be built on an algebroid declared `regular`. | `R`, `Pr` |
| Section maps $\Phi:E\to E$, $\psi:E\to TM$ | `Phi = section_map("Phi", A.bundle, A.bundle); psi = section_map("psi", A.bundle, jacopy.TM)` | $C^\infty$-linear bundle maps ($E\to E$ for the Derivator, $E\to TM$ for the Predator). | `Phi`, `psi` |
| Local pre-Leibniz algebroid $L_p$, antisymmetric algebroid $A_s$ | `Lp = algebroid("Lp", declare=("local", "anchor-morphism")); l1, l2 = Lp.sections("u v"); As = algebroid("As", declare=("antisymmetric",)); s1, s2, s3 = As.sections("u v w"); (muS,) = jacopy.forms("mu", degree=1, bundle=As.bundle)` | Used to supply the hypotheses of some ready-made theorems. | `Lp`, `As` |
| Tangent algebroid $(TM,\mathrm{id},[\cdot,\cdot])$ | `TMa = tangent_algebroid()` | The case $E=TM$: the anchor is the identity and the bracket is the Lie bracket. It has no declarations; everything is a theorem. | `TMa` |

**Scalar or function?** {py:func}`jacopy.functions` defines smooth functions
$f\in C^\infty(M)$. A derivation either kills them or expands them by the Leibniz rule,
$X(fh)=X(f)h+fX(h)$. A real constant is a `jacopy.Symbol` declared with
`reg.declare(lam, Scalar())`; after this declaration every derivation kills it
($X(\lambda)=0$, $d\lambda=0$) and it commutes freely in products. Numbers such as `2` or
`jacopy.Rational(1, 2)` are already constants.

**Symbolic dimension.** The dimension of `jacopy.TM` is a symbolic $n$, and every object
created without an explicit bundle is built on it, so proofs run in this abstract setting.
When a concrete dimension is needed (for example $n=3$ in the Hodge star), create
`M3 = jacopy.tangent_bundle(dim=3)` and pass `bundle=M3` to the object.

## Property declarations

Declarations are written `reg.declare(object, Property())`. The central engines and the
simplifier read `Scalar`, `Graded` and the order relations of
operators (below), and the slot
symmetries `Symmetric`, `Antisymmetric` and `SlotSymmetries` of an untyped evaluated head
(`MultiEval(Q, X, Y)`; an assumption the proof then requires). `Antisymmetric` is a
statement about a map of TWO slots; evaluating such a head on more slots raises
`MultiEvalSlotError`, and a symmetry of more slots is declared with
`SlotSymmetries(n, generators)`. A declaration no judge would read is refused with
`ConflictingDeclarationError`: `Scalar` on a compound such as `f + g` (a compound is constant
by its parts) or on an object whose type is no function (a 1-form, a vector field, `d`, a
metric: the constant judgment reads the type), and a slot symmetry on a compound head such as
`a ^ b` or `T + U`. `Closed` is read by every root engine: the de Rham $d\omega$ of a
declared form of $TM$ (or $df$ of a declared function, a closed 0-form) reduces to zero, and
the result lists the declaration in its `requires`; the declaration belongs to the declared
object, not to its name. It is not yet read for forms of other bundles (such a form is closed
for an algebroid differential the bundle alone does not fix), and it is refused where the
object's own type contradicts it (`Closed` on a vector field). `Poisson` is an annotation: it
grants nothing, so no engine acts on it until a rule reads it, and it is refused only where the
object's own type contradicts it. Package axioms such as
$[\pi,\pi]_{SN}=0$ are declared on the package structures instead (see
[Poisson](poisson.md)). Declaring an equal property a second time is a no-op; declaring a
conflicting one on the same object raises `ValueError`.

Order declarations (`NonCommuting` and `Graded`) are made with
`reg.declare` or `reg.declare_for_class` only, and must agree with what the library reads:

- `NonCommuting` goes on leaf objects, those with no sub-expression such
  as `f`, `X` or `g`. The library derives the order of a compound such as `f + g` or `k * m`,
  or of a slot-carrying object such as `g(X, Y)` or `{f, g}`, from its parts, and a
  simplification that expands or regroups it would lose a restriction stated of it. So
  `reg.declare(f + g, NonCommuting())`, or the same declaration for a whole compound class,
  raises `ConflictingDeclarationError`.
- A parity is read from the degree alone. Two forms or graded symbols swap in a product with
  the Koszul sign of their degrees (`a * b = -b * a` for two 1-forms, `a * a = 0`; two
  multivectors swap in `jacopy.wedge`, their `*` product is not defined); a symbolic odd
  degree is given as such: a form is built with
  `degree=2*j + 1`, a symbol declares `Graded(2*j + 1)` (a `Graded` declared on a form of
  another symbolic degree is an equation the proof requires, not its parity).
  `Graded(k)` on a plain symbol makes it an element of degree k of a graded-commutative
  algebra; declare NonCommuting for a non-commutative graded algebra such as Clifford or
  matrix-valued forms. A proof that swaps
  such a symbol lists `Graded(degree=1) on p` and `p has no NonCommuting declared` (the algebra
  is graded commutative) among its requirements. For a multivector next to a form no swap of
  their product is certified, and the factors keep their order: three standard structures
  give three laws (multivector-valued forms `Ω ⊗ 𝔛`, unsigned; the graded tensor product,
  signed; the Clifford algebra of `T ⊕ T*`, neither) and none is the canonical one. What the
  library evaluates the product to is its evaluation rule: `a * V` is the multivector-valued
  form `a ⊗ V`, and both orders evaluate on `X` to `a(X) * V`.
- `GradedCommutative` was removed: the Koszul sign rule is a law of the product of a graded
  algebra, not a property of one element. Declaring it is refused on every route with
  `ConflictingDeclarationError`, naming what to declare instead (the degree of a value, the
  relation of two operators). Declared on a 1-form and a 3-vector it used to sign their
  mixed product, `a * V = -(V * a)`, against the library's own evaluation of it. The
  class itself still exists so that the refusal can name it: it can be imported
  (`from jacopy.core import GradedCommutative`; it is still listed in
  `jacopy.core.__all__`, not in `jacopy.__all__`) and constructed, and only a declaration
  of it (`declare`, `declare_for_class`, `declare_for_predicate`) is refused.
- An operator product is a composition, and two operators trade places only by a relation
  of the two that you state, your axiom: `reg.declare(AntiCommute(D, E))` for
  $D\circ E=-E\circ D$, `reg.declare(AntiCommute(D, D))` for $D\circ D=0$,
  `reg.declare(Commute(D, E))` for $D\circ E=E\circ D$, and
  `reg.declare(Commutator(D, E), Vanishes())` for $[D,E]=0$, whose sign
  $(-1)^{\lvert D\rvert\lvert E\rvert}$ is read from the degrees (refused when their parity is
  not decided). `reg.declare_anticommuting(D, E, F)` states every pair and every square, each
  its own axiom. A relation is accepted between two abstract operators (such as
  `Derivation("D", 1)`) or an abstract operator and one the library knows (`d`, `ι_X`, `L_X`,
  a vector field). It is refused between two operators the library knows (what their
  composition is follows from the library's own rules: `AntiCommute(d, ι_X)` would make
  $L_X=0$; for two vector fields $X\circ Y-Y\circ X$ is the Lie bracket $[X,Y]$, and that it
  vanishes, as for coordinate fields, is a consistent hypothesis that has no relation spelling
  yet), between an
  operator and a form or function (the commutator of `D` with the multiplication by `a` is
  the multiplication by `D(a)`: state `D(a) = 0` itself), and between two values (their sign
  comes from their degrees). A proof that uses a relation lists it in its requirements as
  `caller axiom: D∘E = −E∘D`, inside a longer product too (`E * D * D`, `F * D * E`);
  `reg.retract(AntiCommute(D, E))` withdraws it (only the relation named: `reg.retract(Commute(D, E))`
  leaves an `AntiCommute(D, E)` in place). The relation also closes as the graded commutator
  it states: `Commutator(D, E) = 0` closes when the relation's sign is
  $(-1)^{\lvert D\rvert\lvert E\rvert}$ (declared with `Vanishes()`, or `AntiCommute` of two
  odd operators, `Commute` of an even one), with the axiom in the requirements; a relation of
  the other sign leaves it open (`Commute(D, E)` of two odd operators makes
  $[D,E]=2\,D\circ E$). Without a relation no composition trades
  places: `d * a` is the composition `d(a ^ ·)`, and `d * a + a * d` is `d(a) ^ ·`, not zero.
  A square the library proves needs no declaration, and an operator spelling of it gets the
  verdict of its applied spelling: `jacopy.Act(d * d, f) = 0` closes on a function as `d(d(f)) = 0`
  does, and `jacopy.Act(ι_X * ι_X, w) = 0` on a form of a concrete degree as `ι_X(ι_X(w)) = 0` does
  (a product of operators is a composition; it is applied with `Act`, not called). `d * d = 0`
  as an operator identity is `d² = 0` in every degree, a theorem the library cites without a
  general derivation: it closes, like `d(d(w)) = 0` on a form, only when the cited
  `DSquaredZeroDefinition` is registered on the engine, and the proof names it among its cited
  theorems. `ι_X * ι_X = 0` as an operator identity has no rule and stays open.
- `AntiCommuting` (a per-object anticommutation marker) was removed: declaring it is refused
  with `ConflictingDeclarationError`, naming what to declare instead (the relation for an
  operator, `Graded` for a form or a multivector, an odd `Graded` for a plain symbol, with
  `NonCommuting` too for a graded algebra that is not graded commutative).
- `Graded` must agree with the degree the library reads from the object's type: a 1-form
  is of degree 1, `X ^ Y` of degree 2, a function such as `f + g` or `g(X, Y)` of degree 0.
  An operator has its own degree (`d` 1, `ι_X` −1) and a tensor or a metric degree 0.
  Restating that degree is accepted; another one raises `ConflictingDeclarationError`. Where
  the type gives no degree (a bare symbol) `Graded` is accepted on a leaf object only. A
  class whose objects carry degrees of their own (`Form`, `PVector`, `Derivation`, a frame
  component such as `ConnectionCoefficient`) takes no `Graded` declaration. A conflict that
  arises later (an operand re-declared after its compound) is caught when the degree is
  read: every proof touching the object stays open, naming the conflicting declaration. A
  symbolic degree such as `Graded(n)` on a 1-form is read as the equation `n = 1`, which a
  proof that relies on it lists among its requirements; the equations of all the symbolic
  declarations must have a common integer solution, decided exactly (`Graded(n)` on a 1-form
  and on a 2-form is refused, and so is a system that has a rational but no integer
  solution); a product of degree variables is not decided and is refused. An operator built
  of others has the degree its parts give it (`[d, ι_X]` 0, `f * d` 1).
- `reg.declare_for_predicate` takes no order declaration at all: the objects a predicate
  matches cannot be checked when it is declared.

The other properties may be declared by a predicate, and on a compound where a judge reads
them (`NonDegenerate`, the annotations); a predicate's declaration is
checked on each object it matches when that object is typed, and one no judge reads there
(`Symmetric` on a wedge, `Scalar` on a sum) leaves every proof holding the object open. An
order property may be declared on your own subclass node (`MySum(f, g)`), which the library
never rewrites.

| Mathematics | In code | Meaning | Read by the engines |
|---|---|---|---|
| Is $\lambda$ constant? | `reg.has(lam, Scalar)` | query for the constant declared above (returns `True`) | yes: $D(\lambda)=0$, free commutation |
| $\lvert\varphi\rvert=1$ | `reg.declare(jacopy.Symbol("phi"), Graded(1))` | degree declaration (`functions` already records degree 0) | yes: Koszul signs |
| $d\omega=0$ | `reg.declare(omega, Closed())` | closed form | yes: the de Rham $d\omega=0$ in every root engine, the declaration in `requires` (not yet read for forms of other bundles) |
| $\omega$ non-degenerate | `reg.declare(omega, NonDegenerate())` | $X\mapsto\iota_X\omega$ is injective | recorded only |
| $[\pi,\pi]_{SN}=0$ | `reg.declare(pi, Poisson())` | Poisson bivector | recorded only |
| $B(a,b)=B(b,a)$ | `reg.declare(P, Symmetric())` | symmetry | yes: slot order of `MultiEval(P, a, b)` |
| $B(a,b)=-B(b,a)$ | `reg.declare(Q, Antisymmetric())` | antisymmetry of a two-slot map | yes: slot order and repeated-slot zero of `MultiEval(Q, a, b)` |
| $B(a,b)=-(-1)^{\lvert a\rvert\lvert b\rvert}B(b,a)$ | `reg.declare(T, GradedAntisymmetric())` | graded antisymmetry | recorded only |
| $D\circ E=-E\circ D$ | `reg.declare(AntiCommute(D, E))` | your axiom about two operators | yes: product sorting in the simplifier |
| $D\circ E=E\circ D$ | `reg.declare(Commute(D, E))` | your axiom about two operators | yes: product sorting in the simplifier |
| $ab=(-1)^{\lvert a\rvert\lvert b\rvert}ba$ | no declaration: `Graded` degrees give it (declaring `GradedCommutative` is refused; the class stays importable only for that refusal) | the Koszul law of two values | yes: Koszul signs |
| Is $\omega$ closed? | `reg.has(omega, Closed)` | declaration query (returns `True` after the declaration above) | |
| The declaration itself | `reg.get(omega, Closed)` | the property object, with provenance `AXIOM` | |

The declaration and the same queries in a script:

```python
reg.declare(omega, Closed())
print(reg.has(lam, Scalar), reg.has(omega, Closed))
print(reg.get(omega, Closed))
```

```text
True True
Closed(provenance=<Provenance.AXIOM: 'axiom'>, proof=None)
```

### Bulk and temporary declarations

A registry can also declare a property for a whole class or for every object matching a
predicate, roll declarations back at the end of a `with` block, or hide all properties
except a chosen set:

```python
reg2 = jacopy.PropertyRegistry()
reg2.declare_for_class(jacopy.Symbol, Scalar())               # every Symbol is a constant
reg2.declare_for_predicate(lambda x: getattr(x, "name", "").startswith("w"), Closed())
reg2.declare(jacopy.Symbol("q"), Graded(1))                    # order declarations: exact or class
c0 = jacopy.Symbol("c0")
print(reg2.has(c0, Scalar))                                    # inherited from the class
with reg2.scope():                                             # rolled back at the end
    reg2.declare(c0, Closed())
    print(reg2.has(c0, Closed))
print(reg2.has(c0, Closed))
with reg2.axioms([Graded]):                                    # only Graded is visible
    print(reg2.get(c0, Scalar))
```

```text
True
True
False
None
```
