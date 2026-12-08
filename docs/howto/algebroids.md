# Algebroids

An algebroid $(E,\rho,[\cdot,\cdot]_E)$ is a vector bundle with an anchor $\rho:E\to TM$ and
a bracket on sections. In JacoPy the axioms an algebroid satisfies are chosen explicitly:
nothing beyond the definitions holds unless it is declared. This page shows how to declare
axioms, how to write the structure maps, the algebroid calculus $d_E$, $\mathcal L^E$,
$\iota^E$, the Jacobiator, Derivator and Predator, the locality operator, and the reduction
to $E=TM$.

## Setup

```python
import jacopy
from jacopy.central.algebroid import (algebroid, tangent_algebroid, section_map,
                                      locality_projector, DECLARATIONS, LEVELS)

reg = jacopy.PropertyRegistry()
f, h = jacopy.functions("f h", registry=reg)
X, Y = jacopy.vector_fields("X Y")

E = algebroid("E", declare=("leibniz",))
u, v, w = E.sections("u v w")
(mu,) = jacopy.forms("mu", degree=1, bundle=E.bundle)
A = algebroid("A")
a1, a2, a3 = A.sections("u v w")
C = algebroid("C", declare=("courant",))
c1, c2, c3 = C.sections("u v w")
R = algebroid("R", declare=("local", "regular"))
r1, r2 = R.sections("u v")
(muR,) = jacopy.forms("mu", degree=1, bundle=R.bundle)
Pr = locality_projector(R)
Phi = section_map("Phi", A.bundle, A.bundle)
psi = section_map("psi", A.bundle, jacopy.TM)
TMa = tangent_algebroid()

from jacopy.central.algebroid import (d_E, lie_E, jacobiator, derivator, predator,
    anchor_predator, locality_term, LocalityOperator, algebroid_engine)
from jacopy.central.algebroid.calculus import evaluate, algebroid_calculus
```

## Declaring axioms

`algebroid("E", declare=(...))` takes a subset of axiom names. Declared axioms enter the
engine as axioms and are reported as such in every proof that uses them. The individual
axioms (`DECLARATIONS`) are:

```python
print(DECLARATIONS)
```

```text
('right-leibniz', 'left-leibniz', 'anchor-morphism', 'jacobi', 'antisymmetric', 'symmetric-part', 'metric-invariance', 'regular', 'bourbaki-invariance', 'courant-invariance', 'exact', 'positive-rank')
```

Level names (`LEVELS`) switch on several axioms at once. Axioms that can be derived from the
others are deliberately left out of the levels; they are provided as theorems instead.

| Level | Axioms it switches on |
|---|---|
| `almost-leibniz` | right-leibniz |
| `local` | right-leibniz, left-leibniz |
| `pre-leibniz` | right-leibniz, anchor-morphism |
| `leibniz` | right-leibniz, jacobi |
| `lie` | right-leibniz, antisymmetric, jacobi |
| `almost-courant` | right-leibniz, symmetric-part |
| `metric` | symmetric-part, metric-invariance |
| `pre-courant` | symmetric-part, metric-invariance, anchor-morphism |
| `courant` | symmetric-part, metric-invariance, jacobi |

## Structure maps

| Mathematics | In code | Arguments | Result | LaTeX | Note |
|---|---|---|---|---|---|
| $\rho(u)$ | `E.anchor(u)` | u: section of E | vector field | `\rho\!\left(u\right)` | |
| $u(f)=\rho(u)(f)$ | `E.act(u, f)` | u; f | function | `\rho\!\left(u\right)\!\left(f\right)` | |
| $[u,v]_E$ | `E.bracket(u, v)` | u, v: sections of E | section of E | `\left[u,\, v\right]_{E}` | Sections do not act on functions directly |
| $Df=\rho^*df$ | `E.D(f)` | f | $E$-1-form | `d_{E}f` | |
| $\langle Df,u\rangle=\rho(u)f$ | `jacopy.pairing(E.D(f), u)` | | function | `\langle d_{E}f,\, u \rangle` | The engine reduces it to $\rho(u)(f)$ |
| $[u,fv]_E=\rho(u)(f)v+f[u,v]_E$ | `E.bracket(u, f*v)` | | section of E | `\left[u,\, f \, v\right]_{E}` | Expanded under the `right-leibniz` declaration |
| $g_C(u,v)$ | `C.metric(u, v)` | algebroid with fibre metric; sections | function | `g_{C}\!\left(u,\, v\right)` | Symmetric and non-degenerate by definition |
| $g^{-1}(Df)$ | `C.sharp(C.D(f))` | $E$-1-form | section of E | `g^{-1}\!\left(d_{C}f\right)` | |
| declaration query | `E.declares("jacobi")` | axiom name | bool | | `True` |
| adding a declaration | `A.with_declarations("jacobi")` | axiom names | a new algebroid | | The original algebroid is unchanged |

## Calculus: $d_E$, $\mathcal L^E$, $\iota^E$

| Mathematics | In code | Arguments | Result | LaTeX | Note |
|---|---|---|---|---|---|
| $d_E\mu$ | `d_E(E, mu)` | algebroid; $E$-form | $E$-form of degree $+1$ | `d_E\!\left(\mu\right)` | Palais formula under evaluation |
| $(d_E\mu)(u,v)$ | `evaluate(d_E(E, mu), u, v)` | head; sections | function | `\left(d_E\!\left(\mu\right)\right)\!\left(u,\, v\right)` | Same as `jacopy.multi_eval` |
| $\mathcal L^E_u$ | `lie_E(E, u)` | algebroid; section | operator | `L^E_{u}` | |
| $\mathcal L^E_uv=[u,v]_E$ | `lie_E(E, u)(v)` | | section of E | `L^E_{u}\!\left(v\right)` | |
| $\iota_u\mu$ | `jacopy.interior(u)(mu)` | section of E; $E$-form | $E$-form of degree $-1$ | `\iota_{u}\!\left(\mu\right)` | The same `interior` as on $TM$ |
| calculus object | `algebroid_calculus(E)` | algebroid | `BracketCalculus` | | Provides `.d` and `.lie(u)`; `.structure` is `E` |

The calculus belongs to its algebroid. Its identity is the algebroid's identity (name, bundle, anchor),
not its name: two algebroids called `"E"` with another anchor or bundle have different $d_E$ and
$\mathcal L^E$, and an equation between them is never closed by identification. A declared copy of one
algebroid (`E.with_declarations(...)`) has the same calculus operators, except that $d_E$ is alternating
only under `antisymmetric`. The intrinsic $d_E$ / $\mathcal L^E$ rules are owned by the algebroid: their proof
steps record it. Registering another same-named algebroid's calculus rule in an engine of `E` raises
`AmbiguousOwnerError` when the two are different structures: another bundle or anchor, or declaration
sets neither of which contains the other. A rule of the same algebroid with fewer or more declarations
is accepted, and the one with more declarations becomes the owner of the name (see
[Trust model](../explanation/trust-model.md)).

## Jacobiator, Derivator, Predator

| Mathematics | In code | Arguments | Result | LaTeX | Note |
|---|---|---|---|---|---|
| $J^E(u,v,w)$ | `jacobiator(E, u, v, w)` | algebroid; three sections | section of E | `J_{E}\!\left(u,\, v,\, w\right)` | On $E$ (declared `jacobi`) the engine reduces it to 0; on $A$ (no axioms) it expands to $[u,[v,w]]-[[u,v],w]-[v,[u,w]]$ |
| $D^E_\Phi(u,v)$ | `derivator(A, Phi, a1, a2)` | algebroid; $\Phi:E\to E$; two sections | section of E | `D_{\Phi}\!\left(u,\, v\right)` | Build $\Phi$ first with `section_map` |
| $P^E_\psi(u,v)$ | `predator(A, psi, a1, a2)` | algebroid; $\psi:E\to TM$; two sections | vector field | `P_{\psi}\!\left(u,\, v\right)` | |
| $P^E_\rho(u,v)$ | `anchor_predator(A, a1, a2)` | algebroid; two sections | vector field | `P_{\rho}\!\left(u,\, v\right)` | $P_\rho\equiv0$ if and only if the anchor is a morphism |
| $\Phi(u)$ | `Phi(a1)` | map; section | section | `\Phi\!\left(u\right)` | |

`section_map("Phi", source, target)` takes **bundles** (`A.bundle`, `jacopy.TM`), not
algebroids.

**Sign of the Predator.** The `Predator` node is
$P^E_\Phi(u,v)=\Phi[u,v]_E-[\Phi u,\Phi v]_{\text{Lie}}$, so
`anchor_predator(A, a1, a2)` applied to $f$ equals $\rho([u,v])f-[\rho u,\rho v]f$
(this closes on an algebroid with no axioms; the opposite sign stays `RESIDUAL`). The
defect formulas in `jacopy.central.algebroid.defect_formulas` follow the opposite
convention, $\mathcal P_\rho(u,v)=[\rho u,\rho v]_{\text{Lie}}-\rho([u,v])=-P^E_\rho(u,v)$,
which the module's own comment gives as the convention of its source (according to the
source's definition as recorded there). When you compare a formula from that source with
the library's node, change the sign of $P^E_\rho$.

## Locality

| Mathematics | In code | Arguments | Result | LaTeX | Note |
|---|---|---|---|---|---|
| $L(Df,u,v)$ | `locality_term(R, f, r1, r2)` | algebroid; f; u, v | section of E | `L\!\left(d_{R}f,\, u,\, v\right)` | The correction term of the left Leibniz rule |
| $L(\mu,u,v)$ (general form) | `LocalityOperator(R, muR, r1, r2)` | algebroid (or its **name**, str); form; u, v | section of E | `L\!\left(\mu,\, u,\, v\right)` | With the algebroid object the node carries its identity (name, bundle, anchor). A name string builds a node without identity; an engine of `R` resolves it to `R` (one structure per name) and records the step |
| $\mathcal P(L(Df,u,v))$ | `Pr(locality_term(R, f, r1, r2))` | projector; section | section of E | `P\!\left(L\!\left(d_{R}f,\, u,\, v\right)\right)` | The engine with the projector reduces it to $L(Df,u,v)$ |
| $\rho(\mathcal P L(\mu,u,v))=0$ | `R.anchor(Pr(LocalityOperator(R, muR, r1, r2)))` | | vector field | `\rho\!\left(P\!\left(L\!\left(\mu,\, u,\, v\right)\right)\right)` | Kernel rule of the projector |

## Reduction to $TM$

By the library's convention an algebroid on a tangent bundle (the class `TangentBundle`: `TM`, or a dimension-tagged
`TangentBundle(dim=n)`) has the identity anchor and behaves as the tangent algebroid: its anchor is the identity,
its bracket the Lie bracket and its coboundary `d`, whatever its name (the name stays part of its identity:
`algebroid("A", TM)` and `tangent_algebroid()` are two objects with the same nodes). Where the bracket is an anchor
morphism this is a theorem (an anchor-morphism bracket on $TM$ with the identity anchor is the Lie bracket): the
levels `pre-leibniz` and `pre-courant` declare it, and right Leibniz with Jacobi (`leibniz`, `lie`) implies it.
Where it is not (`almost-leibniz`, `local`, `almost-courant`, `metric`) it is the library's convention, since a
weaker structure such as $[X,Y]' = \nabla_XY - \nabla_YX$ also has the identity anchor.

$(TM, \sigma, [\cdot,\cdot]_\sigma)$ with $\sigma \neq \mathrm{id}$, e.g. $(TM, 0, 0)$, is a legitimate algebroid.
The `algebroid()` constructor does not build it: `algebroid("A", TM, anchor_name="σ")` is refused (`ValueError`;
`anchor_name="id"` too: the identity anchor is written by leaving `anchor_name` at its default). The library
expresses it in two other ways, and the refusal names both:

- as a calculus on $TM$ itself, from the anchor and the bracket as functions of sections:
  `BracketCalculus("TM_N", anchor=lambda X: N(X), bracket=..., bundle=TM)` (`jacopy.central.calculus`), with
  `IntrinsicDDefinition(calculus, registry)` registered on a tangent engine to expand its `d`. For
  `N = section_map("N", TM, TM)` and $[X,Y]_N = [NX,Y] + [X,NY] - N[X,Y]$ this closes
  $\langle d_N f, X\rangle = N(X)(f)$ and the formula of $d_N\alpha$ on two vector fields, and leaves their false
  twins open;
- as an abstract structure with declared axioms on a `Bundle` (the class `Bundle`, not `TangentBundle`):
  `algebroid("A", Bundle("A"), anchor_name="σ")`; it keeps the abstract axioms but not the identification with $TM$.

The derived context of the tangent algebroid, `derived_algebroid(tangent_algebroid(), connection)`, is the tangent
algebroid again: on $TM$ the locality operator is forced to vanish ($L(df, X, Y) = 0$, and the differentials span
$T^*M$). It is built, and its anchor, bracket and `d(∇)` are the tangent ones.

| Mathematics | In code | Arguments | Result | LaTeX | Note |
|---|---|---|---|---|---|
| $\rho=\mathrm{id}$ | `TMa.anchor(X)` | section of $TM$ | the same X | `X` | Returns `X` itself |
| $[\cdot,\cdot]_{TM}$ is the Lie bracket | `TMa.bracket(X, Y)` | | vector field | `\left[X,\, Y\right]` | |
| $D=d$ | `TMa.D(f)` | f | 1-form ($=df$) | `d\!\left(f\right)` | |
| $d_{TM}=d$ | `d_E(TMa, f)` | | 1-form | `d\!\left(f\right)` | `algebroid_engine(TMa)` is the tangent engine |

## Checking the entries with the engine

`algebroid_engine(E, registry=reg)` loads the definitions of $E$ together with its declared
axioms; `projectors=(Pr,)` adds the rules of a locality projector.

```python
engE = algebroid_engine(E, registry=reg)
engA = algebroid_engine(A, registry=reg)
engR = algebroid_engine(R, registry=reg, projectors=(Pr,))
checks = [
    (engE, jacopy.pairing(E.D(f), u), E.act(u, f)),
    (engE, E.bracket(u, f*v), E.act(u, f)*v + f*E.bracket(u, v)),
    (engE, lie_E(E, u)(v), E.bracket(u, v)),
    (engE, jacobiator(E, u, v, w), jacopy.Zero),
    (engR, Pr(locality_term(R, f, r1, r2)), locality_term(R, f, r1, r2)),
    (engR, R.anchor(Pr(LocalityOperator("R", muR, r1, r2))), jacopy.Zero),
]
for eng, lhs, rhs in checks:
    chain = jacopy.show_equal(lhs, rhs, registry=reg, engine=eng)
    print(jacopy.to_ascii(lhs), "closes in", len(chain.steps), "steps")
print(jacopy.to_ascii(engA.expand(jacobiator(A, a1, a2, a3))[0]))
```

```text
⟨Df, u⟩ closes in 2 steps
[u,(f * v)]_E closes in 2 steps
L^E_u(v) closes in 2 steps
J_E(u,v,w) closes in 2 steps
P(L(Df,u,v)) closes in 2 steps
ρ(P(L(mu,u,v))) closes in 3 steps
[u,[v,w]_A]_A - [[u,v]_A,w]_A - [v,[u,w]_A]_A
```
