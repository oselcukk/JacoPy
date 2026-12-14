"""Realizers for algebroid nodes, the algebroid Cartan calculus, frames
and indexed sums. Registered into :mod:`jacopy.oracle.realize`'s table.

Conventions (each matched to the library, cited at the realizer):

* sections of ``E ≠ TM`` are :class:`~jacopy.oracle.values.SecV`
  (``r`` components in the model's constant frame of ``E``); E-forms
  are LAZY ordered multilinear maps :class:`~jacopy.oracle.values.EFormV`;
* ``d_E`` is the ORDERED Palais formula of ``bracket_calculus.py``
  (``dω(X_0…X_p) = Σ_i (−1)^i ρ(X_i)ω(…X̂_i…) + Σ_{i<j} (−1)^{i+j}
  ω([X_i,X_j], …X̂_i…X̂_j…)``) for every bracket, skew or not; it is
  alternating only when the model's bracket is verified skew;
* ``L^E_u`` is the definition ``L_u f = ρ(u)f``, ``L_u v = [u, v]_E``
  (on ``f·v`` too: the calculus' ``right_leibniz`` flag is False, so a
  product split is never assumed), ``(L_u ω)(Y…) = ρ(u)ω(Y…) −
  Σ_i ω(…[u,Y_i]…)``;
* ``ι_u`` inserts into the FIRST slot (``central/objects/interior.py``).
"""

from __future__ import annotations
from jacopy.core.interrupt import caller_interrupt  # the caller's interrupt (no engine import)
from jacopy.core.trust import is_tangent_bundle
from jacopy.core.trust import same_bundle as _same_bundle_id
from jacopy.core.trust import library_declarations

from jacopy.central.algebroid.context import (
    AlgebroidBracket,
    AlgebroidCarrier,
    AnchoredVF,
    CoboundaryForm,
    EMetric,
    LocalityOperator,
    MetricSharp,
)
from jacopy.central.algebroid.operators import Derivator, Jacobiator, MappedSection, Predator
from jacopy.central.objects.frame import CoframeField, FrameField, FrameIndex, KroneckerDelta
from jacopy.central.tangent.anholonomy import AnholonomyCoefficient
from jacopy.core.indexed_sum import IndexedSum

import time

from jacopy.oracle import values as V
from jacopy.oracle.realize import (
    DomainError,
    OpV,
    Unsupported,
    add,
    as_form,
    as_vec,
    atom_key,
    is_scalar,
    is_zero,
    kind,
    norm,
    register,
)
from jacopy.oracle.values import EFormV, FormV, SecV, VecV, position_of

# --------------------------------------------------------------------- #
# Helpers                                                                #
# --------------------------------------------------------------------- #


def as_sec(v, bundle, path=()):
    """The components of a section of ``bundle`` (0 → zero section)."""
    if isinstance(v, SecV):
        if not _same_bundle_id(v.b, bundle):
            raise Unsupported("section[bundle mismatch]", path, f"{v.b!r} ≠ {bundle!r}")
        return v.c
    if is_scalar(v) and v.is_zero:
        return None  # caller treats as the zero section
    raise Unsupported(f"expected-section:{kind(v)}", path)


def _sec(v, env, bundle, path):
    c = as_sec(v, bundle, path)
    if c is None:
        r = env.model.rank(bundle, path)
        return tuple(env.R.zero() for _ in range(r))
    return c


def _structure(env, name, path):
    st = env.model.structure(name, path)
    return st, env.model.bundle_of(name)


# The oracle's OWN reading of a node's identity (K-SAG phase 2.5, lane K):
# the node's recorded fields — name, carrier bundle, anchor, metric name,
# referenced structure, map — are compared here with what THIS model built
# for that name, by bundle identity and plain field equality. The library's
# identity predicates (owned_by, Frame.owns, …) are never asked
# (tests/test_contract_identity_by_name.py forbids it): an engine bug in
# them must be falsifiable, not mirrored.


def _node_structure(e, env, path, *, any_anchor=False):
    """``(structure, bundle)`` the node is OF, or UNSUPPORTED when its own
    identity is not the modeled structure's (another bundle or anchor under
    the same name: a structure this model does not contain)."""
    name = e.algebroid_name
    st, b = _structure(env, name, path)
    c = getattr(e, "carrier", None)
    if c is not None:
        if not _same_bundle_id(c.bundle, b):
            raise Unsupported("algebroid[foreign carrier: bundle]", path, name)
        if not any_anchor and c.anchor_name != env.model.anchors.get(name, "ρ"):
            raise Unsupported("algebroid[foreign carrier: anchor]", path, name)
    return st, b


def _calculus_structure(e, alg, env, path):
    """``(structure, bundle)`` of the algebroid whose calculus an operator
    (``d_E``, ``L^E``) belongs to, or UNSUPPORTED when the operator's own
    structure fields (its calculus' algebroid: bundle, anchor) are not the
    modeled structure's — a same-named algebroid this model does not
    contain (K-SAG F25-I, M-1). Read from the operator's fields, never by a
    library identity predicate."""
    st, b = _structure(env, alg, path)
    owner = getattr(e, "structure", None)
    if owner is None:
        raise Unsupported("algebroid[calculus without a structure]", path, alg)
    if getattr(owner, "name", None) != alg or not _same_bundle_id(getattr(owner, "bundle", None), b):
        raise Unsupported("algebroid[foreign calculus: bundle]", path, alg)
    if getattr(owner, "anchor_name", None) != env.model.anchors.get(alg, "ρ"):
        raise Unsupported("algebroid[foreign calculus: anchor]", path, alg)
    return st, b


def _own_anchor(e, env) -> bool:
    """The node's anchor is the modeled structure's anchor (by the node's
    own anchor field, never by a library predicate)."""
    return getattr(e, "anchor_name", None) == env.model.anchors.get(e.algebroid_name, "ρ")


def _own_metric(e, env) -> bool:
    """The node is the modeled structure's fibre metric ``g``: metric name
    ``g`` and — when it references a structure — that structure's
    declarations are the modeled ones (J-512: a rank-0 and a rank ≥ 1
    algebroid have different metrics)."""
    if e.metric_name != "g":
        return False
    struct = getattr(e, "algebroid", None)
    if struct is None:
        return True
    want = env.model.declared.get(e.algebroid_name)
    return want is not None and frozenset(library_declarations(struct) or ()) == want


def _basis(R, r, a):
    return tuple(R.one() if i == a else R.zero() for i in range(r))


def _oneform_comps(om: EFormV, R, r):
    """Components ``ω(e_a)`` of an E-1-form on the constant frame (a
    C∞-linear slot, as for every E-1-form the engine pairs)."""
    return tuple(om([_basis(R, r, a)]) for a in range(r))


def _index(env, label, path):
    """The value of an index label in this run, as a LABEL value (a frame
    holds ``index_base … index_base+rank−1``): a position label is the
    integer it names (a constant, never assigned); a name is the run's
    assignment, or the value its enclosing sum gives it."""
    position = position_of(label)
    if position is not None:
        return position
    if label not in env.indices:
        raise Unsupported("FrameIndex[unassigned]", path, label)
    return env.indices[label]


def _slot(env, base, label, n, path):
    """The model's 0-based slot of ``label`` on a frame whose declared first
    position is ``base`` (the node's own ``index_base``): its value minus
    the base; a value the frame does not hold is not modelled."""
    if type(base) is not int:
        raise Unsupported("FrameIndex[no index base]", path, label)
    k = _index(env, label, path) - base
    if not 0 <= k < n:
        raise Unsupported("FrameIndex[out of range]", path)
    return k


# --------------------------------------------------------------------- #
# Atoms: sections and E-forms                                            #
# --------------------------------------------------------------------- #


def _section_atom(e, env, path):
    return env.model.section(e.bundle, atom_key(e))


def _eform_atom(e, env, p, path):
    if p == 0:
        return env.model.eform(e.bundle, atom_key(e), 0)
    if p > env.model.rank(e.bundle, path):
        return env.R.zero()
    return env.model.eform(e.bundle, atom_key(e), p)


# --------------------------------------------------------------------- #
# Anchor, bracket and the defect operators (context.py, operators.py)    #
# --------------------------------------------------------------------- #


@register(AnchoredVF)
def _anchored(e, env, path):
    """``ρ(u) = u^a ρ_a`` — a vector field on M."""
    st, b = _node_structure(e, env, path, any_anchor=True)  # the anchor is decided below
    u = _sec(env.value(e.section, path + ("section",)), env, b, path)
    if not _own_anchor(e, env):
        # another anchor σ of the same bundle: an INDEPENDENT random bundle
        # map E → TM (so σ(u) = ρ(u) is refuted, never mirrored)
        # keyed by the anchor's whole identity (its carrier: algebroid name,
        # bundle, anchor name), never by the anchor name alone (K-SAG F25-I)
        return VecV(_phi(env, ("anchor", e.algebroid_name, e.anchor_name), b, True, u))
    return VecV(st.anchor(u))


@register(AlgebroidBracket)
def _algebroid_bracket(e, env, path):
    """``[u, v]_E`` — the model's ℝ-bilinear bracket (a section)."""
    st, b = _node_structure(e, env, path)
    u = _sec(env.value(e.u, path + ("u",)), env, b, path)
    v = _sec(env.value(e.v, path + ("v",)), env, b, path)
    return SecV(b, st.bracket(u, v))


@register(Jacobiator)
def _jacobiator(e, env, path):
    """``J(u,v,w) = [u,[v,w]] − [[u,v],w] − [v,[u,w]]`` (operators.py,
    Leibniz form); on the tangent algebroid with the Lie bracket."""
    R = env.R
    vals = [env.value(s, path + (i,)) for i, s in enumerate(e.sections)]
    if e.tangent:
        u, v, w = (as_vec(x, R, path) for x in vals)
        br = lambda a, b: V.vf_bracket(R, a, b)  # noqa: E731
        out = [x - y - z for x, y, z in zip(br(u, br(v, w)), br(br(u, v), w), br(v, br(u, w)))]
        return VecV(out)
    st, b = _node_structure(e, env, path)
    u, v, w = (_sec(x, env, b, path) for x in vals)
    br = st.bracket
    out = [x - y - z for x, y, z in zip(br(u, br(v, w)), br(br(u, v), w), br(v, br(u, w)))]
    return SecV(b, out)


def _matvec(M, u, R):
    return tuple(sum((M[i][j] * u[j] for j in range(len(u))), R.zero()) for i in range(len(M)))


@register(MappedSection)
def _mapped_section(e, env, path):
    """``Φ(u)`` for a random C∞-linear ``Φ`` (a polynomial matrix):
    ``E → TM`` when ``tangent`` (a vector field), otherwise ``E → E`` —
    the node does not record a non-tangent target bundle, and the
    derivator (its only producer) needs ``Φ: E → E``."""
    R = env.R
    s = env.value(e.section, path + ("section",))
    if isinstance(s, VecV):
        b, u = None, s.c
    elif isinstance(s, SecV):
        b, u = s.b, s.c
    elif is_scalar(s) and s.is_zero:
        return R.zero()
    else:
        raise Unsupported(f"MappedSection[{kind(s)}]", path)
    M = env.model.section_map(_map_key(e), b, e.tangent)
    out = _matvec(M, u, R)
    if e.tangent:
        return VecV(out)
    return VecV(out) if b is None else SecV(b, out)


def _map_key(e):
    """The oracle's key of a node's map: the map's own identity fields
    (name, source, target bundles) when it records a map, else its name."""
    m = getattr(e, "map", None)
    if m is None or type(m) is AlgebroidCarrier:
        return ("name", e.map_name)
    # bundles are keys by their library identity (Bundle hashes by its library key)
    return ("map", m.name, m.source, m.target, type(m))


def _phi(env, map_name, b, tangent, u):
    M = env.model.section_map(map_name, b, tangent)
    return _matvec(M, u, env.R)


@register(Derivator)
def _derivator(e, env, path):
    """``D_Φ(u,v) = Φ[u,v] − [Φu, v] − [u, Φv]`` for ``Φ: E → E``."""
    R = env.R
    vals = [env.value(s, path + (i,)) for i, s in enumerate(e.sections)]
    if e.tangent:
        u, v = (as_vec(x, R, path) for x in vals)
        br = lambda a, b: V.vf_bracket(R, a, b)  # noqa: E731
        ph = lambda a: _phi(env, _map_key(e), None, True, a)  # noqa: E731
        out = [x - y - z for x, y, z in zip(ph(br(u, v)), br(ph(u), v), br(u, ph(v)))]
        return VecV(out)
    st, b = _node_structure(e, env, path)
    u, v = (_sec(x, env, b, path) for x in vals)
    ph = lambda a: _phi(env, _map_key(e), b, False, a)  # noqa: E731
    br = st.bracket
    out = [x - y - z for x, y, z in zip(ph(br(u, v)), br(ph(u), v), br(u, ph(v)))]
    return SecV(b, out)


@register(Predator)
def _predator(e, env, path):
    """``P_Φ(u,v) = Φ[u,v]_E − [Φu, Φv]_Lie`` for ``Φ: E → TM``; ``Φ = ρ``
    only when the node records the ANCHOR ITSELF as its map (the
    algebroid's carrier, built by ``anchor_predator``) and that anchor is
    the modeled one — a section map is an independent random map whatever
    its name (T2a-S4). An uncertified ``Φ`` (``tangent`` False) has no
    vector-field images: UNSUPPORTED."""
    R = env.R
    if not e.tangent:
        raise Unsupported("Predator[uncertified target]", path)
    st, b = _node_structure(e, env, path)
    u, v = (_sec(env.value(s, path + (i,)), env, b, path) for i, s in enumerate(e.sections))
    m = getattr(e, "map", None)
    if (type(m) is AlgebroidCarrier and m.anchor_name == env.model.anchors.get(e.algebroid_name, "ρ")
            and _same_bundle_id(m.bundle, b)):
        ph = st.anchor
    else:
        ph = lambda a: _phi(env, _map_key(e), b, True, a)  # noqa: E731
    out = [x - y for x, y in zip(ph(st.bracket(u, v)), V.vf_bracket(R, ph(u), ph(v)))]
    return VecV(out)


@register(CoboundaryForm)
def _coboundary(e, env, path):
    """``Df`` with ``⟨Df, u⟩ = ρ(u)(f)`` [MC Def 3.5]."""
    st, b = _node_structure(e, env, path)
    f = env.value(e.function, path + ("f",))
    if not is_scalar(f):
        raise Unsupported("CoboundaryForm[non-function]", path)
    if f.is_zero:
        return f
    return EFormV(b, 1, lambda args: st.act(args[0], f), alt=True, ctx=env.model, label="Df")


@register(LocalityOperator)
def _locality(e, env, path):
    """``L(ω, u, v)``: the model's C∞-trilinear locality tensor (present
    only in families where left Leibniz holds; its defining identity
    ``[fu,v] = −ρ(v)(f)u + f[u,v] + L(Df,u,v)`` is self-checked)."""
    st, b = _node_structure(e, env, path)
    om = env.value(e.form, path + ("form",))
    u = _sec(env.value(e.rewritable_slots[1], path + ("u",)), env, b, path)
    v = _sec(env.value(e.rewritable_slots[2], path + ("v",)), env, b, path)
    if is_scalar(om) and om.is_zero:
        return env.R.zero()
    if not (isinstance(om, EFormV) and _same_bundle_id(om.b, b) and om.deg == 1):
        raise Unsupported(f"LocalityOperator[form slot {kind(om)}]", path)
    return SecV(b, st.locality(_oneform_comps(om, env.R, st.r), u, v))


@register(EMetric)
def _emetric(e, env, path):
    """``g(u, v)`` — the model's fibre metric (symmetric, non-degenerate);
    another metric of the same bundle (another name, another structure) is
    an INDEPENDENT random symmetric form."""
    st, b = _node_structure(e, env, path)
    u = _sec(env.value(e.u, path + ("u",)), env, b, path)
    v = _sec(env.value(e.v, path + ("v",)), env, b, path)
    if not _own_metric(e, env):
        struct = getattr(e, "algebroid", None)
        # the metric's whole identity: its algebroid's name (the bundle is the
        # model key's), its metric name and its structure (K-SAG F25-I)
        key = ("metric", e.algebroid_name, e.metric_name,
               None if struct is None else tuple(sorted(library_declarations(struct) or ())))
        M = env.model.section_map(key, b, False)
        R = env.R
        Gu = _matvec(M, u, R)
        Gv = _matvec(M, v, R)
        # u^T (M + M^T) v: symmetric by construction
        return sum((Gu[i] * v[i] + Gv[i] * u[i] for i in range(len(u))), R.zero())
    return st.metric(u, v)


@register(MetricSharp)
def _metric_sharp(e, env, path):
    """``g⁻¹(ω)``: ``g(g⁻¹(ω), w) = ⟨ω, w⟩``."""
    st, b = _node_structure(e, env, path)
    if not _own_metric(e, env):
        raise Unsupported("MetricSharp[another metric]", path, e.metric_name)
    om = env.value(e.form, path + ("form",))
    if is_scalar(om) and om.is_zero:
        return env.R.zero()
    if not (isinstance(om, EFormV) and _same_bundle_id(om.b, b) and om.deg == 1):
        raise Unsupported(f"MetricSharp[{kind(om)}]", path)
    return SecV(b, st.sharp(_oneform_comps(om, env.R, st.r)))


# --------------------------------------------------------------------- #
# The algebroid Cartan calculus (bracket_calculus.py, Cartan-<E>)        #
# --------------------------------------------------------------------- #


def _tick(deadline):
    """Lazy E-form evaluation runs outside ``Env.value``: honour the
    check's time budget here too."""
    if deadline is not None and time.monotonic() > deadline:
        raise V.Budget("time budget exhausted (E-form evaluation)")


def e_d(st, b, val, ctx, path=(), deadline=None):
    """Ordered Palais ``d_E`` (see module docstring)."""
    R = st.R
    if is_scalar(val):
        f = val
        if f.is_zero:
            return f
        return EFormV(b, 1, lambda args: st.act(args[0], f), alt=True, ctx=ctx, label="d_E f")
    if not (isinstance(val, EFormV) and _same_bundle_id(val.b, b)):
        raise DomainError(f"d_E[on {kind(val)}]", path)
    p = val.deg
    om = val.fn

    def fn(args):
        _tick(deadline)
        total = R.zero()
        for i in range(p + 1):
            rest = args[:i] + args[i + 1:]
            term = st.act(args[i], om(rest))
            total = total + term if i % 2 == 0 else total - term
        for i in range(p + 1):
            for j in range(i + 1, p + 1):
                br = st.bracket(args[i], args[j])
                rest = [a for k, a in enumerate(args) if k not in (i, j)]
                term = om([br] + rest)
                total = total + term if (i + j) % 2 == 0 else total - term
        return total

    # alternating only for an alternating ω and a (verified) skew bracket
    return EFormV(b, p + 1, fn, alt=val.alt and "antisymmetric" in st.satisfied, ctx=ctx, label=f"d_E({val.label})")


def _e_exterior_derivative(alg, e, env, path):
    st, b = _calculus_structure(e, alg, env, path)
    model = env.model

    def d(a):
        if isinstance(a, (SecV, VecV, FormV, OpV)) or (isinstance(a, EFormV) and not _same_bundle_id(a.b, b)) or not (
                is_scalar(a) or isinstance(a, EFormV)):
            raise DomainError(f"d_E[on {kind(a)}]", path)
        return e_d(st, b, a, model, path, env.deadline)

    return OpV(d, 1, f"d_{alg}")


def e_lie(st, b, X, val, ctx, path=(), deadline=None):
    R = st.R
    if is_scalar(val):
        return st.act(X, val)
    if isinstance(val, SecV) and _same_bundle_id(val.b, b):
        return SecV(b, st.bracket(X, val.c))
    if isinstance(val, EFormV) and _same_bundle_id(val.b, b):
        om, p = val.fn, val.deg

        def fn(args):
            _tick(deadline)
            total = st.act(X, om(args))
            for i in range(p):
                rep = list(args)
                rep[i] = st.bracket(X, args[i])
                total = total - om(rep)
            return total

        return EFormV(b, p, fn, alt=val.alt, ctx=ctx, label=f"L_E({val.label})")
    raise DomainError(f"L_E[on {kind(val)}]", path)


def _e_lie_derivative(alg, e, env, path):
    st, b = _calculus_structure(e, alg, env, path)
    X = _sec(env.value(e.vector, path + ("X",)), env, b, path)
    model = env.model
    return OpV(lambda a: norm(e_lie(st, b, X, a, model, path, env.deadline), env.R), 0, f"L^{alg}")


def _e_interior(Xv: SecV, env, path):
    """``ι_u`` on E-forms: first-slot insertion; ``ι_u f = 0``."""
    R = env.R
    u = Xv.c

    def i(a):
        if is_scalar(a):
            return R.zero()
        if isinstance(a, EFormV) and _same_bundle_id(a.b, Xv.b):
            if a.deg == 1:
                return a([u])
            om = a.fn
            return EFormV(a.b, a.deg - 1, lambda args: om([u] + list(args)), alt=a.alt, ctx=a.ctx,
                          label=f"ι({a.label})")
        raise DomainError(f"ι_u[on {kind(a)}]", path)

    return OpV(i, -1, "ι_u")


def _e_wedge(vals, env, path):
    """Wedge of E-forms (and scalars), determinant convention; defined
    only for ALTERNATING factors (core/wedge.py)."""
    R = env.R
    c = R.one()
    forms = []
    for v in vals:
        if is_scalar(v):
            c = c * v
        elif isinstance(v, EFormV):
            if not v.alt:
                raise Unsupported("Wedge[non-alternating E-form]", path)
            forms.append(v)
        else:
            raise Unsupported(f"Wedge[E-form∧{kind(v)}]", path)
    if len({f.b for f in forms}) > 1:
        raise Unsupported("Wedge[E-forms of different bundles]", path)
    if c.is_zero:
        return R.zero()
    fn, p = forms[0].fn, forms[0].deg
    for f in forms[1:]:
        fn, p = V.e_wedge(fn, p, f.fn, f.deg), p + f.deg
    out = EFormV(forms[0].b, p, fn, alt=True, ctx=env.model, label="∧".join(f.label for f in forms))
    return out if c == R.one() else EFormV(out.b, p, lambda args: c * fn(args), alt=True, ctx=env.model, label=out.label)


# --------------------------------------------------------------------- #
# Frames, Kronecker delta, anholonomy, indexed sums (frame.py)           #
# --------------------------------------------------------------------- #


def _frame_bundle(e):
    b = e.bundle
    return None if is_tangent_bundle(b) else b  # TM in every dimension flavour: the model's TM frame


@register(FrameField)
def _frame_field(e, env, path):
    """``e_a``: column ``a`` of a random unit upper-triangular frame of
    the bundle (det = 1); ``a`` is the run's value of the index label."""
    b = _frame_bundle(e)
    cols, _ = env.model.frame(e.base_name, b)
    k = _slot(env, e.index_base, e.index, len(cols), path)
    return VecV(cols[k]) if b is None else SecV(b, cols[k])


@register(CoframeField)
def _coframe_field(e, env, path):
    """``e^a``: the dual coframe, ``⟨e^a, e_b⟩ = δ^a_b``."""
    b = _frame_bundle(e)
    _, rows = env.model.frame(e.base_name, b)
    k = _slot(env, e.index_base, e.index, len(rows), path)
    if b is None:
        return norm(FormV({(i,): c for i, c in enumerate(rows[k]) if not c.is_zero}), env.R)
    from jacopy.oracle.models.algebroid import alt_form

    return alt_form(env.model, b, {(i,): c for i, c in enumerate(rows[k]) if not c.is_zero}, 1, label=f"e^{e.index}")


@register(KroneckerDelta)
def _kronecker(e, env, path):
    """``δ^a_b`` (a constant): 1 when the two labels take the same value."""
    return env.R.one() if _index(env, e.upper, path) == _index(env, e.lower, path) else env.R.zero()


@register(AnholonomyCoefficient)
def _anholonomy(e, env, path):
    """``γ^c_ab := ⟨e^c, [e_a, e_b]⟩`` (anholonomy.py) for a TM frame."""
    R = env.R
    if not is_tangent_bundle(e.bundle):
        raise Unsupported("AnholonomyCoefficient[non-TM frame]", path)
    cols, rows = env.model.frame(e.frame_name, None)
    base = e.frame_identity[2]  # the frame's declared first position
    c = _slot(env, base, e.upper, len(rows), path)
    a, b = (_slot(env, base, x, len(cols), path) for x in e.lower)
    br = V.vf_bracket(R, cols[a], cols[b])
    return sum((rows[c][i] * br[i] for i in range(R.n)), R.zero())


@register(FrameIndex)
def _frame_index(e, env, path):
    raise Unsupported("FrameIndex[as a value]", path)


@register(IndexedSum)
def _indexed_sum(e, env, path):
    """``Σ_d body`` over the frame indices of the range's bundle: the
    concrete finite sum, with the dummy bound in the environment."""
    rng = e.range_
    bundle = getattr(rng, "bundle", None)
    if bundle is None:
        raise Unsupported("IndexedSum[range without bundle]", path)
    if is_tangent_bundle(bundle):
        dim = env.R.n  # a declared dim is the model's n (check._fixed_tm_dims)
    else:
        dim = env.model.rank(bundle, path)
    if type(e.dummy) is not FrameIndex:
        # only a frame index binds index labels; a Symbol dummy binds
        # itself (an atom), not the labels of e_s (the binding contract,
        # restated independently): not modelled
        raise Unsupported("IndexedSum[dummy]", path)
    name = e.dummy.name
    base = getattr(rng, "index_base", None)  # the frame's declared first position (the same declaration the
    if type(base) is not int:                # library's membership judgment reads)
        raise Unsupported("IndexedSum[range without an index base]", path)
    saved = env.indices.get(name)
    vals = []
    try:
        for k in range(base, base + dim):
            env.indices[name] = k
            vals.append(env.value(e.body, path + ("Σ", k)))
    finally:
        if saved is None:
            env.indices.pop(name, None)
        else:
            env.indices[name] = saved
    return add(vals, env.R, path)


def free_index_labels(expr, cache) -> frozenset:
    """Index labels occurring free in ``expr`` (indexed atoms'
    ``index_names``, minus the dummies of nested IndexedSums)."""
    from jacopy.core.expr import Expr

    key = id(expr)
    hit = cache.get(key)
    if hit is not None:
        return hit[1]
    if isinstance(expr, IndexedSum):
        bound = {expr.dummy.name} if type(expr.dummy) is FrameIndex else set()
        out = free_index_labels(expr.body, cache) - bound
    else:
        out = set(getattr(expr, "index_names", ()) or ()) if isinstance(
            expr, (FrameField, CoframeField, KroneckerDelta, AnholonomyCoefficient)) else set()
        kids = list(expr.children)
        for s_ in getattr(expr, "rewritable_slots", None) or ():
            if isinstance(s_, Expr):
                kids.append(s_)
        for attr in ("pi", "form", "vector", "multivector", "section", "function"):
            try:
                v = getattr(expr, attr, None)
            except Exception as exc:  # noqa: BLE001
                if caller_interrupt(exc):
                    raise  # the caller's interrupt passes (jacopy.core.interrupt: no engine import in the oracle)
                v = None
            if isinstance(v, Expr):
                kids.append(v)
        for k in kids:
            if k is not expr:
                out |= free_index_labels(k, cache)
        out = frozenset(out)
    cache[key] = (expr, out)  # keep expr alive: id() stays unique
    return out


# silence unused-import linters: kept for symmetry with realize.py helpers
_ = (as_form, is_zero)
