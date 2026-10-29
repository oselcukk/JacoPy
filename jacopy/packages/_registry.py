"""THE registry a package rule asks its typing questions with.

A rule built with a registry asks with it; a rule built without one asks with
the proof context's (``None`` outside a proof). One reading for every rule of
the packages, so no rule reads the context past its own registry (K-SAG F25G3
K4X-E K-4: a rule whose ``typed_site`` used its registry while its shape test
read only the context).
"""
from __future__ import annotations


def rule_registry(rule):
    """``rule``'s own registry (``rule._registry``), else the proof
    context's registry, else ``None``."""
    own = getattr(rule, "_registry", None)
    if own is not None:
        return own
    from jacopy.proof.registry_facts import current_context

    ctx = current_context()
    return ctx[0] if ctx is not None else None


__all__ = ["rule_registry"]
