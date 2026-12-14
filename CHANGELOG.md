# Changelog

All notable changes to JacoPy are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [PEP 440](https://peps.python.org/pep-0440/) version
numbers. The version is defined once, in `jacopy/__init__.py`
(`__version__`).

Finding labels such as `P0-1` or `M1X-5` refer to an independent audit
of commit `0b00e1b` (2026-09-30).

## [Unreleased]

## [0.2.0] - 2026-12-14

The second public release. It contains every change below since
`0.1.0`: the K-SAG Phase 2.6 and F26 rounds of kernel fixes, derived
identity instances, the new `ERROR` status and the speed work on the
typing and the pass memo. Some changes break code written for `0.1.0`;
they are collected under "Breaking" first.

### Breaking (K-SAG Phase 2.6 and F26 since `bbd67e6`: collected from the entries below)

- **`tilde_calculus.FISharpPairingSwapDefinition` is removed.** The FI pairing swap is a derived record
  (`tilde_calculus.fi_pairing_swap`, `pairing_swap_record`). See "Changed (K-SAG F26 MEK-instance)".
- **`tilde_calculus.instance_candidate` lost its `chain` and `owner` parameters.** The signature is now
  `instance_candidate(engine, registry, label, seed, zeros, *, extra=(), source=None, seen=None)`: the fifth
  positional argument is the derived zero records where it was the chain. See "Changed (K-SAG F26
  MEK-instance)".
- **New status `ERROR`.** `STATUSES` has six values: an exception raised in the library's own code is `ERROR`
  where it was a 0-step `RESIDUAL`; code that enumerates or counts the five old statuses sees the new one. See
  "Fixed (K-SAG Phase 2.6, core round)", "New status `ERROR`".
- **The library's strategy boundary raises `ProofFailure("ERROR: …")`** for the library's own exception, where it
  raised `ProofFailure("RESIDUAL: the engine raised …")`; code that reads the message's status (`show_equal`, a
  direct `strategy.prove` call) sees `ERROR`. See "Fixed (K-SAG Phase 2.6, package follow-up round)" and
  "Fixed (K-SAG Phase 2.6, package follow-up round 2)".
- **Verdicts changed.** The builders listed under "Changed (K-SAG F26 MEK-instance)" are `CLOSED` where they were
  `UNVERIFIED` (their `unverified=` declarations are removed; for example `prove_poisson_jacobi`). The engineless
  `prove` closes linear zeros it left `RESIDUAL` (the K5-c inventory: 106 of 114 rows where 33 closed; no row
  closed before is lost). See "Changed (K-SAG F26, item K5-c)" and "Changed (K-SAG Phase 2.6, package follow-up
  round 2: two linear-edge declarations)".
- **A `Closed` declaration is read.** The de Rham `d(omega)` of a form of `TM` declared `Closed` reduces to `0`
  in every root engine and in the engineless `prove`, with the declaration in `requires`; a proof that stayed open
  on it may now close. The root engines hold one rule more (`len(engine.definitions)`). See "Changed (K-SAG
  Phase 2.6, Closed round)".

### Fixed (K-SAG F26 name dependence: a verdict no longer depends on the names of the objects)

- **The simplifier compares the opened expression before it collects.** The collecting phases of `simplify`
  group evaluations by every slot but the last (a coefficient folded into the last slot) and products by their
  leading factor; which atom stands last or leads is decided by the structural order, which compares names
  last. So `prove(ι_X ι_(f·V) B, f·ι_X ι_V B, engine=tangent_engine())` closed for `X, Y` and stayed
  `RESIDUAL` for `X, V`; `B(X, V + Z) = B(X, V) + B(X, Z)`, `C(X, Z, f·V) = f·C(X, Z, V)` and
  `⟨α, P⟩⟨β, Q⟩ + ⟨α, P⟩⟨β, R⟩ = ⟨α, P⟩⟨β, Q + R⟩` flipped the same way. A new comparison phase
  (`algorithms/simplify.py`, `_expanded_comparison`) runs before the collecting phases: in every `MultiEval`
  argument slot and either `Pairing` operand of a typed site, a sum is distributed and a typed scalar is pulled
  out of ANY slot (item 1, the position-independent scalar pull, lives inside this phase: no new engine rule;
  a site is opened only when it and everything below it are the library's own, the engine's gate of a rule site),
  and the opened expression runs through the expansion loop again. Only its verdict "zero" is taken; otherwise
  the collected form stands, and the opened form is never fed back to the collecting phases (no split / collect
  cycle). A pull moves only where THE order judgment reads every requirement of passing what is written before
  the slot as `DEFINED` (`slot_pass_requirements`; a conditional or refused pass leaves the slot closed), so the
  phase records no requirement; in a
  proof it is part of the recorded simplifier step, which the kernel replays. An expression whose opening would
  build more than `EXPANDED_COMPARISON_LIMIT` (256) terms, a name-independent estimate, is not opened.
  Verdicts: these identities close under every permutation of their names in `prove`'s default engine and in
  `tangent_engine` (the contraction family in `tangent_engine`: the default engine has no interior rules), with
  the same requirements; their false twins stay open (`tests/test_name_permutation_verdicts.py`).
- **A negation in a slot is opened like a scalar −1** (gate r12): `B(X, −V) = −B(X, V)`, `B(X, V − Z) = B(X, V) − B(X, Z)`, `C(X, −Z, V)`, `⟨α, X − V⟩` and `B(X, −(f·V))` now close under every name permutation on both roots, under the same `DEFINED` gate as the scalar pull; above the 256-term limit the largest evaluation sites stay closed instead of the collecting phases deciding (`u·⟨b, U⟩ + u·⟨b, W⟩ = u·⟨b, U + W⟩` with a large `u` closes under both name orders).
- **`EXPANDED_COMPARISON_LIMIT` is 512 (was 256), a measured value** (about 1.5 ms per opened term per call, linear): up to 512 opened terms a verdict does not depend on symbol names; above it a true identity may stay `RESIDUAL` under some names, a false identity never closes (`docs/explanation/limitations.md`).
- **The kernel reads a recorded power condition by its code, not its text.** `refuted_record` chose what a
  recorded condition is about by the prefix of its text, the exponent's first: for a function named `-1/2`,
  `prove(f^(−1/2), f^(−1/2))` read the base condition `-1/2 > 0: …` as a condition on the exponent `−1/2`,
  refuted it, and gave `INVALID` where the function named `f` gives `CLOSED`. `power_domain` now records its
  condition as a `Condition` (`jacopy.proof.kernel.power_domain`): the text plus the structural fields `code`
  and `operand` (`"base"` / `"exponent"`), carried unchanged through the record and its replay (it compares as
  its text and pickles with its fields); `refuted_record` dispatches on those fields for every record the
  judgment makes. A plain-text statement (written by hand, not by the judgment) is read by its form only when the
  form is unambiguous: a text that reads both as a condition on the exponent and as one on the base is not
  refuted. Conditions the library refutes (a zero or negative base,
  a non-positive exponent of a power of zero) stay `INVALID` (`tests/test_power_condition_by_code.py`).

### Changed (K-SAG F26 I3: the pass memo is on by default, stage 1 and stage 2a)

- **The pass memo of pure refusals is on by default** (`jacopy/proof/empty_memo.py`), and so is stage 2a (a
  refusal that left registry reads is kept too, only where no read log is open around the query). Where the
  entries below say "off by default", "`JACOPY_EMPTY_MEMO=1` turns it on" or "stage 2a, measured in shadow mode
  only", this entry supersedes them.
- **How to turn it off.** `JACOPY_EMPTY_MEMO=0` turns the memo off (stage 1 and stage 2a: the old code path);
  `JACOPY_EMPTY_MEMO_READS=0` turns stage 2a off only. Unset, empty or `1` keeps the default. The variables are
  read once, at import. Shadow mode (`JACOPY_EMPTY_MEMO_SHADOW=1`) and the log (`JACOPY_EMPTY_MEMO_LOG=<path>`)
  are unchanged and stay opt-in; shadow mode now compares stage 2a too unless `JACOPY_EMPTY_MEMO_READS=0`.
- No chain, `requires` or verdict changes in either mode (`tests/test_f26_i3_empty_memo.py`,
  `tests/test_f26_i3_empty_memo_fixes.py`: the memo's tests set each mode explicitly and still cover off, on
  and shadow; `test_settings_from_the_environment` covers the switches).

### Changed (K-SAG F26 speed phase 2, correction 2: the Koszul certificate search is one typing run)

- **`koszul_jacobi_certificate` runs its search in one typing run** (`jacopy.central.objects.kind.typing_run`):
  its seed and target normalizations share the typings of this call only. Inside a `prove` it is that run, as a
  nested `prove` is; the checking `certify` still types in a run of its own. No chain, `requires` or verdict
  changes.

### Added (K-SAG F26 I3: an expansion pass does not ask a site again where it saw no rule; off by default)

- **The pass memo of pure refusals** (`jacopy/proof/empty_memo.py`). Within ONE expansion pass
  (`normalize`'s pass, `ExpansionEngine.expand`) every step walks the whole expression and asks the firing gate
  at every site; a step rewrites one site, so most sites are asked again with nothing changed. With the memo on,
  a site whose answer was OBSERVED to be a pure refusal (no candidate matched, no registry read, no membership
  claim, no rule event, no abstraction of a caller node, and neither the registry epoch, the engine epoch nor the
  citation per-call state moved during the call) is not asked again in that pass while its key and the memo's
  stamp are unchanged.
  - Key: every stored field of every node of the site's tree (not `==`, not `identity_key`: two equal nodes
    that differ in a display name or a binder's dummy get different keys), with the scope of the site. A
    caller's node, value, range, rule or registry class makes the site bypass the memo.
  - Stamp: a process-wide engine epoch (`register` moves it), a process-wide registry epoch
    (`jacopy.core.registry.registry_epoch`, moved with every registry's version), the proof context and the
    context variables the gate's rules read. Read at the start of every step and after every query the memo did
    not answer; the memo is emptied the moment it moves.
  - Never shared with a nested computation (a rule's own normalization opens its own), never opened inside
    `certify` or the chain replay.
- **Off by default.** `JACOPY_EMPTY_MEMO=1` turns it on; `JACOPY_EMPTY_MEMO_SHADOW=1` computes every query and
  compares it with what the memo would have answered (a mismatch raises `SystemExit` with the mismatch as its
  message: no boundary of the library catches it; the caller's interrupt is not compared);
  `JACOPY_EMPTY_MEMO_READS=1` (stage 2a, measured in shadow mode only) also keeps a refusal that left reads,
  only where no read log is open around the query; `JACOPY_EMPTY_MEMO_LOG=<path>` writes the counters and the
  mismatches as JSON lines. With the memo off the code path is the old one; no chain, `requires` or verdict
  changes in either mode (`tests/test_f26_i3_empty_memo.py`).
- **Measured** (nine representatives, two runs each, CPU): the chains are identical with the memo off, on and in
  shadow mode; shadow mode found no mismatch (stage 1 and stage 2a). With stage 1 on: Courant 3.4×, Koszul
  1.4×, theta 1.4× (same work), Nambu / residual / delta 1.0–1.1×. Stage 2a (not on by default) in one run:
  Nambu 2 5.4×, Koszul 3.6×, Nambu 1 3.0×, residual 2.2×.

### Fixed (K-SAG F26 I3 correction 1: the findings of the pass memo's adversarial review; the memo stays off)

- **A caller's predicate declaration makes the memo step aside.** A predicate
  (`PropertyRegistry.declare_for_predicate`) may answer by a node's identity or by outside state, not by the
  node's fields: two equal sites `X(c1)`, `X(c2)` with a predicate `e is c2` declaring `Scalar` were answered
  alike with the memo on (0 steps instead of 1). A registry holding a predicate declaration (the context's, the
  engine's, one a rule holds, one a node holds) now makes the pass or the site bypass the memo
  (`bypass:predicate`; `tests/test_f26_i3_empty_memo_fixes.py`). The memo asks the registry through a query of
  its own, `PropertyRegistry.has_predicate_declarations()`, and no longer reads the registry's predicate store
  outside `registry.py` (the single-degree-reader contract's `registry-store` check was red on it).
- **`ShadowMismatch` is a class of its own** (`class ShadowMismatch(BaseException)`, was an alias of
  `SystemExit`). A mismatch in a worker thread is now reported by `threading.excepthook` (a `SystemExit` ended
  the thread silently), and `except ShadowMismatch` / `pytest.raises(ShadowMismatch)` no longer catch the
  caller's `sys.exit()`. It is the one exception class outside `JacoPyError`, listed with its reason in
  `tests/test_contract_errors.py`.
- **The kernel switch is a context variable.** `certify` and the chain replay (`jacopy.proof.replay.replay`)
  carry `jacopy.proof.empty_memo.kernel_entry`, which sets a context variable while they run; the memo is
  never opened under it. The memo no longer scans the call stack for the kernel's code objects, a detection
  that a replaced code object (IPython's `%autoreload`) defeated.
- **The kernel reads no judgment a memo-answered pass computed.** THE library zero judgment's process-wide
  cache (`library_reading`) and the entry run's engine-zero cache (`engine_zero`) served `certify` answers the
  entry gate had computed with the memo on. An answer computed while the memo answers
  (`empty_memo.memo_answers()`: on, not shadow mode, outside the kernel) is now kept under a marked key the
  kernel never looks up; the kernel computes its own, with the memo off. With the memo off nothing changes
  (the kernel reads the cache as before). Cost: none of the nine representatives reaches either cache; the
  recomputation is paid only by goals holding a non-natural power, with the memo on.
- **Every condition of the memo has a test that turns red without it.** Of the review's 24 wrong fixes, 16
  left the memo's tests green (the purity conditions, the node class in the key, the inherited collector, the
  registry class, the stamp's context variables, the engine epoch, the two conditions of stage 2a, a full
  memo's last query, the node-number identity check, a caller's value). Each now has its own test (unit tests
  of the observation, the key, the stamp and stage 2a; a refusal that leaves a membership claim; a node
  holding a registry with a predicate), shown red against the wrong fix.

### Changed (K-SAG F26 speed phase 2: the typing is not asked again within one proof)

- **A registry-free typing is kept per node for the run.** Building a pairing asks `kind_of(x)` with no
  registry (the storage order of `⟨·, ·⟩`); each call typed the whole tree afresh, because the node's typing
  cache was closed to that path (a calculus hook reads the proof context's registry). The node cache now keeps
  such a typing too, keyed by the context it reads: the context registry's identity and version and the typing
  mode. Only inside a typing run (one `prove` / `certify`), only for a pure library tree whose whole payload is
  library-plain (no caller's calculus, hook or callable), with library reads only, never while an operand
  abstraction is open; an error is never kept; a hit replays the recorded reads
  (`tests/test_contract_kind_context_cache.py`).
- **A matching pass shares a plain library node's typing with the later passes of the same proof.** Each
  `ExpansionEngine._firings` call opened its own typing memo, so every pass typed the same atoms again.
  `kind_cache(registry, run=True)` (opened by `_firings`) also reads and writes a table of the typing run,
  keyed by the registry's identity and version and the typing mode; only a library atom without slots or a
  pure library tree whose whole payload is library-plain is kept, with library reads only; never a caller's
  node, never inside an abstraction, never an error. The table lives for the outermost proof entry: nothing is
  shared between two proofs run one after the other, while a `prove` nested in another (a strategy's, the
  proving engine's zero query) shares the enclosing run's table; `certify` opens a run of its own (see the
  correction below) (`tests/test_contract_kind_run_memo.py`). No chain, `requires` or verdict changes. An atom
  with slots (`Interior`, `LieDerivative`, …) is still typed in every pass: it is never marked a pure tree (a
  separate, audited change).

### Fixed (K-SAG F26 speed phase 2, correction 1: the typing memories and THE zero judgment; THE kernel's run)

- **No typing crosses THE library zero judgment's border.** Inside the judgment's own normalization a power's
  definedness does not read the library's normal form, so a power types differently there
  (`((2^(1/2))^2 - 2)^(-1)`: a mismatch outside, unknown inside). The node cache, the registry-free context cache
  and the run's shared table had no part of their key for it: a tree (or an equal new one) typed inside was
  answered outside in the same run, and the reverse. While the judgment is open these memories are now neither
  read nor written, and a call's memo (`kind_cache`) is that of the judgment only (it is emptied when the
  judgment opens or closes, as on a typing-mode change). Of the 20 context variables and thread-local flags the
  typing may meet, only this one changed a type in a measured sample; no stale answer was seen in 20 test
  modules' real flow (`tests/test_contract_kind_zero_judgment_memo.py`).
- **`certify` types in a run of its own.** A `prove` calls `certify` inside its own typing run, so THE kernel's
  re-walk of the chain could answer from the typings the producer's search left. `certify` now always opens a
  fresh run, with no call's memo open, and resumes the enclosing run and memo afterwards: a wrong typing planted
  in the producer's memories is not read. No chain, `requires` or verdict changes over the nine speed
  representatives; the CPU cost is within the run-to-run spread.
### Fixed (K-SAG F26: the order-scan record is kept per slice)

- **A step that moves a factor records the factor's absent `NonCommuting` declarations, whatever ran before it.**
  An accepted move of a factor rests on the raw reads "no node of this tree is declared `NonCommuting`"
  (`record_order_scan`). The record was made once per open read log, but the log is consumed in slices (each
  candidate rule's firing keeps its own part): when a candidate that read the same factor was refused first, the
  rule that fired after it lost the reads, so its step carried no `NonCommuting` fact and, when nothing else in the
  proof read the factor, `requires` did not state the condition. The tree is still walked once per log; a later ask
  replays the same entry objects, so each slice holds them (once). With caller rules the refused-then-fired case
  now records the fact in the step and in `requires` (`tests/test_contract_order_scan_slices.py`). Over the
  290 constructors that returned in a full constructor run (351 results, 17,293 steps) 7 proofs gain the fact
  in 1 to 2 steps (a `graded Leibniz / Act linearity` step); no `requires`, status or chain changes there,
  because a later step of the same proof read the same factor.

### Changed (K-SAG F26 speed phase 1: the read log is not copied over and over)

- **The read log holds each entry once per slice.** A `kind_of` computation kept every read its slice of the log
  held, and each nested memo hit had replayed its whole record into that slice, so the records grew with the
  nesting: in one entry gate of a Nambu `prove` the gate's log held 2,217,606 entries of 6 objects. The typing
  memo now keeps its slice with each entry object once (first-seen order; keyed by `id`, no `__eq__` /
  `__hash__` asked) and leaves the live slice the same; a closing `track_reads` / `begin_reads` log hands its
  entries to the enclosing log with each object once within the handed block (the closed log itself is left as
  it was). The same gate log now holds 206 entries. The key is per slice: an entry an earlier candidate rule or
  an earlier sibling typing read is kept again in a later slice, so every step records the reads it rests on
  (`tests/test_contract_read_log_slices.py`). No chain, `requires` or verdict changes. A caller that counted the
  entries of a `track_reads` log sees fewer duplicates of the same entry object; the set of entries and their
  first-seen order are unchanged.
- **The gate steps convert only what they pass on.** `gate_declarations_step` and the step-definedness step
  turned every entry of their log into a fact and then kept only the caller's and the structures'
  declarations; a library registry read is no longer converted when its conversion runs no caller code. A read
  of a caller's node (or with a caller's value in its payload) is converted as before.
### Fixed (K-SAG F26 ADSIRA: a rule decision never reads a display name)

- `tilde_calculus.InteriorAnticommuteDefinition` ordered `ι_X ι_Y` by the printed text of the subscripts
  (`_repr_inner()`). A display name is no part of the identity of several nodes (`lie_bracket_vf(X, Y, name="A")
  == lie_bracket_vf(X, Y, name="Z")`), so two equal terms got two different chains and the name the caller chose
  changed the proof (the number of steps too). The rule now orders by THE structural order
  (`jacopy.core.order.precedes`), as its twin `r_twisted.TildeInteriorAnticommuteDefinition` does; a sharp
  (`NambuSharpVF`) subscript still goes outermost. Chains through the rule may orient the other way (a sign
  and the order of the two interiors; the verdicts do not change).
- A ratchet scans every rule's decision path (`matches`, `_matches_shape`, `_parts`, `rewrite`, `apply` and
  what they call) for a printed text or a display name read outside a message; the remaining reads are listed
  with their reason.

### Fixed (K-SAG F26 B03: the tilde engine cites the derived FI pairing swap)

- `nambu_tilde_engine(N, reg)` of a structure that declares the fundamental identity (or with `declare_fi=True`)
  carries the new rule `tilde_calculus.FIPairingSwapConsequence` (role `theorem`). At each pairing-swap site
  `Π(dι_{Πa}b)` (the old rule's site test, `pairing_swap_site`) it derives the record `fi_pairing_swap` from the
  declared FI and cites it: the step's `cites` is that record, `requires` names the FI declaration only, and the
  record's chain replays. A site the derivation does not reach is left alone. Since `FISharpPairingSwapDefinition`
  was removed only the builders cited the record, so `ExpandAndSimplify` on the engine itself (the paper suite's
  use, B03 checks 13 and 27, `p = 2, 3`) left `Π(dι_{Πη}ω) + Π(dι_{Πω}η)` as the residual; it closes again.
  Without the declaration the engine holds no such rule. The engine holds one rule more when the FI is declared
  (`len(engine.definitions)`).

### Fixed (K-SAG F26 B03 fix: the order of structures no longer decides the FI pairing swap)

- `assemble_engine(..., structures=...)` gave `FIPairingSwapConsequence` only to an FI-declaring structure that
  came FIRST (the one hosting the tilde engine); as a later member it got its `engine_rules` and no swap. So the
  B03 identity `Π(dι_{Πb}a) + Π(dι_{Πa}b) = 0` closed with `structures=(N1, N2)` and was left RESIDUAL with
  `(N2, N1)`, and the engine's rule keys differed by order. Every FI-declaring structure now gets the swap,
  first or not: the new `tilde_calculus.fi_consequence_rules(N, registry)` is the one source for the hosted
  engine and for a member (`engine_assembly`; report line `[consequence of N's declarations]`).
- The swap rule is bound to its structure: its key is `("FIPairingSwapConsequence", N.name)` (was the class and
  a fixed display text), so two FI-declaring structures carry two rules where one was deduplicated away.

### Changed (K-SAG Phase 2.6, Closed round)

- **A `Closed` declaration is read** (mk-41). `registry.declare(omega, Closed())` used to be an annotation no
  engine rule read. The three root engines (`default_engine`, `tangent_engine`, `algebroid_engine`, and every
  engine built from them) now register `jacopy.central.tangent.cartan_rules.ClosedFormDefinition`: the de Rham
  `d(omega)` of a declared form of `TM` (or `d(f)` of a declared function, a closed 0-form) rewrites to `0`, and
  every result whose chain uses it lists the declaration (`registry declaration: Closed() on omega`) in its
  `requires`. The declaration belongs to the declared object (a same-named form of another degree or bundle, or a
  symbol, is another object). It is not yet read for forms of other bundles (closed for an algebroid differential
  the bundle alone does not fix); such a declaration is accepted as before and never zeroes the de Rham `d`.
  Nothing else is derived from `Closed`: `L_X omega = d(iota_X omega)` closes with Cartan's formula registered.
  Without the declaration `d(omega)` stays open, as before. `declaration_readers()` lists `Closed` as read;
  `Poisson` is the one annotation left. The root engines hold one rule more (`len(engine.definitions)`).

### Fixed (K-SAG Phase 2.6, core round: small kernel defects from the paper findings)

- **A chain a verdict was read from no longer changes** (mk-A1). `show_equal` returned a mutable
  `CertifiedChain`: a step could be appended and its `requires` replaced after the kernel sealed it, and
  `prove(...).chain.append(...)` left a `CLOSED` result holding a step the kernel never judged. A `Theorem` whose
  requirements were derived kept the caller's chain, so a step appended to it afterwards left the record's cached
  `chain_replayed` true while `ProofResult.from_theorem` said `UNVERIFIED`. The `CertifiedChain`, the chain of
  every `ProofResult` and the proof of a derived `Theorem` are now a `jacopy.proof.replay.SealedChain`: `append`
  and `extend` raise `JacoPyValueError` (the base class's `ProofChain.append(chain, step)` called on a sealed chain
  too), `CertifiedChain.requires` is read-only. A result or a derived record
  holds a sealed copy of the caller's steps; the caller's own chain stays mutable and changing it changes nothing
  that was read from the copy. Build `ProofChain(chain.steps)` to extend a transcript. No verdict changes: a
  changed chain never produced a wrong `CLOSED` (the kernel judged a reused chain again).
- **The caller's interrupt reaches the caller** (caller-interrupt). A time limit set with `signal.alarm` whose
  handler raised `TimeoutError` was caught by the engine boundary of `prove` (a `RESIDUAL` "the engine raised
  TimeoutError") or by the rule boundary (an incident; the proof went on): one builder ran 2587 s past a 300 s
  limit and returned `CLOSED`. `TimeoutError`, every `BaseException` that is not an `Exception` and an exception
  raised by a caller's signal handler (`SIGALRM`, `SIGVTALRM`, `SIGPROF`, `SIGINT`, `SIGTERM`, `SIGHUP`,
  `SIGUSR1`, `SIGUSR2`; any type) now pass through every broad `except` of the proof kernel (`prove`, `certify`,
  `show_equal`, `engine_failure`, `caller_code_failure`, the goal gate, the chain replay, the package-version read
  of every result's record) and of the expansion
  engine's rule boundary; `prove` and `show_equal` also re-raise such an interrupt when the strategy boundary
  converted it into `ProofFailure`. New: `jacopy.proof.expansion.caller_interrupt`,
  `jacopy.proof.result.strategy_cause`.
- **New status `ERROR`: the library's own exception is no residual** (mk-A2, the owner's decision of 2026-12-08).
  `prove` turned every exception raised while the proof ran into a 0-step `RESIDUAL` "the engine raised …": the
  model oracle's strict refutation of a closure (`OracleDisagreement`) read as "not closed", and a library bug
  read like a goal the engine could not reduce. Now an exception raised in the library's own code is `ERROR`:
  `reason` names it ("the library raised …"; "the model oracle refuted the closure (oracle='strict'): …") and
  the new field `ProofResult.error` (a `jacopy.proof.result.RaisedError`: type, message, module) carries it;
  `summary()` says there is no verdict. A `RESIDUAL` one of whose library rules raised and was therefore not
  applied (the rule boundary's incident) is `ERROR` too. Unchanged: an exception a caller's code raised (a
  caller's rule, strategy or node class) is a `RESIDUAL` naming it, and so is the library's refusal of a value
  the caller's code returned (a caller's rule whose rewrite is no expression, a caller's strategy whose `prove`
  proposes no chain); a budget exception is `BUDGET`; a strategy
  that gave up (`ProofFailure`) is a `RESIDUAL`; a documented refusal about the caller's declarations or the
  goal's depth (`ConflictingDeclarationError`, `MultiEvalSlotError`, `ScalarContractError`,
  `UnknownDeclarationError`, `AmbiguousOwnerError`, `UngradedFactorError`, `RecursionError` /
  `ExpressionDepthError`: `jacopy.proof.result.documented_refusal`) is a `RESIDUAL` naming it, as each class's
  contract says. `ERROR` is no verdict: never closed, never cited, no
  `closes_if`; `require()` raises. `STATUSES` has six values; code that enumerates the five old ones sees the
  new one (in the library: `proof/legs.py` `leg_failed` copies it; an `ERROR` leg of
  `prove_nambu_double_jacobi_via_twist` makes the builder's verdict `ERROR` and `prove_top_slot_jacobi` keeps an
  `ERROR` Dorfman leg as `ERROR`; `packages/drinfeld/tilde_calculus.py` still compares against the old names).
  `prove_jacobi` keeps its documented
  answer when the Jacobi goal itself cannot be stated (undeterminable Koszul signs): a `RESIDUAL` on the cyclic
  sum naming why, whatever raised — no proof ran.
- **A search that ran out of its label budget is `BUDGET`** (mk-A4). `prove(…, method=SearchStrategy(max_states=1,
  max_depth=1))` on a goal it did not prove returned `RESIDUAL` while the search's own record said
  `budget_exhausted=True`. A library search that gives up after its label budget ran out is now `BUDGET`
  (`budget.exhausted`; the reason says "the search's label budget ran out"); one that gave up without touching
  it stays `RESIDUAL`. The depth limit (`max_depth`) is not read as a budget here (the search does not record
  whether it cut a route at that depth).
- **The copy-permutation limit of the slot canonicalization warns** (mk-A6). Beyond `REPEAT_BUDGET` (5040 copy
  permutations; eight copies of one item need 8! = 40320) `jacopy.algorithms.symmetry_canon` left the node as it
  is without a word, while the table budget's overflow (the same outcome) warns. Both now raise a
  `RuntimeWarning` "slot canonicalization skipped: …"; the node is still left as it is and no equality is
  concluded from it.
- **An unused oracle exemption fails the run** (mk-A7). Under `--oracle`, a test marked
  `@pytest.mark.oracle_exempt` that refuted nothing was only listed under `exempt_unused` in the report; the
  run passed and dead exemptions could pile up. Such a test now fails at its teardown ("oracle_exempt is
  unused …") and is still listed. The one dead exemption of the suite is removed:
  `tests/test_oracle_hook.py::test_show_equal_uses_the_strategy_engine` asserts that the kernel refuses the
  bogus chain before any oracle runs, so it refutes nothing.
- **`jacopy.core.index.member` never drops its requirement** (mk-36). On a frame whose rank is not declared,
  `member(5, e)` and `member('a', e)` answered `"in"`: the judgment's "in" rests on a requirement ("the rank is
  at least 5", the free-index convention), and the public answer dropped it. `member` is now `"in"` only when
  the membership rests on no requirement; a conditional "in" is `"unknown"` (`holds` still records the
  requirement and answers the conditional question). No library caller read `== IN` (they ask `== OUT`), so no
  verdict changes.
- **`max_steps` means one thing, and a `CLOSED` result never counts above it** (mk-A3). `prove(f+0, 0+f,
  max_steps=1)` was `CLOSED` with the record `2/1 steps`: the record counted the transcript's steps (the gate
  step, the simplifier's pass steps, the right-hand side's steps read backwards), while `max_steps` is
  documented as the number of rule applications for both sides together, and the right-hand side (and the
  difference) always got at least one rule application even when the left had used them all. Now THE meaning is
  stated once (`jacopy.proof.result.Budget`): for `prove`'s own pipeline a step is a rule application of the
  expansion engine, both sides and their difference together; `budget.steps` counts exactly that (the kernel
  takes it as `certify(..., spent=...)`), and a side gets only what the other left, so a proof that needs more
  is `BUDGET`. `prove(f+0, 0+f, max_steps=1)` is `CLOSED` with `0/1 steps` (the simplifier closes it; its two
  pass steps are in the transcript). With a strategy, `prove` hands `max_steps` to the strategy as its own
  budget and records no `max_steps` on the kernel's verdict.
- **A plain exact number is a goal side** (mk-40). `prove(f - f, 0)` raised `TypeError: Goal sides must be
  Exprs` (a documented pitfall). A Python `int` or `fractions.Fraction` side of `Goal` / `prove` is now read as
  the library's number (`Integer` / `Rational`; `jacopy.proof.result.goal_side`); a `bool`, a `float` and a
  `str` are refused with a `TypeError` that says what to write. `docs/howto/pitfalls.md` and
  `docs/howto/running-proofs.md` say so.

### Changed (K-SAG Phase 2.6, lane T, the delta object round: the Kronecker delta and the indexed sum are the same in every engine)

- **`δ^a_b` and `δ^b_a` are one object.** `KroneckerDelta` is the delta of the unordered pair of its labels
  (equal, one hash); each is shown as it was written. Their equality is no rule and no proof step:
  `prove(δ^a_b, δ^b_a)` closes with an empty chain on every engine.
- **The rules of the index objects are registered in one place.**
  `jacopy.central.calculus.indexed_rules.index_object_rules(registry)` is the one list — the delta's value
  (`KroneckerDeltaValueDefinition`), its idempotence (new: `KroneckerDeltaIdempotenceDefinition`:
  `δ·δ = δ`, `δ^n = δ` for `n ≥ 2`, `δ^a_1·δ^a_2 = 0`), the sum's linearity
  (`IndexedSumLinearityDefinition`), the contraction `Σ_s δ^s_c·t(s) = t(c)`
  (`KroneckerContractionDefinition`) and the evaluation of a sum (`IndexedSumEvalPushInDefinition`) — and the
  three root engines register it (`default_engine`, `tangent_engine`, `algebroid_engine`), together with
  frame duality `⟨e^a, e_b⟩ = δ^a_b` (`FrameDualityDefinition`; new in the default and the algebroid engine).
  Every engine built from a root holds all of it; the metric-affine package no longer registers the sum
  rules by hand (`metric_affine_engine`, the modified / E-Cartan / admissibility engines). Before, the
  identities of the delta closed or not according to the engine: `Σ_{s∈e} δ^s_a·T(s) = T(a)` only on the
  metric-affine family, `⟨e^1, e_2⟩ = 0` not without an engine. An `ExpansionEngine([])` built from nothing
  still holds nothing. Rule order of an engine changes accordingly (in `metric_affine_engine` the three sum
  rules stand right after the value rule, before the package's own rules).
- **A frame of declared rank is counted.** `jacopy.core.index.count(Frame(dim=n))` is `n` (it was `None`: "a
  frame is not counted"), so `Σ_{a∈e} f = n·f`, `Σ_{a∈e} δ^a_a = n` and `Σ_{a∈e} 1 = n` close. A frame whose
  rank is not declared is still not counted.
- **The delta's value reads more of what the sums around it say.** A position outside the range of the sum
  that binds the other label — also a frame: below its first position, or beyond its declared rank
  (`Σ_{s∈e} δ^s_7 = 0` for rank 3) — and two labels bound over disjoint ranges of positions
  (`Σ_{a∈(1,2)} Σ_{b∈(3,4)} δ^a_b = 0`) give `0`. The rule's name (the text of its proof step) says so.
- **The sum rules fire on typed sites only**, like every library rule (they were exempt as "structural"):
  `Σ_{j∈()} ⟨e^1, e^2⟩` (a pairing of two 1-forms) is not rewritten.
- **The contraction leaves a conditional family alone.** `Σ_s δ^s_c·t(s) → t(c)` does not fire where `t`
  holds a negative or symbolic power that depends on `s`: `Σ_{c∈(1,n)} δ^1_c·(δ^1_c)⁻¹ = Σ_{c∈(1,n)} 1`
  closes under its recorded condition by expansion too on the metric-affine engine (it closed only by
  search there).
- **A sum over the unrestricted range** (`IndexedSum(dummy, None, body)`: no range given): `Σ_s 0 = 0` closes
  on every engine (it closed only on the metric-affine family). The linearity of a sum does not read its
  range, so such a sum is split, and a `Neg` or a factor free of the bound index leaves it, on every engine
  as on the metric-affine family before. What needs a range is not done there: the sum is not counted.
- **A zero factor is not pulled out of a sum.** `Σ_s 0·t(s)` stays as it is (a finite sum of typed zeros,
  read by the kernel's zero judgment); the linearity rule made it `0·Σ_s t(s)` on the metric-affine family.
- **The kernel's zero judgment reads a sum over an explicit range as a finite sum**
  (`Σ_{s∈(1,3)} 0` is `0` on every path and engine); the unrestricted range is still not judged there.
- **`ComponentInput.evaluate` asks the definitional rules first.** The delta's value rule, the Kronecker
  contraction and the inverse-metric contraction stand before the data set's own rules (unroll, substitute,
  "concrete basis positions"): `δ^1_2 = 0` no longer records the data set's assumption, and
  `Σ_s δ^s_a·T(s)`, `Σ_s g^{as} g(e_s, e_b)` are contracted instead of unrolled.
- `KroneckerDelta(a, a)` (the atom built past the constructor) keeps its class under a renaming of its name,
  so its value is read under a sum too (`Σ_{a∈e} KroneckerDelta(a, a) = n`).

### Fixed (K-SAG Phase 2.6, lane T, the delta object round)

- **The library zero judgment never rests on the free-index convention.** With the contraction in the
  tangent engine, `jacopy.proof.result.library_reading` read `Σ_{s∈e} δ^s_c` as the number `1` for a name `c`
  the base leaves free (the contraction takes such a name for an index of the frame and records that as a
  requirement of its step; the judgment's reads are no requirement). A normalization step that rests on a
  hypothesis about an index the base leaves free now shows no number: the base is read as it stands, as
  before this round.
- **A free name of a caller's node is not captured by a sum.** A caller's subclass of a library class that
  stands beside a sum and holds, free, the name the sum binds was shown to the rules as a placeholder free of
  that name; the evaluation push-in moved it into the sum without renaming the sum apart
  (`⟨Σ_s ω_s, MyE_s⟩ = Σ_s ⟨ω_s, MyE_s⟩` closed on the engines that held the rule). The placeholder
  abstraction refuses such a site (`jacopy.proof.operand_abstraction`); it stays inert.

### Changed (K-SAG F26, item K5-c: the zero table reads the classes' linear-edge declarations)

- **A plain linear zero closes with the ordinary `prove`** (zero table). The zero table behind the simplifier's zero
  absorption (`extensionality._zero_operands`) knew the multilinear zero ("a node linear in an edge is zero when that
  edge is zero and the other operands are typed") for fifteen classes, listed by hand; every other linear class
  waited for its family's rule. With no engine, `prove(g(0, Y), 0)`, `{0, g}`, `[0, η]_π`, `X_0`, `Π₃♯(α ∧ α)`,
  `Alt(0)`, `⋆_g(0)`, `χ(0)` stayed `RESIDUAL`, and seventeen such forms closed on no path at all. A library class
  now DECLARES its linear edges one by one with the class attribute `linear_edges`: `(edge, slot)` pairs (an index
  of `jacopy.core.fields.edges`, or `"*"` for every argument of an n-ary node), the slot naming what the operand is
  typed for where the typing alone is not enough (`PoissonBracketValue`: functions; `KoszulBracket`: 1-forms of TM,
  so `[0, μ_E]_π` with an E-form stays open). The table generates a row from the declaration (the node's own slot is
  the typing's, a mismatch is no zero); the hand rows stay as they are; a caller's subclass declares nothing. An edge
  the node is not linear in is never declared and must be a defined, non-zero value: `⋆_(g:=0)(0)` is no zero (the
  Hodge star declares its form only). Declared: 35 classes of the core, central, algebroid, Poisson, metric-affine
  (`MetricValue`, `Curvature`) and generalized-geometry families. On the round's inventory (114 rows: one zero per
  edge of every catalogue node, plus applied operators and the ledger's forms) the engineless `prove` closes 106
  of the 114 rows (101 with these 35 classes, five more once `Torsion` and `NonMetricity` declare theirs, see
  package follow-up round 2; was 33; `expand` with the family engine closed 95 before, `search` 94); no row closed before is
  lost.
  No wrong twin closes (a zero in a denominator, a power base or exponent, the Hodge star's metric, beside an
  undefined neighbour or a foreign-bundle operand, an ill-typed zero, a caller's subclass).
- **The definedness judgment reads the same table** (`_zero_why`): "certainly zero" for a library node over a zero
  edge holds only when the node is linear in every zero edge, read from the table by edge position (the wedge and a
  library operator acting are the two multilinear nodes outside it). The Hodge star's metric was counted linear
  there: `⋆_(g:=0) ω` read as "certainly zero"; it now only MAY be (`(⋆_(g:=0) ω)⁻¹` stays `INVALID`, now for its
  own reason: a negative power of a form). A denominator that is a declared node over a zero (`{0, g}⁻¹`,
  `g(0, Y)⁻¹`) is now certainly undefined (`INVALID` where it was `RESIDUAL`). `zero_node` asks a declared row in
  every zero slot.

### Changed (K-SAG F26 labelling round: theorems the library accepts are listed)

- **A theorem written as a rule is visible in the result** (the owner's decision: labelling now, derivation
  later). Ten library rules of role `definition` state a theorem: `SNBivectorExactEvalDefinition`,
  `SNBivectorGeneralEvalDefinition`, `DWedgeLeibnizDefinition`, `SNOrientationDefinition`,
  `InteriorAnticommuteDefinition`, `TildeInteriorAnticommuteDefinition`,
  `ThetaEvalOfContractionInteriorDefinition` (new class flag `accepted_theorem`) and the three cited Cartan
  theorems `MagicFormulaDefinition`, `LieIotaCommutatorDefinition`, `DSquaredZeroDefinition` (`cited_theorem`).
  A result whose chain fires one now lists a requirement of the new kind `accepted`:
  `accepted: <rule> (a theorem the library accepts; not derived in this chain)`, recognised by the step's sealed
  rule key, listed only where the rule fired and carried through a citation. Before, the seven read as
  definitions (`via definition`) and the three cited ones said "not derived" in foundational mode only. For the
  three cited ones the entry names the library prover of the case at hand (`accepted_case`; the 1-form case, and
  functions for `d² = 0`). No verdict changes: the step's tag and role, the kernel, the citation check and the
  oracle do not read the kind. The summary's first line names accepted theorems apart from the caller's
  assumptions: "no assumptions of the caller; rests on N accepted library theorem(s), not derived in this chain"
  where it read "assumption-free"; "under the assumptions below" gains the same addition. The texts are kept in
  one place (`jacopy.proof.expansion.ACCEPTED_*_TEXT`).

### Fixed (K-SAG Phase 2.6, package follow-up round 2: what the first round left open)

- **The caller's interrupt is asked below the engine.** `caller_interrupt` is now defined in the new module
  `jacopy.core.interrupt` (it imports nothing of the library); `jacopy.proof.expansion.caller_interrupt` is the
  same function, re-exported. The core modules no longer import it from the engine. The model oracle and the
  trust readers it calls (13 handlers) re-raised only a `TimeoutError`: a caller's alarm of its own exception type
  was swallowed there; they now ask `caller_interrupt`.
- **The last 12 broad handlers pass the caller's interrupt** (`proof/operand_abstraction.py` 4,
  `proof/kernel/extensionality.py` 3, `proof/kernel/form_agreement.py` 1, `proof/kernel/power_domain.py` 4). In
  the form agreement a caller's alarm counted as "a caller's code raised" and was read as "the proposal did not
  close". The ratchet in `tests/test_contract_caller_interrupt_package.py` lists no handler now.
- **An `ERROR` attempt of a tilde-calculus condition is its verdict.** At `p = 1` with the declared FI,
  `tilde_calculus._prove_condition` went on to the zero-combination fallback after an `ERROR` attempt, and a
  fallback that closed hid the library's exception. The `ERROR` result is now returned with its `error`.
- **The top-slot Jacobi builder's `ERROR` carries its Dorfman leg's `error`** (`prove_top_slot_jacobi`), as
  `leg_failed` does.
- **`show_equal` says `ERROR` where `prove` does when a library rule raised.** It raises
  `ProofFailure("ERROR: " + prove's reason)` ("the library raised … in the rule …, which was not applied"), where it
  gave the strategy's "left residual" message with the event appended.

### Changed (K-SAG Phase 2.6, package follow-up round 2: two linear-edge declarations)

- `Torsion` (`T(X, Y)`, both edges) and `NonMetricity` (`Q(X, Y, Z)`, all three) declare their linear edges, as
  `MetricValue` and `Curvature` do: `T(0, Y) = 0`, `Q(X, 0, Z) = 0` close with the ordinary `prove` and no engine.

### Fixed (K-SAG Phase 2.6, package follow-up round: the core round's interrupt and `ERROR` outside the kernel)

- **The caller's interrupt passes the rest of the library.** The core round made the proof kernel re-raise the
  caller's interrupt; 53 other broad `except` handlers still swallowed it: a time limit whose alarm landed while a
  pairing typed its slots (`core/pairing._slot_class`, where the caller's handler frame read as "the caller's code
  raised") or while a caller's predicate, a degree, an edge or a declaration was read was taken for a failed read,
  and the proof ran on (`prove_nambu_double_jacobi_via_twist` swallowed 12 s and 20 s alarms). 41 of them now
  re-raise it (`caller_interrupt`; in the model oracle, which may not import the proof engine, and in the trust
  readers it calls: a `TimeoutError`), as does `expansion._handler_codes`. A direct `strategy.prove` call now sees
  the interrupt itself, not a `ProofFailure`. The 12 handlers in `proof/operand_abstraction.py` and
  `proof/kernel/` are listed in `tests/test_contract_caller_interrupt_package.py` and change in a later round.
  Python itself ignores an exception raised inside a weak-reference callback: an alarm landing there is lost.
- **A builder's `ERROR` names the exception.** A multi-leg builder whose leg was `ERROR` copied the status and
  named the exception in its reason only; `result.error` was `None`. `jacopy.proof.legs.leg_failed` now carries
  the leg's `error`.
- **`show_equal` and a direct `strategy.prove` call give `prove`'s verdict.** The strategy boundary
  (`gated_prove`) turned every exception into `ProofFailure("RESIDUAL: the engine raised …")`, also the library's
  own exception that `prove` reports as `ERROR`: it now raises `ProofFailure("ERROR: the library raised <type>:
  <message>")` from the exception (a caller's code and a documented refusal keep their `RESIDUAL` message). A
  caller's strategy whose `prove` returns no `ProofChain` raised a bare `TypeError` under `show_equal` and
  returned `None` to a direct call: both now raise `ProofFailure("the caller's strategy proposed no chain: …")`,
  the `RESIDUAL` `prove` gives; the library's own strategy is `ERROR`. Not changed: `show_equal` still reports
  a library rule that raised (an incident of the rule boundary) beside the strategy's own message, where `prove`
  says `ERROR`.
- **A caller's rule whose rewrite is no expression is told by the engine.** The firing gate of the expansion
  engine now refuses a rewrite that is no `Expr` right after the rule returned it, with a `JacoPyTypeError`
  naming the rule and the type ("the rule … returned a str, not an expression"), and marks a caller's rule's
  value on it (`jacopy.proof.expansion.callers_rewrite`). `prove` no longer reads the gate frame's local
  variables to tell (a renamed or re-built gate lost the attribution silently). The verdicts are the same: a
  caller's rule `RESIDUAL`, a library rule `ERROR`; the reason's text changed (it named `free_vars`).

### Changed (K-SAG F26 MEK-instance: an instance of an identity is derived, never stamped)

- New `jacopy.proof.instances`: `proved`, `normal_form_record`, `zero_in_face`, `negated`. A builder names the
  identity and the arguments; the instance record (`NF(seed) = 0` in the citing engine's face) comes from
  library producers — the identity's rule fired at one node, the definition that changes the face read
  backwards, the recorded normalization cited backwards — and the kernel replays it. Its requirements name the
  declaration by the declaration rule's own name. No new step kind, no new replay rule.
- The declared fundamental identity (`tilde_calculus.fi_composed_face`, `_cite_fi_instances`, the p = 1 deep
  instances, the θ-double families) is derived: `prove_tilde_calculus_condition_one/two/three` are `CLOSED` (were
  `UNVERIFIED`) at p = 1 and p = 2, and so is `prove_theta_jacobi` (both components; the vector-field Jacobi
  candidates are derived by agreement on a generic function and paired by citation alone); their `unverified=`
  declarations are removed. The p = 1 s-bridge
  (`tilde_calculus.s_bridge`) is not a declaration: two definitional faces of `⟨L_W b, Πa⟩`. A structure that
  does not declare the FI gets no instance (before, a hand-built record with no key was registered).
  `instance_candidate` takes derived zero records (its record is built on first use); `prove_zero_by_span` drops
  a candidate whose record cannot be derived and solves again (the reason names it).
- `[π,π]_SN = 0` and `dω = 0`: `prove_poisson_jacobi` cites its two legs as records (no "combine the two legs;
  divide by 2" step); the general SN evaluation and the closedness instances likewise
  (`poisson.tilde._declared_face_zero`); the d/X-lift of a Poisson-Jacobi instance is cited inside the lifter.
  `prove_poisson_jacobi`, `prove_hamiltonian_morphism`, `prove_hamiltonian_flow_invariance`,
  `prove_d_tilde_squared_on_exacts`, `prove_lie_tilde_commutator_on_exacts`,
  `prove_lie_tilde_d_iota_commutation_on_exacts`, `prove_lie_tilde_d_iota_exact_on_exacts`,
  `prove_lie_tilde_d_iota_commutation_general`, `prove_lie_tilde_d_iota_exact_general` are `CLOSED` (were
  `UNVERIFIED`); their `unverified=` declarations are removed. The negated record of an instance is derived
  (`showcase.negated_instance`): `negated_chain`'s chain does not replay over a derived record whose last step
  is a simplification. A builder citing a Poisson-Jacobi instance cites it only when it is `CLOSED`.
- Note: `showcase_engine(P)` (`declare_poisson=True`) declares `P` in the call, as before; the declaration now
  shows as the requirement of a `CLOSED` result where a hand-built step used to make it `UNVERIFIED`.
- **Removed `tilde_calculus.FISharpPairingSwapDefinition`.** The FI pairing swap `Π(dι_{Πa}b) = −Π(dι_{Πb}a)`
  is a consequence of the fundamental identity (both orderings, Lie antisymmetry, the Koszul symmetric part),
  but it was a rule of role `assumption` whose proof was one hand-built step, and a Nambu structure declaring
  the FI added it to every engine next to the FI rule (`engine_rules(phase="declared")`): a result resting on it
  listed "theorem (FI consequence)" in `requires` as a second declaration (under the twisted FI of
  `prove_twisted_fi_kills_r_twist_h`, as a hypothesis). The consequence is now a derived record
  (`tilde_calculus.fi_pairing_swap`, `pairing_swap_record`: the declaration fired at both brackets, the
  recorded normalization read backwards, Lie antisymmetry), cited where a residual shows the site
  (`cite_pairing_swaps`; `pairing_swap_site` is the old rule's site test; `retry_with_pairing_swaps` retries a
  proof whose residual shows a site on a fresh engine holding the records). The only declaration left is the FI
  (or the twisted FI). The builders that used the rule stay `CLOSED`: `prove_tilde_calculus_condition_one/two/three`
  (p = 2), `prove_z_metric_invariance`, `prove_phi_z_is_morphism`, `prove_total_anchor_is_bracket_morphism`
  (p = 2), `prove_r22_reduces_to_lifted_cross_term`, `prove_twisted_fi_kills_r_twist_h` (p = 2). A structure that
  does not declare the FI gets no swap record. At p = 2 a tilde condition now runs twice (first attempt, then
  with the records): about twice the time.
- **`roytenberg.prove_fi_collapses_twisted_compat` takes the shared tilde path.** It proved on the FI-declaring
  tilde engine directly, so the pairing-swap records were never cited for it: at p = 2 its verdict depended on
  the argument order (one order `CLOSED`, the swapped one `RESIDUAL`; which one depended on the names). It now
  proves through `tilde_calculus.tilde_zero_result`, like the other builders above: both orders `CLOSED`, the
  declared FI the only declaration in `requires`.

### Fixed (K-SAG Phase 2.6, lane T: a bound index inside a caller's node does not leave its sum)

- **A sum rule no longer reads a caller's node as free of the bound index.** The firing gate gives a rule a site
  that holds a caller's node (a caller's subclass of a concrete library class, `class MySum(Sum)`) with a typed
  placeholder in the node's place. The gate refused a node that holds a variable bound by a binder ENCLOSING the
  site, not one bound by a binder of the site itself. With `N(s) = MySum(⟨e^s, X⟩, f)` the counting rule read the
  body of `Σ_{s∈(1,2)} N(s)` as free of `s` and `Σ_{s∈(1,2)} N(s) = 2·N(s)` closed; the linearity rule closed
  `Σ_{s∈e} N(s)·T(s) = N(s)·Σ_{s∈e} T(s)`; the Kronecker contraction closed `Σ_{s∈e} δ^s_a·N(s) = N(s)`. These
  were false `CLOSED` results on every engine that holds the sum rules (`metric_affine_engine`, the modified, E-Cartan
  and admissible engines, the component engine), for a caller's subclass of `Sum`, `Product`, `Neg`, `Power`,
  `Pairing`, `Wedge`, `IndexedSum`, of a frame field, a coframe field or a Kronecker delta, under one binder or two,
  with the index at any depth below the node. `jacopy.proof.operand_abstraction.abstract_site` now refuses a site
  in which a caller's node stands in the body of a binder of the site and holds the variable that binder binds, or
  is of an opaque identity there (its content is not walked). The site stays inert (`RESIDUAL`), as it was before
  the placeholder abstraction. A caller's node free of the bound variable is abstracted as before
  (`Σ_{s∈(1,2)} N(1) = 2·N(1)`, `Σ_{t∈(1,2)} N(s) = 2·N(s)`, a node whose own sum binds `s`).
  Known limits, true statements that are `RESIDUAL`: `Σ_{s∈e} δ^s_a·N(s) = N(a)` (the substitution does not enter
  a caller's node; unchanged), and three that closed before this change: `Σ_s Σ_t N(t) = 2·Σ_t N(t)` and
  `Σ_s Σ_s N(s) = 2·Σ_s N(s)` (the site of the outer sum holds the inner binder and the node that holds its
  variable), and `Σ_{s∈(1,2)} P = 2·P` for a node `P` of an opaque identity. New contract test:
  `tests/test_contract_caller_node_bound_index.py`.

### Fixed (K-SAG Phase 2.6, fix round 10h: the conditions a result carries are read together)

- **A result whose denominator conditions hold together for no value of a free index name is `INVALID`, also when
  the conditions are born in the chain or inherited from a cited theorem.** Round 10g reads the powers the goal
  itself holds. With a caller's rule `ia_nk := (γ^1_nk)⁻¹` the goal `ia_n1·γ^1_n1·ia_n2·γ^1_n2 = 1` holds no
  power: the two inverses appear where the rule is opened, and on a frame of rank 2 the goal closed with the
  records "γ^1_n1 is nonzero" and "γ^1_n2 is nonzero" side by side. The same held for a condition that reaches
  the result as the record of a cited theorem (`u_n1 = 1`, proved under "γ^1_n1 is nonzero", cited in
  `u_n1·γ^1_n2·(γ^1_n2)⁻¹ = 1`), where the verdict also depended on whether the theorem or the rule was
  registered first. The kernel (`certify`) now reads the records of the result together, with the kernel of
  round 10g (`conditions_together`, unchanged): a set no value of the names it shares satisfies makes the result
  `INVALID` ("the proof rests on (γ^1_n1**-1) and (γ^1_n2**-1), which are defined together for no value of n:
  at n = 1, …"). One record is read the same way (a condition born in the chain on a frame of rank 1).
- **Which records are conditions on one variable is read off the structure, never off the text of a name.** A
  record is read when every index name of its power is free in the goal, no binder of the goal or of an object
  the chain passes through binds one of them, and — for a record only a cited theorem carries — the cited
  statement leaves them free (a citation matches its site without renaming). A set of records that share a name
  and hold a record this rule leaves out is not refused; the result gets one `caller` record that says the set
  was not read together, and why.
- **The condition of a theorem cited under a sum is about the bound variable, whatever the goal's free index is
  called.** `γ^1_n2·(γ^1_n2)⁻¹·Σ_{n∈e} u_n1 = γ^1_n2·(γ^1_n2)⁻¹·Σ_{n∈e} 1` closed (the member `n = 1` of the sum
  is `u_11`, no object), and the same goal with the free index written `m` did not: the inherited record
  "γ^1_n1 is nonzero" was taken for a condition on the goal's own `n` because the two names are one text. Where
  a citation stands is now read off the chain (`standing_requirements`): a record cited under a binder of one of
  its names, or about a name the cited statement does not hold, has no standing it was judged at, and the
  result closes only under it (`RESIDUAL`, `closes_if`), under every naming. A citation that stands free keeps
  its verdict, also beside a sum that binds a variable of the same name.
- The record of a set that was not read together (a frame of undeclared rank, more members than the 64 that are
  read) names its powers and its names in an order no renaming changes; before, the order followed the order
  the powers were written in, and the record changed with the names.
- Reading a member leaves no record about the member: after round 10g a closed result about a caller's atom
  (`kedi_n1·(kedi_n1)⁻¹ = 1`) carried the class declarations of `kedi_2,1`, an object the goal does not hold.
  The members are now read in an evidence scope (`jacopy.core.registry.EVIDENCE_SCOPE_CALLERS` lists
  `conditions_refuted`).
- Not covered: a chain that never opens the definition that carries the power meets no condition (a search that
  closes `h·ia_n1·ia_n2 = ia_n2·h·ia_n1` by the order of the factors); the names of a record inherited through
  two citations are checked against the statement the chain cites, not against the one that theorem cited.
- New: `jacopy.proof.result.records_refuted`.

### Fixed (K-SAG Phase 2.6, fix round 10g: conditions that share a free index name are read together)

- **A goal whose denominator conditions hold together for no value of a free index name is `INVALID`.** A name
  a goal leaves free is a parameter, and the condition of a power that carries it is the caller's record:
  `γ^1_n1·(γ^1_n1)⁻¹ = 1` closes under "γ^1_n1 is nonzero". Two such records were never read together. On a frame
  of rank 2, `γ^1_n1·(γ^1_n1)⁻¹·γ^1_n2·(γ^1_n2)⁻¹ = 1` closed with the records "γ^1_n1 is nonzero" and "γ^1_n2
  is nonzero", although the first is false at `n = 1` and the second at `n = 2` (two equal alternating labels are
  the value 0): the goal is about no object, whatever `n`. The same held for `Σ_{b∈e} γ^1_nb·(γ^1_nb)⁻¹ = Σ 1`,
  for `Σ_{b∈e} δ^b_n·γ^1_nb·(γ^1_nb)⁻¹ = 1`, for `γ̃`, and for a caller's own indexed atom with a zero diagonal.
  The goal gate now reads the conditional powers that share free index names at every member of the names' range
  — the positions of the frames of declared rank whose objects a name labels — before it records their
  conditions. When at every member one of the powers is undefined the goal is `INVALID`, on every entry and
  with every method, and the reason names the power that falls at each member (`at n = 1, (γ^1_n1**-1) is
  (0**-1): …`). The zero at a member is the library's zero judgment or the proving engine's (a caller's rule
  counts where its engine proves the goal; the records that zero rests on are in `requires`).
- One condition is read the same way: `γ^1_n1·(γ^1_n1)⁻¹ = 1` on a frame of rank 2 still closes under its record
  (it holds at `n = 2`); on a frame of rank 1, or with a caller's rule `γ^1_12 = 0` in the proving engine, no
  value of `n` is left and the goal is `INVALID`.
- Nothing changes where some member lets every power stand (`γ^1_n1` and `γ^1_n2` on a frame of rank 3: `n = 3`),
  and where the range is not read: a frame of undeclared rank, a name only a `δ` carries, or more members than the
  64 the member judgment reads. Two or more conditions that share a name and were not read together add one
  `caller` record that says so and why ("… are defined together for some value of n: not tested (…)").
- The gate reads the goal's own powers together; a condition born in the chain or inherited from a cited theorem
  is read with them by the kernel (fix round 10h, above).
- New: `jacopy.proof.kernel.power_domain.conditions_together` (and its result type `Together`).

### Changed (K-SAG F26 documentation round 2: record texts say what was certified)

- The theorem records of `prove_linear_projector_is_a_locality_projector` and
  `prove_b_field_projector_is_a_locality_projector` said "for every bundle map C" / "for every 2-form B"
  whatever `C` or `B` was passed (`C = 0` included). The statement now says the claim is for the `C` or `B`
  given (an opaque one stands for any, a concrete one only for itself) and that it passes the six hand-written
  locality-projector checks. Verdicts, goals and requirements are unchanged; only the statement text differs.
- Docstrings and pages brought in line with the code: the `twisted_courant` module docstring gives the dH
  defect the sign its prover closes with (`+ι_W ι_V ι_U dH`; agreement with the cited literature not
  checked); `Closed` is an annotation no engine rule reads; `canonicalize` also merges like terms and orders
  sums; the tangent engine evaluates wedges itself; `jacopy.prove` takes `oracle=`; an `AxiomSuite` row
  carries the kernel's `ProofResult`; the γ factories keep a pair of free names as written.

### Fixed (K-SAG Phase 2.6, joint branch, fix round 10f: an index atom never follows a name)

- **Changed return form of `anholonomy_coefficient` and `tilde_anholonomy_coefficient` for names.** The factories
  ordered two labels by their TEXTS and wrote the sign of the exchange: `anholonomy_coefficient(e, c, "b", "a")`
  was `−γ^c_ab`. Two writings of one statement that differ only in the names they use were then two different
  objects, and their verdicts differed (`Σ_A Σ_C γ^1_{AC}·(γ^1_{AC})⁻¹ = ΣΣ 1` closed with the dummies named
  `a, c` and was `RESIDUAL` with `c, a`; `γ^1_{ab}·(γ^1_{ab})⁻¹ = 1` closed and `γ^1_{ba}·(γ^1_{ba})⁻¹ = 1` did
  not). The constructor now reads only an order that is a fact of the structure
  (`jacopy.core.binding.out_of_order`): two positions (`γ^c_21` is `−γ^c_12`, as before) and a name a sum of the
  site binds (its binding position, as before). A pair that holds a name no sum binds stands as the caller wrote
  it: `anholonomy_coefficient(e, c, "b", "a")` is the atom `γ^c_ba`, and a position put for a name next to a free
  name stays where the name stood. The simplifier's slot-order pass still gives the normal form (`simplify` of it
  is `−γ^c_ab`), so `γ^c_ab + γ^c_ba = 0` closes as before; code that compared the factory's raw result with
  `Neg(...)` for two names must compare the simplified form.
- Two equal alternating labels are the value `0` through the open classes too: `AnholonomyCoefficient("e", "1",
  "1", "1")` and `TildeAnholonomyCoefficient(π, "e", "2", "2", "1")` built an atom whose value is 0, and
  `γ^1_11·(γ^1_11)⁻¹ = 1` closed under the record "γ^1_11 is nonzero". The class call now gives `Integer(0)`, as
  the factory and a substitution do (one place: `_canonical` / `_canonical_tilde`), and a saved node with two
  equal alternating labels is not restored.
- The sign of an exchange no longer lands on the base of an inverse by accident. A sign a label substitution
  makes under a sign the caller wrote is folded (`(−γ^1_{2c})[c := 1]` is `γ^1_12`, not `−(−γ^1_12)`:
  `jacopy.core.binding.substitute`), so a member of a sum that is a plain atom is judged as one. In the
  simplifier's normal form a sign over an alternating index atom that is the base of an integer power leaves the
  power, whoever wrote it — the slot-order pass, the constructor's order of two positions, a caller
  (`(γ^c_{ba})⁻¹` and `(−γ^c_{ab})⁻¹` are `−(γ^c_{ab})⁻¹`: `jacopy.algorithms.normalize_alternating`), so
  `γ^c_{ab}·(γ^c_{ba})⁻¹ = −1` closes under the caller's condition whichever of the two names the order puts
  first. A goal that WRITES the inverse of `−γ^c_12` still states the condition on that compound base
  (`RESIDUAL`, closes if). The rewrite is a power rewrite like the
  others: it declares the written and the created power to the central judgment, and the law
  `(−b)^n = (−1)^n·b^n` for an integer `n` is listed as domain-preserving
  (`jacopy.proof.judgment.IMPLIED_DEFINEDNESS_LAWS`, checked on the pointwise oracle with negative exponents and
  `b = 0`), so the zero judgment reads through it too: the inverse of `(γ^c_{ba})⁻¹·γ^c_{ab} + 1` is `INVALID`
  under every name. It does not fire for a fractional or a symbolic exponent, nor for a sign over anything but
  an alternating index atom: `(−f)⁻¹` is still the inverse of a compound base.

### Fixed (K-SAG Phase 2.6, joint branch, fix round 10e: a power is judged where it stands)

- `Σ_{c∈R} F(c)` is an object only if `F(v)` is one for every `v` in `R`. The definedness judgment read a power in
  the body of a sum without the sum: `(δ^1_c)⁻¹` under `Σ_{c∈(1,2)}` was "a symbol that may be nonzero", the
  recorded condition "δ^1_c is nonzero" was a condition on every member (false at `c = 2`), and
  `Σ_{c∈(1,2)} δ^1_c·(δ^1_c)⁻¹ = 1` closed on the ordinary `prove` path of the metric-affine engine (the
  contraction swallowed the undefined term). The same held for every base that carries the bound name: a pairing
  `⟨e^1, e_c⟩`, `γ^1_{1c}`, `δ^1_c − 1`.
- The walk of the judgment (`jacopy.proof.kernel.power_domain`) now carries the binders it descends through. A
  power under binders of a variable it carries (`family_of`: by variable, transitively through a range that lists
  an outer name; the innermost binder of a name binds it) is a family, not a symbol: its condition is ONE
  condition on the whole family, "for every c in R: …", whose subject is the family node, and a proof that rests
  on it is `RESIDUAL` and says what it closes under (`closes_if`). The goal gate, the step definedness and the
  proving engine's zero query read the same pairs. A base that does not carry the bound name, and a name no
  binder binds (a parameter: `δ^1_c·(δ^1_c)⁻¹ = 1` for a free `c`), are judged as before.
- Where the range can be enumerated the family is judged at its members
  (`jacopy.core.index.members`: an explicit range holds the labels it lists, a frame of declared rank its
  positions, a frame of undeclared rank its first position for certain; `jacopy.core.binding.instances`
  instantiates the binders from the outermost in, so `Σ_{a∈(1,2)} Σ_{c∈(a)}` is read with `a`'s value). A member
  that is zero makes the goal `INVALID` and the reason names it ("the member c = 2 of Σ_c∈(1,2) (δ^1_c**-1)");
  members that are all defined need no condition (`Σ_{c∈(1)} δ^1_c·(δ^1_c)⁻¹ = Σ_{c∈(1)} 1` closes with none; it
  closed under "δ^1_c is nonzero"); a member that is a plain symbol is a condition on that member (`g^11`, `g^22`);
  a compound member is a condition the goal closes under. A family of more than 64 members
  (`power_domain.INSTANCE_BUDGET`) is not enumerated. Changed verdicts: a sum over the unrestricted range or a
  frame of undeclared rank whose summand inverts a plain indexed atom (`Σ_{c∈e} g^{cc}·(g^{cc})⁻¹`) closed under
  one condition and is now `RESIDUAL` with `closes_if` (owner decision: such a family is no plain symbol).
- A condition recorded about a power as written is judged where the power stands when the result is used under a
  binder (`jacopy.proof.result.standing_requirements`): the cancellation rule's own record and a cited theorem's
  condition "δ^1_c is nonzero" no longer travel as a condition on a bound name. A chain whose steps are stated
  on sites (the expanding strategy's) is replayed into its goal for this judgment, so a binder the step does not
  show is read. A condition about an index name the goal does not leave free that was judged at no standing does
  not close a goal.
- The index atoms `γ^c_ab`, `γ̃_c^{ab}` (alternating in two labels) and `g^{ab}` (symmetric):
  - the value. Two equal alternating labels are `0` whoever builds the atom. The substitution of a bound label
    built the raw atom `γ^1_11` past the constructor (`γ^1_11·(γ^1_11)⁻¹ = 1` closed under "γ^1_11 is nonzero";
    the raw `γ^1_11 = 0` did not close). `TildeAnholonomyCoefficient` had no `substitute_atom` at all: a bound
    label of a `γ̃` under a sum was renamed by nothing (a silent no-op of `substitute`, α-renaming and
    instantiation). A position put for a name is the object the constructor builds; a name put for a name
    renames a variable, which keeps its slot;
  - the order. The canonical order of the two labels was the order of the label texts, so under a sum the
    written form, and with it a verdict, followed the dummy's name
    (`Σ_a ⟨e^t,[e_a,e_b]⟩ + Σ_z ⟨e^t,[e_b,e_z]⟩ = 0` closed with the second dummy named `a`, not `z`; the Ricci
    scalar's proof had 59 or 60 steps by the naming). It is the order judgment's order (`jacopy.core.order`):
    a label a sum binds is read by its binding position. The constructors read it where they are called, the
    three atoms declare their slot symmetry (`slot_symmetry`), and the simplifier's slot-order pass
    (`jacopy.algorithms.normalize_alternating`) puts a leaf that declares one in order where it stands — the
    same declaration and the same judgment as for every other node — so an atom built outside a sum and put
    under it is ordered too. Two labels no sum binds stand in the order of their texts, as before. Written
    forms under a binder change (a bound label stands first); `g^{ab}` keeps every verdict.

### Fixed (K-SAG F26-MEK item 4: zero candidates are combined by an exact linear solve)

- `prove_theta_jacobi` (paper supplement B02 #8) stopped with a residual for the forms `omega eta zeta` and
  closed for `ω η ζ`. Three builders combined the zero instances they offer (declared-axiom and theorem
  instances, lifted and paired) by a greedy loop: try an instance, keep it when the residual's node count gets
  smaller. The criterion depended on how the normal form prints (a wrong-sign instance was taken, the right one
  refused) and so on the names, the order of the instances decided, and two instances needed together were never
  found. The loops are gone: `drinfeld.tilde_calculus._stall_difference_prove` (used by the p = 1 face of the
  tilde-calculus conditions and by `prove_theta_jacobi`), the greedy phase of
  `poisson.koszul_jacobi.koszul_jacobi_certificate` and the loop of
  `generalized.bourbaki_precalculus.prove_standard_metric_invariance`.
- New `jacopy.proof.zero_span`, THE combination: `solve_zero_span(R, candidates)` solves
  `R + Σ c_i·NF(S_i) = 0` exactly over ℚ on the term vectors (terms keyed by `structural_key`); the solution is the
  one supported on the first independent candidates in the caller's order, and callers label their candidates by
  roles, never by names. `certify_zero_combination` turns a solution into a chain of library steps only (the
  recorded normalization, a reduction record `R = Σ (−c_i)·S_i` proved by the engine and cited at the root, one
  engine citation of each candidate's `S_i = 0` record) and THE kernel replays it: a wrong coefficient is refused
  by the engine, not trusted; no solution is a `RESIDUAL` whose reason names the candidates considered.
  `prove_zero_by_span` does both. `koszul_jacobi._to_vec` / `_gauss_solve` now read and solve through it (one
  reader, one solver).
- Verdicts: the θ-Jacobi components, the p = 1 tilde conditions and the Bourbaki metric invariance stay
  `UNVERIFIED` (their instance records are hand-built axiom instances, cited explicitly), now in every naming;
  the general Koszul Jacobi stays `CLOSED`. A component no combination closes is now returned as its `RESIDUAL`
  instead of raising. The instance lists carry one sign per seed and no repeated seed.

### Changed (K-SAG side lane: course-material citations replaced by publications)

- The Poisson, symplectic and tilde rules no longer cite course material: they cite Kosmann-Schwarzbach (2008),
  Marle (2008), Cannas da Silva (2006), McMillan (2011, a doctoral dissertation) and Çatal-Özer et al. (2024) at
  the place checked against the work. Two of them state a convention difference: the declared `π = ω⁻¹` (opposite
  sign convention for ω in Kosmann-Schwarzbach (2008), Sect. 7.4) and the decomposable multivector interior (reverse
  composition order in Marle (2008), Sect. 4.2.3). `ι̃_α f → 0` is marked as a library convention. The derivator
  keeps its Çatal-Özer et al. (2024) citation only. The SN evaluation on exact forms and the decomposable
  multivector interior now carry a source. A source stays metadata only: no verdict changes.
- The two course-material entries are removed from `BIBLIOGRAPHY`;
  `KosmannSchwarzbach2004` gains its last page and DOI. New reference kind `"book"` (`publisher`, `series`,
  `series_number`).
- Equation numbers of an unpublished manuscript in the exceptional-twist modules are written "manuscript Eq. (…)"
  and the manuscript is named "unpublished manuscript (in preparation)".
- The tangent calculus-identity tests now live in `tests/test_tangent_calculus_identities.py` (file renamed).
- The Cannas da Silva (2006) entry says in its APA and biblatex forms that 2006 is the year of the author's
  revision and that the printed edition's year is not in the source (listed in `missing`); the two bracket-twist
  notebooks write the manuscript numbers "manuscript Eq. (…)"; with `cite_style="biblatex"` /
  `references="biblatex"` a citation whose user reference is no longer registered is shown by its key and
  `[no longer registered]` (no `.bib` entry) instead of raising `KeyError`. No verdict changes.

### Added (K-SAG side lane: a caller's own references)

- `jacopy.register_reference(key, *, authors, title, year, kind=…, …)` (also in `jacopy.bibliography`) registers
  a work of your own; `jacopy.bibliography.cite(key, locator)` then cites it from your `Definition`,
  `ExplicitAssumption` or `Theorem`, and it prints like a library reference (step, `references=True` list, LaTeX,
  biblatex, Jupyter). Library entries are never replaced; the same fields again are a no-op, different fields
  need `replace=True`. The table is process-wide and kept apart from `BIBLIOGRAPHY`; `unregister_reference` and
  `reference_scope()` undo registrations. A source stays metadata only: verdict and `requires` are unchanged.
- An unknown key and a plain-text `source` say how to register a work. A plain-text `source` is now refused where
  it is declared (rule class definition, `ExplicitAssumption(...)`, `Theorem(...)`), not at the first proof step.
- A structure of your own (provider protocol) may name an optional `source`: a step of one of its rules that has
  no source of its own shows the structure's. It enters no identity, key, requirement or verdict; a plain-text
  structure source is refused where the structure is declared (`require_provider`). A list of citations is
  accepted and shown like a tuple.
- A `source` attribute of a rule's owner that is not a citation (plain text, a field with another meaning, a
  property that raises) is ignored at the proof step: a hand-built engine gives the verdict it gave before user
  references (it no longer turns `CLOSED` into `RESIDUAL`). A citation whose user reference was registered in a
  `reference_scope()` that has closed is displayed by its key and `[no longer registered]` instead of raising
  `KeyError`.

### Fixed (K-SAG Phase 2.6, joint branch of lanes T and MEK: one order below a binder)

- The two lanes met at the order below a binder. Lane MEK's order reads a bound name by its binding position, at
  the engine's rewrite site too; lane T's firing gate orders the free atoms of a site for its record. Below two
  index binders the order marked the bound names one after another, and a site that holds an operator atom
  carrying a binder (`∇_{−Σ_t γ^t_su e_t}(e_t)` below `Σ_s Σ_t Σ_u`) raised `BinderCaptureError` while the second
  name was marked: the atom was hashed into a set of free variables, and its binder, which held the first marker,
  was refused as if a caller had written a marker label. The engine reported the raise and
  `prove_ricci_scalar_components` was left with a residual in every process (each lane alone: `CLOSED`).
- The key of a binder that holds the binding service's own markers is built while the service works
  (`jacopy.core.binding.marker_base`, `keying_marked`): its binders are numbered after the binders it stands under.
  A reserved label that is not such a marker, or that is met outside the service's work, is refused as before.
  A key built there says where it starts, so it is the key of no expression keyed from the root (a binder keeps
  the key it was first asked for: `Σ_t e_⟨marker 0⟩` numbered after its marker would otherwise read as `Σ_t e_t`).
  The same raise is gone from the identity key: `Σ_s Σ_u ∇_{Σ_t Γ^t_su e_t}(e_s)` has a `structural_key` and a hash
  (it raised on both lanes).
- One meaning: an orientation rule, a sorter, the fresh names of the gate's trial match and the order of the
  variables a step records ask the one judgment of `jacopy.core.order`, which reads a bound name by its binding
  position and a free name by its name. Below `Σ_u Σ_t Σ_s` the bracket orientation rule turns `[e_s, e_u]`, not
  `[e_u, e_s]`: the firing below `Σ_s Σ_t Σ_u`, α-renamed. `tests/test_contract_trial_order.py` asked the rule at
  the root and carried the answer under the binders (the order of the names); it now asks where the gate asks.
- Not changed: the components `γ^c_ab`, `γ̃_c^{ab}` and `g^{ab}` keep their labels in the order of the label texts
  (their identity). A verdict does not follow the dummies' names; the written record of a proof that builds such
  a component from two bound names still does (the Ricci scalar: 59 or 60 steps by the naming).

### Fixed (K-SAG Phase 2.6, lane T fix round 10d: a delta of a position and a name bound outside it is 0)

- Under `Σ_{c∈(2,3)}` every value of `c` differs from `1`, but `δ^1_c` stayed a symbol there: the sum of
  `δ^1_c·(δ^1_c)⁻¹` over `(2)` closed as `Σ_{c∈(2)} 1` under the hypothesis "δ^1_c is nonzero" (sibling of 5d-B1).
- `KroneckerDeltaValueDefinition` also gives `0` for a position and a name that a sum binds at the site over an
  EXPLICIT range that does not hold the position (THE membership judgment answers "out": the range lists positions
  only and not that one). The firing gate records the step for the values of that range (`c is in the range (2,3)`),
  so the step is not used where a sum gives `c` other values. A range that holds the position, a frame, the
  unrestricted range, a range that lists a name, and a free name decide nothing.

### Fixed (K-SAG Phase 2.6, lane T fix round 10d: a Kronecker delta of fixed labels is its value)

- The library could not prove `δ^1_2 = 0` (two different positions): no engine had a rule that reads the value of a
  delta, so `δ^1_2`, `⟨e^1, e_2⟩`, `ι_{e_2} e^1` and the contractions that leave a delta of two positions stayed
  RESIDUAL against `0`, and the typing gate read `δ^1_2` as a bare symbol that may be nonzero: `0·(δ^1_2)⁻¹ = 0` and
  `δ^1_2·(δ^1_2)⁻¹ = 1` closed under the hypothesis "δ^1_2 is nonzero" (finding 5d-B1).
- New rule `KroneckerDeltaValueDefinition` (`jacopy.central.calculus.indexed_rules`): `δ^p_q → [p = q]` for one label
  written twice (also an atom built past `kronecker_delta`, e.g. `KroneckerDelta(1, 1)`) and for two positions. A
  position is an integer constant and the atom carries no frame, so the step records no requirement. A name beside
  another label decides nothing. Registered in `tangent_engine`, `algebroid_engine` and `default_engine` (the engines
  built on them — metric-affine, modified, E-connection, E-Cartan, admissible, Drinfeld double, component workflow —
  inherit it). `0·(δ^1_2)⁻¹ = 0` is now refused as undefined.

### Fixed (K-SAG Phase 2.6, lane T fix round 10c: an applied equality is judged where it is applied)

- `certify` closed a capture: with `X = Y` proved by agreement on the generator `Γ^a_bc` (resting on the caller's
  assumption `X(Γ^a_bc) = Y(Γ^a_bc)`, a fact about that one generator), the chain was accepted for
  `Σ_b X(Γ^a_bc) = Σ_b Y(Γ^a_bc)` — over a frame, an explicit range, the unrestricted range, nested, with the
  name also outside the argument. A fresh `prove` of the same goals never closed them (the firing gate holds the
  whole site); the replay handed the scope check the equality `X = Y`, which mentions no name of the argument.
  Present in the four earlier trees measured too.
- The replay now judges, and collects for the claim's record, the equality as it is used at the site: the site and
  what replaces it — `X(g) = Y(g)` for an applied equality. A name of the argument a binder of the site binds has
  no record, so the use is refused; in a claim's record the names of the argument are one-name facts (a later
  schema step no longer makes the claim a schema in them). Sums over a name that is not in the argument close as
  before.

### Fixed (K-SAG Phase 2.6, lane T fix round 10c: the record of a replayed claim says what the use of each step carried)

- A FALSE statement closed by citation, with no assumption (a regression of fix round 10b's "a step records every
  free index name it mentions"; a caller's chain of a local step only, never a chain the library builds). A step
  established for an index `c` of a frame `e`, replayed under `Σ_{c∈(t)}`, holds where `t` is an index of `e`: the
  scope check answers so and `certify` lists the requirement. The collector of the claim's one record
  (`jacopy.core.index.state_claim`) did not take that answer and recorded the context name `t` as a schema ("for
  every value"), so the theorem `Σ_{c∈(t)} Σ_{s∈e} δ^s_c = Σ_{c∈(t)} 1` over a frame of rank 1 was cited under
  `Σ_{t∈(2)}`: `0 = 1`, CLOSED, assumption-free. The collector now records what the scope check answers for the
  use, as the step of a whole expression is written (`jacopy.core.index.restated`): what the use carries on, and
  a schema record only for a context name the use carries nothing about.
- The same answer was missing where the name stays free (present before round 10b too): the citation of such a
  claim listed no requirement. It now lists "t is an index of the frame e", and for a sum over explicit positions
  of a frame of undeclared rank (`Σ_{c∈(1,2,7)}`) "its rank is at least 7" — what `certify` of the same chain
  lists.
- A step collected at a site where the scope check refuses its use makes the claim no usable record.

### Added (K-SAG Phase 2.6, lane T fix round 10b: a constant term is counted over an explicit range of known size)

- `Σ_{a∈S} t = |S|·t` for a term `t` that does not depend on the bound index, when the number of labels of the
  explicit range `S` is known: `Σ_{a∈(c)} 1 = 1`, `Σ_{a∈(1,2,3)} f = 3·f`. The indexed-sum linearity rule
  (`IndexedSumLinearityDefinition`) fires on such a sum; before, a sum of a term free of its index stayed as
  it was over every range but the empty one, and a true statement that needs the count did not close
  (`Σ_{c∈h} Σ_{a∈(c)} 1 = Σ_{d∈h} Σ_{a∈(c)} 1`; gate r10's row `Σ_{d∈h} Σ_{a∈(c)} Σ_{s∈e} δ^s_a = Σ_{c∈h} Σ_{a∈(c)} 1`,
  which now closes under "c is an index of the frame e").
- The number is asked of one judgment, `jacopy.core.index.count` (`empty` is `count == 0`). A range is a SET of
  labels: a range that lists exactly one label holds one — a position or a NAME, `{c}` has one element whatever
  `c` denotes — and a range of positions holds as many as it lists. A name beside another label is not counted:
  `(c, d)` has one element where `c = d` and two otherwise, `(c, 1)` likewise, so `Σ_{a∈(c,d)} 1 = 2` does not
  close (nor `= 1`). A frame, the unrestricted range and an opaque range are not counted.
- Sums over explicit ranges of positions with a term free of the index now normalize to the multiple
  (`Σ_{c∈(1,2)} f` is `2·f`).

### Fixed (K-SAG Phase 2.6, lane T fix round 10b: the record of a claim does not follow the order of a set)

- The collector of what a replayed chain states of its free variables (`jacopy.core.index.state_claim`) walked the
  SET of the variables a step mentions; the order of the record of a cited claim, and of the `index`
  requirements a result closed by the citation lists, therefore changed with the interpreter's hash seed, from one
  process to the next (a theorem whose chain is one citation step about four names, cited again: nine different
  result texts over twenty seeds). The verdict and the steps never changed. The collector now follows the order
  of the step's own record, then of the names.
- `Scope.reach` returns the free variables that are no index names in the structural order of their atoms (they
  came in the order of a set; nothing read that part of the order).

### Fixed (K-SAG Phase 2.6, lane T fix round 10b: a step records every free index name it mentions)

- A lemma about two or more free index names proved by the default `prove` could not be cited, not even for its
  own claim (`Σ_s δ^s_c e_s(f) + Σ_t δ^t_b e_t(h) = e_c(f) + e_b(h)`: the lemma CLOSED, its citation RESIDUAL).
  The step of the whole expression that restates a rewrite made at one of its sites carried the local step's
  records only; a name standing in the untouched context (`b`, while the first contraction is about `c`) had no
  record, which reads "a fact about that one name", and the next step's hypothesis about `b` then left the claim
  without a usable record. Completeness only: no false statement closed. The same goals of the library proved by
  the default `prove` (torsion, connection form, curvature, second Cartan equation on a frame) were affected; the
  library's own proofs of them use local steps and were not.
- One function now derives a step's index record from its expression, `jacopy.core.index.step_record`: what the
  producer established of the variables its own equality is about, and a schema record (the unrestricted range:
  "for every value") for every other free index name the step mentions. It is used wherever an equality is
  stated as a step of a larger expression, and three places that lost such a name go through it:
  the whole-expression step (`jacopy.core.index.restated`); the replay of a local step at a site of the running
  expression, when it collects the record of a chain (a chain of local steps about `c` inside an expression that
  also mentions `b` was not cited under `Σ_b`; this holds for an object equality, by congruence — an equality
  that holds only applied to the members of a domain states nothing of the names of the argument it is applied
  to, as before); and a rule fired on a site whose caller nodes are typed
  placeholders (a name inside a caller's node had no record, its library twin had one). The pass and identity
  steps (`schema_records`) are the same derivation.
- The firing gate tries the free index names of a site together, as before; when the rule is no schema in all of
  them it now adds them one at a time and keeps those it still fires alike with (what is recorded passed one
  trial together). Before, one name-dependent name left every other name of the site without a record: a
  caller's rule about the one name `c` (`e_c(X) = k·X`) made a step that could not be used under a sum over a
  bystander `b`.
- `jacopy.core.index.index_names` returns the names in their own order (it returned them in the order of its
  argument, mostly a set).

### Breaking (K-SAG Phase 2.6, lane T fix round 10: an index name does not start like a number)

- An index label that starts with a digit (of any script), a sign or a point without being the canonical decimal of
  an integer is refused, and so is one with white space around it: `"1a"`, `"1_0"`, `"1_2"`, `"0x1"`, `"-a"`,
  `"−1"` (the minus sign U+2212), `" a"`, `"a "` — beside the number spellings refused before (`"01"`, `"+1"`,
  `"1.0"`). Before, only a full number spelling was refused and the others were NAMES: `Σ_{s∈e} δ^s_"−1" = 1`
  closed under "−1 is an index of the frame e", and `" a"`, `"a "` and `"a"` were three labels that print alike.
  Write a name that starts with a letter (`"a_2"`, `"a1"`). The label type itself enforces the rules
  (`IndexLabel(name="1")` built a name spelled like the position 1); an integer too long for a decimal string is
  refused by the library's own error.

### Fixed (K-SAG Phase 2.6, lane T fix round 10: the chef's rulings of gate r10 and small items)

- A position is a constant, not a variable: `free_vars` no longer counts one (`δ^s_2`, `e_2`), nothing is
  substituted for one (in a sum or in an indexed atom), and the documentation that said so is now true.
- A cited claim is judged from ONE record. The firing gate asked the scope check of the claim's record and then
  discarded what it carried, while the citation's own `matches` asked a second record (the theorem's `index`
  requirements); the two disagreed on positions (a requirement "2 is an index of e" was missing from the first).
  `TheoremDefinition.recorded_equality()` is now the only thing asked, the citing step records what its use
  rests on, and `jacopy.core.index.meets` is removed. A claim that is a fact about one name under a hypothesis
  about that name has no usable record and is not cited (as before, now said in one place).
- `FrameIndex` and `KroneckerDelta` are restored (pickle, copy) through their constructors' label check.
- The first position of a frame is an index of it whatever its rank: "its rank, which is not declared, is at
  least 1" is no longer listed as an assumption (a bundle of rank 0 does not exist).
- A requirement names its range fully: `the frame e of TM(dim=2)` / `the coframe e of TM` (a frame of `TM` and one
  of `TM(dim=2)`, a frame and its coframe, printed one sentence); the index set of a frame of undeclared rank reads
  `positions 1 … n (index_base=1; n is its rank, which is not declared)` instead of "positions from 1 on".
- A result closed under two `index` requirements that no label meets together (an index of a frame whose
  positions are `0 … 0` and of one whose positions are `1 … 2`) says so in its summary: the statement holds
  vacuously. The closure itself is unchanged.
- `ComponentInput`: `metric_component((2, 2))`, `gamma((1, 1, 2))`, `anholonomy_value`, `pi_component` read a
  component by its labels however they are written (before, only the string key the setter had stored found it,
  and the integer key answered `None`, "not given"). Whether a label is a position of the data set is asked of
  the one membership judgment (`ComponentInput.positions`), by the setters, the zero defaults and the two rules
  of the evaluation.

### Fixed (K-SAG Phase 2.6, lane T fix round 10: the frame duality reads the frame from the coframe field)

- On a frame declared `index_base=0` the duality `⟨e^a, e_b⟩ = δ^a_b` never fired: the rule rebuilt the coframe's
  frame from its name and bundle, that is with the default base 1, and that frame does not own a field of the
  0-based one. A regression of fix round 9, which made the base part of a frame's identity: a user who declares
  `jacopy.frame("e", index_base=0)` (the path the documentation names for counting from 0) lost the definition of
  the dual basis (`⟨e^k, e_j⟩ = δ^k_j`, `Σ_s Γ^s_{jm}⟨e^k, e_s⟩ = Γ^k_{jm}`; unreduced `⟨e^0, e_0⟩` factors in the
  component workflow). For the same reason the coframe of the 0-based frame was paired with a field of the
  1-based frame of the same name: `⟨e0^1, e1_1⟩ = 1` closed "assumption-free" (two different frames; read as one
  frame renumbered it is `⟨e0^1, e0_0⟩ = 0`).
- The rule now asks `frame_of(coframe field).owns(field)`: the frame a node belongs to is read from the node, with
  its three identity fields. No call in the library builds a `Frame`, a `Coframe` or a frame field without
  `index_base` any more (a test scans for it), and every node class that carries a frame's identity keeps the
  frame through a rename, a substitution, a pickle and a copy (run for the eight classes).

### Fixed (K-SAG Phase 2.6, lane T fix round 10: a computation started inside a firing runs at no site)

- A proof, a replay or a normalization that a rule starts while the engine asks it at a site took that site's
  binders for its own: a caller's rule that proved `Σ_{s∈e} δ^s_c = 1` (a free `c`) while it was asked at a site
  under `Σ_{c∈(1,2)}` got the result with "c is an index of e" replaced by the outer binder's two positions (and
  a chain that does not certify outside the firing). Fix round 9 made inheritance the default and marked two
  places as standing alone. It is now the other way round: every computation starts under the empty scope with
  no collector of the asking firing (`jacopy.core.index.scope_under`; the gate resets what starts inside a site
  when it enters it), and the one computation that IS about the asking site says so
  (`with jacopy.core.index.inherit_site():` in `TheoremDefinition._matches_modulo`: it normalizes an expression
  built from the site, and its normal form becomes the citation's rewrite). `jacopy.core.index.standalone` is
  removed: it described the default.

### Fixed (K-SAG Phase 2.6, lane T fix round 10: every step says whether it is a schema in its index names)

- A theorem about a free index `c` whose proof normalizes (`Σ_s δ^s_c e_s(f·h) = e_c(f)·h + f·e_c(h)`: a Kronecker
  step, then the product rule and the canonical form) was no longer citable, not even where `c` is free: a
  regression of fix round 9 (measured: 40 rows that closed by the citation alone before it). The round made "a
  step that mentions `c` without a requirement" mean "a fact about the one name `c`", and only steps the firing
  gate had tried on a fresh name recorded anything. A normalization pass (`product-rule`, `simplify`) does not read
  a label: it meets a name only through node equality and the structural order, which choose between two
  spellings equal for every value, and through a registry answer about an expression that carries the name, which
  its step records. Its step now says so: a record over the unrestricted range for every free index name of its
  two sides, except a name in the subject of a declaration the pass read
  (`jacopy.proof.registry_facts.schema_records`; in `normalize`, the search's two sweeps, `prove`'s bridge and
  side steps, the derived-bracket strategy's simplification, and the two identity steps of the kernel).
- Such a claim is cited where `c` is free (the citing result lists the requirement), under a sum over `c` that
  ranges inside the requirement, and its chain is replayed under such a sum
  (`certify(Σ_c lemma, the chain of the free-c lemma)`).
- A step restated for the whole expression keeps the record that it is a schema in the names left free there
  (before, only a root-level firing kept it). A record over the unrestricted range is no assumption and is never
  listed under `requires`.
- "c takes its values in the frame e", recorded by a step made under `Σ_{c∈e}`, IS "c is an index of e" for a free
  `c`: the membership judgment gives one answer whoever asks, and the step read for a free `c` closes its
  statement UNDER that requirement, which the result lists (before, a requirement a binder had made was refused
  of a free label, so `Σ_{s∈e} δ^s_c = 1` could not be certified by the step that proves it under `Σ_{c∈e}`).
  A requirement about an explicit set is still shown (a listed label), never assumed.
  `IndexRequirement` no longer carries a flag for who wrote it.

### Fixed (K-SAG Phase 2.6, lane T fix round 10: a name listed in an explicit range is a variable)

- `Σ_{a∈("c",)} t(a)` sums over the set `{c}`: the listed `c` is an occurrence of the variable `c`, read outside
  the sum whose range it is, so an enclosing `Σ_c` binds it. The membership judgment read it so; the free
  variables, the α-canonical key (`==`, hash), the substitution, the fresh-name service and the scope check of a
  reused step did not see it at all. The two readings closed false statements: by structural equality alone
  `Σ_{i∈(2,)} Σ_{i∈(1,)} Σ_{j∈(i,)} δ^j_1 = Σ_{i∈(2,)} Σ_{k∈(1,)} Σ_{j∈(i,)} δ^j_1` (that is `1 = 0`), and by
  replay a lemma proved for the indices `c` of a frame under a sum over another range, with its requirement
  dropped (`2 = 3`, "assumption-free"). Now there is one answer (`jacopy.core.index.listed_names`):
  `free_vars` counts a listed name; renaming a dummy renames the ranges it binds (`Σ_{c∈I} Σ_{a∈(c,)} …` equals
  `Σ_{d∈I} Σ_{a∈(d,)} …` and nothing else); a substitution reaches a range, and a range is a set
  (`{s, 1}[s := 1] = {1}`), so the Kronecker contraction instantiates `Σ_{a∈(s,)}` too; a fresh name avoids listed
  names; a factor whose range lists the dummy is not pulled out of the sum.
- The membership judgment reads a label and a range each where it stands: "listed" means the same variable (one
  binder binds both, or none), so two ranges spelled alike under two binders of a name they list are two sets.
- The scope check asks EVERY requirement of a step where the step is used, whether or not its variable occurs in
  the two sides (a hypothesis about a name only a range lists was skipped), and the variables a step mentions
  include the names its requirements' ranges list. The firing gate records, with "a takes its values in `(c,)`",
  the binder of `c` as well, and renames the scope's ranges in its trial. A firing whose record would use one
  name for two variables (a name shadowed between the site and a range that lists it) is not made.
- A listed name may not use the reserved prefix of the binder markers (as every index label a caller writes).
- Follow-up (same round): the firing gate's trial match renames by an order-preserving map
  (`jacopy.core.binding.fresh_vars_in_order`), and the variables a step records come in a fixed order (binder
  order, then name order). The first form of this change took the names from a set: a canonical-direction rule
  (`[e_u, e_s] → −[e_s, e_u]`, which fires by the order of its operands) met fresh names in an order that changed
  from process to process, and the Ricci scalar proof closed or was left with a residual by the run's hash seed.
  A free name only the result of a firing mentions gets no schema record (as before the round).

### Fixed (K-SAG F26-MEK, item 7: a verdict does not depend on the name of a bound index)

- The order reads a bound variable by its binding position, never by its name. A sorter working inside an index
  sum keyed the body's operands on their own, where the bound `e_z` looked free, so `Σ_a φ(e_b, e_a)` and
  `Σ_z φ(e_b, e_z)` (one expression) got different normal forms: `f·Σ_a φ(e_a,e_b) + f·Σ_d φ(e_b,e_d) = 0` was
  CLOSED for `d = a` and RESIDUAL for `d = z`. `jacopy.core.order.order_key` (and `structural_order`, `precedes`,
  `sorted_structurally`) now read the binders the ordering happens under: those enclosing the engine's rewrite
  site, and those a tree pass has descended through (`jacopy.algorithms.base.pass_scope`, entered by every pass).
  A variable they bind is read as its binder's nameless marker; free names are read as before, and outside every
  binder the order is unchanged. The sorters (`normalize_alternating`, `canonicalize`, `sort_product`,
  `symmetry_canon`, the scalar factor order) use it. Identity (`structural_key`, `==`, `hash`, `identity_key`)
  does not read the scope.
- Written forms below a binder change: the bound variable now sorts before the free labels of the same frame
  (`Σ_z (−φ(e_z, e_b))` instead of `Σ_z φ(e_b, e_z)`).
- The frame decomposition `[e_a, e_b] → Σ_s γ^s_ab e_s` builds `γ` through `anholonomy_coefficient`, in γ's own
  canonical label order, whatever order the bracket's legs come in (it relied on the bracket's orientation being
  the label order, which below a binder it no longer is).

### Removed (K-SAG F26-MEK, item 6b: package patches the one descent made redundant)

- `jacopy.packages.drinfeld.roytenberg.SharpSlotWedgeNormalizeDefinition` and
  `jacopy.packages.generalized.dialect_bridge.PoissonSharpSlotAlternatingNormalizeDefinition`, with their
  registrations (the ψ-twisted FI consistency engine, `bridge_engine`, the Koszul seed `symD` engine, and the
  `assemble_engine` family rule "wedges inside sharp slots"). Every `simplify` pass descends into slots (item 6), so
  the wedge order and the alternation inside a sharp's form slot need no rule of their own; no verdict changes.
- Kept: `jacopy.packages.generalized.r_twisted.SharpSlotAlternatingNormalizeDefinition`. It still decides verdicts:
  it pulls the sign that the alternating pass leaves inside the slot out of the sharp, so
  `Π₃♯(b∧a) + Π₃♯(a∧b) = 0` closes in an engine hosted by another `Π` (no linearity rule for `Π₃♯` there).

### Fixed (K-SAG F26-MEK, item 5d: an unknown denominator gets an honest verdict)

- The inverse of a compound base nobody shows zero or nonzero closes nothing: `0·J^(−1) = 0` with `J` the declared
  Poisson Jacobi sum (zero, but no engine proves it) was CLOSED under the false record "J is nonzero". A chain that
  reaches its goal only under the `b ≠ 0` / `b > 0` condition of a COMPOUND base is now RESIDUAL, with the conditions
  in `ProofResult.closes_if` and as `closes if:` lines of `summary()`; a PLAIN base (no child, no slot:
  `power_domain.plain_base`) still closes under its recorded condition. Engineless entries (`certify`,
  `ProofResult.from_chain`) follow the same rule.
- An INVALID that rests on a premise states it: when the proving engine shows a base zero under a `hypothesis`
  (metric compatibility), a caller's rule, a structure's declaration or a registry answer, those records are in the
  INVALID result's `requires` and named with their kind in its reason (the gate's reason is a `GateReason`, a `str`
  carrying them). The kinds an inner zero proof may rest on are unchanged.
- The definedness gate looks at the theorems the proving engine cites, under the engine's own citation settings:
  a citation of `b = 0` (the base itself, or α-equal in canonical form: `cited_zero`), or an inner proof `b = 0` that
  is unverified only by the engine's citations, makes `b^(−1)` INVALID, with the citation's records (an unreplayed
  record cited with `allow_legacy`, its `scope`) in `requires`. The declared Poisson Jacobi sum is INVALID as a
  denominator where the caller cited the `prove_poisson_jacobi` record, RESIDUAL (closes if `J ≠ 0`) elsewhere.

### Fixed (K-SAG F26-MEK, item 6: every tree pass descends through one edge definition)

- The same statement closed under one naming of its symbols and not under another:
  `ι_(ω(q,p)·X)(β) = ι_((−ω(p,q))·X)(β)` (a 2-form `ω`) was CLOSED with the vector fields named `U V` and RESIDUAL
  with `V U`. Item 3 made the alternating canonical order walk every edge of a node, the `rewritable_slots` (the
  operand of `ι_X`, `L_X`, `ρ`, a sharp, a bracket of vector fields, a metric value, ...) as the children; there it
  turned `−ω(V,U)` into `−(−ω(U,V))`, and `simplify`'s canonical form (`canonicalize`), which stopped at a slot,
  never folded it. The same gap sat in every other pass that rewrites a tree by walking `children`: `flatten`,
  `distribute`, `collect_terms`, the zero absorption (compound nodes), the vanishing commutators, the graded sort of
  products, `factor_common`, `collect_pairings`, `product_rule`, the rule rewriter (`apply_bottomup`,
  `apply_topdown`) and the bracket unfolding of the verifier (`_expand_all_brackets`).
- Every such pass now reads its edges from ONE place, `jacopy.algorithms.base.pass_edges` (`core.fields.edges`:
  children, then slots; no reference field, nothing below an opaque identity, a binder's bound marker and an index
  atom are no edges; a caller's node whose accessor fails is left as it is, a library one raises), and rebuilds
  with `core.fields.rebuild` (`map_edges` for the plain case). No pass keeps a descent of its own: the operator of
  an application is a POSITION on an edge (judged in operator position by the zero absorption, left to the product
  rule by the vanishing commutators), not a separate walk. The final factoring phase of `simplify` measures size
  over the same edges (`iter_pass_nodes`), and so do the `can_apply` gates of `Flatten`, `Distribute`,
  `CollectTerms` and `ProductRule`.
- A slot's operand now has the normal form it has as a child: `ι_((−(−a))·X) → ι_(a·X)`, `ι_((a + a)·X) →
  ι_(2·a·X)`, `ι_((a + b)·X) → ι_(a·X + b·X)`, `ι_((a − a)·X) → 0`; the slot keeps its type (a vector-field slot
  holds a vector field, a function slot a function, the zero where the operand cancels).
- `tests/test_f26_mek_one_descent.py`: every pass × every edge of every library node class (children and slots)
  under three name sets ("what a pass does in a child it does in every edge"), the slot types after `simplify`,
  the sign family that split on the names (three true statements and their false twins × seven slot kinds × three
  name sets), the wedge sign in a Nambu sharp, and a source scan: no library function rewrites a tree by recursing
  through `.children` alone (the node-level steps that do are listed with their reason).

### Changed (K-SAG F26-MEK, item 5, K5-m: the definedness gate asks the engine that proves the goal whether a base is zero)

- THE zero judgment of a base reads the central tangent calculus only, so a base zero by a structure's own rule
  was assumed nonzero: with the Poisson engine, `ι_W(2·D^(−1)) = 0` for `D = {f, h·s} − {f, h}·s − h·{f, s}` (zero
  by the Leibniz rule of the bracket) was CLOSED "under the assumption that D is nonzero". The definedness gate
  (`goal_gate`, `undefined_goal`) and THE step definedness (`step_definedness`) now take the engine that proves the
  goal (`engine=`; `prove` passes it to its entry gate and to THE kernel `certify` on every verdict, a strategy's
  chain and `show_equal` reach `certify` with it). Before a `b ≠ 0` / `b > 0` condition is recorded, the engine's
  normal form of `b` is computed (budget `ENGINE_ZERO_STEPS = 256`); when it is 0 or the zero polynomial, an inner
  `prove(b, 0)` with the same engine and registry certifies it (`jacopy.proof.result.engine_zero`). A CLOSED inner
  proof makes the goal INVALID ("… which is zero: the engine proving the goal proves it zero (the zero rests on:
  …)"), an intermediate object of a chain undefined (`inverse_of_zero_by_engine`, the chain RESIDUAL).
- The inner proof runs at no site (`jacopy.core.index.scope_under`: no binder of the goal binds its names), with the
  registry reads suspended (what it rests on is shown in the reason, never added to the outer `requires`), the
  model oracle off, never inside THE library zero judgment and never nested (`ENGINE_ZERO_DEPTH = 1`). An inner
  proof that rests on the free-index convention, a restricted validity or an instance scope shows no zero: bound
  over the positions `{3}` outside a frame of rank 2, `Σ_{s∈e} δ^s_c − 1` is `−1`, while the inner proof, with
  `c` free, closes it to 0 under "c is an index of e". A computation that raises shows no zero. Not memoized (an
  engine is no weakly referenced key and may gain rules): asked once per power by each walk.
- The same goal may get two verdicts with two engines (Oğuzhan, 2026-12-06): INVALID with the Poisson engine,
  CLOSED under the recorded condition with the tangent engine, which cannot see the zero. A caller's engine rule
  counts (`h := 0` makes `h·h^(−1) = 1` INVALID, the reason names the rule). Not covered: a zero no engine proves
  with `prove` — the Jacobi sum of a declared Poisson bracket (the library's proof combines two legs by hand):
  `D·D^(−1) = 1` with that `D` still closes under the recorded condition.
- `tests/test_ksag_f26mek_k5_engine_zero.py` (three name sets). Changed:
  `tests/test_f25_5p_definedness.py::test_wrong_fix_a_zero_test_outside_the_gate_reopens_show_equal` (the wrong
  fix that lifts the library zero judgment reopens `show_equal` only with an engine that cannot show the zero;
  with the tangent engine the gate's engine query still refuses it), and two allow lists of the contract
  ratchets: the unrecorded reads (`tests/test_contract_root_classes.py`: the engine query reads untracked) and the
  record-name uses (`tests/test_contract_trust_invariant.py`: the reason displays what the zero rests on).
- The query is asked only of a power whose exponent THE library reads as negative (a zero base has no negative
  power; `0^(1/2)` is defined; a zero base of a symbolic exponent turns the condition into `e > 0`).

### Changed (K-SAG F26-MEK, item 5, K5-b: `prove`'s final comparison asks the scalar polynomial judge)

- `prove(f**2, f*f)` and `prove((f + h)**2 - f**2 - 2*f*h - h**2, 0)` closed nowhere: the two normal forms
  keep their natural powers as written and differ in shape. When the simplified difference of the two normal
  forms is the zero polynomial in its atoms (the judge of K5-a, `jacopy.proof.kernel.scalar_polynomial`, the
  one THE zero judgment asks), `prove` (method `"expand"`) now closes the goal with a library step
  `scalar polynomial` that joins them and carries the registry reads the judge rested on (the atoms' typing, the
  absence of a `NonCommuting` declaration). So a base the zero judgment reads as 0 is proved 0 with the engine
  whose normal form the judgment reads: the two answers no longer disagree. A difference that is not the zero
  polynomial (`p·q − q·p` with `p`, `q` `NonCommuting`; operators) does not close by it.

### Fixed (K-SAG F26-MEK, item 5, K5-a: the zero judgment of a base is complete on scalar polynomials)

- A goal holding the inverse of an identically zero function the zero judgment did not recognise closed:
  `D·D^(−1) = 1` with `D = f^2 − f·f` was CLOSED "under the assumption that D is nonzero". The library's normal form
  keeps a product of natural powers as written (`f^2` next to `f·f`; `(f + h)^2` is not opened), so THE zero judgment
  of a base (`jacopy.proof.result.library_reading`, which the definedness gate, the step definedness, the record check
  and the typing ask) read such a base as symbolic. It now reads the base's normal form with a new judge,
  `jacopy.proof.kernel.scalar_polynomial`: every natural power is bound to the product it is, the polynomial is
  expanded and its monomials collected, with every other node a defined function (`X(f)`, `ι_X a`, `f^(−1)`) as an
  opaque indeterminate. A normal form that is the zero polynomial is zero, a constant polynomial is that number:
  `(f^2 − f·f)^(−1)`, `((f + h)^2 − f^2 − 2fh − h^2)^(−1)`, `(X(f·f·f) − 3f^2·X(f))^(−1)` (a zero the product rule
  produces) make a goal INVALID, the reason reads "THE library's normal form of it is the zero polynomial in its
  atoms"; `((f + h)^2 − f^2 − 2fh − h^2 − 1)^(1/2)` is the even root of `−1`. The same zero born in the middle of a
  chain (a caller's rule `g := f·f`) stops the chain (RESIDUAL), through the step definedness.
- The judge's class is stated: a product of functions only (an operator composition `f·X − X·f` or a wedge of forms
  is no answer); an atom that THE order judgment does not let move (`NonCommuting`) is expanded in the free
  associative algebra (`p^2 − p·p` is zero, `p·q − q·p` is not); an atom must be a value (THE prove gate lets
  `a = a` run); it never calls a polynomial "nonzero"; over 4096 monomials it gives no answer and the base keeps
  the recorded condition "b is nonzero" as before. Ordinary denominators (`f^(−1)·f = 1`, `X(f^(−1))`,
  `(f^2 + 1)^(−1)`) close as before, under the recorded condition.
- `tests/test_ksag_f26mek_k5_scalar_polynomial.py` (the judge, an independent numerical evaluation of every
  constant it reads, the gate, three name sets) and `tests/test_ksag_f26mek_k5_nonzero_denominators.py` (48 true
  identities with nonzero denominators over the tangent, a Poisson and a Nambu engine keep closing).

### Fixed (K-SAG F26-MEK, item 3: the alternating canonical order reaches every edge, so a verdict no longer depends on the names)

- The canonical ordering pass of `simplify` (`jacopy.algorithms.normalize_alternating.normalize_alternating`) put the
  arguments of an alternating evaluation (`ω(Y, X) → −ω(X, Y)`, a wedge's factors) in canonical order only where the
  evaluation was a child of a node. Below a slot of an operator (the operand of `ι_X`, `L_X`, `ρ`, a sharp `π♯` /
  `Π♯`, a bracket `[X, Y]_VF`, a metric value, a torsion or curvature argument, ...: 68 of the 96 edges of the
  library's node classes) it was left as written, and an orientation pair there cancelled only when the spelling a
  proof produced happened to be the canonical one, which the names decide. The compatibility check
  `prove_fi_collapses_twisted_compat` (`H(U, R(η, μ)) = 0` under the fundamental identity) closed with the 1-forms
  named `eta mu` and stopped on the residual `H(U, Y, Π(d(Π(a, b))) + Π(d(Π(b, a))))` with the same forms named
  `b a`. The pass now walks one edge definition, the node field contract's (`jacopy.core.fields.edges`, rebuilt with
  `jacopy.core.fields.rebuild`): children and slots alike. Reference fields, a node of opaque identity and a binder's
  bound marker are no edges and are not entered, as before; nothing but an alternating (or declared symmetric)
  evaluation and a wedge is reordered, so a symmetric pairing `g(v, u)`, an ordered pair `D_Φ(v, u)` or a bracket
  `[Y, X]_VF` keeps its written order. A node none of whose edges changes is no longer rebuilt.
- `tests/test_f26_mek_alternating_every_edge.py` holds the contract: every edge of every library node class is
  reached, the same proposition gives the same verdict under four name sets (an order-reversing one included), and
  nothing that does not alternate is swapped.

### Breaking (K-SAG Phase 2.6, lane T fix round 9: a position below a frame's base is refused when the node is built)

- `jacopy.frame("e").field(0)` — a field, a coframe field, a connection or anholonomy coefficient, an inverse-metric
  component at a position below the frame's `index_base` — is refused when it is built on a frame whose rank is not
  declared too, by the same clause and message as on a frame of declared rank
  (`0 is not an index of the frame 'e', whose indices are the positions from 1 on (index_base=1, rank not declared);
  declare another first position with frame(..., index_base=…)`). Before, the node was built and every statement
  about it stayed open without a word. A user who counts from 0 declares `frame("e", index_base=0)`. A Kronecker
  delta carries no frame and is built as before; under a sum over the frame it is simply not contracted there.

### Fixed (K-SAG Phase 2.6, lane T fix round 9: a cited claim is judged from its record where it is cited)

- A theorem whose claim carries a label requirement (`Σ_{s∈e} δ^s_c = 1` proved for a free `c`: "c is an index of
  the frame e") no longer fired by citation: the firing gate tried every rule on a fresh name, and a citation matches
  its claim exactly. Where `c` is free this was a regression of this round (the citation alone closed the statement
  before it); under `Σ_{c∈e}` the citation alone never fired. A citation is not code to try on another name: it uses
  one recorded equality. `TheoremDefinition.recorded_equality()` gives the gate what the claim was established under,
  read off the theorem's own chain by the kernel's replay (`ChainShape.claim`), and the gate asks the one scope check
  of it (`jacopy.core.index.usable`), as the replay does of a recorded step; the trial match is kept for the
  variables outside the claim and for every other rule.
- Cited where `c` is free, the requirement is taken and listed by the citing result; cited under a sum over `c`
  whose range lies inside the requirement's range, it is discharged; under a sum ranging elsewhere (another bundle's
  frame, another index base, positions the frame does not have, the unrestricted range) the citation does not fire;
  a claim that is a fact about one name (some step of its chain states no requirement of it) is not cited under a
  sum over that name; a citation whose result would bring a bound name into the site is refused as before.
  `docs/howto/algebraic-operations.md` shows the three cases with an engine that holds only the citation.

### Fixed (K-SAG Phase 2.6, lane T fix round 9: a position of a frame of undeclared rank is an index under a requirement)

- `Σ_{s∈e} δ^s_2 e_s = e_2` on `jacopy.frame("e")` (a frame of `TM`: no rank declared) holds exactly when the frame
  has a position 2, that is when its rank is at least `2 − index_base + 1`. The round's first answer was "unknown",
  which left every such statement open: measured on the index table, a user who writes integer labels on a frame of
  undeclared rank lost 32 true rows. The membership judgment now answers "in" under that REQUIREMENT, as it does for
  a free index name: the step records it, the result lists
  `index: 2 is an index of the frame e of TM: its rank, which is not declared, is at least 2 (index_base=1)` under
  `requires` and is not "assumption-free", and a replay or a citation carries it to the result that uses it. Several
  positions give several requirements.
- Nothing else moves: a position below the frame's base is in no frame; on a frame of declared rank a position is
  decided (in or out, nothing required; out of range it is refused when the node is built); a frame of declared
  rank is another frame than the one of undeclared rank with the same name (a frame's identity holds its bundle,
  the bundle's its rank), so a requirement about one is never used on the other.

### Fixed (K-SAG Phase 2.6, lane T fix round 9: one restoration for every node; small items)

- Every node is restored (pickle, copy) by one method, `Expr.__setstate__`: the saved fields are set, a library node
  that lacks a field its class declares is refused by name ("saved by an earlier version of the library, which did
  not record …" instead of an `AttributeError` later, inside `hash` or `repr`), and the node is asked what its
  constructor asks (`_restored`). The central `InverseMetric` and the package's `InverseMetricComponent` are judged
  by their constructors again (an inverse metric on another bundle than its metric's, saved by a version that built
  it, loaded whole); the frame-carrying nodes are asked the position check; the opaque algebroid nodes keep their
  refusal on the tangent algebroid, and a subclass of one gets that refusal, not a `KeyError`. A caller's node
  class is restored as before.
- A frame, a frame field or a frame coefficient saved before frames declared an index base reads as base 0, the
  base its writer counted from: its integer indices keep their meaning, and it is another frame than today's
  default (base 1) frame of the same name. It is never re-read under the new default.
- `e_cartan_second_sides(..., projector=None)` is refused: with `projected_d=True` it stated `d(∇)` for `d̂(∇)`
  without a word.
- The default anchor name is read from one constant (`DEFAULT_ANCHOR`) at the four sites of
  `central/algebroid/context.py` that spelled it.
- Docs: three printed outputs that the library no longer prints are corrected, with the sentences around them
  (`docs/tutorials/algebroids.md`: a citation with `allow_legacy=True` is `UNVERIFIED`, not `CLOSED`;
  `docs/howto/running-proofs.md`: the budget example runs out at 1 step, not 2;
  `docs/tutorials/first-proof.md`: the two summaries, and "assumption-free" for a result that lists that `h` is a
  function). `docs/check_examples.py --outputs` passes on every page.

### Fixed (K-SAG Phase 2.6, lane T fix round 9: the refusal on TM names the path that works; texts)

- `algebroid(name, TM, anchor_name="σ")` is still refused, and the refusal no longer says "the library cannot
  express" it: the `algebroid()` constructor does not build a second anchor on a tangent bundle, but the calculus of
  such a bracket is expressible, and the message names it first:
  `BracketCalculus(name, anchor=…, bracket=…, bundle=TM)` (with `IntrinsicDDefinition(calculus, registry)` on a
  tangent engine), then the abstract structure on a `Bundle`. `docs/howto/algebroids.md` shows both.
- "An identity-anchored algebroid on TM is the tangent algebroid": a theorem where the bracket is an anchor
  morphism (`pre-leibniz`, `pre-courant` declare it; right Leibniz with Jacobi, `leibniz` and `lie`, implies it),
  the library's convention where it is not (`almost-leibniz`, `local`, `almost-courant`, `metric`). The earlier
  wording "from the level `pre-leibniz` up" read `LEVELS` as a chain, which it is not.
- The derived context of the tangent algebroid is the tangent algebroid again because on TM the locality operator
  is forced to vanish (`L(df, X, Y) = 0` and the differentials span `T*M`); the earlier entry gave "a Lie
  algebroid's locality operator vanishes" as the reason, which for a non-surjective anchor is a choice, not a
  consequence.
- `derived_algebroid(..., name=…)`: the name is part of the identity, as every algebroid's name is (the docstring
  and `docs/howto/metric-affine.md` called it a display name). Its refusals no longer name an audit round, name
  `e_connection` by its module, and a call that binds with something that is no connection is told so instead of
  being called an earlier call; likewise `inverse_metric_component(g, "e", a, b)` (a frame's name where the frame
  goes) is told what `fr` must be.
- `Antisymmetric` on a metric, and every declaration the object's own type contradicts, is refused with the
  contradiction alone; the sentence "A declaration no judge reads would be lost" stays on the refusals it is true
  of.

### Fixed (K-SAG Phase 2.6, lane T fix round 9: a stored registry and engine work in another process)

- A `PropertyRegistry` pickled in one process and loaded in another answered "nothing declared" for every
  expression it held: `reg.lookup(f, Graded)` gave an empty declaration, a correct proof was refused with "declare
  it" for a declared `f`, and an engine stored with its registry left its own goals `RESIDUAL`. The registry files
  declarations under their property class in a table keyed by `id(class)` (so that no class's `__eq__` decides a
  lookup), and that table was pickled with the saving process's addresses as keys. The tables now pickle their
  entries and are filed again where they are loaded (`_ClassTable.__reduce__`, `_ExprTable.__reduce__`); a registry
  pickle written by an earlier version is filed again on load too (`__setstate__`). Inside one process nothing
  changes.

### Fixed (K-SAG Phase 2.6, lane T fix round 9: a free label's range is a requirement; one scope check)

- `Σ_{s∈e} δ^s_c t(s) = t(c)` holds for the indices `c` of the frame `e`. For a free `c` the library takes `c` to
  be one (the free-index convention), and now says so: the result lists `index: c is an index of the frame e …`
  under `requires` and no longer prints "assumption-free" (new assumption kind `index`). A position of a frame of
  known rank, a label an explicit range lists and a label bound in the claim itself need no requirement.
- The requirement travels with the proof. A step records what it was established under
  (`ProofStep.registry_facts`: `jacopy.core.index.IndexRequirement` records, next to the registry answers): the
  convention above, and, for a step made under a sum over `c`, "`c` takes its values in that sum's range". They
  survive a whole-expression restatement, a reversal, a copy and a pickle of the step.
- One judgment decides where a step, a chain or a theorem may be used (`jacopy.core.index.usable`, asked by the
  engine's firing gate, the chain replay — for a step that restates the whole expression too —, the
  whole-expression wrapper and a citation): a sum over `c` at the site must range inside the requirement's range
  (containment, not identity: a chain proved for a free `c` certifies the statement under `Σ_{c∈e}` again); a
  `c` free at the site must be assumable — only the convention is — and the requirement goes on to the result; a
  variable the site binds that the step has no requirement for is a capture; a firing whose output brings a bound
  variable into a site that does not mention it is a capture.
- Gate r9 findings closed by it: a step made under `Σ_{c∈(1,2)}` was sliced out of its chain and certified
  `Σ_{s∈(1,2)} δ^s_c = 1` for a free `c`, and a theorem built from it closed that false statement on every path;
  a lemma proved for a free `c` (`f g = Σ_{s∈e} δ^s_c f g`) was cited under `Σ_{c∈h}` over another bundle's frame
  (`3 f g = 2 f g`); a dummy name bound twice over two ranges lost three proof paths (the replay tested the
  shadowed outer binder too); a legitimate chain replayed under a binder inside its range was `UNVERIFIED`.
- Removed: `ProofStep.scope`, `core.binding.made_under`, `enclosing_range`, `set_enclosing`, `reset_enclosing`,
  `enclosing_scope`, `scope_of`, `iter_sites(scopes=…)` (`iter_sites(binders=True)` yields the enclosing binder
  nodes). An engine run inside a firing keeps that firing's scope.

### Breaking (K-SAG Phase 2.6, lane T fix round 9: index labels and summation ranges are typed)

- **An integer index is a position, and a frame's positions start at its `index_base`, which is 1 by default.**
  `jacopy.frame("e", bundle=B)` on a bundle of rank `n` holds the positions `1 … n`; declare another first position
  with `jacopy.frame("e", bundle=B, index_base=0)` (`coframe` alike; `Frame.dual()` keeps it). Before, positions were
  `0 … n−1`. `ComponentInput(fr, dim=n)` and the model checker (`jacopy.oracle`) enumerate the same positions.
  Migration: write `1 … n` (`data.set_gamma(1, 1, 2, f)` for the old `("0", "0", "1")`), or declare
  `index_base=0` on the frame.
- A field or component of a frame of known rank at a position the frame does not have is refused when it is built
  (`e.field(3)` on rank 2, `connection_coefficient`, `connection_form`, `inverse_metric_component`,
  `anholonomy_coefficient`, `nonmetricity_form`, `tilde_anholonomy_coefficient`, `Frame.pairing`, the setters of
  `ComponentInput`): `ValueError`, naming the frame's positions and its `index_base`. A Kronecker delta carries no
  frame; its labels are judged where a sum over a range meets them.
- `index_base` is part of a frame's identity, and of every node built on the frame (frame and coframe fields,
  `γ`, `Γ`, `ω`, `g^{ab}`, `Q_ab`, `γ̃`): two frames of one name and bundle with different bases are two frames.
- `1`, `"1"` and `Integer(1)` are one label (the position 1); `-1` is the position −1. A spelling that looks like a
  number without being the canonical decimal of an integer (`"01"`, `"+1"`, `" 1"`, `"1.0"`, `"²"`) is refused, and
  so is a value that is no label (`True`, `1.0`, a tuple). The dummy of a sum is a name: `IndexedSum(FrameIndex("2"),
  …)` is refused (an integer is a constant, a sum binds a variable).
- An explicit range (a tuple, a frozenset, a Python `range`) is the set of labels its elements name: an element that
  is no label is refused when the sum is built, and so is a repeated label however it is written (`(1, "1")`,
  `frozenset({1, "1"})`, `(Integer(1), 1)`). The stored range holds the canonical values (`("1", Integer(2))` is
  stored and compared as `(1, 2)`).
- On a frame whose rank is not declared a position from the base on is an index under a requirement the result
  lists (see "a position of a frame of undeclared rank" above; this entry first said such a position was neither in
  nor out and the sum stayed as written). A position below the base is in no frame.

### Fixed (K-SAG Phase 2.6, lane T fix round 9: one membership judgment)

- "Is this label in this range", "is this range inside that one" and "is this range empty" are answered in one
  module, `jacopy.core.index` (`member`, `subset`, `empty`, three-valued: in / out / unknown), from the typed label
  (`IndexLabel`: a position or a name) and the typed range (the unrestricted range `None`, a frame or coframe with
  its rank and index base, an explicit set of labels). The readers that judged a label by its spelling are removed
  (`indexed_rules.range_holds`, `range_within`, `_listed`, `_free_label_in`, `_empty_range`).
- Gate r9 findings closed by it: a negative integer was read as a symbolic name, hence as an index of every frame
  (`Σ_{s∈e} δ^s_{-1} = 1` closed on a frame of rank 2; the position −1 is in no frame); an explicit range whose
  elements were `Integer`, `FrameIndex` or `True` was read as empty, so `Σ_{s∈(Integer(1), Integer(2))} c = 0`
  closed (the range is `(1, 2)`; `True` is refused); `frozenset({1, "1"})` passed the repeated-label refusal.
- The inverse-metric contraction `Σ_s g^{as} g(e_s, e_c) = δ^a_c` asks the same judgment as the Kronecker
  contraction: `a` and `c` are indices of the component's frame, and the sum runs over exactly that frame's index
  set — the frame, a frame or coframe with the same index set, or an explicit range listing every position of a
  frame of known rank (`Σ_{s∈(1,2,3)} g^{1s} g(e_s, e_3) = δ^1_3` on rank 3 closes; over `(1, 2)` it does not).
- A dummy name bound twice (`Σ_{c∈(1,2,3)} Σ_{c∈(1,2)} Σ_{s∈(1,2)} δ^s_c`): the engine's capture guard renamed the
  shadowed outer binder too and the inner contraction stopped firing; the innermost binder of a name is the one
  that binds it (`jacopy.core.index.Scope`), and the scope of a site is set by the firing gate itself, at a site no
  binder encloses too.

### Fixed (K-SAG Phase 2.6, lane T fix round 8: small items)

- `inverse_metric_component(g, fr, first, second)`, `inverse_metric_component_named(...)` and
  `InverseMetricComponent(...)` require `second` again (round 7 refused the old call through a fake default
  `second=None`, which the signatures advertised and which named the old call for calls that were not it). The
  old-call message is given to the old call only (`jacopy.core.old_call.refuses_old_call`), a coframe where the
  frame goes has its own message, a forgotten second index gets Python's own error.
- The refusal of `Antisymmetric` on a metric points to the right object (a 2-form, `jacopy.forms(name, degree=2)`).

### Fixed (K-SAG Phase 2.6, lane T fix round 8: on TM a refusal hits only what the library cannot express)

- Round 7 refused every structure on a tangent bundle other than the tangent algebroid, the derived context of the
  tangent algebroid included. That context is the tangent algebroid again (on TM the locality operator is forced
  to vanish, so `[u,v]^∇ = [u,v]`), and `d(∇)f = df` on `E = TM` no longer could be stated. It is built again:
  `derived_algebroid(tangent_algebroid(), connection)` has the identity anchor, the Lie bracket and `d(∇) = d`.
- "The anchor is the identity" is one judgment, `anchor_expressible` (the identity anchor of TM is written by the
  default `anchor_name`; any other name, `"id"` included, is refused), and the refusal says what the library cannot
  do: it cannot express another anchor on TM (`(TM, 0, 0)` exists mathematically); such a structure is built on a
  `Bundle` (the class, not a `TangentBundle`), with advice that builds (for an algebroid named `TM` it advises
  another name, since the tangent calculus name is reserved).
- The texts say what is mathematics and what is the library's convention: an identity-anchored algebroid on TM is
  the tangent algebroid by a theorem where its bracket is an anchor morphism, and by convention where it is not
  (fix round 9 corrected the wording "from the level `pre-leibniz` up"); such an algebroid
  behaves as the tangent algebroid and keeps its name in its identity (`algebroid("A", TM) != tangent_algebroid()`,
  with the same nodes).
- The opaque nodes of a tangent carrier that the structure's methods never build (`AlgebroidBracket`,
  `CoboundaryForm`, `EMetric`, `MetricSharp`, as `AnchoredVF` before) are refused at
  construction and on restore; a derived structure on another bundle than its base's is refused (since item 1).

### Fixed (K-SAG Phase 2.6, lane T fix round 8: a restored algebroid passes its constructor's judgment)

- Pickle and copy restore a slotted object without `__init__`. An algebroid on `TM` with anchor σ pickled by the
  round-7 library (where the constructor accepted it) came back on this version and closed `T.act(X, f) = X(f)`
  (false for σ = 0) on every path, and the legitimate `algebroid("E")` from the same pickle lost `==`, `hash` and
  `repr` (the carrier fields added in round 7 were missing). `AlgebroidCarrier.__setstate__` now fills the fields an
  older version did not save with today's defaults (no base, connection or projector) and runs the constructor on
  the result: what today's constructor refuses is refused on load with the same message, what it accepts comes back
  whole. The anchor node on the tangent algebroid, which the constructor refuses, is refused on restore as well
  (`core.expr.restore_slots`, `state_slots`).

### Fixed (K-SAG Phase 2.6, lane T fix round 8: range membership is read from the binder and the rank)

- Round 7 read the membership of a label in a summation range from the label's spelling: a frame "held every label",
  so on `TangentBundle(dim=1)` (one position) `Σ_s (δ^s_1 + δ^s_2) = 2` closed, and a label bound by an OUTER sum
  over a frame of another bundle was contracted (`Σ_{c∈h} Σ_{s∈e} δ^s_c = Σ_{c∈h} 1`, false when rank h > rank e),
  while `Σ_{c∈(1,2)} Σ_{s∈(1,2)} δ^s_c = Σ_{c∈(1,2)} 1` (true) no longer closed. `range_holds` now asks the
  label's binder first: the engine's site traversal records the binders enclosing a site
  (`core.binding.enclosing_range`), and a bound label is in a range when its binder's whole range is (the same
  frame, a frame or coframe of the same bundle, a listed subset); a frame of another bundle decides nothing (the
  sum stays as written: a δ between two bundles' indices is a component of a bundle map). A free integer label is
  a position of a frame of known rank when it is one of its positions `0 … rank−1` (the positions `ComponentInput`
  and the model checker enumerate); a free symbolic label is an index of the frame (the free-index convention). A
  proof step records the binders it was made under (`ProofStep.scope`), and the chain replay substitutes it under a
  binder that captures one of its free labels only when it was made under that binder: a step proved for a free
  `c` no longer certifies the statement under `Σ_{c∈h}`.
- A range is a set of labels: a tuple that repeats a label is refused when the sum is built; `range(n)` is built as
  the tuple of its positions (`range(0)` is the empty range); `None` is the unbounded range (every label is in it,
  it is not known to be finite). An explicit range is shown (`Σ_s∈(1,2)`, `Σ_s∈()`, LaTeX `\sum_{s \in (1,2)}`),
  and the linearity rule's name says that the empty sum is 0.

### Fixed (K-SAG Phase 2.6, lane T fix round 8: the inverse-metric contraction keeps a derivative between its factors)

- `Σ_s g^{as}·X·g_{sb}` is the operator `f ↦ Σ_s g^{as} X(g_{sb} f)`: the vector field X written between the two
  factors differentiates `g_{sb}`. `MetricInverseContractionDefinition` took the two factors out of the product
  wherever they stood and put `δ^a_b` in front, dropping `Σ_s g^{as} X(g_{sb})` (on the real line with
  `g_11 = exp(x)` and `X = ∂_x`, it closed `1 = 0`). Two factors are now brought together only when every factor
  between them acts by multiplication (a function that may be passed: the pull judgment,
  `indexed_rules.multiplies_between`); adjacent factors and a function between them contract as before.

### Breaking (K-SAG Phase 2.6, lane T fix round 8: the derived context carries its connection)

- The bracket of the derived context `E^∇` is `[u,v]_E − Σ_s L(e^s, ∇_{e_s}u, v)`: it depends on the connection ∇
  (and the projected one on the locality projector 𝒫 as well), but the context recorded only its base, and the
  connection was chosen when the engine was built. Two connections C and D of one algebroid met in one node
  `[u,v]_{A^∇}`: a bridge proved under C and cited under D, or the two one-step transcripts joined, closed
  `mod_C[u,v] = mod_D[u,v]` with no requirement (over a point with `L(e*,e,e) = e`, `C_e e = 0`, `D_e e = e` the
  two sides are 0 and −e). The connection and the projector are now identity fields of the derived context
  (`AlgebroidCarrier.derivation` is the connection, `.projector` the projector; `Algebroid(..., base=,
  derivation=, projector=)`), checked once at construction: the context lives on its base's bundle with its base's
  anchor, its connection is a connection of the base and its projector a locality projector of the base.
  `derived_engine`, `e_cartan_engine` and the bracket bridge refuse a connection, a projector or a frame that is not
  the context's own (a frame of another bundle included), and "is this a derived context of `A`" is read from the
  context itself, so `derived_algebroid(A, C, name="custom")` gets its own bridge (before: refused by its engine).
- Signature: `derived_algebroid(base, connection, *, projector=None, name=None)`. The old calls
  `derived_algebroid(base)` and `derived_algebroid(base, projected=True)` are refused with a `TypeError` saying what
  to write; nothing is built from them. Migration: `derived_algebroid(E)` → `derived_algebroid(E, nabla)` with the
  E-connection `nabla` given to `derived_engine`; `derived_algebroid(E, projected=True)` →
  `derived_algebroid(E, nabla, projector=P)`. The default display name names the connection (`E^∇` for a
  connection named `∇`). `e_cartan_first_sides(..., projected_d=True)` takes the projector (`projector=`).

### Fixed (K-SAG Phase 2.6, lane T fix round 7: the derived context carries its base)

- `derived_algebroid(B)` (the context `E^∇` whose anchor and bracket are defined from `B`'s) was
  `algebroid(f"{B.name}^∇", B.bundle)`: the derived contexts of two bases of one name and bundle (anchors `ρ` and
  `σ`), and a caller's own `algebroid("A^∇", E)`, were one structure, so the engine built for `A` closed
  `derived_algebroid(B).act(u, f) = A.act(u, f)` and `derived_algebroid(B).bracket(u, v) = modified_bracket(A, ...)`
  with no requirement. The derived context now records its base (the base's carrier) and the construction
  (`AlgebroidCarrier.base`, `.derivation`; `Algebroid(..., base=, derivation=)`), every node it builds (anchor,
  bracket, coboundary, calculus operators, its E-connection) carries them, and its anchor is the base's. A copy with
  other declarations keeps the base (`Algebroid.declaring`). The connection is still chosen when the engine is built.

### Breaking (K-SAG Phase 2.6, lane T fix round 7: an algebroid on TM is the tangent algebroid, or it is refused)

- Every algebroid on a tangent bundle was built as the tangent algebroid (anchor the identity, bracket the Lie
  bracket) and `anchor_name` was dropped silently: for `algebroid("A", TM, anchor_name="σ")`, `σ(X) = X`,
  `[X, Y]_A = [X, Y]`, `⟨Df, X⟩ = X(f)`, antisymmetry and Jacobi closed with no requirement, although
  `(TM, σ, [·,·]_σ)` with `σ ≠ id` is a legitimate algebroid (e.g. `(TM, 0, 0)`). The library cannot express it on
  `TM`; the constructor now refuses another anchor on a tangent bundle (`TM` or a dimension-tagged `TangentBundle`),
  and so a derived context of an algebroid on `TM`, with a `ValueError` saying what to write
  (`tangent_algebroid()`, or the algebroid on a `Bundle` of another name). `AnchoredVF` is not built on the tangent
  algebroid (its anchor is the identity, `alg.anchor(X) is X`). An algebroid on a tangent bundle with the identity
  anchor is the tangent algebroid, whatever its name (documented). Migration: `algebroid("A", TM, anchor_name="σ")` →
  `algebroid("A", Bundle("A"), anchor_name="σ")`.

### Fixed (K-SAG Phase 2.6, lane T fix round 7: metric-affine checks and messages)

- The old call `inverse_metric_component(g, a, b)` (and `inverse_metric_component_named(name, a, b)`,
  `InverseMetricComponent(name, a, b)`) failed with Python's "missing argument 'second'"; it is refused with a
  `TypeError` that names the new signature `inverse_metric_component(g, fr, a, b)` (no compatibility layer: the
  frame cannot be guessed). A frame given by name where the `Frame` goes is refused the same way.
- The bundle checks live in the nodes: `InverseMetricComponent` (and so `inverse_metric_component_named`) refuses
  a frame of another bundle than the metric's, `NonMetricityForm` refuses a bundle off `TM` and three bundles that
  are not one `TM`, and `InverseMetric(name, bundle=B, metric=g)` refuses a bundle other than `g`'s (without
  `bundle`, it lives on `g`'s bundle).
- `NonMetricityForm.bundle` is the bundle the form lives on (the connection's: `Q_ab(v)` is evaluated on the
  directions of ∇); the metric's bundle is `NonMetricityForm.metric_bundle`, which `Metric.owns` reads.
- A metric is symmetric by definition: `Antisymmetric` declared on a metric (or an inverse metric) is refused
  (`ConflictingDeclarationError`), as `Vanishes` is.
- A component of the inverse metric on a frame other than `e` prints its frame (`g(f)^ab`, LaTeX `g_{(f)}^{ab}`),
  as `Γ(∇,f)^a_bc` does: the components on two frames no longer print alike.

### Fixed (K-SAG Phase 2.6, lane T fix round 7: zero and function coefficients of a valued form)

- `0·x = 0` holds in every module (a consequence of the module axioms: `0·x = (0+0)·x`), but the typed zero judgment had no slot for a tensor or a valued form: `0·T`,
  `0·β·u`, `0·(β·u)`, `β·0·u`, `0·β·P` did not reduce to `0`. The judgment (`ZERO_SLOTS`, one place) now has the
  slots `tensor` and `valued_form`: a product with a zero factor is the zero valued form when it is defined and THE
  typing reads it as a valued form. This also closes the regression `ι_X((β·v)·f) = ι_X(f·(β·v))` (its Leibniz term
  `ι_X(f)·(β·v)` was left as `0·β·v`).
- A function written after the value of a valued form stayed there: `α·u·f = f·α·u`, `α·β·P·f = f·(α∧β)·P` did not
  close, and the depth-3 right action `ι_X((β·(γ·P))·α) = (−1)^{pq+pr} ι_X(α·(β·(γ·P)))` with a multivector value
  closed only on the search path. In a product the typing reads as a valued form (an element of the `C∞(M)`-module
  `Ω(M; E)`), the normal form puts the function coefficients first, then the wedge of the forms, then the value; a
  function declared `NonCommuting` stays, the value is not moved past a form, and `X·f` (an operator) is unchanged.
  (Measured for section, multivector and tensor values; with a vector-field value `(a·Y)·f` is read through
  `Y·f`, the operator `Y∘f`, so a function written after a vector-field value is not moved — corrected in fix
  round 8 after gate r8 KT K-1.)
- Not closed (recorded, strict xfail): `ι_X` on an E-valued 0-form (`ι_X ι_Y(β·u) = 0`, `ι_X(f·u) = 0`) is INVALID,
  because the typing reads such a form as a section of `E`.

### Fixed (K-SAG Phase 2.6, lane T fix round 7: a finite sum reads its range)

- The Kronecker contraction `Σ_s δ^s_b t(s) → t(b)` substituted `b` whatever the summation range: over the explicit
  range `("1",)` it closed `Σ_s δ^s_2 = 1` (the only summand is `δ^1_2`, which the library keeps symbolic: two
  distinct labels may name one position; it is not 1), and over the empty range it closed the
  empty sum to `1`. It now contracts only when the range holds `b` (`indexed_rules.range_holds`: a frame holds every
  index label, an explicit tuple the labels it lists; a label a non-empty tuple does not list is left alone, since a
  name not listed may still denote a listed position). The sum over the empty range is `0`. (Corrected in fix round
  8: a frame of known rank holds its positions only, and a label bound by an enclosing sum is read from its binder.)

### Breaking (K-SAG Phase 2.6, lane T fix round 6b: an inverse-metric component carries its frame)

- `g^{ab} = g⁻¹(e^a, e^b)` is a component on a frame, and the components on two frames are two functions.
  `inverse_metric_component(g, a, b)` recorded no frame, so its defining contraction
  `Σ_s g^{as} g(e_s, e_c) = δ^a_c` read the same node as the component of whichever frame it was summed
  over: `Σ_s g^{as} g(e_s, e_c) = Σ_s g^{as} g(f_s, f_c)` closed for two frames `e`, `f`. The component now
  records its frame (name and bundle, as `connection_coefficient(conn, fr, ...)` does), the contraction fires
  only over the legs of that frame, and a frame of another bundle than the metric's is refused
  (`ValueError`). New signatures: `inverse_metric_component(g, fr, a, b)`,
  `inverse_metric_component_named(metric_name, frame_name, a, b, *, bundle=None, frame_bundle=None)`,
  `InverseMetricComponent(metric_name, frame_name, first, second, *, bundle=None, frame_bundle=None)`.
  Migration: pass the frame the component is taken on, `inverse_metric_component(g, a, b)` →
  `inverse_metric_component(g, fr, a, b)` (the frame you contract it with; `ricci_scalar(conn, fr, g)` and
  `prove_ricci_scalar_components` already pass theirs).

### Fixed (K-SAG Phase 2.6, lane T fix round 6b: a derived object holds every identity field of its parents)

- The non-metricity `Q(X, Y, Z)` of `(∇, g)` recorded the metric by its name and the connection's bundle: for a
  connection on `TM(dim=3)` the non-metricities of a metric on `TM` and of one on `TM(dim=3)` were one node, and the
  definition unfolded into the values of the connection's bundle. It records the metric's bundle
  (`NonMetricity(..., metric_bundle=...)`, `metric_bundle` property) and unfolds into the values of its own metric.
- The non-metricity 1-form `Q_ab(∇, g)` on a frame recorded its connection, metric and frame by name only and read
  every bundle as `TM`: forms of `TM` and `TM(dim=3)`, or of frames on `TM(dim=3)` and `TM(dim=2)`, were one node,
  and a metric on another bundle than `TM` was accepted with its bundle dropped
  (`⟨Q_ab(∇, g_E), X⟩ = ⟨Q_ab(∇, g_TM), X⟩` closed). It records the three bundles
  (`NonMetricityForm(..., connection_bundle=, metric_bundle=, frame_bundle=)`), and `nonmetricity_form` refuses a
  metric off `TM` and three bundles that are not one `TM` (`ValueError`).

### Breaking (K-SAG Phase 2.6, lane T: `AntiCommuting` removed; order relations of operators)

To anticommute is a relation between two objects in a given product, not a property of one, and a
parity is read from the degree alone. The per-object `AntiCommuting` declaration said two things at once
("anticommutes with the other marked factors" and "is an odd element"); they agree in an exterior
algebra but not under composition (an odd derivation `D` has `D∘D = ½[D, D]`, a derivation, not zero in
general). This changes what released code (0.1.0) may declare.

- `AntiCommuting` is refused on every declaration route (`declare`, `declare_for_class`,
  `declare_for_predicate`) with `ConflictingDeclarationError`, naming what to declare instead. The class
  stays importable.
- Operators trade places in a product (a composition) only by a relation of the two that the caller
  states, the caller's axiom: `reg.declare(AntiCommute(D, E))` (`D∘E = −E∘D`; `AntiCommute(D, D)`:
  `D∘D = 0`), `reg.declare(Commute(D, E))`, `reg.declare(Commutator(D, E), Vanishes())` (the sign
  `(−1)^{|D||E|}` read from the degrees; refused when their parity is not decided) and the shorthand
  `reg.declare_anticommuting(D, E, F)` (every pair and every square, each its own record). A relation
  is accepted between two abstract operator atoms or an abstract one and a library operator (`d`,
  `ι_X`, `L_X`, a vector field); it is refused between two library operators (what their composition is
  follows from the library's own rules; for two vector fields `X∘Y − Y∘X` is the Lie bracket `[X, Y]`, whose
  vanishing is a consistent hypothesis with no relation spelling yet), between an operator and a form or a
  function (`[D, a∧] = (Da)∧`: state `D(a) = 0`),
  between two values and on a composite operator. It holds inside a longer product (`E·D·D = 0`,
  `F·D·E = −D·E·F`). A verdict that uses it carries `caller axiom: D∘E = −E∘D` in its `requires` on
  every proof path; `reg.retract(AntiCommute(D, E))` withdraws it (only the relation it names: a relation
  of the pair with the other sign stays). The relation closes in its commutator spelling too:
  `Commutator(D, E) = 0` closes when the relation's sign is the commutator's `(−1)^{|D||E|}`, with the
  axiom in `requires`; a relation of the other sign leaves it open. It is stored as an `OrderRelation`
  on the key `Commutator(D, E)`, hidden by `axioms()` like any other declaration.
- No square is an order relation, and an operator spelling of a square gets the verdict of its applied
  spelling: `Act(d * d, f) = 0` closes on a function as `d(d(f)) = 0` does, `Act(ι_X * ι_X, ω) = 0` on a form of a
  concrete degree as `ι_X(ι_X(ω)) = 0` does. `d·d = 0` as an operator identity (and `d·d·ι_X`, `d**2`, …)
  is the cited theorem `d² = 0`: it closes, like `d(d(ω)) = 0` on a form, only with
  `DSquaredZeroDefinition` registered on the engine, and the proof lists it among `theorems_cited`.
  `ι_X·ι_X = 0` as an operator identity has no rule and stays open. No other square closes.
- `GradedCommutative` (a per-object Koszul sign marker) was removed too: the Koszul sign rule is a law of
  the product of a graded algebra, not a property of one element (forms satisfy it under `∧`, multivectors
  under `∧`; for the mixed product of a multivector and a form no swap is certified, see below; an operator
  composition never has it). Declared on a 1-form `a` and a 3-vector `V`, it signed their mixed product,
  `a * V = -(V * a)`, while the library's own evaluations close `(a * V)(X) = a(X) * V = (V * a)(X)`: together
  `V = -V`. It is refused on every declaration route with `ConflictingDeclarationError`, naming what to
  declare instead; the class stays importable. `Graded(k)` on a plain symbol makes it an element of degree k
  of a graded-commutative algebra, so two such symbols swap with the Koszul sign of their `Graded` degrees;
  declare `NonCommuting` on a graded symbol of an algebra that is not graded commutative (Clifford
  generators, matrix-valued forms). For a multivector next to a form no swap of their product is certified,
  and its factors keep their order: three standard structures give three laws (multivector-valued forms,
  unsigned; the graded tensor product, signed; the Clifford algebra of `T ⊕ T*`, neither), none canonical; the
  library's evaluation of the product (`(a * V)(X) = a(X) * V`) is its evaluation rule. The requirement
  records `… has no GradedCommutative declared` are no longer produced (nothing reads the declaration).
- Migration of `GradedCommutative`: two values, `reg.declare(x, GradedCommutative())` → nothing (a form's
  degree gives the sign; a plain symbol declares `Graded(k)`); two operators → `reg.declare(AntiCommute(D,
  E))` / `reg.declare(Commute(D, E))`; a multivector and a form → no declaration states a sign of their
  product (none is canonical).
- Migration. A form: `reg.declare(a, AntiCommuting())` → nothing (a 1-form is odd by its degree), or
  `Graded(2*j + 1)` for a symbol of a symbolic odd degree; a form of a symbolic odd degree is built with
  `degree=2*j + 1` (a `Graded` declared on a form of another symbolic degree, `degree=k`, is an equation
  `k = 2j + 1` the verdict requires, not a parity: `bk ∧ cm = −cm ∧ bk` no longer closes for forms of degrees
  `k`, `m` whose oddness was stated only by `AntiCommuting`). A plain symbol: `reg.declare(theta,
  AntiCommuting())` → `reg.declare(theta, Graded(1))` (plus `NonCommuting()` for a graded algebra that is
  not graded commutative). An operator: `reg.declare(D, AntiCommuting())` → `reg.declare(AntiCommute(D, E))` for the pairs
  meant, `reg.declare(AntiCommute(D, D))` for `D∘D = 0`, or `reg.declare_anticommuting(D, E)`.
- Removed with the declaration: the parity reading of `AntiCommuting` (`kind.anticommuting_parity`,
  `parity_gradings`, `class_parity_gradings`), its integer parity conditions in the joint degree system,
  its forcing citations, the read-time parity contradictions it produced, and the wedge parity condition
  it added (`scalars.order_parities`). The joint integer check of the symbolic `Graded` declarations stays.

### Fixed (K-SAG Phase 2.6, lane T fix round 5)

- The interior product of a form times a bundle-valued (or multivector-valued) form, `ι_X(a * (c * u))`,
  contracts both form parts: `ι_X a * (c * u) + (−1)^p a * (ι_X c * u)` (p = |a|). The nested valued form was
  taken for the value and its term dropped, so for odd p and |c| `ι_X(a * (c * u)) = ι_X((c * u) * a)` closed,
  although `(c * u) * a = (−1)^{p|c|} a * (c * u)` in Ω(M; E) (and for an even p the dropped term made
  `ι_X(a * (c * u)) = ι_X a * (c * u)` close).
- The requirement of a plain symbol's `Graded(k)` declaration no longer adds "(typed a form of degree k:
  graded commutative)": it missed a caller's `Symbol` subclass, stood on a symbol also declared
  `NonCommuting` and named a form of negative degree. The assumption a Koszul swap of graded symbols rests
  on is the absence of `NonCommuting`, which the swap records of each factor (`p has no NonCommuting
  declared`).

### Fixed (K-SAG Phase 2.6, lane T fix round 6)

- A frame component is the pair (frame, index): `frame("e").field("1_2")` and `frame("e_1").field("2")`
  both print `e_1_2` and are two sections (`ι_u a = ι_v a` closed); the same for coframe components.
  `FrameField` / `CoframeField` compare by their frame's name and bundle and the index; the joined name
  only displays them.
- An inverse metric records the metric it inverts: `g.inverse("k")` and `h.inverse("k")` are two tensors
  (`g⁻¹(a, a) = h⁻¹(a, a)` closed). `InverseMetric(name, bundle=..., metric=...)`; an inverse metric declared
  by name alone (`metric=None`) is no longer equal to `g.inverse()` of the same name.
- A valued form written forms·value has the normal form (their wedge)·value: `a * (c * u)`, `a * c * u` and
  `(a ∧ c) * u` are one element (Ω(M; E) = Ω(M) ⊗ Γ(E), the tensor product over C∞(M); the value is not moved).
  So `ι_X(a * (c * u)) = (−1)^{pq} ι_X((c * u) * a)` (p = |a|, q = |c|) closes on every proof path for the
  degrees measured, p, q ∈ {1, 2, 3}, with a section of E or a trivector as the value; it closed only for
  p = q = 1, or by search. (A function coefficient, p = 0, closes since fix round 7.)

### Breaking (K-SAG Phase 2.6, lane T stage T0.0: one degree reading judge)

A node's degree is read in one place (`central/objects/kind.py`: `own_degree`, `declared_graded`,
`degree_reading`); a declaration that contradicts the node's own degree is refused
when it is made and, should it be there anyway, when it is read (no proof path closes a goal holding it).

- `Graded` is compared with the degree the node's type gives it on every node: a form, a p-vector and a
  vector field their degree; an operator atom its own degree (`d` 1, `L_X` 0, `ι_X` −1, `Derivation("D", k)`
  k); a compound operator or tensor the degree the degree law's graded law gives it from its parts (one
  source with `degree_of`: `[d, ι_X]` 0, `d·d` 2, `f·d` and `2·d` 1, `a ⊗ X` 1, `a ⊗ b` 2; an
  inhomogeneous sum such as `a + X` none); a tensor leaf (`Metric`, `InverseMetric`, `Tensor`) 0.
  `Graded(1)` on a metric, `Graded(0)` on `d`, `Graded(2)` on a caller's 1-form, `Graded(2)` on `f·d` are
  refused; a `Graded` on a node whose type gives it no degree and that carries Expr edges is refused.
- A library class whose instances carry a degree of their own (`Form`, `PVector`, every derivation class,
  `ConnectionCoefficient`, `KroneckerDelta`, `ConnectionForm`, `ExteriorDerivative`, ...) refuses
  `declare_for_class(cls, Graded(k))`: declare the degree on the instances.
- A symbolic `Graded(n)` on a leaf is read as an equation (`n = 1` for `d`), stated in the verdict's
  `requires` as a caller assumption. The equations of all a registry's degree declarations — every
  `Graded` whose difference with the node's own degree is symbolic — must have a common INTEGER solution, decided exactly (`Graded(n)` on a 1-form and on a
  2-form, `Graded(1 − 3m)` on a form of degree `3n`, `Graded(m)` on forms of degrees `2n` and `2k + 1` are
  refused). An equation with a product of degree variables (`Graded(1)` on a form of degree `n·m`) is not
  decided and is refused. The check runs on every declaration route, a caller's node and class included,
  and refuses the declaration that makes the system inconsistent; a reading judges only the part of the
  system its own variables touch. On a node with Expr edges a symbolic degree is accepted only when it is
  exactly the type's (`Graded(n)` on `an + bn`).
- A declaration on a library node with Expr edges whose operands changed after it was made (the node's
  type now gives another degree, or none) is refused when read.
- (The parity reading of `AntiCommuting` introduced at this stage is superseded: the declaration is
  removed, see the section above.)
- A signed swap of two product factors (by `GradedCommutative` or by the Koszul default) is admitted only
  where the type judge reads the product as one a signed swap may reorder: neither factor an operator (the
  wedge reading). An operator whose action the library knows (`d`, `ι`, `L`, a vector field, a typed
  derivation next to a form or a function) passes no factor with a sign, whatever is declared:
  `d·a = −a·d` and `D1·a = −a·D1` no longer close (`[d, a∧] = (da)∧`).
- A symbolic `Graded` on a caller's compound node (a `Wedge` subclass) is an equation of the joint degree
  system like any other.
- A goal left open names, in its reason, the caller predicates that raised on a node of the goal.
- A library property is accepted only on a subject shape some judgment reads (the unread-declaration
  guard): `Scalar` on an atom whose type is no function (a form, a vector field, an operator, a tensor)
  and on a compound; a slot symmetry (`Symmetric`, `Antisymmetric`, `SlotSymmetries`,
  `GradedAntisymmetric`) on a compound head; `Closed` on a node that is no form; `Poisson` on a node that
  is no bivector. The predicate route is judged where a matched node is read: a predicate that declares
  `Symmetric` on a wedge makes every goal holding a wedge RESIDUAL. A caller's predicate that raises on a
  node (`e.name` on a node without a name) does not match that node: its declaration is not used there, and
  a verdict that read the node states it in `requires`.
- `real_typing(branches)` belongs to the calling thread / context only (a context variable, part of every
  typing memo key) and refuses a branch whose signature is not marked real (`Interior`: its signature would
  turn the legacy-unknown `ι_{Df}` rows known).
- `judge(Typed(expr, slot=, degree=))` answers one question one way: the slot's own degree and `degree` are
  equations solved with the registry's (`Typed(an, slot="form", degree=1)` is the same `degree_equation` as
  `Typed(an, degree=1)`, no longer `ill_typed`; `Typed(hn, degree=2)` with `hn` declared `Graded(3)` is
  `ill_typed`); an operator's degree is its operator degree (`Typed(d, degree=1)` is typed).
- `show_equal` returns a `CertifiedChain` (a `ProofChain`) carrying the verdict's `requires`.
- A caller's `degree` property that raises while the goal is typed is reported as the caller's code
  failing ("the engine raised ..."), the boundary `prove`, `certify` and `show_equal` share.

### Breaking (K-SAG Phase 2.6: lanes O, C and the merge MERGE-F26-OC)

Fixes of the merge (MERGE-F26-OC fix round 1):

- A factor that holds a compound of an *opaque identity* (a caller class
  overriding `_key` or another identity read) is never moved, passed,
  signed or zeroed: the order judgment cannot read inside it, while the
  typing does. `f·KeyProd(u, g) = KeyProd(u, g)·f` with `u`
  `NonCommuting` is RESIDUAL. An opaque atom keeps its own declarations.
  The product sort's own entry gate for caller compounds is gone: the
  order judgment answers alone.
- A pairing reads form first in every spelling: in a registry,
  `⟨f·X, a⟩` is the same element as `⟨a, f·X⟩`, the head-slot pull no
  longer reads `f·X` as the head, and `ι̃_a V` builds `⟨a, V⟩`. A Leibniz
  split moves a factor past what the operator writes before its operand
  (`written_before_operand`; `ι̃_a` declares its form), so
  `ι̃_a(f2·X) = f2·⟨a, X⟩` is RESIDUAL for a `NonCommuting` `f2`.
- The research engine's wedge rules, the Bourbaki slot rules (`ι`, `l`,
  `ℒ^R`, `ℒ^Z`, `𝕃_{df}`) and the engine `d`-over-wedge Leibniz rule ask
  the order judgment: `a_n ∧ b = −b ∧ a_n` and `a_n ∧ (f·b) = f·(a_n ∧ b)`
  on the research engine, `𝕃_{df_2}(g·r) = g·𝕃_{df_2} r` and
  `ι_{X_n}(f·z) = f·ι_{X_n} z` are RESIDUAL; `(f_2·a) ∧ b = f_2·(a ∧ b)`
  closes on the research engine as on the tangent one.
- A result that stops at the gate (an `INVALID` or untyped goal) names the
  opaque nodes of the goal in `requires` too.

Fixes of the merge (MERGE-F26-OC fix round 2):

- `scalar_split` and `is_pullable_scalar` take a required keyword
  `passes`: the operands written outside the product, before its slot,
  that a pulled factor passes (`()` when it passes nothing). The split
  judges those passes with the order judgment it already asks inside the
  product. The new `slot_split` / `slot_pull_requirements` are the pull of
  a linear slot: a slot with nothing written before it leads, its leading
  functions are pulled in place. `ι_P(f_2·w) = f_2·ι_P w`,
  `ι(f_2·X, z) = f_2·ι(X, z)`, `L(f_2·Df, u, v) = f_2·L(Df, u, v)` and
  `g_E(f_2·u, v) = f_2·g_E(u, v)` close for a `NonCommuting` `f_2`.
- The algebroid (anchor, section maps, metric, inverse metric, locality,
  bracket ℝ-linearity, section coefficients), endomorphism, Bourbaki
  (`d`, `𝔻`, `ℒ^Z` laws, `ℒ^R` derivation, R-valued metric, `φ`/`χ`),
  general-twist `Ψ`, Courant identity (i) and connection-direction rules
  declare what their pulled factor passes: `L(Df, u_n, g·v) = g·L(Df, u_n, v)`
  and `L(Df_2, u, g·v) = g·L(Df_2, u, v)` are RESIDUAL.
- The Schouten-Nijenhuis wedge-Leibniz terms ask the order judgment for
  the wedge factor the bracket passes (a factor of conflicting
  declarations leaves the bracket unexpanded).
- An exception a caller's code raises inside the engine reaches `prove`,
  `certify` and `show_equal` through one boundary: a `RESIDUAL` "the
  engine raised …" (`show_equal` raises it as its `ProofFailure`).

The order of factors (lane O):

- One order judgment (`jacopy.central.calculus.scalars.order_judgment`,
  `order_movable`, `order_passable`) answers every question of the form
  "may these factors trade places" or "may this factor leave its slot".
  It is asked by the product sort, `Commutes`, the new `Movable`
  requirement, the scalar pull-out of every linear slot (leading factor
  included), the slot collection of `simplify`, the graded Leibniz rules
  (including those of the packages and the cited Bourbaki Leibniz
  theorems) and the oracle.
- A function that the caller also declares `NonCommuting` /
  `AntiCommuting` (conflicting declarations) is never moved, pulled out of
  a slot, passed by a graded derivation, or turned into a sign or a zero.
  The following are now RESIDUAL: `h·h = 0`, `h·f = f·h`, `h·dh = dh·h`,
  `d(h·h) = 2h·dh`, `d(h·k) = dh·k + h·dk`, `⟨a, h·X⟩ = h·a(X)`,
  `w(X, h·Y) = h·w(X,Y)`, `∇_{hX}Y = h∇_XY`, `[h·u, v]_E` and
  `f·h·f^(-1) = h`. An open goal names each conflicting factor together
  with its declarations, for example "a function (Graded(0)) also declared
  NonCommuting" or "a value of even degree also declared AntiCommuting".
- A `NonCommuting` node anywhere in a factor's tree forbids the move: a
  power's base, a slot, or an application (`X(f)·h = h·X(f)` with `f`
  NonCommuting is RESIDUAL). `AntiCommuting` gives `-1` only between two
  consistently odd factors. A lone `AntiCommuting` factor commutes only
  past a partner shown to have even degree.
- `AntiCommuting` on a graded value (a form, a multivector, a `Graded`
  element) is read against its degree. On an odd degree the sign is the
  degree law's. On an even degree the declaration conflicts with the
  degree, so the factor is never moved, signed or zeroed. On vector fields
  and operators it remains the caller's own statement.
- A factor pulled out of an evaluation slot passes what is written before
  that slot: the form of `⟨α, f·X⟩` and `ι_{f·X}α`, and the head and
  earlier slots of `ω(X, f·Y)`. A symmetric or alternating head is passed
  on its own. Slot-linearity rules declare this through `Movable` /
  `Commutes` requirements, including the multi-evaluation, interior,
  partial-evaluation, multivector-interior, metric and frame-pairing rules
  and the Poisson / Nambu sharp rules.
- `d(d(f)) = 0` is a definitional rule for functions only (derived
  without the rule it backs). `d(d(α))` for a 1-form stays open.
- The wedge normal form and the bare `canonicalize_by_symmetry` ask the
  order judgment. `w∧w` of an even-degree form is no longer zero, and a
  repeated factor of unknown parity is no longer a certain zero.
- Declaring `NonCommuting` / `AntiCommuting` / `Graded(k ≠ 0)` on a
  numeral (a library or caller `Integer` / `Rational`, or closed
  arithmetic of them) raises `ConflictingDeclarationError`, through both
  `declare` and `declare_for_class`.
- The oracle returns UNSUPPORTED (never AGREE) on a symbol, form,
  multivector or vector field declared `NonCommuting` / `AntiCommuting`.

Caller subclasses (lane C; see the trust model, "Trust model: caller
subclasses"):

- A caller subclass of a concrete library class (for example
  `class MyPower(Power)`) no longer enters any library rewrite on any path,
  the bare API included: rule firing, `canonicalize`, `simplify`,
  `sort_product`, `collect_terms`, `normalize_alternating` and
  `product_rule`. The node stays in its own class while its library
  children may be rewritten. `canonicalize(MyPower(f, −1)·f)` is no longer
  `1`. A caller operator that states no product rule of its own is not
  distributed over a sum.
- The rebuild methods of library nodes (`_rebuild`, `with_slots`,
  `with_*`) keep the caller's class, and a caller's own `_rebuild` is
  never called by the library.
- The type is inherited and the value is not. `kind_of(Act(MyOp, x))`,
  `MyPairing(a, 0)` and `MySum()` are not the zero. `has_typing_contract`
  gives a caller subclass the library class's contract.
- Caller numerals follow one policy: `MyInt(v)` stays a `MyInt` and is
  never the library's numeral. `MyInt(0)·f = 0`, `MyInt(0) + f = f` and
  `MyInt(1)·f = f` are now RESIDUAL.
- Identity is the library's structural key. A caller class that overrides
  the identity protocol (`_key`, `children`, … or an attribute hook) gives
  its nodes an opaque identity: such a node is equal only to itself, its
  edges are not read, and a result whose goal holds one names it in
  `requires` (kind `caller`). Judgments compare expressions with
  `trust.same_value`, never with a caller's `__eq__`. The registry, its
  facts and the trust caches key classes by identity. An ABC registration
  is not membership.
- `with_form_agreement` no longer swallows a library error, and
  `raised_in_callers_code` no longer counts third-party (site-packages)
  frames as the caller's.

### Breaking (K-SAG pilot P: lanes P1, P2 and the merge MERGE-PILOT)

- **`Power.exponent_class()` has two new classes**: `"irrational"` (a closed numeral exponent with no
  exact value, `2^(1/2)`) and `"undefined"` (`0^(−1)` as an exponent); `"symbolic"` now means an
  exponent holding a symbol. `Power.exponent_value()` reads every closed numeral spelling
  (`Sum(1, −2)`, `Product(−1, 1)`, `Neg(Power(2, −1))`) through `jacopy.core.numeral.numeral_value`.
- **`jacopy.proof.result._numeral_value` and `_power_condition` are gone**; `inverse_base_zero` is a
  wrapper of the new `library_reading` (the library normal form read as a numeral).
- **Recorded condition texts:** a power is judged once, by its value in any spelling. The prove gate
  refuses the even root / negative fractional power of a base that reads as a negative number
  (`(f − f − 1)^(1/2)`, `Neg(1/4)^(1/2)`) and the negative power of a zero in any exponent spelling
  (`0^(1 + −2)`); `0^(0·g) = 1`, `0^e = 1` for an exponent that is zero in any reading, and the odd root
  of any real base (`f^(1/3)`, `(−8)^(1/3) = −2`) are unconditional and record nothing (before: a wrong
  `e > 0` or `f > 0` record); a literal too large to write makes the reading `budget` (RESIDUAL), never
  an exception on the proof path.
- **Outside a proof, a rewrite may use generic conditions** (e.g. `k > 0`) that are not recorded; only
  prove/certify results carry recorded requirements. `admit(..., record=True)` is required for a
  conditional admission.

### Added (K-SAG pilot P)

- `jacopy.proof.judgment`: `Requirement` classes (`PowerDefined`, `Positive`, `Commutes`), `judge`,
  `admit`; `Definition.requirements` and `Rule.requires` declare what a rewrite needs, and the engine
  admits a rule only through `admit` (an undeclared or unrecognized requirement does not fire).
- `certify` judges every step's objects: an undefined intermediate object gives RESIDUAL "step k holds
  …", and their conditions are recorded in a `("pass", "step-definedness")` step.
- The canonical form folds `(b^m)^n` for an odd-denominator `n`, folds numeral powers exactly
  (`jacopy.core.numeral.literal_fits`, `writable`, `written`), and refuses to merge or regroup scalar
  powers past a `NonCommuting`/`AntiCommuting` factor; the product rule's power rule records the lowered
  power's condition and needs the base to commute with its derivative.
- `jacopy.oracle.pointwise` (pointwise values of a tree; not used by `check_equal`).
- `jacopy.central.objects.signature`: a declared signature language and checker for `Interior` and
  `MultivectorInterior`, run as a shadow of the existing typing (`JACOPY_SHADOW_TYPING=1` or
  `shadow_typing()`); the shadow only logs divergences and never changes a verdict.

### Breaking (K-SAG Phase 2.5 round 5: lanes C, D, B, Z, T, R and the merge MERGE-F25-6)

- **A caller's subclass of a concrete library node class keeps the typing, but library rules do not
  fire on it** (`jacopy.core.trust.library_node`, `EXTENSION_BASES`): register your own Definitions.
  This holds for the engine's rules and for the library rewrites outside it (the product rule's
  Leibniz / C∞-linearity: `M(f·g)` of a caller's `VectorField` subclass that states nothing stays
  inert). A caller's subclass of the Schouten-Nijenhuis bracket is unfolded by its own `expand`
  only, recorded as a `caller` requirement (lane C).
- **`ChiSec` / `PhiSec` require a `BourbakiAlgebroid` that declares `exact`** (B Definition 8.1; the
  splitting φ exists because (8.5) splits): on any other structure their construction raises
  `MissingDeclarationError`, and so do `exact_bourbaki_engine` and `severa_engine`. One structure has
  one splitting. `SplitAnchorDefinition`, `BLieREChiDirectionVanishes`, `DopViaChiDefinition`,
  `LSymbolViaChiDefinition` are declared rules (licence `exact`); their steps record "(8.5) exact"
  and "(8.6) φ is a right splitting of ρ". `BourbakiInvarianceDeclaration`, `TwistedFIDeclaration`,
  `PsiTwistedFIDeclaration` are declared rules (licences `bourbaki-invariance`,
  `("twisted-fundamental-identity", H)`, `("psi-twisted-fundamental-identity", ψ)`); their provers
  require the declaration (lane R).
- **E-connections are bound to their algebroid** (`Connection(..., algebroid=)`, `e_connection(alg)`;
  `CovariantOp`, `Torsion`, `Curvature`, `NonMetricity`, `ConnectionCoefficient`, `ConnectionForm`
  carry the structure in their identity): two algebroids on one bundle have different E-connections
  (a false CLOSED `∇^{E2}_u f = ρ_E(u)(f)` with E's engine is gone). Plain and TM connections are
  unchanged (lane R).
- **`Axiom914Declaration(bracket, quintet=)` / `bourbaki_engine(quintet=)`**: (9.14) is declared of
  one quintet and fires only on its Z-sections (lane R).
- **Theorem statements are qualified from the goal**: a record that proves an operator identity
  applied to one function says "[proved applied to the given function h]" (or, for a certified
  generic probe, "[applied to the certified generic probe h: the operator identity]") (lane R).
- **A zero is the zero of its computed type** (lane Z): `0·x` has exactly the type of `x` (kind,
  degree, bundle) and fits only where `x` fits — `⟨0·w, X⟩` of a 2-form, `π♯(0·μ)` of another
  bundle's form, `Π(0·a)`, `0∧u + X`, `0⊗u + X`, `[0, u]`, `T(0, u)`, `0(X·Y)`, `u(0)`,
  `d(0) + u`, `(0·a)(X)` are `INVALID`. The bare numeral is the zero of its slot's space (an open
  degree under `d`, `ι_X`, `ι_P`, `⋆` and as a wedge factor: `Kind.any_degree`); in the operator
  slot it is the zero operator (`0(f)` is the zero). `Wedge.make` keeps a numeral zero as a factor
  (no longer `0·rest`, lane D).
- **Tangent bundles of different declared dimensions in one goal make it `INVALID`**
  ("contradictory dimension declarations for M"; every tangent bundle is the TM of the one
  manifold M), on every entry (`prove`, `certify`, `show_equal`, a strategy's `prove`, a theorem
  record). Multi-operand typing unifies the operand bundles (`operand.unify_bundles`) and the value
  carries the most specific one: `w(X3, Y2)`, `[X3, Y2]`, `L_X3 a2`, `∇_X3 Y2` are ill-typed. A sum
  or a pairing with a section whose bundle is not shown (a bare-name `CourantD("C", f)`) beside a
  known bundle is `RESIDUAL` / unknown, never glued onto that bundle (lane B; pairing at the merge).
- **`M(X, a)` of a (1, 1) tensor is ill-typed**: a mixed tensor takes its covector slots first; a
  `Symmetric` / `Antisymmetric` / `GradedAntisymmetric` / `SlotSymmetries` declaration that trades a
  covector slot for a vector slot raises `ConflictingSlotDeclarationError` (a `MultiEvalSlotError`)
  (lane T, one conflict family at the merge).
- **Slot-symmetry declarations are judged by one conflict matrix** (`ConflictingDeclarationError`,
  `ConflictingSlotDeclarationError`): Symmetric, Antisymmetric, GradedAntisymmetric (by the
  arguments' degree parity), SlotSymmetries, alternation by class or typing, and the intrinsic
  symmetry of the library metric and its inverse (an antisymmetry declared on `metric("g")` is a
  named contradiction, merge). A compound node's `Graded` that contradicts its typing and a
  `Graded` that contradicts a form / p-vector / vector field's own degree are contradictions (lane D).
- **`PropertyRegistry.hides(expr, prop_classes)`** takes the property types the reader reads
  (required); `type_properties()` / `order_properties()` (lane D).
- **A pairing has one node**: a vector given beside a 1-form is stored 1-form first
  (`Pairing(X, a) == Pairing(a, X)`, displayed `⟨a, X⟩`); rules read pairing slots by role
  (`jacopy.core.pairing.pairing_roles`, one helper for the core and the packages) (lane T, merge).
- **`derivation_signature` refuses a sum the typing refuses**, typed zero summands included
  (`X + L_X`, `0·X + 0·d`, `ι_0 + ρ(0)` are no derivations) (lane D, merge).

### Fixed (K-SAG Phase 2.5 round 5)

- `AxiomSuite` certifies every probe through the generic-probe judge; a constant or declared probe
  raises `NonGenericProbeError`; the default probe is a fresh `ProbeFunction` (lane C).
- `kind_of`'s active memo is per thread: another thread's in-flight call can no longer answer, nor
  drop a registry read from a proof's record (lane C).
- Bourbaki splitting rules are scoped by the structure identity of the φ/χ node; a typed zero in a
  quintet slot has the type of its value (lane R).
- `π♯(0·μ_E)` is no longer the zero vector (lane Z); a graded Leibniz term `ι_V(f)·ω` is dropped as
  the zero of its own degree (lane Z).
- A partial evaluation of a valued form keeps its values and its arity; TM derivatives of an
  E-valued form are refused like those of an E-section; `D f` of a Courant algebroid is a section of
  its bundle; a bundle-less value is not shown to fit a tangent slot (lane T).
- The package pull-outs of the Poisson pairing, the Nambu sharp and the Koszul bracket are THE
  `scalar_split`: a function declared `NonCommuting` is never moved past a form (T5-D2, merge).
- The tilde calculus grades an application of any other operator by THE typing (`X(g)` is a tilde
  0-form), so `L̃_{df} d̃(X(g))` is no longer the ill-typed Koszul bracket `[df, d̃(X(g))]_π`; the
  tilde calculus-identity provers reach their cited Jacobi instance again (merge).
- The Koszul bracket's typing unifies both operands' bundles; a numeral head of a partial
  evaluation is the zero of the space its fixed values give it (merge).
- `LieDCommutationDefinition`'s foundational derivation no longer raises `TypeError`; package
  pairing rules read their slots by role; in a Lie algebroid `[f·u, v]_E = f[u,v]_E − ρ(v)(f)·u`
  closes; `DNumericHomogeneityDeclaration` is documented as the opt-in assumption it is (lane R).

### Added (K-SAG Phase 2.5 round 5)

- `ι_f x = f·x` along a 0-vector (`MultivectorInteriorLinearityDefinition` in `tangent_engine`);
  `π♯(0) = 0`, `ι̃_0 P = 0`, `0♭(u) = 0`, `[0, X] + Y = Y`, `0⊗X + Y = Y` close (zero table rows
  for the linear slots only; lane Z).
- `LieBracketZeroDefinition` and `WedgeEvalDefinition` in `tangent_engine`;
  `jacopy.proof.kernel.form_agreement.AgreementOnVectorFields` and `AgreementOnCovectors` (an open
  identity between two k-forms / two vector fields is proposed to agreement on generic probes;
  `extensionality.fresh_generic_form`); products of forms, wedge scalar prefixes and one-slot
  evaluations of 1-forms have one normal form; an acting commutator of library operators unfolds
  (lane D).
- `ValuedHeadEvaluationDefinition` (a valued form evaluates on its coefficients and carries its
  value) and `FormTensorValueDefinition` (`α ⊗ v → α·v` for a form written first and a value of
  E or TM; `v ⊗ α` is never rewritten) in the tangent and algebroid engines; a TM-valued p-form
  beside a tensor is the (1, p) tensor it is (`T + a·X` is a (1, 1) tensor,
  `(a·X)(β, Y) = β(X)·a(Y)`); a metric and its inverse are symmetric bilinear forms intrinsically;
  `Antisymmetric` / `GradedAntisymmetric` are read on typed (0, r) / (q, 0) tensors; nested
  evaluations and the Schouten square evaluation are certified alternating (lane T).
- `fresh_unclaimed_name(..., make=, avoid_names=)` avoids names a class or predicate declaration
  answers for (every fresh generic probe, the 1-form one included); the oracle realizes a
  value-position product of forms as their wedge (lane C).
- `jacopy.errors.ConflictingDeclarationError`, `ConflictingSlotDeclarationError` (lane D).

### Changed (K-SAG Phase 2.5 round 5)

- `modified_torsion` / `projected_curvature` accept a frame of any dimension flavour of the
  algebroid's TM; `a·X3 + X` is a TM(dim=3)-valued form (lane B).
- The tensor product keeps the written factor order; its slot convention is documented
  (`docs/reference/math-content-table.md`) (lane T, merge).
- `scripts/run_notebooks.py` refuses to run a `jacopy` imported from another tree.
- Tests: root-class scans for KS-9, KS-10, KS-11 and R-18 (their pending lists are empty); the
  slow-tier report does not judge runs traced by the affected-test map tool (lane C).
- Tests: the slow-tier timing ceilings are advisory (the 15 s per-test CPU ceiling, a `keep`
  line's ceiling, the 1000 test-s fast-suite total and the wall backstop are printed as `OVER` in
  the "slow tier" summary and never fail the run); the two-way `tests/slow_tier.txt` list check
  and the static-scanner rule still fail (`tests/test_slow_tier.py`).

### Changed (breaking): definedness is a property of the goal, not of the method

K-SAG Phase 2.5 round 5, lane P (findings F25G4 K4 S-1 / K2 S-1, K3a S-1 / K3b S-6, T2a M-2,
K2 M-1 / M-2 / K-1 / K-2 / K-3 / K-5, K3b M-1, K3d M-2, T2a K-3).

- **One zero judgment, inside the gate.** The zero test of an inverse's base
  (`jacopy.proof.result.inverse_base_zero`: the structural zero, then THE library's normal form of
  the base with the central tangent calculus and a fixed budget) sits inside `undefined_goal`, so
  `prove` (every method, every engine — `None`, an empty one, a caller's), `certify` (any chain),
  `show_equal`, a strategy's gated `prove` and a theorem record give ONE verdict: the inverse of
  `L_X f − X(f)` is `INVALID` everywhere (it closed through `certify` / `show_equal` before).
  `goal_gate`, `entry_gate` and `undefined_goal` lose their `zero_test` argument;
  `engine_zeros` and `engine_zero_test` are removed.
- **A non-natural power is an operation of the scalars** (`Power.exponent_class`). `f**-1`,
  `f**(1/2)` of a function are functions (no longer unknown); `a**-1`, `X**-1`, `u**-1`,
  `(a∧c)**-1`, `a**(1/2)`, `a**k` are type errors (`INVALID`; they closed with a meaningless
  "invertible" record before). The recorded condition follows the exponent: `b ≠ 0` for a
  negative integer, `b ≥ 0` for a real root, `b > 0` for a negative root or a symbolic
  exponent, `e > 0` for a symbolic power of a zero; `0**(1/2) = 0` is defined. `b**0` is typed
  only where `b·b` is (`(X + a)**0 = 1` is `INVALID`).
- `degree_of` and `wedge_factor_degree` raise `ValueError` for an ill-typed value (`X**-1`,
  `(X + a)∧c`, `[X + a, Y]`, `0·u + a`) instead of returning a degree.
- The canonical form merges powers of one scalar base when a non-natural exponent takes part
  (`f·f**-1 = 1`, `f**2·f**-1 = f`), folds `(b**m)**n = b**(m·n)` for an integer `n`, and
  `0**(p/q) = 0`; `product_rule` applies `D(b**e) = e·b**(e−1)·D(b)` for a numeral exponent of
  a function.
- A goal side that is an element of T(M) (`X + a`, `T + S`) is compared with the other side in
  T(M): `(X + a) − a = X`, `(a + g) − g = a`, `L_X(X + a) = L_X a`, `(a + g)(X) = a(X) + g(X)`
  close.
- `prove(..., engine=e)` without `registry=` proves in the engine's registry.
- The expand method normalizes `lhs − rhs` as one value (remaining budget) when the two sides'
  normal forms differ; a normal form 0 closes the goal with the chain `lhs − rhs → 0`
  (`[u,u]_E = ½ g⁻¹Dg(u,u)` in a metric algebroid; F25G4 K3d M-2).
- A numeral exponent is read by its value however it is spelled (`Power.exponent_value`:
  `0**Neg(1)` is the inverse of zero). A defined numeral power of a function coefficient is a
  coefficient (`0·h**-1` is the zero `0·h` is). The structural zero judgment answers a typed zero
  only where `kind_of` does not find the node ill-typed (the single zero rule).
- The prove gate answers only `RecursionError`, a `JacoPyError` and an exception a caller's code
  took part in (`result.raised_in_callers_code`) with a `RESIDUAL`; an exception raised by library
  code alone propagates.

### Changed (breaking): the opaque nodes of the generalized package are bound to their structure

An opaque node must know whose structure it is a datum of (K-SAG Phase 2.5 round 4, lane R
bq; findings T1 K-4 / T2b L2-4 and the Ψ identity).

- `PsiSec(psi, u)` / `PsiInvSec(psi, u)` (`jacopy.packages.generalized.general_twist`) take a
  REQUIRED `TwistMorphism` — the new structure object `TwistMorphism(alg, label="Ψ")`
  (`twist_morphism(alg)` is the canonical one), identified by the algebroid's carrier and its
  label (`identity_fields()`, `jacopy.core.trust.same_structure`). The morphism is part of
  the node's identity and survives `with_slots` and pickling; the value is a section of the
  morphism's bundle and `u` is typed as a section of THAT bundle (`Ψ(w_F)` of another
  algebroid's section is a type error: `INVALID`, no longer `CLOSED`). `Ψ⁻¹Ψ = id` fires only
  for one morphism: `Ψ_A⁻¹Ψ_B u` is not rewritten. `twisted_metric(alg, u, v)` and
  `twisted_d(alg, r)` take the algebroid; every builder accepts `psi=` (default the
  algebroid's canonical twist; a morphism of another algebroid is refused).
- `BourbakiAlgebroid(name, bundle, *, anchor_name, declare, quintet)` (an `Algebroid`
  subclass, `jacopy.packages.generalized.bourbaki_precalculus` / re-exported from
  `bourbaki_structure`) is a Bourbaki algebroid WITH its quintet `(R, Z)`
  (`BourbakiPreCalculus`, now a structure object with `R`, `Z`, `identity_fields()`, `==`).
  `bourbaki_structure_context(name, *, declare=(), quintet=None)` and
  `exact_bourbaki_context(name, *, quintet=None)` return it (default quintet
  `BourbakiPreCalculus()`); the quintet ENTERS the structural identity (`identity_fields()`,
  `==`, `same_algebroid`): two Bourbaki structures on one carrier with different quintets share
  no node and no rule. `with_declarations` and `stripped()` keep the quintet.
- `BMetric(alg, u, v)`, `BDop(alg, r)`, `BSymbolL(alg, f, r)`, `BLieRE(alg, u, r)`
  (`bourbaki_structure`) and `PhiSec(alg, U)`, `ChiSec(alg, z)` (`bourbaki_exact`) take their
  `BourbakiAlgebroid` first (REQUIRED; a name, a carrier, `None` or a plain `Algebroid` is a
  `TypeError`). Carrier and quintet are part of the node's identity (declarations are
  hypotheses: the declaration-stripped copy owns the same nodes); section slots are typed as
  sections of THAT algebroid's bundle, R-slots as R-sections of ITS quintet, `χ`'s slot as a
  Z-section of ITS quintet, through `kind_of` — the node-class tables (`_PART_NODES["E"]`, the
  `BMetric`/`BLieRE` entries of `"R"`) are gone. A `g`-value carries its R
  (`kind_of(BMetric(alg, u, v)).bundle == alg.R`). `ℒ^R_{ρ_E(u_F)} …` with a section of another
  algebroid and `g(χ_E z_{B2}, χ_E y_B)` with Z-sections of two quintets are `INVALID`.
  `BourbakiInvarianceDeclaration`, `BLieREDerivationDefinition`, `BLieREChiDirectionVanishes`,
  `SplitAnchorDefinition`, `LieZDefinitionRule`, `SymPartChiSwapDeclaration`,
  `DopViaChiDefinition`, `Iota99Definition`, `IsotropyDeclaration`, `LSymbolViaChiDefinition`
  and `PhiIsotropyDeclaration` fire only on their own structure's nodes (two structures on one
  bundle do not share rules); the ones without a structure argument gained an optional `alg`.
- The scoped splitting rules of `bourbaki_exact` (`SplitAnchorDefinition`,
  `LieZDefinitionRule`, `SymPartChiSwapDeclaration`, and the newly scoped ones) accept an
  `Algebroid` or `None` only: a bare-name scope raises `TypeError` instead of staying inert.

### Changed (breaking): one `prove`, one proof kernel

There is one proof entry and one place a verdict is built.

- `jacopy.prove` (the same function as `jacopy.proof.prove` and
  `jacopy.proof.result.prove`) is
  `prove(lhs, rhs=Zero, *, engine=None, method="expand", prefer=None, oracle=None,
  registry=None, max_steps=1024, generality=…, owner=None, simplify_normal_forms=True)`
  and always returns a `ProofResult`; the transcript is `result.chain`, and
  `result.require()` returns it or raises `ProofFailure`. `method` chooses who proposes the
  chain: `"expand"` (normalize both sides and compare; the former `result.prove`),
  `"search"` (`SearchStrategy(prefer=prefer)`) or any `Strategy` instance.
- THE proof kernel `jacopy.proof.result.certify` builds every `CLOSED` result: the goal
  typing gate (`goal_gate`), then the replay of the proposed chain against the goal.
  Constructing a `CLOSED` `ProofResult` anywhere else raises. `ProofResult.from_chain`,
  `ProofResult.from_theorem`, `Theorem.with_structural_requires` / `chain_replayed`,
  `show_equal`, `prove_operator_equation`, `prove_jacobi`, `prove_equivalence` and
  `VanishingCondition.holds` reach it.
- New status `UNVERIFIED`: a chain that reaches its goal but cannot be replayed (a
  hand-built or narrative step, an engine subclass's unminted step, a step that does not
  follow from the previous one, a cited record that is itself not replayed —
  `allow_legacy=True` carries it). It is not a proof (`result.closed` is false). Results
  that were `CLOSED` with a `legacy` / `unreplayed` requirement are now `UNVERIFIED`.
- Every `Strategy` subclass's `prove` (a caller's own included) runs behind the goal gate
  automatically; `SearchStrategy` did not (F25G T1 S-1: `⟨dg, h⟩ = h·g` closed by search).
- An operator equation is typed applied to its generators: the gate checks `op(g)` on each
  generator (`goal_gate(..., on=generators)`), so `L_X = X` on functions is well typed again.
- The engine boundary: a rule whose `matches` / `rewrite` raises is not applied at that
  site and the verdict's `reason` names it; an exception raised while `prove` runs is a
  `RESIDUAL` with its reason; a strategy's `prove` raises only `ProofFailure`; no prove
  entry lets an exception escape.
- The model oracle runs in the kernel on every chain that reaches its goal (`CLOSED` and
  `UNVERIFIED`); strategies no longer call it themselves.
- `ExpansionEngine.expand` raises `jacopy.errors.ExpansionBudgetExceeded` (a `ProofFailure` and
  still a `RuntimeError`) when it runs out of steps; the proof entry reports it as `BUDGET`.
- Every `prove_*` builder of `jacopy.central` and `jacopy.packages` is a `@prover` and returns a
  `ProofResult` — one per component claim when a builder states several (a vector and a form
  component …); `.theorem` / `.lemmas` carry the records it makes (formerly `(chain, theorem)` /
  `(chain, [theorems])`). A builder that reaches its claim only through a narrative step it writes
  by hand is declared `@prover(unverified="…")` and returns `UNVERIFIED`; a builder that does not
  close returns its `RESIDUAL` result (pre-kernel refusals — wrong arguments, a missing
  declaration — still raise). Components get their own theorems, named `<name>_c<i>`.
- `ExplicitAssumption(..., source=...)` carries the literature source onto its step.
- `Theorem.with_structural_requires(registry)` types the record's claim in `registry`
  (default: the current proof context's registry, else the declarations the record itself
  depends on); a claim the gate refuses is an `unreplayed` record.
- `docs/check_examples.py` has `--keep-going` and `-j N`.

Migration:

| Before | After |
|---|---|
| `jacopy.prove(lhs, rhs, registry=r, engine=e)` (a `ProofChain`) | `jacopy.prove(lhs, rhs, registry=r, engine=e, method=ExpandAndSimplify()).require()` |
| `jacopy.prove(lhs, rhs, ..., prefer="shortest")` | `jacopy.prove(lhs, rhs, ..., method="search", prefer="shortest").chain` |
| `jacopy.prove(lhs, rhs, ..., prefer=p, max_depth=6)` | `jacopy.prove(lhs, rhs, ..., method=SearchStrategy(prefer=p, max_depth=6))` |
| `from jacopy.proof.search import prove` | `from jacopy.proof import prove` |
| `jacopy.proof.result.prove(engine, lhs, rhs, ...)` | `jacopy.prove(lhs, rhs, engine=engine, ...)` |
| `show_equal(lhs, rhs, strategy=s)` | unchanged (the sealed chain or `ProofFailure`); the non-raising form is `jacopy.prove(lhs, rhs, method=s)` |
| `prove_operator_equation(...)`, `prove_jacobi(...)`, `prove_equivalence(...)` (a `ProofChain`, raising `ProofFailure`) | the same call returns a `ProofResult`; `.require()` gives the old chain-or-raise |
| `ProofResult(goal=..., status="CLOSED", ...)` | not allowed: `ProofResult.from_chain(chain, goal, registry=r)` |
| `ProofResult.from_chain(chain, goal)` | add `registry=` (the goal's registry; default: the proof context's) |
| `Theorem(...).with_structural_requires()` | `Theorem(...).with_structural_requires(registry)` |
| `chain = prove_X(...)` (a package builder) | `prove_X(...).require()` (CLOSED) or `prove_X(...).chain` (UNVERIFIED); `res.status` says which |
| `chain, thm = prove_X(...)` | `res = prove_X(...); chain, thm = res.require(), res.theorem` |
| `chain, used = prove_X(...)` | `res = prove_X(...); chain, used = res.require(), res.lemmas` |
| `c1, c2 = prove_X(...)` (component chains) | `r1, r2 = prove_X(...)` (one `ProofResult` per component) |
| `with pytest.raises(ProofFailure): prove_X(...)` for a goal that does not close | `prove_X(...).status == "RESIDUAL"` (or `.require()` inside the `raises`) |
| `except RuntimeError` around `ExpansionEngine.expand` | unchanged (`ExpansionBudgetExceeded` is a `RuntimeError`) |
| `result.closed` on a result citing an unreplayed record via `allow_legacy=True` | `result.status == "UNVERIFIED"` |

### Changed (breaking): every proof step is an equality; a verdict has no truth value

- A proof step is a licensed equality `before = after`. `prove` (method `"expand"`) no longer
  records the difference of two normal forms as a step: `prove(2*g, g)` closed through such a
  step ("residual: lhs − rhs") and is `RESIDUAL` again. The difference is the result's
  `residual`; the right-hand side's normalization and the simplification of the difference
  are side computations. `certify(..., residual=...)` takes that report (it is never read for
  the verdict).
- `bool(ProofResult)` raises `TypeError`: a verdict has five statuses and no truth value. Ask
  `result.closed`, `result.status` or `result.require()`.
- The goal gate is inside the engine boundary: a goal whose typing raises (an expression too
  deep for the recursive judgments, a strategy's `gate_generators` that raises) is a
  `RESIDUAL` naming the exception, on every prove entry and in the kernel; it no longer
  escapes. New `jacopy.proof.result.entry_gate`.
- `show_equal`, `prove_jacobi`, `prove_equivalence` and `AgreementOnGenerators(sub_strategy=)`
  accept only a `Strategy` instance (`ValueError` otherwise), as `prove(method=)` does
  (`jacopy.proof.strategies.check_strategy`).
- `research.AxiomSuite`: a component's status is the proof kernel's verdict (`certify` on the
  recorded normalization): `CLOSED`, `UNVERIFIED`, `RESIDUAL`, `BUDGET` or `INVALID`
  (`FAILED` for a check that raised). `CheckResult.result` carries the `ProofResult` and
  `CheckResult.requires` its assumptions; a `CheckResult` with a sealed status and no
  `result` raises. A Leibniz–Jacobi component that does not close reports the kernel's
  status instead of `FAILED`.
- `metric_affine.prove_fundamental_theorem_components` proves (3.44) itself (`K∇` named on
  the right-hand side) and derives the E-Koszul components from `K∇`'s declaration; its
  `requires` lists the two hypotheses (`K∇` E-Koszul, `L = 0`). It previously proved the goal
  with the components already substituted.

Migration:

| Before | After |
|---|---|
| `if prove(...):` / `assert prove(...)` | `if prove(...).closed:` / `prove(...).require()` |
| `bool(result)` | `result.closed` |
| `show_equal(..., strategy=obj)` with an object that is not a `Strategy` | subclass `Strategy` |
| `report.results[i].status == "FAILED"` for a Leibniz–Jacobi component that did not close | `not report.results[i].closed` (the status is the kernel's) |
| `CheckResult(axiom, component, "CLOSED", seconds)` | build it from a kernel verdict: `CheckResult(..., res.status, ..., result=res)` |

### Changed (breaking): positive typing

- **Typing (`kind_of`)** answers by position and refuses known-wrong operands: `X·f` (a vector
  field with a function behind it) is the composition X∘f, an operator, not `f·X`; `X·Y` is an
  operator; a 1-vector is a vector in a sum; a zero `0·x` joins a sum only within one graded
  algebra; a section of a bundle other than TM acting on a function (`u(f)`, `[u,f]_SN`,
  `∇_u f` on TM), a vector field acting on a form or a section, a form or bivector in operator
  position, an operator or tensor in an SN bracket or a wedge are `mismatch` (the prove gate
  calls such goals `INVALID`, also in an operator equation applied on generators). Musical and
  endomorphism images carry their bundle; a slot of one named bundle takes only a value shown
  to be of it.
- **Caller classes:** `user_declared_kind` reads only what the caller's own class states; an
  attribute inherited from a library class is no user declaration (new `core.trust.user_stated`,
  `library_value`). A caller's subclass of a library class that states nothing is typed by its
  library class; `requires` no longer lists inherited attributes.
- **simplify:** `x − x → 0` and `x^0 → 1` only for a value the prove gate admits
  (`canonicalize.is_value`): no mismatch anywhere below, no untyped typed node
  (`⟨T,X⟩ − ⟨T,X⟩` with `T` undeclared stays); a bare undeclared symbol still cancels.
  `kind.is_ill_typed(x)` is `kind_of(x).kind == "mismatch"`.
- **Rules fire only on typed sites** (`proof.kernel.extensionality.typed_site`): an engine-level
  `expand` without a registry types nothing; pass the registry to the engine builder. Rule
  constructors take `registry=`: `LieBracketActionDefinition`, `HeadSumDefinition`,
  `SlotNegDefinition`, `OperatorSlotAdditivityDefinition`, `PairingArgSplitDefinition`,
  `BracketBilinearityDefinition`, `MetricSymmetryDefinition`, `MetricSharpEvaluationDefinition`,
  `CoboundaryPairingDefinition`, `OwnerResolutionDefinition`, the algebroid declarations,
  `PoissonBracketDefinition`, `SymplecticHamiltonianDefinition`, `SNBivectorGeneralEvalDefinition`,
  `CourantInvarianceDeclaration`, `BourbakiInvarianceDeclaration`,
  `LocalityProjectorAbsorptionDefinition`, `MetricValueSymmetryDefinition`;
  `LocalityProjector.rules(registry=None)`. A cited theorem whose proof used such a rule records
  the operands' declarations: cite it in their registry (`registry_context(reg)` or an engine
  built with `registry=`).
- **BracketCalculus** takes `bundle=` (the bundle it differentiates along) and `skew_source=`
  (why the bracket is skew); a bare `skew=True` without a source is recorded as the caller's
  assumption; `belongs_to` refuses a same-named calculus' `d` of another alternation.
  `algebroid_calculus` types `d_E` and `L^E`.
- Bare-name algebroid nodes resolve only to a node that types against the engine's structure;
  `Act(u, f)` for an A-section in the Bourbaki quintet is written `ρ_A(u)(f)`; new rule
  `SectionCoefficientOrderDefinition` (`u·f = f·u` for algebroid sections).
- `prove_abstract_double_*`: the vector component is an equation of E-sections (no `(…)(f)`).

Migration:

| Before | After |
|---|---|
| `MultivectorInterior(X·h)` | state `multivector_degree=` (`X·h` is no multivector) |
| `ExteriorDerivative(name, skew=True)` | build it from a `BracketCalculus(..., skew=True, skew_source=...)`, or accept the recorded caller assumption |
| `rule.matches(...)` outside an engine | pass `registry=` to the rule |

### Changed (breaking): structure declarations are recorded

- A structure declaration read off an object is recorded (`jacopy.core.trust.rely_on`). The `d`
  of `C.with_declarations("antisymmetric")` is alternating because `C` declares antisymmetry; a
  goal closed through that alternation (by `simplify`, an empty engine or `C`'s own engine)
  carries `C`'s antisymmetry requirement (`declared` + `structure`), the same record on every
  path. A theorem built from such a proof is citable only where that rule is registered.
- `BracketCalculus` takes `right_leibniz_source` beside `skew_source`; both are typed sources
  (`Licence`, `ConstructionFact`). A calculus built with `skew=True` / `right_leibniz=True` and no
  library source (or a text source) is the caller's claim, recorded as a `caller` assumption
  where a decision uses it (previously the right-Leibniz flag and a text `skew_source` were used
  silently). Callers that passed a string `skew_source` get a `caller` record instead of a silent
  fact: pass nothing, or declare the property on a structure.
- The identity of `d` and `L_X` includes why their bracket is skew / right-Leibniz: a bare-flag
  `d` is not equal to the `d` of a structure-declared or by-construction skew bracket of the same
  name.
- `SkewSwapCompositeDefinition` is licensed by the `antisymmetric` declaration: its steps record
  `declared` + `structure` (was `hypothesis`).
- A locality projector rule records its algebroid's `regular` declaration.

### Changed (breaking): a calculus is identified by its structure and its maps

- `BracketCalculus` takes `structure=` (an `Algebroid`, `PoissonStructure` or
  `NambuPoissonStructure`); `algebroid_calculus`, `tilde_calculus` and `lichnerowicz_calculus`
  pass it. The identity of a calculus (and of its `d` and `L_X`) is its name, bundle, anchor,
  bracket, grading hooks and structure, not its name. The `d_E` / `L^E` of two algebroids called
  `"E"` with another anchor or bundle are different operators, and equations between them no
  longer close by identification. A declared copy of one algebroid keeps the same operators
  (`d_E` differs only in its alternation). A library function or a library structure's method
  compares by value; a function you write (a lambda included) compares as that object: build
  equal calculi from the same maps. A calculus naming `structure=A` with maps other than A's is
  not A's calculus.
- `belongs_to(op, calculus)` compares identities. An ownerless `ExteriorDerivative(name)` is
  never equal to the `d` of a structure's calculus of that name.
- The intrinsic `d` / `L` rules and `TensorLieEvalDefinition` of a structure's calculus are owned
  by the structure. Their steps record it, and registering another same-named structure's
  calculus rule in an engine raises `AmbiguousOwnerError`.
- New `jacopy.central.calculus.bracket_calculus.CalculusHook`: a library callable of a
  structure's calculus, identified by its function and structure (the tilde and Lichnerowicz
  calculi use it).
- `tilde_multivector_degree(calculus, expr, registry)` takes the tilde calculus or its
  `PoissonStructure`: `tilde_multivector_degree("tilde-π", e, reg)` →
  `tilde_multivector_degree(P, e, reg)`.
- The model oracle keys every atom by its identity (class, name, degree, bundle). It answers
  `UNSUPPORTED` for owners that share a name but differ in bundle, anchor or multivector, for two
  different bivectors under one name, and for a calculus operator of a structure it does not
  model (it previously used whichever owner came first). A tilde / Lichnerowicz operator is
  modeled from its own structure's bivector.
- `repr(Algebroid)` shows a non-default anchor (`Algebroid('E', bundle=Bundle('E'), anchor='σ')`).

### Changed (breaking): slots are typed positively (tilde, Bourbaki quintet, zeros)

- **Typing (`kind_of`).** These are now `mismatch`, and the prove gate calls such goals `INVALID`:
  - the tilde and Lichnerowicz operators type their slots by their calculus' own hooks:
    `L̃_X f` (X a vector field), `d̃α` (α a 1-form), `⟨d̃f, X⟩`, `(d̃X)(α, Y)`;
  - `ι̃_ω V` types its 1-form and its multivector;
  - a form (the zero form `0·a` included) in a Schouten–Nijenhuis slot;
  - a wedge, product or bracket of values over two different known bundles;
  - the TM `d` of a vector / multivector / tensor / operator;
  - `m̃` of a vector;
  - `ι_P α` with P and α over different bundles.

  `L̃_α f` and an evaluation of a calculus form on its sections are typed as functions.
- **A calculus that names no bundle is typed by its own hooks.** Its sections are what its
  `section_test` admits (by default the vector fields of M). With a bare
  `BracketCalculus(..., skew=True)` that names no bundle, an E-section `u` is no section of the
  calculus: `(d m)(u, u) = 0` is `INVALID` (it closed before, as a recorded caller
  assumption). Pass `bundle=E.bundle` to type the calculus along E and the identity closes
  again.
- **Bourbaki.** `BourbakiPreCalculus` bundles are `RBundle` / `ZBundle` (new classes in
  `bourbaki_precalculus`). Every quintet / structure / exact node types its slots by part:
  - `χ` takes a Z-section, `d`/`l` an R-section, the metric E-sections;
  - `ι_U z` is an R-section and `d r` a Z-section of the same quintet.

  Migration: build Z/R sections with `B.z_sections` / `B.r_sections` (a vector field, a function
  or a section of another bundle in those slots is `INVALID`). `χ(d k)` with a function `k`
  becomes `χ(d r)` with an R-section `r`.
- **`MappedSection` / `Derivator` / `Predator`** type their sections against the map's source
  bundle.
- **`typed_from_operands`** accepts a verdict function `(x, registry) -> "ok"|"unknown"|"mismatch"`
  as a slot.
- **`simplify`** absorbs a library node linear in a zero operand (`ι_0`, `L_0`, `[X, 0]_VF`,
  `ρ(0)`) through the typed structural zero.
- **`scalar_split`** never moves a factor that is also declared `NonCommuting` /
  `AntiCommuting`: `a·f2 = f2·a` for `f2` declared both a function and `NonCommuting` is
  `RESIDUAL`, and its reason names the conflicting declarations.
- **Rules.** Every library rule's `matches` asks `typed_site` after its shape test (the shape
  test is `_matches_shape`); so do `ProjectorAbsorbsExactFormsDefinition`,
  `SlotZeroDefinition` and the intrinsic `d` / `L` of a calculus that names no bundle (a tilde,
  Lichnerowicz or caller calculus: an undeclared operand no longer unrolls). Calling
  `rule.matches(...)` outside a proof needs the registry: build the rule with `registry=` or
  call it inside `registry_context(reg)`.

Migration:

| Before | After |
|---|---|
| `BracketCalculus(name, anchor=..., bracket=..., skew=True)` used on E-sections | add `bundle=E.bundle` |
| `χ(d k)`, `k` a function | `χ(d r)`, `r` from `B.r_sections(...)` |
| `rule.matches(e)` outside a proof | `rule.matches(e)` inside `registry_context(reg)`, or the rule built with `registry=` |

### Changed (breaking): a calculus source speaks only for what it is about

- **A by-construction fact names its claim and every map it rests on.** A `ConstructionFact`
  now names its claim (`"antisymmetric"`, `"right-leibniz"`): skewness is bound to the bracket,
  right Leibniz to the anchor and the bracket. A `BracketCalculus` that borrows a library fact
  with another anchor (for example `CARTAN_TM.right_leibniz_source` with the anchor `2X`),
  another bracket or for another claim no longer splits `L_X(fY)` silently: the split is
  recorded as a caller assumption, like a bare `right_leibniz=True`.
- **A structure's declaration licenses only that structure's own calculus.**
  `Licence(C, "antisymmetric")` as `skew_source` makes `d` alternating by `C`'s declaration only
  when the calculus is `algebroid_calculus(C)` (every identity field equal) and the flag is the
  claim. For any other calculus it is your claim, recorded as a caller assumption (previously
  recorded as `C`'s declaration).
- `jacopy.core.trust.rely_on(source, of, subject, statement, *, claim=None)` and
  `source_kind(source, of, claim=None)`: `of` is the object the claim is about (the calculus,
  or the structure), no longer the bracket callable. `ConstructionFact(statement, claim,
  subjects)` and `holds_for(subjects, claim)` replace `ConstructionFact(statement, subject)` and
  `holds_for(subject)`.
- `ProjectorAbsorbsExactFormsDefinition` (`P(dg) = dg`) fires only on the TM exterior
  derivative, no longer on the `d` of a tilde or algebroid calculus.
- A function whose module is not a file of the installed package is never a library function
  (the same check as for library classes), even when its module is registered under a
  `jacopy.` name.
- The Lichnerowicz calculus grades only its OWN `d_θ` / `L̃` (THE owner test `belongs_to`): the
  `d` of a calculus that names the same Nambu structure with other maps is not raised in its
  degree. Its form-degree hook carries the calculus' registry, like its section test.

Added: `jacopy.core.trust.is_library_definition`; `BracketCalculus.fact_subjects`,
`is_object_of`, `source_kind_of`; `jacopy.central.calculus.bracket_calculus.SKEW_CLAIM`,
`RIGHT_LEIBNIZ_CLAIM`.

Migration:

| Before | After |
|---|---|
| `ConstructionFact(statement, subject)` / `fact.holds_for(subject)` | `ConstructionFact(statement, claim, subjects)` / `fact.holds_for(subjects, claim)` |
| `rely_on(source, bracket, subject, statement)` | `rely_on(source, calculus, subject, statement, claim=...)` |
| a calculus borrowing `CARTAN_TM.right_leibniz_source` with its own anchor | pass `identity_anchor` (the library's map) or accept the recorded caller assumption |

### Changed: the oracle, `simplify` and reasons (K-SAG F25 round 3 merge)

- The model oracle realizes the Schouten–Nijenhuis bracket on multivectors only: a form
  operand, its zero multiple `0·a` included, is outside its domain (`UNSUPPORTED`,
  `"SN[on form]"`). `check_equal([0·a, Z]_SN, 0)` was `AGREE` (the zero form was read as the
  function 0).
- `simplify` on an expression nested too deeply for its recursive passes raises
  `jacopy.errors.ExpressionDepthError` (a `JacoPyError` and still a `RecursionError`) instead of
  a bare `RecursionError`. The prove entries report such a goal `RESIDUAL`, as before.
- A `RESIDUAL` / `BUDGET` verdict names a goal's conflicting declarations (a factor declared
  both a function and `NonCommuting` / `AntiCommuting`).

### Changed (breaking): every value is typed; no degree is read from an arity (K-SAG F25 lane T4)

- **No degree is read from the arity of an evaluation any more.** A form of symbolic degree k
  evaluated on n vectors is a (k - n)-form. A goal whose slot fit depends on an equation in k
  (the Palais expansion of `(dh)(X, Y)` puts the (k - 1)-form `h(Y)` in the function slot of X)
  is `INVALID`, and the reason names the equation and the declaration that would type it
  ("declare h with degree 1 to prove it"). The record "caller assumption: h is a p-form (degree
  read from the evaluation arity)" is gone; the Palais and intrinsic Lie-derivative rules fire
  on a concrete degree only. Slot insertion `(i_X h)(Y) = h(X, Y)` closes at every degree
  without a record. A class stating `wedge_degree` is still read (and recorded) as the caller's
  declaration.
- **No value is opaque to the prove gate any more** (the "leaves are typed" exemption is
  retired). An untyped composite (a caller's operator that declares no output kind or degree)
  in a typed slot makes the goal `RESIDUAL` ("declares no output kind or degree").
- **A symbol that declares only a slot symmetry** (`Antisymmetric`, `Symmetric`,
  `SlotSymmetries`) has no value type: in a typed slot the goal is `RESIDUAL` ("declares a slot
  symmetry but no value type"); declare a tensor or form and the symmetry on it.
- **`kind_of` types every building block from its operands:** musical maps, the Hodge star
  (`*f` an n-form; a degree-0 result is a function), mixed tensor partial evaluation, symbolic
  tensor signatures, the graded commutator, `PartialEval` slot kinds, and the values of a
  cotangent-algebroid calculus (new `BracketCalculus(cotangent_of=B)`; the tilde and
  Lichnerowicz calculi declare it: `d~f` is a vector field, `d~X` a bivector).
- **Products are typed by what they denote:** form coefficients times one vector, section,
  multivector or tensor are a valued form (new kind `"valued_form"`, `Kind.values`; `e^b*e_a` is
  `e^b (x) e_a` in Omega^1(M; TM)); form coefficients times one operator are an operator. Every
  other product of known factors (two sections, two p-vectors, two tensors, an operator beside a
  value, `X*a` with the vector field on the left) is ill-typed (`INVALID`).
- `X*u` (a vector field left of a function) is the composition `X o u` everywhere; the product
  rule no longer expands `d~(X*u)` as the module product (spell it `u*X` or `X^u`).
- The interior product contracts the first covariant slot of a tensor (`i_X T = T(X, .)`) and
  only the form part of a valued form; `i_X` of a vector, a multivector or a (q, 0) tensor is
  ill-typed.
- **Sums of different degrees in one graded algebra are typed inhomogeneous elements:** `a + b`,
  `f + a` (forms, Omega^.(M)), `X + f`, `X + P` (multivectors, Lambda^.TM), `T + S` (tensor
  algebra); a slot of one degree holding one is ill-typed with the reason named.
  `(X + f)(g)` is `X(g) + f*g`. Sums across different spaces (form + vector, tensor + form)
  stay ill-typed.
- Evaluation slots of a calculus are no longer accepted by position: the record "is a section of
  ... (its form degree is not declared)" is gone; the calculus' section test decides.
- A library typing hook that raises is an error, never an unknown kind.
- `Kind` has new fields: `equation` (on a mismatch caused by a symbolic degree; not part of the
  identity), `sym_signature`, `values` and `parts` (part of the identity).

Migration:

| Before | After |
|---|---|
| `(dh)(X, Y)` expanded with `h` of symbolic degree (recorded "degree read from the evaluation arity") | declare the degree (`forms("h", degree=1)`); a symbolic degree is `INVALID` with the equation named |
| a symbol declared only `Antisymmetric` / `SlotSymmetries` in a typed slot | declare its value type (e.g. `Tensor("R", upper=0, lower=4)`) and the symmetry on it |
| `d~(X*u)` read as the module product | write `u*X` or `X^u` |

### Added: the example notebooks' verdicts are tests (K-SAG F25 lane NB)

- `tests/test_example_notebook_verdicts.py` rebuilds the computations of the four example
  notebooks through the public API and pins every verdict they demonstrate (status, closing
  rows, `requires`); the long rows run in the slow suite.

### Changed: the slowest fast tests form a listed slow tier (K-SAG F25 lane TQ)

- `tests/slow_tier.txt` lists the slowest tests of the default suite whose lines other fast tests
  (or a small twin in `tests/test_slow_tier_twins.py`) also run. They are skipped by default and
  run with `JACOPY_RUN_SLOW=1` (the slow suite) or `JACOPY_RUN_SLOW_TIER=1` (only the tier; CI's
  per-push `wheel` and `oracle` jobs set it, so their coverage is unchanged).
- A default-suite test slower than 15 s, a kept slow test over its own ceiling, or a tier total
  over 1000 test-seconds fails the session (`tests/conftest.py::slow_tier_ratchet`);
  `tests/test_slow_tier.py` checks that every listed id names a test and that the CI jobs set the
  variables.

### Changed (breaking): one registry per question, verdicts on the builder's own goal (K-SAG F25-4 lane R)

- `ExpansionEngine(definitions, *, mode=…, registry=None)`: the engine's registry is the proof
  context of its expansions when no proof context is active, so a rule gives the same verdict in
  `prove(…)` and in a bare `engine.expand(…)`; a rule's own registry comes first. Copies, pickles
  and `with_mode` keep it. `default_engine(registry=)` forwards it, and every library engine
  factory passes its `registry`.
- `BracketCalculus.is_section(expr, registry=None)`: the `section_test` hook is called as
  `section_test(expr, registry)` (like `form_degree(expr, registry)`). A `CalculusHook` refuses a
  registry as context: a registry is never part of a calculus' identity.
- `lichnerowicz_calculus(N)` and `lichnerowicz_d(N, R)` take no `registry` (the operator is one per
  `N`: equal across registries and pickling, so a declared closure `d_θR = 0` fires on the user's
  `d_θR`).
- `jacopy.proof.legs.leg_failed(goal, leg, sub)` is THE verdict of a builder whose leg does not
  reach its goal: the builder's goal with the leg's status (never the leg's own equation, never an
  exception, never a sealed status); `legs.reached(sub)` tells a leg that reached its goal.
  `prove_admissible_implies_metric_compatible`, `prove_levi_civita_unique`, the E-Koszul builders,
  `prove_theta_form_jacobi_by_citation`, `prove_911`/`prove_912`, `prove_r_twisted_jacobi`,
  `prove_hamiltonian_morphism`, `prove_d_tilde_squared_on_exacts`, `prove_left_leibniz_from_metric`
  and `prove_anchor_predator_vanishes` return it instead of a leg's result or a `TypeError`.
- `ComponentInput`: Γ components belong to the data set's connection (`set_gamma` without
  `connection=` raises `ValueError`; a data set without a connection fills no Γ, not even the zeros
  of `total=True`). Every substituted component is recorded in `requires` as a caller assumption
  naming the data set.
- `NonMetricityExpansionDefinition(algebroid=None)`: off the tangent bundle `Q(u,v,w)` unfolds
  through the given algebroid's anchor and is inert otherwise; `nonmetricity(∇, g, …)` refuses a
  metric on another bundle than the connection's.
- `TwistedFIDeclaration(N, H, registry=None)`, `PsiTwistedFIDeclaration(P, ψ, registry=None)`: the
  constructor types `H` with the given registry.
- The declared Nambu fundamental identity also reads its evaluated face `Π(L_{Πω}η, dh)` at
  `p = 1`, so the Leibniz-Jacobi identity on exact forms closes under it.
- A symbolic calculus-form degree is undetermined (`ValueError`), never a `TypeError`;
  `NambuPoissonStructure` refuses a multivector of symbolic degree.

### Changed (breaking): typing — operators, sums of T(M), inverses, hidden declarations (K-SAG F25-4 lane T5)

- **Bare operator atoms are operators.** A bare musical map is an operator judged by its carrier
  (`kind.musical_carrier_fit`: `♭` lowers with a (0, 2)-tensor or a 2-form, `♯` raises with a
  (2, 0)-tensor or a bivector; `f♭`, `a♭`, `f♯`, `P1♯` are no musical maps). `g♭` is no longer a
  1-form and `π♯` no (−1)-form, so `g♭∧g♭ = 0` and `g♭ + a = a + g♭` no longer close. The bare
  tilde interior `ι̃_z` is judged by its 1-form.
- **Sums of different signatures over one base are elements of T(M)** (`X + a`, `X + g`, `T + S`;
  `Kind.parts`), evaluated component by component; a slot of one signature (`ι_{X+a}`,
  `⟨X + a, Y⟩`, `(X + a)(f)`) refuses them, and a sum over two bundles (`u + X`) stays a type
  error. `HeadSumDefinition` evaluates each term in its own slots (`(T + S)(X) = T(X) + S(X)`).
- **Inverse definedness.** `b^e` with a non-natural exponent is defined only on a nonzero base:
  the inverse of a zero shown structurally or by the engine's normal form makes the goal
  `INVALID` (the reason names why the base is zero), for every method; an undecided base is
  assumed nonzero and recorded in `requires` ("b is nonzero (invertible)"). The kind of a
  structural zero's inverse is a mismatch.
- **A hidden declaration hides the symbol** (revises K1-11). `PropertyRegistry.get` answers with
  the MOST SPECIFIC declaration if it is visible (strict mode, `axioms()`), else `None`: it no
  longer falls back to a less specific visible one, unless that one states the same fact
  (`registry.same_fact`). New `PropertyRegistry.hides(expr)`; the typing gives a hidden atom no
  kind and the product sort does not move it. The model oracle restates the rule from raw records.
- Typed zeros and the numeral-zero operators: `0·x` is a term of a sum exactly when a nonzero `x`
  would be (`0·u + X` is ill-typed like `u + X`); `ι_0`, `L_0`, `∇_0`, `ι_{P=0}`, `ι̃_0` are the
  zero only on their domain (`ι_0 μ_E = 0`; `ι_0 X` is a mismatch).
- Fixed: a form coefficient over another base times a valued form is ill-typed (a `Kind` never
  carries the bundle-clash sentinel); metric values, non-metricity, torsion and curvature type
  every operand against their structure's bundle (`typed_from_operands(bundle=...)`); a
  covariant derivative or Lie derivative of a bundle acts on that bundle's values (and functions)
  only; `Derivator` / `Predator` check their map at construction; a repeated-item zero drops its
  neighbours only when they are defined and typed (`symmetry_canon.zero_admitted`); inhomogeneous
  valued forms are typed on every path; the tangent bundle in every dimension flavour is one
  bundle for the typing (`operand.same_bundle`); `(ι_X S)(Y…) = S(X, Y…)` for covariant tensors;
  `g♭(P)` of a 1-vector unfolds; `π♯(0·w)` is the zero vector; `hodge()` reads a declared degree.
- Tests: typing-totality coverage is checked two-way against `kind.py`'s dispatch and the
  `value_kind` hooks; a ratchet lists every broad `except` around a typing query.

### Changed (breaking): one degree source, binary symmetry declarations, substitution (K-SAG F25-4 lane D)

- `jacopy.algebra.derivation.degree_of` grades a typed value by `kind_of`: a partial evaluation
  `b(Y)` of a 2-form is degree 1 (was 0), `♭(d̃f)` is 1 (was 2); an evaluation typed as a
  multivector, a tensor or ill-typed raises `ValueError` (was 0); a term the typing types as a
  zero does not decide a sum's degree. Graded-commutative signs of such values change accordingly
  (the old ones were wrong: `b(Y)·a = a·b(Y)` closed).
- A `Symmetric` (or `Antisymmetric`) declaration applies to two-slot evaluations only; on another
  arity `MultiEval.slot_symmetry` raises `MultiEvalSlotError` (use `SlotSymmetries`). A head
  declared `Symmetric` that is also alternating (a form, `Antisymmetric`) raises
  `MultiEvalSlotError`: a contradictory declaration set gets no verdict.
- `Expr.substitute_atom` raises `PayloadSubstitutionError` when the variable occurs only in a
  structure reference (was a silent no-op), as under an index sum. New
  `jacopy.core.binding.occurs_unreachable`.
- Added `PropertyRegistry.version`, a mutation counter. `kind_cache` drops its memo when the counter
  moves, replays the registry reads behind a memoized answer into the open read log, and is
  thread-confined; the expansion engine holds one `kind_cache` per matching pass.
- Fixed: `Wedge.make(0, 2)` is `0`; compound-pattern substitution under `IndexedSum` no longer
  captures; `Σ_a (x − x) = 0` over a frame closes; the metric-affine builders
  (`modified_torsion`, `projected_curvature`, `generalized_ricci_anomaly`,
  `curvature_component_formula`, `ricci_component`, `prove_ricci_components`) take a fresh bound
  label (`bound=None`; one helper, `frame_components.bound_index_label`); the product sort's
  `a·a = 0` drops a neighbour only when it is defined (`zero_admitted`).

### Changed (breaking): trust, identity and oracle independence (K-SAG F25-4 lane O)

- **Display (breaking).** A custom display name labels the node it was given to: a rebuild with
  the same slots keeps it, a rebuild with other slots (a substitution, a rule's output) shows the
  default display of the new parameters (`jacopy.core.fields.rebuilt_display_name`). Previously
  the old name was carried onto the new node (a proof step could read `X -> f·X`). Identity and
  equality never depended on the name.
- **Rule scopes (breaking).** A bare-name `str` rule scope is retired: `scope_owns` accepts an
  `Algebroid` or `None` (`TypeError` otherwise).
- The model oracle no longer reads a structure's declarations through the engine's opt-in
  predicate: it reads `jacopy.core.trust.library_declarations` (a library structure's set only);
  a caller's structure registered with `DeclaringStructure` is unmodeled (`UNSUPPORTED`). The
  oracle compares the classes it models by object, never by class name; the independence ratchet
  scans the call chains of every helper the oracle imports. A tangent bundle with a declared
  dimension is modeled as TM with `n = dim`; two different declared dimensions are `UNSUPPORTED`.
- The record readers (`owner_of`, `key_of`, `records_owner`, the step readers) test the class by
  MRO: an ABC registration or a `__class__` property no longer makes an object read as a rule or
  a step.
- `fresh_unclaimed_name` avoids every name an exact registry declaration is about, whatever strict
  mode or an `axioms()` whitelist hides (new `PropertyRegistry.claimed_names()`); class and
  predicate declarations claim no name.
- `register_family_rule` asks `key=` for every build without a name of its own (a
  `functools.partial`, a callable instance, a bound method).
- `Algebroid(...)` validates `anchor_name` at construction; its carrier is built once and is the
  one source of name, bundle, anchor, `==` and `hash`.

### Changed: the proof kernel certifies every premise (K-SAG F25-4 lane P4)

- Every premise of `AgreementOnGenerators` is certified by `certify` (`certified_premise`); a
  caller's sub-strategy that proposes an empty chain, or a chain of another goal, no longer closes
  an operator equation. Library proofs embed only kernel-certified sub-chains (`certified_chain`).
- `certify` judges a chain's own registry reads against the goal's registry with the citation's
  judgment (`unmet_registry_reasons`): a chain carried from a registry with other declarations is
  `RESIDUAL`. With no goal registry the reads are the result's hypotheses (`requires`).
- A generic probe's name is nobody else's: a function probe is generic only when the one exact
  declaration involving its name is its own visible `Graded(0)`, a section probe carries none
  (`PropertyRegistry.claimed_names(besides=...)`); fresh probes are named by
  `fresh_unclaimed_name`.
- The goal gate compares an inhomogeneous side (Ω^•, Λ^•) in its graded algebra (`(X + f) − f = X`,
  `[X + f, g]_SN = X(g)` close) and uses the typing bundle identity.
- The gate's caller declarations reach a `Theorem` record and `from_theorem` without a gate step.
- `prove_jacobi` reports on the Jacobi statement when its signs are unknown; `prove_equivalence`
  proves the asked `B1(a, b) = B2(a, b)` with a recorded unfolding.
- Foundational mode: `MagicFormulaDefinition`, `LieIotaCommutatorDefinition` and
  `DSquaredZeroDefinition` are cited theorems without a mechanized derivation, named as such in
  the provenance (no longer `UNVERIFIED`; no literature citation recorded yet).
  `LieBracketLeibnizDefinition` inlines the library proof and no longer declares `h_auxN` in the
  caller's registry.
- `research.CheckResult` names its component's goal and refuses a verdict on another goal.

### Tests (K-SAG F25-4 lanes Q and KS, merge round 5)

- The slow tier never holds a static scanner (a test that reads source); the two one-kernel AST
  ratchets are back in the fast tier, and `tests/test_slow_tier.py` keeps it so.
- The duration ratchet judges CPU time (the test's process and the children it waits for) against
  the unchanged ceilings, with a wall-time backstop at twice each ceiling; it runs with
  `JACOPY_RUN_SLOW_TIER` too, so in CI's per-push wheel job.
- The shared-engine thread races fail on one deadline with an assert instead of hanging to the
  run's time limit.
- The pull-site, value-judgment, user-typing, identity-by-name and definedness ratchets read the
  other spellings of the reads they police (aliases, attributes, `getattr`, references, `is`,
  else branches). Two end-to-end checks dropped by the typing round are back; the oracle wrong-fix
  controls carry their own shortcut.
- `tests/test_contract_root_classes.py`: permanent contract scans for the root classes of the
  findings (a check missing in a copy, two sources of one answer, a zero shortcut that skips the
  type, a node bound to no structure, a sub-proof the kernel never saw, a wrong fallback branch,
  an over-read or conflicting declaration, an unrecorded user datum), each two-way with a wrong-fix
  test; their pending lists are empty on the merged tree but for two rows reported for decision.

## [0.1.0] - 2026-10-14

The first public release. It contains every change below since the
internal version `0.0.1`.

### Changed: public release

- License: JacoPy is now distributed under the BSD 3-Clause License
  (`LICENSE`, SPDX `BSD-3-Clause` in `pyproject.toml` and
  `CITATION.cff`). The earlier source-available terms no longer apply.
- Version: `0.0.1` becomes `0.1.0`, the first public release (published on PyPI). The
  version string is the only release number; internal codenames do not
  appear in it.
- Repository: renamed to `oselcukk/JacoPy`
  (https://github.com/oselcukk/JacoPy); the project URLs in
  `pyproject.toml` and `CITATION.cff` follow the new name.
- Documentation: a public documentation site
  (https://oselcukk.github.io/JacoPy/) with installation notes,
  tutorials, how-to guides, explanations, an API reference and
  development pages. `docs/TESTING.md` moved to
  `docs/development/testing.md` and `docs/CITATIONS.md` to
  `docs/development/citations.md`.
- Sources: comments, docstrings, documentation and test names are in
  English only.
- Project files for contributors: `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1), `SECURITY.md`, issue
  forms, a pull request template, Dependabot configuration and a
  release workflow that publishes to PyPI through trusted publishing.


### Display polish (`fix/display-polish`), 2026-10-02

Rendering and documentation only; no rule, role, tag or proof changes.

- LaTeX: Greek letter names spelled in ASCII render as commands, as
  whole words — `forms("omega")` → `\omega`, `omega_1` → `\omega_1`,
  `alpha_ij` → `\alpha_{ij}`, `Pi` → `\Pi`; `omegax` and the
  Latin-looking capitals (`Alpha`, `Eta`, `Mu`) stay as written. The
  ASCII renderer keeps the name as typed.
- Step labels follow the role, in the terms `ProofResult` counts them
  with: `(definition)` / `(assumption)` / `(theorem)` (and `(axiom)`
  only for a step that records no role), in the ASCII, terminal,
  LaTeX, TikZ and Jupyter renderers and in `ProofStep.format`; engine
  justifications read `apply definition: …` / `apply assumption: …`.
  New: `ProofStep.classification`, `jacopy.proof.step.classification_label`.
  Before, `print_chain` labelled definition steps `(axiom) … apply
  axiom` while `ProofResult` called the proof assumption-free.
- APA 7 in-text citations: one author–date–locator item per cited
  place, items separated by semicolons; only locator-free works of the
  same authors join years. The "Sub-steps cite" row of the
  anchor-morphism document read `…, 2022, Definition 4.1, Eq. [4.4],
  Definition 4.1, 2025, Eq. [3.20]; …` and now reads `…, 2022,
  Definition 4.1, Eq. [4.4]; Çatal-Özer et al., 2025, Eq. [3.20]; …`.
  A locator subsumed by a more specific one of the same work is
  dropped (`bibliography.work_locators`); biblatex `\parencites` emit
  one entry per place.
- `bibliography.in_text` / `apa_reference` accept `style="apa"` (alias
  of `"plain"`: the style selects markup, the format is always APA 7);
  an unknown style raises `ValueError` naming `TEXT_STYLES`.
- `central/tangent/cartan_rules.py` docstrings: the four rules have
  role `definition` (as in `tests/rule_roles_inventory.json`); three are
  theorem-*tagged* because they carry a sub-proof builder. They were
  described as "THEOREM-classified".
- Docs: `docs/explanation/architecture.md` (measured numbers, notebook smoke 4/4,
  the deferred `calculus` → `tangent` edge inside `central`, the oracle
  hook edges of `research/axiom_suite.py` and
  `poisson/koszul_jacobi.py`, the `metric_affine/rules.py`,
  `metric_affine/decomposition.py` and `generalized/_cited_rule.py`
  modules), `docs/development/testing.md` counts, and the `jacopy` docstring's
  layer order (display on top, as in the architecture map).
- Changed test expectations: `tests/test_display.py` (the Cartan step is
  `(definition)`), `tests/test_citations.py` (two in-text strings, the
  C3/C5 `(assumption)` label). New tests:
  `tests/test_display_greek.py`, `tests/test_display_step_labels.py`,
  `tests/test_citation_places.py`, `tests/test_cartan_rules_docs.py`.

### Example notebooks run 4/4 (`fix/notebooks`, merged at `8b46a5d`), 2026-10-02

- Operator sums inherit alternation (M2-1 follow-up, `273e18b`):
  `admits_alternation` (default reject since M2-1) did not certify an
  operator `Sum`/`Neg` such as `(L_U + L_Πω)`, which vector-slot
  linearity produces from `L_{U+Πω}`; the enclosing alternating
  `MultiEval` was rebuilt plain and DD (D.19) at p = 3 (Claim 6,
  `bracket_twist_research_interface.ipynb` §1.5) left a residual. An
  operator sum now inherits when every summand declares `"inherit"`;
  tensors, the `d` of a non-skew calculus and mixed sums stay rejected.
  D.19 at p = 3 closes again (913 steps); the wrong-sign variant does
  not (`tests/test_audit_0b00e1b_notebooks.py`).
- `algebroid_declarations_demo.ipynb` cites the anchor-morphism record
  explicitly with `allow_legacy=True` (M1-5, `83ca05f`): since `d1b807b`
  that record is requirements-derived but its chain does not replay,
  so `cite()` refuses it otherwise. The notebook prints the record
  status and the citing result's requirements, including `unreplayed`;
  its outputs were re-executed in a clean kernel.

### Documentation and test portability

- `README.md` rewritten in English: what jacopy is, installation with
  the extras, a quick start through the top-level surface, the
  packages and their status (planned items marked), proof trust and
  the oracle, licence and citation.
- `docs/explanation/architecture.md` rewritten for the current tree: measured layer
  map with the 29 deferred upward imports listed (T2-2), the proof
  flow, the trust model (requirement kinds, minting, replay,
  default-reject citation, the Scalar contract), the model oracle,
  extension points (`Definition`, `StructureKind`) with runnable
  examples, the support levels and known limits.
- `docs/development/testing.md`: sympy is the `oracle` extra; `--oracle`,
  `--oracle-report`, the `oracle_exempt` and `contract_table` markers,
  the wheel run and the merge gate.
- `docs/development/citations.md`: file paths follow the renamed modules.
- The `jacopy` docstring names the `cite` / `prove` homonyms.
- The fast suite runs from a sympy-free wheel (CI job `wheel`): the
  module-level sympy import of `tests/test_audit_0b00e1b_metric_affine.py`
  moved into the four tests that use it (`pytest.importorskip`), and the
  tests that call the oracle or need a repository file skip with a
  reason.
- `CITATION.cff` keeps its `version`; `tests/test_citation_metadata.py`
  checks that it equals `jacopy.__version__`.
- The research-interface notebook uses `antisymmetrize_indices`.

### Unambiguous names, 2026-10-02

- Module files that shared a basename were renamed; each old path is a
  compatibility alias that *is* the moved module:
  `metric_affine/koszul.py` → `metric_affine/metric_koszul.py`,
  `poisson/koszul.py` → `poisson/koszul_forms.py`,
  `central/tangent/engine.py` → `central/tangent/tangent_expansion.py`,
  `central/algebroid/engine.py` → `central/algebroid/algebroid_expansion.py`,
  `metric_affine/engine.py` → `metric_affine/metric_affine_expansion.py`.
- A name that two different objects carried across subpackage
  `__all__` lists has an unambiguous alias (same object) in the second
  package; the old name stays importable: `research.ZeroOperator`,
  `research.antisymmetrize_indices`, `algorithms.rewrite_to_fixpoint`,
  `core.PropertyProvenance`, `central.tangent.prove_lie_jacobi`,
  `central.algebroid.prove_algebroid_*`. The known collisions shrink
  from 11 to 2 (`Metric` / `metric`).
  The old names left their subpackage `__all__` lists, so a star
  import (`from jacopy.core import *`, `jacopy.research`,
  `jacopy.central.tangent`, …) no longer brings them; import them by
  name, or use the new aliases.
- Public names for private helpers used across packages and by the
  notebooks (same objects; the private names stay):
  `poisson.tilde.normalized_by`, `drinfeld.tilde_calculus.nambu_tilde_engine`,
  `central.objects.frame.frame_index_str`, `drinfeld.double.evaluate_on_slots`,
  `drinfeld.double.double_engine`, `poisson.showcase.is_exact_form`,
  `drinfeld.twist_engine`, `generalized.exceptional_rotation_engine`,
  `algorithms.normalize_alternating.structural_sort_key`,
  `proof.search.node_count`. Private from-imports inside the library:
  150 → 80 (across subpackages 74 → 28); the notebooks import no
  private name.
- `jacopy.research.structure_kinds`: the built-in families, family
  rules and kinds load before any user entry, whenever the user
  registers (a kind registered before first use no longer displaces
  Nambu–Poisson; `first=True` still puts a kind in front on purpose);
  `families()`, `family_rules()` and `additive_slot_tags()` load the
  built-ins; `register_family_rule` is idempotent for the same
  condition, builder, reason and order.

### Architecture, merged 2026-10-02

- Nine structure-free rule classes moved, byte-identical, into the
  central layer: `central.tangent.cartan_rules`
  (`MagicFormulaDefinition`, `LieIotaCommutatorDefinition`,
  `DSquaredZeroDefinition`, `DWedgeLeibnizDefinition`) and
  `central.calculus.slot_rules` (`PairingArgSplitDefinition`,
  `FormProductToWedgeDefinition`, `WedgeSumScalarDefinition`,
  `WedgeZeroNegDefinition`, `TrivialZeroSumDefinition`). The old
  modules (`drinfeld.twist`, `drinfeld.tilde_calculus`,
  `poisson.nambu`) re-export the same class objects; no engine changes
  which rules it registers or in which order.
- `assemble_engine` and `Scan` no longer name Nambu–Poisson. They read
  a registry in `jacopy.research.structure_kinds`: node families
  (`register_family`), family rules (`register_family_rule`, explicit
  order) and structure kinds (`StructureKind`,
  `register_structure_kind`). The Nambu–Poisson kind lives in
  `jacopy.research.nambu_kind`. A structure without a registered kind
  raises a `TypeError` that names `register_structure_kind`.

### Public surface and packaging

- Top-level `jacopy` now exposes a stable, documented surface
  (`jacopy.__all__`, 66 names): the expression classes, the object
  factories, the tangent operators, the proof entry points (`show_equal`,
  `prove`, `ProofChain`, `ProofResult`, `Theorem`, …) and the display
  helpers. Names beyond the expression classes load lazily, so
  `import jacopy.core` costs what it did before. The module docstring
  states four support levels and the canonical binding of shared names.
- Package facades aligned: `jacopy.packages.drinfeld` now covers all of
  its modules (twists, Roytenberg bracket, examples, tilde calculus,
  metric invariance, bracket morphisms); `poisson`, `generalized` and
  `metric_affine` gained their missing user-path entry points. Old deep
  import paths keep working.
- Removed the empty placeholder packages `jacopy.packages.algebroid_calculus`
  (item 13 lives in `jacopy.packages.drinfeld`) and
  `jacopy.packages.research` (item 15 lives in `jacopy.research`).
- Packaging: single version source; extras match real use (`oracle` =
  sympy replaces the unused `components`; the unused `parallel`/joblib
  extra and the unused nbformat/nbclient pins are gone); `py.typed`
  marker; `[project.urls]`; `requirements.txt` reduced to `-e .[dev]`;
  this changelog and `CITATION.cff`.

### Fixed — findings of an independent audit, merged 2026-09-30 … 2026-10-02

- **Metric-affine** (P0-6 / M7-1, M7-2): `CoframeRecombinationDefinition`
  no longer fires at non-linear positions (it closed a false equality);
  `ComponentInput.set_anholonomy` no longer swallows data given in a
  non-canonical index order.
- **Core product rule** (P0-1 / K1-2, M1X-1; P0-2 / M1-3; K1-1 / M1X-5):
  the wedge Leibniz rule takes factor degrees, not the operator degree
  (sign on multivector factors); a degree-0 non-derivation operator is
  no longer treated as a multiplier; `collect_pairings` keeps
  non-scalar coefficients out of the pairing slot.
- **Algebroid `d_E`** (P0-4 / M2-1, P0-5 / M2-2, M2-3, M7-1 root): no
  unconditional alternation of `d_E` on a non-antisymmetric bracket;
  `LieDerivative` needs a declared right Leibniz rule before using the
  product rule on sections; indexed-sum ordering.
- **Integration** (P0-5 / M2-2 end to end): non-derivation section
  values, the metric-affine registry, `ConnectionForm` alternation,
  `EndoForm` kind.
- **Proof trust** (P0-3 / M1X-2, K2-16; M1-5 group / M1-6, K2-7,
  M1X-4; M1X-3 / K2-13, M1-8): a theorem record carries the registry
  declarations it relied on as requirements, so citing it in another
  context cannot close a false identity; follow-ups add registry read
  propagation, `end_reads` by identity, the exact `Theorem` type in
  classification, a single minting gate, structure records and a cheap
  `__copy__`.
- **Rule matching** (M1X-6 / K1-12, M1-4): payload-aware matching,
  cited theorem rules, LieZ Lemma 9.1, declaration gates and a narrow
  Σ-binder contract.
- **Citations** (M8, M4-1, M4-2, T3-2 / K1-9): APA 7 rule sources
  (bibliography plus `Definition`/`Theorem` sources on proof steps),
  LaTeX rendering fixes, `docs/development/citations.md`.
- **Poisson** (M3-1 / M3-2, M3-3): calculus-scoped TM rules (reserved
  Cartan-TM, `belongs_to`) and the Koszul–Jacobi certificate with
  replayed seeds.
- **Roadmap items** (M7-4, M4-3): ADM Prop. 3.9 E-Cartan structure
  equations with `Q_ab` one-forms; Nambu double Jacobi via the twist
  (p = 1 form part); `FISharpPairingSwap` calculus scope.
- **Core contracts** (K1-3 / K1-4, M1X-7; M1-1 / M1-2): Schouten and
  derived-bracket degree hooks; the "Scalar = R-constant" contract end
  to end (one predicate, specificity shadowing, raw-clash checks on
  every path, `f·D` on one plain symbol, an independent oracle
  restatement). The AoG-domain cases are deferred to their own lane and
  kept as strict-xfail known bugs.

### Added — model oracle

- Model oracle F0 + F1 (audit K4-2 direction): a coordinate falsifier
  for engine closures, off by default (`jacopy.oracle`).
- Oracle F2: algebroid model families with self-checked axiom
  separation, E-form realizers, counter-model selection and leak checks.
- `oracle_exempt` test marker (reasoned, reported as `EXEMPT`) and a
  strict-oracle CI job that uploads its JSON report.
