"""Semantic validation over the AST. Returns a flat list of Issues; errors block compilation."""
from __future__ import annotations

from dataclasses import dataclass

from trail import ast
from trail.deps import extract as _extract
from trail.compiler import agg_spec
from trail.ops import AGG_NAMES as _AGG_NAMES, FREQ_DUR, OPS
from trail.schema import is_field, kind_of

_FREQ_NAMES = frozenset(FREQ_DUR)
_TO_FUNCS = frozenset({"to_annual", "to_quarterly", "to_monthly", "to_daily"})

# panel index columns that expressions may reference directly (e.g. year(time) for calendar
# factors). They always exist on the panel and are never requested as source fields.
_RESERVED_ATOMS = frozenset({"time", "entity"})

# arities derive from the single function registry (trail.ops.OPS)
KNOWN_FUNCTIONS: dict[str, tuple[int, int]] = {n: (sp.lo, sp.hi) for n, sp in OPS.items()}


@dataclass(frozen=True)
class Issue:
    severity: str  # error | warning
    code: str
    message: str


def _kind(e) -> str | None:
    return kind_of(e.column) if isinstance(e, ast.FieldRef) else None


def _is_ws_call(e) -> bool:
    return isinstance(e, ast.Call) and e.name == "weighted_score"


def _contains_ws(e) -> bool:
    """weighted_score anywhere in the expression tree (deps.extract sees all calls)."""
    from trail.deps import extract

    return "weighted_score" in extract(e).functions


def _check_agg(agg: ast.Expr, out: list[Issue]) -> None:
    """An aggregation name must be one the engine knows (catches typos and non-strings).

    Normalizes through the compiler's `agg_spec`, so every documented form is checked - a bare
    `mean`, a `quantile(q)` call, or a quoted string. Checking only quoted literals let a typo'd
    bare name through to be silently replaced by the kind default.
    """
    spec = agg_spec(agg)
    if spec is None:
        if isinstance(agg, ast.Literal):  # a number/bool is never an aggregation name
            out.append(Issue("error", "E-AGG-UNKNOWN",
                             f"unknown aggregation {agg.value!r}; expected one of "
                             f"{sorted(_AGG_NAMES)}"))
        return
    name = spec.partition("(")[0]
    if name not in _AGG_NAMES:
        out.append(Issue("error", "E-AGG-UNKNOWN",
                         f"unknown aggregation {name!r}; expected one of {sorted(_AGG_NAMES)}"))


def _check_freq_agg(e: ast.Call, out: list[Issue]) -> None:
    """resample(x, freq, agg) / to_<freq>(x[, agg]): validate literal freq and agg names."""
    if e.name == "resample" and len(e.args) == 3:
        freq = e.args[1]
        if isinstance(freq, ast.Literal) and freq.value not in _FREQ_NAMES:
            out.append(Issue("error", "E-FREQ-UNKNOWN",
                             f"unknown frequency {freq.value!r}; expected one of {sorted(_FREQ_NAMES)}"))
        _check_agg(e.args[2], out)
    elif e.name in _TO_FUNCS and len(e.args) == 2:
        _check_agg(e.args[1], out)


_STOCK_LIKE = {"stock", "level", "price", "index"}


def _lint_stock_flow(e: ast.BinOp, out: list[Issue]) -> None:
    kinds = {_kind(e.left), _kind(e.right)}
    if e.op == "div" and "flow" in kinds and kinds & _STOCK_LIKE:
        out.append(Issue("warning", "W-KIND-STOCK-FLOW",
                         "flow/stock ratio uses a point-in-time balance value; consider avg2(...)"))


def _check_align(e, out: list[Issue]) -> None:
    """Validate an `@ align(expr)` coordinate override. Its NAMEs are the source's date columns
    (existence checked at load), so only function names/arities are statically checkable here."""
    match e:
        case ast.NameRef() | ast.Literal():
            pass  # a source date-column name or a literal unit (e.g. "1y")
        case ast.Call():
            if e.name not in KNOWN_FUNCTIONS:
                out.append(Issue("error", "E-FUNC-UNKNOWN", f"unknown function '{e.name}' in @align"))
            else:
                lo, hi = KNOWN_FUNCTIONS[e.name]
                if not (lo <= len(e.args) <= hi):
                    out.append(Issue("error", "E-FUNC-ARITY",
                                     f"{e.name} takes {lo}..{hi} args in @align, got {len(e.args)}"))
            for a in e.args:
                _check_align(a, out)
        case ast.FieldRef():
            out.append(Issue("error", "E-ALIGN-EXPR",
                             "@align may not reference a schema field; use the source's date column names"))
        case _:
            out.append(Issue("error", "E-ALIGN-EXPR",
                             "@align supports only temporal functions over the source's date columns"))


def _check_expr(e, defined: set[str], out: list[Issue]) -> None:
    match e:
        case ast.FieldRef():
            if not is_field(e.column):
                out.append(Issue("error", "E-FIELD-UNKNOWN", f"unknown field '{e.column}'"))
            # a `@ source` pin is live (per-cell coalescing phase); its source-name existence is
            # config-dependent, so it is validated in the loader (E-PIN-SOURCE-UNKNOWN), not here.
            if e.align is not None:
                _check_align(e.align, out)
        case ast.NameRef():
            if e.name not in defined and e.name not in _RESERVED_ATOMS:
                out.append(Issue("error", "E-NAME-UNDEFINED", f"name '{e.name}' is not defined here"))
        case ast.Call():
            if e.name == "fwd_return":
                out.append(Issue("error", "E-FWD-CONTEXT", "fwd_return is only legal in learn.target"))
            elif e.name not in KNOWN_FUNCTIONS:
                out.append(Issue("error", "E-FUNC-UNKNOWN", f"unknown function '{e.name}'"))
            else:
                lo, hi = KNOWN_FUNCTIONS[e.name]
                if not (lo <= len(e.args) <= hi):
                    out.append(Issue("error", "E-FUNC-ARITY",
                                     f"{e.name} takes {lo}..{hi} args, got {len(e.args)}"))
                _check_freq_agg(e, out)
            for a in e.args:
                _check_expr(a, defined, out)
            for _, v in e.kwargs:
                _check_expr(v, defined, out)
            if e.by is not None and not is_field(".".join(e.by)):
                out.append(Issue("error", "E-FIELD-UNKNOWN", f"unknown 'by' field {'.'.join(e.by)}"))
        case ast.BinOp():
            _lint_stock_flow(e, out)
            _check_expr(e.left, defined, out)
            _check_expr(e.right, defined, out)
        case ast.Compare() | ast.BoolOp() | ast.Coalesce():
            _check_expr(e.left, defined, out)
            _check_expr(e.right, defined, out)
        case ast.In():
            _check_expr(e.item, defined, out)
        case ast.Not() | ast.Neg():
            _check_expr(e.operand, defined, out)
        case ast.Ternary():
            _check_expr(e.value, defined, out)
            _check_expr(e.cond, defined, out)
            _check_expr(e.orelse, defined, out)


def _phase_warnings(decl, out: list[Issue]) -> None:
    """Constructs that parse but whose full semantics land in a later phase."""
    if getattr(decl, "on_missing", None) == "median":
        out.append(Issue("warning", "W-MEDIAN-DEFERRED",
                         "on_missing median is treated as skip until phase 2"))


def _subexprs(node):
    """Every node in an expression tree, depth-first. Generic over the frozen
    dataclasses in `trail.ast`, so a new node type is walked without edits here."""
    import dataclasses

    yield node
    if not dataclasses.is_dataclass(node):
        return
    for f in dataclasses.fields(node):
        v = getattr(node, f.name, None)
        for item in (v if isinstance(v, tuple) else (v,)):
            if dataclasses.is_dataclass(item):
                yield from _subexprs(item)


def _cond_polarity(cond):
    """(key, negated) for a ternary's condition, with one `not` peeled off."""
    if isinstance(cond, ast.Not):
        return repr(cond.operand), True
    return repr(cond), False


def _check_null_conditionals(exprs, out: list[Issue]) -> None:
    """Warn when one condition drives both a positive and a negated ternary.

    Conditions are three-valued: a null is neither true nor false, and BOTH
    forms take their `else` branch on null. So

        score = raw   if g else -1        -> null gives -1   (treated as false)
        grade = "BAD" if not g else "OK"  -> null gives "OK" (treated as true)

    disagree about exactly the rows where `g` is null, and nothing about that is
    an error - each expression is individually correct. Found in production: a
    gate flag null on 1,170 of 47,485 rows produced companies simultaneously
    SCORED as vetoed and GRADED as fine, and anything filtering on the grade
    picked up names carrying the veto sentinel as their score.

    Make the condition definite (e.g. `count_true(g) == 1`) so both forms agree.
    """
    pos: dict[str, None] = {}
    neg: dict[str, None] = {}
    for e in exprs:
        for node in _subexprs(e):
            if isinstance(node, ast.Ternary):
                key, negated = _cond_polarity(node.cond)
                (neg if negated else pos)[key] = None
    for key in pos:
        if key in neg:
            out.append(Issue(
                "warning", "W-NULL-COND",
                "the same condition is used both directly and negated in "
                "conditionals; on a null it is treated as false in one and true "
                "in the other, so the two results disagree for those rows - make "
                "it definite (e.g. count_true(x) == 1)"))
            break


def validate(program: ast.Program) -> list[Issue]:
    out: list[Issue] = []
    universes = {d.name for d in program.decls if isinstance(d, ast.UniverseDecl)}

    seen_top: set[str] = set()
    for decl in program.decls:
        # backtest/learn REFERENCE a name (none binds), so `strategy s {...}` followed by
        # `backtest s ...` is not a rebind (spec App. C). An ImportDecl has no name and is
        # resolved away in the pipeline before validation, so it skips via the getattr guard.
        if isinstance(decl, ast.OpaqueDecl):
            # the body is parsed and discarded (post-1.0, §1.2). Say so: `validate` is what
            # callers - the CLI, the MCP `validate` tool, agents told to check before trusting
            # an expression - rely on, and silence here reports a runnable program.
            out.append(Issue("warning", "W-PHASE-DEFERRED",
                             f"{decl.kind} '{decl.name}' parses but does not execute; "
                             f"{decl.kind} execution lands in a later phase"))
        # backtest/learn REFERENCE a name (none binds), so `strategy s {...}` followed by
        # `backtest s ...` is not a rebind (spec App. C).
        if isinstance(decl, ast.OpaqueDecl) and decl.kind in ("backtest", "learn"):
            continue
        name = getattr(decl, "name", None)
        if name is not None:
            if name in seen_top:
                out.append(Issue("error", "E-NAME-REBOUND",
                                 f"duplicate top-level declaration '{name}'"))
            seen_top.add(name)

    # universe roots must resolve (stocks or a declared universe) and must not cycle
    for decl in program.decls:
        if isinstance(decl, ast.UniverseDecl):
            root = ".".join(decl.root)
            if root != "stocks" and root not in universes:
                out.append(Issue("error", "E-UNIVERSE-UNKNOWN",
                                 f"universe '{decl.name}' has unknown root '{root}'"))
    by_name = {d.name: d for d in program.decls if isinstance(d, ast.UniverseDecl)}
    for name, decl in by_name.items():
        seen_chain = {name}
        cur = by_name.get(".".join(decl.root))
        while cur is not None:
            if cur.name in seen_chain:
                out.append(Issue("error", "E-UNIVERSE-CYCLE",
                                 f"universe '{name}' participates in a root cycle"))
                break
            seen_chain.add(cur.name)
            cur = by_name.get(".".join(cur.root))

    for decl in program.decls:
        match decl:
            case ast.UniverseDecl() if decl.where is not None:
                _check_expr(decl.where, set(), out)
            case ast.ModelDecl():
                _phase_warnings(decl, out)
                # Scoped per model: two models may legitimately use opposite
                # polarities of the same flag without their results ever meeting.
                _check_null_conditionals(
                    [st.expr for st in decl.statements
                     if isinstance(st, ast.Assignment) and st.expr is not None],
                    out)
                for col in sorted(_extract(ast.Program((decl,))).align_conflicts):
                    out.append(Issue("error", "E-ALIGN-CONFLICT",
                                     f"field '{col}' is referenced with conflicting @align coordinates "
                                     f"(plain vs overridden, or two different overrides) in model '{decl.name}'"))
                if decl.universe is not None and decl.universe not in universes:
                    out.append(Issue("error", "E-UNIVERSE-UNKNOWN",
                                     f"model '{decl.name}' references unknown universe '{decl.universe}'"))
                elif decl.universe is None and len(universes) > 1:
                    out.append(Issue("error", "E-UNIVERSE-UNKNOWN",
                                     f"model '{decl.name}' must declare 'on': multiple universes exist"))
                defined: set[str] = set()
                for st in decl.statements:
                    # bare `export NAME` (no RHS): surface an already-defined local; it neither
                    # rebinds nor introduces a new name, so it is checked apart from the rebound rule.
                    if isinstance(st, ast.Assignment) and st.expr is None:
                        if st.name not in defined:
                            out.append(Issue("error", "E-EXPORT-UNDEFINED",
                                             f"export '{st.name}' names no local defined earlier in "
                                             f"model '{decl.name}'"))
                        continue
                    if isinstance(st, ast.Assignment):
                        _check_expr(st.expr, defined, out)
                        if (not _is_ws_call(st.expr)) and _contains_ws(st.expr):
                            out.append(Issue("error", "E-MODEL-CONTEXT",
                                             "weighted_score() is legal only as the complete "
                                             "right-hand side of a model assignment"))
                    else:  # ScoreDecl
                        for c in st.cases:
                            _check_expr(c.cond, defined, out)
                    if st.name in defined:
                        out.append(Issue("error", "E-NAME-REBOUND",
                                         f"'{st.name}' is already defined in model '{decl.name}'"))
                    defined.add(st.name)
            case ast.SignalDecl():
                _phase_warnings(decl, out)
                if decl.universe is not None and decl.universe not in universes:
                    out.append(Issue("error", "E-UNIVERSE-UNKNOWN",
                                     f"signal '{decl.name}' references unknown universe '{decl.universe}'"))
                _check_expr(decl.expr, set(), out)
    return out
