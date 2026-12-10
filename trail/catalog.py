"""Discovery core: catalog / describe over the schema, function, and source registries.

Shared engine behind every discovery front-end (REPL `?` meta-commands, the `trail
catalog` CLI, and - later - MCP tools and Jupyter magics). Returns CatalogResult (a
titled metadata table), never a panel: discovery is metadata, not computation.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import polars as pl

from trail.ops import OPS

from trail import ast
from trail.config import DEFAULT_CONFIG, Config
from trail.schema import active_schema
from trail.sources import all_available_fields
from trail.validate import KNOWN_FUNCTIONS


@lru_cache(maxsize=1)
def _stdlib_functions() -> dict[str, int]:
    """Bundled stdlib macro name -> parameter count (the derived layer). Internal
    helpers (names starting with '_') are hidden from discovery."""
    from trail.library import stdlib_source
    from trail.macro import collect_functions
    from trail.parser import parse_program

    funcs = collect_functions(parse_program(stdlib_source()))
    return {name: len(fd.params) for name, fd in funcs.items() if not name.startswith("_")}

# axis/summary derive from the single function registry (trail.ops.OPS)
_FUNC_META: dict[str, tuple[str, str]] = {n: (sp.axis, sp.summary) for n, sp in OPS.items()}


@dataclass(frozen=True)
class CatalogResult:
    """A titled metadata table. Renders in a terminal (str) and in Jupyter (_repr_html_)."""

    title: str
    frame: pl.DataFrame

    def __str__(self) -> str:
        return f"{self.title}\n{self.frame}"

    def _repr_html_(self) -> str:  # Jupyter rich display
        return f"<strong>{self.title}</strong>{self.frame._repr_html_()}"


def namespaces() -> list[str]:
    return sorted({c.split(".", 1)[0] for c in active_schema()})


def served_fields(config: Config = DEFAULT_CONFIG) -> frozenset[str]:
    """The fields `config`'s sources can actually serve.

    `active_schema()` is the union of every *installed* package's vocabulary: with
    trail-edgar installed it carries `edgar.*` whether or not the config uses edgar, and the
    bundled fixture contributes `income.*`/`balance.*` whether or not the fixture panel is in
    play. Discovery reports both - the vocabulary and the subset this config answers - so a
    field that would otherwise die at the data layer ("unable to find column") shows up as
    unserved first. Source construction failing (offline, missing credential) leaves the set
    empty rather than aborting discovery.
    """
    try:
        return frozenset(all_available_fields(config))
    except Exception:  # noqa: BLE001 - discovery degrades, never raises
        return frozenset()


def fields(namespace: str | None = None, config: Config = DEFAULT_CONFIG,
           served: frozenset[str] | None = None) -> CatalogResult:
    """Schema fields (optionally one namespace), each flagged with whether `config` serves it."""
    served = served_fields(config) if served is None else served
    items = [
        (c, spec.kind) for c, spec in active_schema().items()
        if namespace is None or c.split(".", 1)[0] == namespace
    ]
    frame = pl.DataFrame({
        "field": [c for c, _ in items],
        "kind": [k for _, k in items],
        "served": [c in served for c, _ in items],
    }).sort("field")
    where = f"Fields in '{namespace}'" if namespace else "All fields"
    n = sum(c in served for c, _ in items)
    return CatalogResult(f"{where} ({frame.height}, {n} served by this config)", frame)


def functions() -> CatalogResult:
    rows = {"function": [], "layer": [], "axis": [], "args": [], "summary": []}
    for n in sorted(KNOWN_FUNCTIONS):
        lo, hi = KNOWN_FUNCTIONS[n]
        axis, summary = _FUNC_META.get(n, ("", ""))
        rows["function"].append(n)
        rows["layer"].append("primitive")
        rows["axis"].append(axis)
        rows["args"].append(str(lo) if lo == hi else f"{lo}..{hi}")
        rows["summary"].append(summary)
    std = _stdlib_functions()
    for n in sorted(std):
        rows["function"].append(n)
        rows["layer"].append("derived")
        rows["axis"].append("")
        rows["args"].append(str(std[n]))
        rows["summary"].append("stdlib macro")
    return CatalogResult(f"Functions ({len(KNOWN_FUNCTIONS)} primitive + {len(std)} derived)",
                         pl.DataFrame(rows))


def sources(config: Config = DEFAULT_CONFIG) -> CatalogResult:
    names = sorted(config.sources)
    frame = pl.DataFrame({
        "source": names,
        "driver": [config.sources[n].driver for n in names],
    })
    precedence = ", ".join(f"{ns}=[{', '.join(chain)}]" for ns, chain in config.precedence.items())
    return CatalogResult(f"Sources ({len(names)}) | precedence: {precedence}", frame)


def _kv(title: str, pairs: list[tuple[str, str]]) -> CatalogResult:
    frame = pl.DataFrame({"property": [k for k, _ in pairs], "value": [v for _, v in pairs]})
    return CatalogResult(title, frame)


def _source_detail(name: str, spec) -> CatalogResult:
    """Source metadata plus a best-effort coverage view for a discoverable source.

    Instantiating a source can fail (e.g. a missing credential); that is reported
    inline rather than raised, so discovery stays usable without a live connection.
    """
    from trail.registry import resolve_driver

    rows: list[tuple[str, str]] = [("driver", spec.driver), ("options", str(spec.options))]
    try:
        src = resolve_driver(spec.driver)(spec.options)
    except Exception as e:  # instantiation/credential failure: report, do not raise
        rows.append(("discovery", f"unavailable ({e})"))
        return _kv(f"Source {name}", rows)
    try:
        caps = src.capabilities()
        rows.append(("frequency", caps.frequency))
        if caps.frequencies:
            rows.append(("frequencies", ", ".join(caps.frequencies)))
        if caps.entity_dim != "entity":
            rows.append(("entity_dim", f"{caps.entity_dim} (remapped onto entities via a bridge field)"))
        if caps.period_range:
            rows.append(("period_range", f"{caps.period_range[0]}..{caps.period_range[1]}"))
        if caps.provenance:
            rows.append(("provenance", caps.provenance))
        avail = src.available_fields()
        all_fields = active_schema()
        ns = {f.split(".", 1)[0] for f in avail}
        relevant = {c for c in all_fields if c.split(".", 1)[0] in ns}
        rows.append(("provides",
                     f"{len(avail & relevant)}/{len(relevant)} fields in [{', '.join(sorted(ns))}]"))
        missing = sorted(relevant - avail)
        if missing:
            rows.append(("unavailable_fields", ", ".join(missing)))
            for f in missing:  # a source may explain WHY (edgar: "no market data in filings")
                info = src.describe_field(f)
                if info is not None and info.note:
                    rows.append((f"  {f}", info.note))
    finally:
        try:
            src.close()
        except Exception:
            pass
    return _kv(f"Source {name}", rows)


def describe(target: tuple[str, ...], config: Config = DEFAULT_CONFIG) -> CatalogResult:
    dotted = ".".join(target)
    # category list-alls
    if target == ("functions",):
        return functions()
    if target == ("sources",):
        return sources(config)
    if target == ("fields",):
        return fields(config=config)
    # a specific field (dotted path in the schema)
    _schema = active_schema()
    if dotted in _schema:
        return _kv(f"Field {dotted}", [("column", dotted), ("kind", _schema[dotted].kind),
                                       ("served", str(dotted in served_fields(config)).lower())])
    # a namespace
    if len(target) == 1 and target[0] in namespaces():
        return fields(target[0], config)
    # a primitive function
    if len(target) == 1 and target[0] in KNOWN_FUNCTIONS:
        lo, hi = KNOWN_FUNCTIONS[target[0]]
        axis, summary = _FUNC_META.get(target[0], ("", ""))
        return _kv(f"Function {target[0]}", [
            ("layer", "primitive"), ("axis", axis),
            ("args", str(lo) if lo == hi else f"{lo}..{hi}"), ("summary", summary),
        ])
    # a derived (stdlib macro) function
    if len(target) == 1 and target[0] in _stdlib_functions():
        return _kv(f"Function {target[0]}", [
            ("layer", "derived"), ("args", str(_stdlib_functions()[target[0]])),
            ("kind", "stdlib macro"),
        ])
    # a source
    if len(target) == 1 and target[0] in config.sources:
        return _source_detail(target[0], config.sources[target[0]])
    return CatalogResult(
        f"Unknown catalog target: '{dotted}'",
        pl.DataFrame({"hint": ["try ? , ?fields, ?functions, ?sources, or ?<namespace>"]}),
    )


def catalog(config: Config = DEFAULT_CONFIG) -> CatalogResult:
    schema, served = active_schema(), served_fields(config)
    counts: dict[str, list[int]] = {}
    for c in schema:
        row = counts.setdefault(c.split(".", 1)[0], [0, 0])
        row[0] += 1
        row[1] += c in served
    ns = sorted(counts)
    frame = pl.DataFrame({
        "namespace": ns,
        "fields": [counts[n][0] for n in ns],
        "served": [counts[n][1] for n in ns],
    })
    title = (f"Trail catalog - {len(schema)} fields across {len(ns)} namespaces "
             f"({len(served & frozenset(schema))} served by this config), "
             f"{len(KNOWN_FUNCTIONS)} primitive + {len(_stdlib_functions())} derived functions, "
             f"{len(config.sources)} source(s). Use ?<namespace>, ?functions, ?sources, ?<name> for detail.")
    return CatalogResult(title, frame)


def evaluate_meta(node, config: Config = DEFAULT_CONFIG) -> CatalogResult:
    """Route a parsed meta-command AST node to the discovery core."""
    match node:
        case ast.MetaCatalog():
            return catalog(config)
        case ast.MetaDescribe():
            return describe(node.target, config)
    raise TypeError(f"not a meta-command: {type(node).__name__}")
