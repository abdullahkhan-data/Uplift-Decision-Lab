"""Command-line interface: ``uplift fit | evaluate | optimize | memo | run | export-site``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

import typer

from uplift_lab import __version__
from uplift_lab.config import load_config

app = typer.Typer(
    name="uplift",
    help="Uplift modelling with a decision layer: who to target, with which offer, "
    "and what it is worth.",
    no_args_is_help=True,
    add_completion=False,
)
data_app = typer.Typer(help="Dataset utilities.", no_args_is_help=True)
app.add_typer(data_app, name="data")

RunDir = Annotated[Path, typer.Option("--run", "-r", help="Run directory.")]


def _money(x: float) -> str:
    sign = "-" if x < 0 else ""
    return f"{sign}${abs(x):,.0f}"


def _print_estimators(results: dict[str, Any]) -> None:
    selected = results["selection"]["selected"]
    typer.echo(f"{'estimator':<22}{'arm':<16}{'qini':>8}{'95% CI':>20}{'auuc':>8}{'uplift@k':>10}")
    for est in results["estimators"]:
        mark = "*" if est["name"] == selected else " "
        for arm in est["arms"]:
            q = arm["qini_coefficient"]
            ci = f"[{q['lower']:.3f}, {q['upper']:.3f}]"
            typer.echo(
                f"{mark}{est['display_name']:<21}{arm['arm_name']:<16}{q['estimate']:>8.3f}"
                f"{ci:>20}{arm['auuc']['estimate']:>8.3f}{arm['uplift_at_k']['estimate']:>10.3f}"
            )
    typer.echo("* selected for decisions")


def _print_decision(results: dict[str, Any]) -> None:
    dec = results["decision"]
    alloc = dec["allocation"]
    budget = "none" if dec["budget"] is None else _money(dec["budget"])
    typer.echo(
        f"budget {budget}: targeting {alloc['n_targeted']:,} of {dec['population']:,} "
        f"customers ({alloc['method']} solver) -> "
        + ", ".join(f"{k}: {v:,}" for k, v in alloc["counts_by_arm"].items())
    )
    typer.echo(
        f"{'policy':<34}{'contacted':>10}{'cost':>10}{'incr. outcome (95% CI)':>34}{'profit':>11}"
    )
    unit = results["data"].get("outcome_unit", "money")

    def amount(x: float) -> str:
        return _money(x) if unit == "money" else f"{x:,.1f}"

    for p in dec["policies"]:
        o = p["incremental_outcome"]
        ci = f"{amount(o['estimate'])} [{amount(o['lower'])}, {amount(o['upper'])}]"
        typer.echo(
            f"{p['policy']:<34}{p['n_targeted']:>10,}{_money(p['total_cost']):>10}{ci:>34}"
            f"{_money(p['incremental_profit']['estimate']):>11}"
        )


@app.command()
def fit(
    config: Annotated[Path, typer.Option("--config", "-c", help="YAML experiment config.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Run directory to create.")],
) -> None:
    """Fit all configured estimators and select the primary one."""
    from uplift_lab.pipeline import fit_run

    state = fit_run(load_config(config), out)
    typer.echo(
        f"fitted {len(state.fit.models)} estimators on {state.train.n_samples:,} customers; "
        f"selected {state.fit.selected} -> {out}"
    )


@app.command()
def evaluate(run: RunDir) -> None:
    """Evaluate fitted estimators on the held-out customers."""
    from uplift_lab.pipeline import evaluate_run

    _print_estimators(evaluate_run(run))


@app.command()
def optimize(
    run: RunDir,
    budget: Annotated[
        float | None, typer.Option(help="Campaign budget (overrides config).")
    ] = None,
    capacity: Annotated[int | None, typer.Option(help="Maximum customers contacted.")] = None,
) -> None:
    """Choose who gets which treatment under the budget, and value the plan."""
    from uplift_lab.pipeline import optimize_run

    _print_decision(optimize_run(run, budget=budget, capacity=capacity))


@app.command()
def memo(
    run: RunDir,
    llm: Annotated[
        bool, typer.Option(help="Polish wording with an OpenAI-compatible LLM.")
    ] = False,
    out: Annotated[Path | None, typer.Option(help="Output stem (default: <run>/memo).")] = None,
) -> None:
    """Write the executive memo (Markdown + HTML) and verify every number in it."""
    from uplift_lab.pipeline import RESULTS_FILE, read_json
    from uplift_lab.report import build_memo, html_to_text, polish_memo

    results = read_json(run / RESULTS_FILE)
    if "decision" not in results:
        raise typer.BadParameter("run `uplift optimize` first", param_hint="--run")
    m = build_memo(results)
    md_report = m.check()
    html_report = m.check(html_to_text(m.html))
    stem = out or run / "memo"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".md").write_text(m.markdown, encoding="utf-8")
    stem.with_suffix(".html").write_text(m.html, encoding="utf-8")
    typer.echo(f"numeric consistency (markdown): {md_report.summary()}")
    typer.echo(f"numeric consistency (html): {html_report.summary()}")
    typer.echo(f"wrote {stem.with_suffix('.md')} and {stem.with_suffix('.html')}")
    if llm:
        polished = polish_memo(m)
        typer.echo(f"LLM polish: {polished.reason}")
        if polished.polished:
            target = stem.with_name(stem.name + ".polished.md")
            target.write_text(polished.markdown, encoding="utf-8")
            typer.echo(f"wrote {target}")
    if not (md_report.ok and html_report.ok):
        raise typer.Exit(code=1)


@app.command()
def run(
    config: Annotated[Path, typer.Option("--config", "-c", help="YAML experiment config.")],
    out: Annotated[Path, typer.Option("--out", "-o", help="Run directory to create.")],
) -> None:
    """Fit, evaluate, optimise and write the memo in one go."""
    from uplift_lab.pipeline import run_pipeline

    results = run_pipeline(load_config(config), out)
    _print_estimators(results)
    typer.echo("")
    _print_decision(results)
    memo(run=out, llm=False, out=None)


@app.command("export-site")
def export_site(
    run: RunDir,
    out: Annotated[Path, typer.Option("--out", "-o", help="Site data directory.")] = Path(
        "site/data"
    ),
    name: Annotated[str | None, typer.Option(help="Dataset key in the site data.")] = None,
) -> None:
    """Export curves, decile tables and the memo for the static site."""
    from uplift_lab.export import export_site_data

    path = export_site_data(run, out, name=name)
    typer.echo(f"wrote {path}")


@app.command()
def serve(
    run: RunDir,
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
) -> None:  # pragma: no cover - starts a server
    """Serve the selected model over HTTP (needs the [api] extra)."""
    import uvicorn

    from uplift_lab.api.app import create_app

    uvicorn.run(create_app(run), host=host, port=port)


@data_app.command("download")
def data_download(
    cache_dir: Annotated[Path | None, typer.Option(help="Cache directory.")] = None,
) -> None:
    """Download and checksum-verify the Hillstrom dataset into the local cache."""
    from uplift_lab.data import fetch_hillstrom

    typer.echo(f"verified {fetch_hillstrom(cache_dir)}")


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(__version__)
