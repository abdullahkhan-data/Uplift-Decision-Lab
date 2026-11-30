"""Deterministic one-page executive memo built from a run's ``results.json``.

Every number goes through a :class:`~uplift_lab.report.facts.FactSheet`, so the
memo can be verified - before and after any optional LLM polishing - by
:func:`~uplift_lab.report.consistency.check_consistency`.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from typing import Any

from uplift_lab import __version__
from uplift_lab.report.consistency import ConsistencyReport, check_consistency
from uplift_lab.report.document import Bullets, Document, Heading, Paragraph, Table
from uplift_lab.report.facts import FactSheet

#: Facts that must survive any rewrite of the memo.
REQUIRED_FACTS = (
    "rec.n_targeted",
    "rec.revenue",
    "rec.revenue_lo",
    "rec.revenue_hi",
    "rec.profit",
)

_DATA_LABELS = {"hillstrom": "the Hillstrom MineThatData e-mail experiment (public)"}


@dataclass(frozen=True)
class Memo:
    """A rendered memo with the facts it is allowed to state."""

    document: Document
    facts: FactSheet

    @property
    def markdown(self) -> str:
        """Markdown rendering."""
        return self.document.to_markdown()

    @property
    def html(self) -> str:
        """Standalone HTML rendering."""
        return self.document.to_html()

    def check(self, text: str | None = None) -> ConsistencyReport:
        """Verify ``text`` (default: this memo's Markdown) against the facts."""
        return check_consistency(
            self.markdown if text is None else text, self.facts, required=REQUIRED_FACTS
        )


def html_to_text(page: str) -> str:
    """Visible text of an HTML page (drops ``<style>``/``<script>`` and tags)."""
    page = re.sub(r"<(style|script)\b.*?</\1>", " ", page, flags=re.DOTALL | re.IGNORECASE)
    text = html.unescape(re.sub(r"<[^>]+>", " ", page))
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class _Ctx:
    """Shared state while rendering the sections."""

    results: dict[str, Any]
    f: FactSheet
    doc: Document

    @property
    def data(self) -> dict[str, Any]:
        return dict(self.results["data"])

    @property
    def dec(self) -> dict[str, Any]:
        return dict(self.results["decision"])

    @property
    def rec(self) -> dict[str, Any]:
        return dict(self.dec["policies"][0])

    @property
    def outcome(self) -> str:
        return str(self.data["outcome"])

    @property
    def chosen(self) -> dict[str, Any]:
        selected = self.results["selection"]["selected"]
        return dict(next(e for e in self.results["estimators"] if e["name"] == selected))

    @property
    def level(self) -> str:
        return self.f.pct("ci_level", 0.95, 0)

    @property
    def money_outcome(self) -> bool:
        return bool(self.data.get("outcome_unit", "money") == "money")

    def amount(self, key: str, value: float, *, per_customer: bool = False) -> str:
        """Format an amount of the outcome: money for revenue, plain number for counts."""
        if self.money_outcome:
            return self.f.money(key, value, 2 if per_customer else 0)
        return self.f.number(key, value, 4 if per_customer else 1)

    def ci(self, key: str, est: dict[str, Any], *, outcome: bool = False) -> tuple[str, str, str]:
        fmt = self.amount if outcome else self.f.money
        return (
            fmt(key, float(est["estimate"])),
            fmt(f"{key}_lo", float(est["lower"])),
            fmt(f"{key}_hi", float(est["upper"])),
        )


def _join(parts: list[str]) -> str:
    if not parts:
        return "nobody"
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _recommendation(c: _Ctx) -> None:
    f, rec, dec = c.f, c.rec, c.dec
    population = f.count("population", dec["population"])
    n_t = f.count("rec.n_targeted", rec["n_targeted"])
    share = f.pct("rec.share", rec["n_targeted"] / dec["population"])
    rev, rev_lo, rev_hi = c.ci("rec.revenue", rec["incremental_outcome"], outcome=True)
    profit, profit_lo, profit_hi = c.ci("rec.profit", rec["incremental_profit"])
    cost = f.money("rec.cost", rec["total_cost"])
    if dec["budget"] is not None:
        budget_txt = f"within the {f.money('budget', dec['budget'])} budget"
    else:
        budget_txt = "with no budget limit"
    who = _join(
        [
            f"{f.count(f'rec.count.{name}', n)} the {name}"
            for name, n in rec["counts_by_arm"].items()
            if n > 0
        ]
    )
    c.doc.add(Heading("Recommendation"))
    c.doc.add(
        Paragraph(
            f"Contact {n_t} of {population} customers ({share}) - send {who} - "
            f"{budget_txt}, choosing customers and offers with the "
            f"{c.chosen['display_name']} uplift model. Expected incremental {c.outcome}: "
            f"**{rev}** ({c.level} CI {rev_lo} to {rev_hi}); expected incremental profit after "
            f"contact costs of {cost}: **{profit}** ({c.level} CI {profit_lo} to {profit_hi})."
        )
    )
    if rec.get("roi") is not None:
        c.doc.add(
            Paragraph(
                f"Return on contact spend: {f.ratio('rec.roi', rec['roi'])} "
                "(incremental profit divided by contact cost)."
            )
        )
    vs = dec.get("vs_random")
    if vs:
        d_est, d_lo, d_hi = c.ci("vs_random.profit", vs["incremental_profit"])
        significant = float(vs["incremental_profit"]["lower"]) > 0
        verdict = (
            "so the model's ranking adds value beyond the offer and budget choice."
            if significant
            else "an interval that includes zero: on this data the targeting model is not "
            "reliably better than picking the same number of customers at random, so most of "
            "the value comes from the choice of offer and budget."
        )
        c.doc.add(
            Paragraph(
                f"Against random selection of the same number of customers, the uplift ranking "
                f"adds **{d_est}** profit ({c.level} CI {d_lo} to {d_hi}), {verdict}"
            )
        )
    over = [
        (i, p)
        for i, p in enumerate(dec["policies"])
        if not p.get("within_budget", True)
        and float(p["incremental_profit"]["estimate"])
        > float(rec["incremental_profit"]["estimate"])
    ]
    if over:
        i, best = max(over, key=lambda ip: float(ip[1]["incremental_profit"]["estimate"]))
        b_est, b_lo, b_hi = c.ci(f"p{i}.profit", best["incremental_profit"])
        c.doc.add(
            Paragraph(
                f"**The budget is binding.** {best['policy']} would cost "
                f"{f.money(f'p{i}.cost', best['total_cost'])} and earn an estimated {b_est} "
                f"profit ({c.level} CI {b_lo} to {b_hi}); consider raising the budget."
            )
        )


def _comparison(c: _Ctx) -> None:
    rows = []
    for i, p in enumerate(c.dec["policies"]):
        r_est, r_lo, r_hi = c.ci(f"p{i}.revenue", p["incremental_outcome"], outcome=True)
        rows.append(
            [
                p["policy"] + ("" if p.get("within_budget", True) else " (over budget)"),
                c.f.count(f"p{i}.n", p["n_targeted"]),
                c.f.money(f"p{i}.cost", p["total_cost"]),
                f"{r_est} ({r_lo} to {r_hi})",
                c.f.money(f"p{i}.profit", float(p["incremental_profit"]["estimate"])),
            ]
        )
    c.doc.add(Heading("Why this plan"))
    c.doc.add(
        Table(
            ["Policy", "Contacted", "Cost", f"Incremental {c.outcome} ({c.level} CI)", "Profit"],
            rows,
            ["l", "r", "r", "r", "r"],
        )
    )
    c.doc.add(
        Paragraph(
            "All figures are doubly robust estimates on held-out customers the models never "
            "saw, so they measure what each policy would have earned in this experiment."
        )
    )


def _who(c: _Ctx) -> None:
    counts = c.rec["counts_by_arm"]
    main_arm = max(counts, key=lambda a: counts[a])
    items = []
    for j, s in enumerate(c.dec["segments"].get(main_arm, [])):
        if s["label"] == "Uncertain":
            continue
        for ci, cond in enumerate(s["conditions"]):
            for side in ("lower", "upper"):
                if cond[side] is not None:
                    c.f.number(f"seg{j}.c{ci}.{side}", cond[side], 1)
        lift = c.amount(f"seg{j}.uplift", s["observed_uplift"], per_customer=True)
        size = c.f.count(f"seg{j}.n", s["n_eval"])
        items.append(
            f"**{s['label']}** - {s['rule']}: the {main_arm} changes {c.outcome} by {lift} "
            f"per customer ({size} held-out customers)."
        )
    if not items:
        items.append(
            f"No segment's {main_arm} effect is distinguishable from zero on its own; the "
            "gain comes from ranking individuals rather than from a simple rule."
        )
    c.doc.add(Heading("Who to target"))
    c.doc.add(Bullets(items))


def _risks(c: _Ctx) -> None:
    f, dec = c.f, c.dec
    zero, one = f.count("scale.zero", 0), f.count("scale.one", 1)
    q_parts = []
    for a in c.chosen["arms"]:
        q, arm = a["qini_coefficient"], a["arm"]
        q_parts.append(
            f"{a['arm_name']} {f.number(f'q.{arm}', q['estimate'])} "
            f"({f.number(f'q.{arm}_lo', q['lower'])} to {f.number(f'q.{arm}_hi', q['upper'])})"
        )
    risks = [
        f"Model ranking quality (Qini coefficient, {zero} = random, {one} = perfect): "
        + "; ".join(q_parts)
        + "."
    ]
    if float(c.rec["incremental_profit"]["lower"]) <= 0:
        risks.append(
            "The profit interval includes zero or losses: treat the roll-out as a measured "
            "pilot, not a certain gain."
        )
    tor = dec["sensitivity"]["tornado"]
    low_u = tor["uplift"][0]
    swing = f.pct("tornado.swing", 1 - low_u["uplift_multiplier"], 0)
    base = f.money("model.profit", dec["allocation"]["expected_profit_model"])
    high_cost = f.money("tornado.cost_high", tor["cost_per_contact"][1]["profit"])
    risks.append(
        f"The model itself expects {base} profit from this plan; if true effects are {swing} "
        f"smaller it would be {f.money('tornado.uplift_low', low_u['profit'])}, and if contact "
        f"costs are {swing} higher, {high_cost}."
    )
    econ = dec["economics"]
    costs = "; ".join(
        f"{e['name']} costs {f.money(f'econ.{i}.cost', e['cost_per_contact'], 2)} per contact"
        for i, e in enumerate(econ)
    )
    risks.append(
        f"Economics are assumptions: {costs}, and each unit of {c.outcome} is worth "
        f"{f.money('econ.value', econ[0]['value_per_unit'], 2)} of gross profit."
    )
    excl = dec["exclusions"]
    if excl["rules"]:
        n_ex = f.count("excluded", dec["population"] - excl["n_eligible"])
        names = ", ".join(r["name"] for r in excl["rules"])
        risks.append(f"Exclusion rules ({names}) removed {n_ex} customers before targeting.")
    fair = dec.get("fairness")
    if fair:
        ratio = "n/a" if fair["ratio"] is None else f.number("fair.ratio", fair["ratio"])
        status = "passes" if fair["passed"] else "fails"
        risks.append(
            f"Targeting-rate ratio across {fair['attribute']} groups is {ratio} "
            f"(lowest / highest), which {status} the "
            f"{f.number('fair.threshold', fair['threshold'])} screening threshold"
            + ("." if fair["passed"] else "; review the targeting rule before launch.")
        )
    c.doc.add(Heading("Risks and guardrails"))
    c.doc.add(Bullets(risks))


def _measurement(c: _Ctx) -> None:
    f = c.f
    meas = c.dec.get("measurement", {})
    items = []
    hold = meas.get("holdout")
    if hold:
        mde = c.amount("hold.mde", hold["minimum_detectable_effect"], per_customer=True)
        expected = c.amount("hold.expected", hold["expected_effect"], per_customer=True)
        items.append(
            f"Hold back a random {f.pct('hold.fraction', hold['holdout_fraction'])} of the "
            f"selected customers ({f.count('hold.n', hold['n_holdout'])}) as a control group. "
            f"This detects a per-customer effect of "
            f"{mde} with "
            f"{f.pct('hold.power_target', hold.get('power_target', 0.8), 0)} power; the "
            f"expected effect is {expected} "
            f"(power {f.pct('hold.power', hold['power_at_expected_effect'], 0)})."
        )
        if hold["power_at_expected_effect"] < hold.get("power_target", 0.8):
            items.append(
                "The holdout is capped to limit forgone revenue, so a single campaign wave is "
                "under-powered: pool several waves or extend the measurement window before "
                "concluding."
            )
    pilot = meas.get("pilot_proportions")
    secondary = c.data.get("secondary_outcome")
    if pilot and secondary:
        items.append(
            f"For a fresh A/B pilot on {secondary}, "
            f"{f.count('pilot.n_t', pilot['n_treatment'])} treated and "
            f"{f.count('pilot.n_c', pilot['n_control'])} control customers detect a lift from "
            f"{f.pct('pilot.p_c', pilot['p_control'], 2)} to "
            f"{f.pct('pilot.p_t', pilot['p_treatment'], 2)}."
        )
    items.append(
        "Report incremental revenue and profit against the holdout each week; refit the "
        "model when the measured effect drifts outside the interval above."
    )
    c.doc.add(Heading("Measurement plan"))
    c.doc.add(Bullets(items))


def _footer(c: _Ctx) -> None:
    data = c.data
    if data.get("synthetic"):
        src = "synthetic data with known effects"
    else:
        src = _DATA_LABELS.get(data["name"], data["name"])
    n_est = c.f.count("n_estimators", len(c.results["estimators"]))
    c.doc.add(
        Paragraph(
            f"Method: {n_est} uplift estimators compared on held-out data; data: {src}. "
            f"Generated by uplift-decision-lab v{__version__}; every number above is checked "
            "against the run's results file."
        )
    )


def build_memo(results: dict[str, Any]) -> Memo:
    """Render the executive memo for a completed run."""
    title = f"Targeting recommendation: {results['experiment']['name']}"
    c = _Ctx(results, FactSheet(), Document(title))
    if c.data.get("synthetic"):
        c.doc.add(
            Paragraph(
                "**Synthetic data.** All figures below come from a simulated experiment used "
                "to validate the method, not from a real campaign."
            )
        )
    for section in (_recommendation, _comparison, _who, _risks, _measurement, _footer):
        section(c)
    return Memo(c.doc, c.f)
