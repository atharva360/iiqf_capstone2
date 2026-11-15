"""Phase I: eight task-specific agents + supervisor with human oversight.

These are DETERMINISTIC agents (no LLM calls): each wraps one pipeline phase, checks its own
output, and returns an AgentResult. The Supervisor validates, flags inconsistencies, and writes
a report marked PENDING HUMAN REVIEW. No trade or advice is ever auto-approved.
To make an agent LLM-powered later, replace `run()` only; keep the AgentResult contract.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from .. import pipeline as P
from ..config import reports_dir
from ..logger import Logger
from ..recommend.engine import DISCLAIMER


@dataclass
class AgentResult:
    agent: str
    phase: str
    status: str                       # ok | warning | failed
    summary: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    finished_at: str = ""


class Agent:
    name = "base"
    phase = "-"
    requires: list[str] = []          # state keys that must exist before running

    def run(self, state, cfg, **kw) -> dict:
        raise NotImplementedError

    def execute(self, state, cfg, **kw) -> AgentResult:
        phase = self.phase
        if self.name == "market_prediction":
            phase = "C" if kw.get("stage", "classify") == "classify" else "E"
        logger = Logger(f"phase_{phase}_{self.name}", f"phase_{phase}_{self.name}.log")
        logger.info("Started")
        missing = [k for k in self.requires if k not in state]
        if missing:
            logger.error(f"Failed: missing upstream outputs {missing}")
            logger.info("Completed with status=failed")
            return AgentResult(self.name, self.phase, "failed",
                               warnings=[f"missing upstream outputs: {missing}"],
                               finished_at=datetime.now(timezone.utc).isoformat())
        try:
            summ = self.run(state, cfg, **kw)
            warns = list(summ.pop("warnings", []) or [])
            status = "warning" if warns else "ok"
            for warning in warns:
                logger.warning(warning)
        except Exception as e:  # noqa: BLE001
            summ, warns, status = {}, [f"{type(e).__name__}: {e}"], "failed"
            logger.error("Failed during agent execution", e)
        logger.info(f"Completed with status={status}")
        return AgentResult(self.name, self.phase, status, summ, warns,
                           datetime.now(timezone.utc).isoformat())


class DataAcquisitionAgent(Agent):
    name, phase = "data_acquisition", "A"

    def run(self, state, cfg, offline=False):
        s = P.phase_a(state, cfg, offline)
        w = []
        if not s["same_window"]:
            w.append("tickers do not share the same date window; see data_quality.json")
        if s["failures"]:
            w.append(f"failed tickers: {list(s['failures'])}")
        if offline:
            w.append("SYNTHETIC DATA - not for conclusions")
        return {**s, "warnings": w}


class IndicatorEngineeringAgent(Agent):
    name, phase, requires = "indicator_engineering", "B", ["panel"]

    def run(self, state, cfg):
        return P.phase_b(state, cfg)


class MarketPredictionAgent(Agent):
    name, phase, requires = "market_prediction", "C+E", ["dataset"]

    def run(self, state, cfg, stage="classify"):
        if stage == "classify":
            return P.phase_c(state, cfg)
        r = P.phase_e(state, cfg)
        w = []
        if "fallback" in state["nn_info"]["backend"]:
            w.append("torch missing: sklearn MLP fallback used (no early stopping)")
        return {**r, "warnings": w}


class ExplainabilityAgent(Agent):
    name, phase, requires = "explainability", "D", ["models_fitted"]

    def run(self, state, cfg):
        r = P.phase_d(state, cfg)
        return {**r, "warnings": [] if r["shap"] else ["shap not installed: permutation importance only"],
                "note": "importance is association, not causation"}


class ForecastingAgent(Agent):
    name, phase, requires = "forecasting", "F", ["panel"]

    def run(self, state, cfg):
        r = P.phase_f(state, cfg)
        return {**r, "warnings": r["warnings"]}


class PortfolioAgent(Agent):
    name, phase, requires = "portfolio", "G", ["panel", "split", "bench"]

    def run(self, state, cfg):
        return P.phase_g(state, cfg)


class RecommendationAgent(Agent):
    name, phase, requires = "recommendation", "H", ["latest", "forecasts", "compact", "conv_model"]

    def run(self, state, cfg):
        return P.phase_h(state, cfg)


class Supervisor:
    """Runs agents in order, validates, and writes the human-review report."""

    def __init__(self, cfg, offline=False):
        self.cfg, self.offline, self.state, self.results = cfg, offline, {}, []

    def _run(self, agent, **kw):
        res = agent.execute(self.state, self.cfg, **kw)
        self.results.append(res)
        return res

    def run_all(self, until="H"):
        plan = [(DataAcquisitionAgent(), "A", {"offline": self.offline}),
                (IndicatorEngineeringAgent(), "B", {}),
                (MarketPredictionAgent(), "C", {"stage": "classify"}),
                (ExplainabilityAgent(), "D", {}),
                (MarketPredictionAgent(), "E", {"stage": "neural"}),
                (ForecastingAgent(), "F", {}),
                (PortfolioAgent(), "G", {}),
                (RecommendationAgent(), "H", {})]
        for agent, ph, kw in plan:
            res = self._run(agent, **kw)
            if res.status == "failed":
                break                                   # do not build on broken upstream output
            if ph == until:
                break
        return self.validate()

    def validate(self):
        flags = []
        for r in self.results:
            if r.status == "failed":
                flags.append(f"{r.agent}: FAILED - {r.warnings}")
        times = [r.finished_at for r in self.results]
        if times != sorted(times):
            flags.append("timestamps out of order")
        te = self.state.get("test_table")
        if te is not None and (te["roc_auc"] > 0.65).any():
            flags.append("test ROC-AUC > 0.65 on daily direction is unusual: CHECK FOR LEAKAGE")
        perf = self.state.get("perf")
        if perf is not None and (perf["sharpe"] > 2.5).any():
            flags.append("Sharpe > 2.5 is suspicious: check lookahead and cost assumptions")
        self.flags = flags
        return self.write_report()

    def write_report(self):
        lines = ["# Supervisor report", "", "**STATUS: PENDING HUMAN REVIEW. Nothing here is approved.**", "",
                 f"> {DISCLAIMER}", "", "## Agent log"]
        for r in self.results:
            lines.append(f"- `{r.agent}` (phase {r.phase}): **{r.status}** at {r.finished_at}")
            lines += [f"  - warning: {w}" for w in r.warnings]
        lines += ["", "## Supervisor flags"] + ([f"- {f}" for f in self.flags] or ["- none"])
        perf = self.state.get("perf")
        if perf is not None:
            lines += ["", "## Out-of-sample portfolio performance", "", perf.round(4).to_markdown()
                      if _has_tabulate() else perf.round(4).to_string()]
        path = reports_dir("tables").parent / "supervisor_report.md"
        path.write_text("\n".join(lines))
        return path


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False
