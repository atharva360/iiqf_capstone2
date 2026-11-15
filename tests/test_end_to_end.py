"""Smoke test: full agent pipeline on synthetic data, small config for speed."""
from capstone.agents.workflow import Supervisor
from capstone.config import load_config


def test_full_pipeline_offline():
    cfg = load_config()
    cfg["data"]["start"], cfg["data"]["end"] = "2019-01-01", "2024-12-31"
    cfg["models"]["rf_trees"] = 30
    cfg["split"]["walk_forward_splits"] = 3
    cfg["neural"]["max_epochs"] = 5
    cfg["forecast"]["initial_window"], cfg["forecast"]["step"] = 600, 40
    cfg["portfolio"]["max_weight"] = 0.4
    sup = Supervisor(cfg, offline=True)
    report = sup.run_all("H")
    statuses = {(r.agent, r.phase): r.status for r in sup.results}
    assert all(s != "failed" for s in statuses.values()), statuses
    assert len(sup.results) == 8
    assert "PENDING HUMAN REVIEW" in report.read_text()
    recs = sup.state["recommendations"]
    assert set(recs) == {"conservative", "balanced", "growth"}
