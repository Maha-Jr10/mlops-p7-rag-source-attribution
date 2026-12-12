"""Runs every experiment, writes reports/results/*, logs everything to MLflow, then draws the figures.

    python -m ragattr.run_all            (or: make all, or: dvc repro)
"""
from __future__ import annotations

import json
import time

import mlflow
import numpy as np
import pandas as pd

from . import config, figures
from .detector import threshold_curve
from .engine import build_engine
from .experiments import detection, fidelity


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flat(v, key + "."))
        elif isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
            out[key] = float(v)
    return out


def main():
    P = config.params()
    R = config.RESULTS
    R.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("rag-source-attribution")
    engine = build_engine()

    # ---- Experiment 1: fidelity of the approximations
    t = time.time()
    with mlflow.start_run(run_name="exp1_fidelity"):
        mlflow.log_params({"k_values": P["retrieval"]["k_fidelity"], "utility": P["attribution"]["utility"],
                           "mc_permutations": P["attribution"]["mc_permutations"],
                           "kernel_budgets": P["attribution"]["kernel_budgets"], "repeats": P["attribution"]["repeats"],
                           "seed": P["seed"], "embedding": P["embedding"]["model"],
                           "tmc_tolerance": P["attribution"]["tmc_tolerance"], "beta": P["attribution"]["beta"],
                           "beta_samples": P["attribution"]["beta_samples"],
                           "contextcite_budgets": P["attribution"]["contextcite_budgets"]})
        fid = fidelity.run(engine)
        fid.to_csv(R / "fidelity_raw.csv", index=False)
        fs = fidelity.summarise(fid)
        fs.to_csv(R / "fidelity_summary.csv", index=False)
        for _, r in fs.iterrows():
            tag = f"k{int(r.k)}.{r.method}.b{int(r.budget)}"
            mlflow.log_metrics({f"{tag}.spearman": float(r.spearman), f"{tag}.top1": float(r.top1),
                                f"{tag}.calls": float(r.calls)})
        mlflow.log_metric("seconds", time.time() - t)
        mlflow.log_artifact(str(R / "fidelity_summary.csv"))
    print("exp1 done")

    # ---- Experiments 2 and 3: hallucination alert and citations
    t = time.time()
    with mlflow.start_run(run_name="exp2_detection"):
        mlflow.log_params({"k": P["retrieval"]["k"], "utility": P["detection"]["utility"],
                           **{f"generator.{a}": b for a, b in P["generator"].items()}})
        det, details = detection.run(engine)
        det.to_csv(R / "detection.csv", index=False)
        (R / "attributions.json").write_text(json.dumps(details, indent=1), encoding="utf-8")
        summ = detection.summarise_detection(det, "fabricated")
        summ_inc = detection.summarise_detection(det, "incorrect")
        (R / "detection_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        (R / "detection_summary_incorrect.json").write_text(json.dumps(summ_inc, indent=1), encoding="utf-8")
        tune = det["split"] == "tune"
        curve = threshold_curve(det.loc[tune, "exact_total"], det.loc[tune, "fabricated"])
        (R / "threshold_curve.json").write_text(json.dumps(curve), encoding="utf-8")
        mlflow.log_metrics(_flat({k: v for k, v in summ.items() if k != "per_scenario"}))
        mlflow.log_metric("seconds", time.time() - t)
        for f in ("detection_summary.json", "detection.csv"):
            mlflow.log_artifact(str(R / f))
    print("exp2 done")

    with mlflow.start_run(run_name="exp3_citations"):
        cit, cs = detection.citation_study(det, details, tuple(P["attribution"]["contrib_shares"]))
        cit.to_csv(R / "citations.csv", index=False)
        (R / "citations_summary.json").write_text(json.dumps(cs, indent=1), encoding="utf-8")
        mlflow.log_param("contrib_share", cs["share"])
        mlflow.log_metrics(_flat(cs))
        mlflow.log_artifact(str(R / "citations_summary.json"))
    print("exp3 done")

    figures.make_all()
    engine.embedder.save()
    print(pd.read_csv(R / "fidelity_summary.csv").round(3).to_string())
    print(json.dumps({k: v for k, v in summ.items() if k != "per_scenario"}, indent=1)[:1500])


if __name__ == "__main__":
    main()
