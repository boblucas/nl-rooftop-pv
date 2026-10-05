"""Per-building PV area error of out-of-fold features against the expert area truth.

Truth table (release labels, `area_truth.csv`): one row per expert building with drawn PV:
  sample_id, src (expert_mask | national_drawn), truth_m2 (all drawn PV pixels of the sample),
  inside (share of the truth inside the lean-corrected roof; NaN for re-judged rows),
  truth_src (v7 | to1: owned area re-judged on source-photo true orthos, 5 Oct 2026).
Prediction = <col> + cs_attached (owned area at the chosen threshold + attached annex PV).
"""
from __future__ import annotations

import json

import pandas as pd

from .metrics import area_errors


def evaluate(oof_csvs, truth_csv, folds=None, col="cs_area") -> dict:
    t = pd.read_csv(truth_csv)
    o = pd.concat([pd.read_csv(c) for c in oof_csvs], ignore_index=True)
    if folds is not None:
        o = o[o.fold.isin(folds)]
    o = o.drop_duplicates("sample_id").set_index("sample_id")
    m = t.join(o[[col, "cs_attached"]].rename(columns={col: "pred_main"}), on="sample_id", how="inner")
    m["pred"] = m.pred_main.fillna(0) + m.cs_attached.fillna(0)
    out = {}
    subsets = [("all", m), ("expert_mask", m[m.src == "expert_mask"]), ("national_drawn", m[m.src == "national_drawn"]),
               ("clean", m[m.inside >= 0.9])]
    if "truth_src" in m:
        subsets.append(("to1", m[m.truth_src == "to1"]))
    for name, sub in subsets:
        if len(sub):
            out[name] = area_errors(sub.pred.values, sub.truth_m2.values)
    return out


def print_report(r: dict):
    for k, v in r.items():
        print(f"{k:15s} n={v['n']:4d} med|err| {v['med_abs']*100:5.1f}%  within20 {v['within20']:.2f}  "
              f"within30 {v['within30']:.2f}  bias {v['bias']*100:+.1f}%")
    print(json.dumps(r))
