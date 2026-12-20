"""Збирає інтерактивну HTML-презентацію з results/*.csv.

Запуск:  python tools/webdeck.py
Вихід:   JINX_interactive.html, один самодостатній файл без зовнішніх залежностей.
"""
import json
import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TEMPLATE = ROOT / "tools" / "deck_template.html"
OUT = ROOT / "index.html"


def rows(name, **kw):
    return pd.read_csv(RESULTS / name, **kw)


def build():
    warm = rows("warmup_table.csv")
    pca = rows("main_pca_wells.csv")
    var = rows("main_pca_variance.csv")
    heat = rows("main_structure_heatmap.csv", index_col=0)
    top = rows("main_top_features.csv")
    null = rows("main_permutation_null.csv")
    clf = rows("main_classification.csv").iloc[0]
    within = rows("main_within_dose.csv")
    shared = rows("main_shared_direction.csv")
    zprof = rows("warmup_profiles_z.csv", index_col=0)
    cos = rows("main_cosine_similarity.csv", index_col=0)
    bx = rows("bonus_X_profile.csv")
    brep = rows("bonus_replicate_consistency.csv")
    bcnt = rows("bonus_cellcount.csv")
    bev = rows("bonus_evidence.csv")
    bpos = rows("bonus_position_probe.csv")

    # Розкладка головного планшета: рядок -> умова. K у даних відсутній.
    plate = [
        ("B", "DMSO", "0.1%"), ("C", "Piperine", "EC90"), ("D", "Piperine", "EC50"),
        ("E", "Piperine", "EC20"), ("F", "Cmpd 1", "EC90"), ("G", "Cmpd 1", "EC50"),
        ("H", "Cmpd 1", "EC20"), ("I", "Cmpd 2", "EC90"), ("J", "Cmpd 2", "EC50"),
        ("K", None, None), ("L", "Cmpd 3", "EC90"), ("M", "Cmpd 3", "EC50"),
        ("N", "Cmpd 3", "EC20"), ("O", "Cmpd 2", "EC20"),
    ]

    warm_by_cond = {r["condition"]: r for _, r in warm.iterrows()}
    top_by_cond = {}
    for cond, g in top.groupby("condition"):
        top_by_cond[cond] = g.head(5)[["feature", "z", "channel", "kind"]].round(1).to_dict("records")

    data = {
        "plate": [
            {
                "row": r, "compound": c, "dose": d,
                "cells": None if c is None else round(float(warm_by_cond[f"{c} {d}"]["mean_cells"])),
                "pct": None if c is None else round(float(warm_by_cond[f"{c} {d}"]["pct_of_dmso"]), 1),
                "rms": None if c is None else round(float(warm_by_cond[f"{c} {d}"]["effect_size_rms_z"]), 2),
                "repro": None if c is None else round(float(warm_by_cond[f"{c} {d}"]["reproducibility"]), 2),
                "signal": None if c is None else str(warm_by_cond[f"{c} {d}"]["signal"]),
                "top": [] if c is None else top_by_cond.get(f"{c} {d}", []),
            }
            for r, c, d in plate
        ],
        "pca": {
            "wells": [
                {"x": round(float(r.PC1), 1), "y": round(float(r.PC2), 1),
                 "cells": int(r.cells), "cond": r.condition, "cmp": r.compound,
                 "dose": r.dose, "well": r.well, "rms": round(float(r.rms_z), 1)}
                for r in pca.itertuples()
            ],
            "var": [round(float(v), 3) for v in var["explained"].head(3)],
            "rho_cells": round(float(pca["PC1"].corr(pca["cells"], method="spearman")), 3),
        },
        "heat": {
            "conds": list(heat.index),
            "channels": list(heat.columns),
            "values": [[round(float(v), 1) for v in row] for row in heat.to_numpy()],
            # Для кожної умови й каналу: три ознаки з найбільшим |z|, зі знаком.
            # Без них клік по клітинці показував би лише те саме число іншими словами.
            "top": {
                cond: {
                    ch: [
                        {"f": f, "z": round(float(zprof.loc[cond, f]), 1)}
                        for f in zprof.loc[cond, [c for c in zprof.columns if c.endswith(ch)]]
                                      .abs().sort_values(ascending=False).head(3).index
                    ]
                    for ch in ("wv1", "wv2", "wv3", "wv4", "wv5")
                }
                for cond in heat.index
            },
        },
        "shared": {
            "n": len(shared),
            "rows": shared.round(1).to_dict("records"),
        },
        "cosine": {
            "labels": list(cos.index),
            "values": [[round(float(v), 2) for v in row] for row in cos.to_numpy()],
        },
        "perm": {
            "bins": [{"acc": round(float(r.accuracy), 3), "n": int(r.count)} for r in null.itertuples()],
            "total": int(null["count"].sum()),
            "ours": round(float(clf["condition_level_accuracy"]), 3),
            "p": round(float(clf["exact_p_value"]), 4),
            "well_level": round(float(clf["well_level_accuracy"]), 3),
            "within": within.round(4).to_dict("records"),
        },
        "bonus": {
            "profile": {
                dose: [
                    {"f": r.feature, "ch": r.channel,
                     "z": round(float(r.z_all11), 2),
                     "zcol": round(float(r.z_colmatched), 2),
                     "sdr": round(float(r.sd_ratio_to_dmso), 2),
                     "own": round(float(r.z_all11 / r.sd_ratio_to_dmso), 2)}
                    for r in bx[bx.dose == dose].itertuples()
                ]
                for dose in ("EC20", "EC50", "EC80")
            },
            "repro": brep.round(3).to_dict("records"),
            "count": bcnt.round(1).to_dict("records"),
            "evidence": {
                "classes": ["A антимітотики", "B HDAC", "C топоізомерази, ДНК",
                            "D Aurora, PLK", "E mTOR, синтез білка"],
                "rows": bev.to_dict("records"),
            },
            "position": [{"col": int(r.Column), "mean": round(float(r.mean)), "n": int(r.n)}
                         for r in bpos.itertuples()],
        },
    }
    return data


def main():
    data = build()
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("/*__DATA__*/", json.dumps(data, ensure_ascii=False))
    OUT.write_text(html, encoding="utf-8")
    size = OUT.stat().st_size
    print(f"{OUT.name}: {size/1024:.0f} KiB")
    assert size > 40_000, "файл підозріло малий, шаблон не підставився?"


if __name__ == "__main__":
    main()
