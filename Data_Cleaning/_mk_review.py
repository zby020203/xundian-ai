# -*- coding: utf-8 -*-
"""生成空瓶口径裁决清单：已洗的 16 张 + 新抽 4 张 = 20 张，供用户本人看图裁决。"""
import csv
import random
from pathlib import Path

import common as C

OUT = C.OUTPUTS / "review_empty_bottle_20.csv"
COLS = ["image_id", "abs_path", "business_form", "business_dup", "photo_pos",
        "vlm_empty", "vlm_depth", "vlm_scene_error", "vlm_evidence",
        "human_has_empty_bottle", "human_what_business_meant", "human_note"]

wl = C.read_csv(C.WORKLIST_PATH)
master = {r["image_id"]: r for r in C.read_master()}
wash = {r["image_id"]: r for r in C.read_csv(C.OUTPUTS / "wash_pseudo.csv")}

eb = [r for r in wl if r["stratum"] == "empty_bottle"]
washed = [r for r in eb if r["image_id"] in wash]
rest = [r for r in eb if r["image_id"] not in wash]
extra = random.Random(42).sample(rest, max(0, 20 - len(washed)))
picked = washed + extra

rows = []
for r in picked:
    m = master.get(r["image_id"], {})
    w = wash.get(r["image_id"], {})
    cp = r.get("canonical_path", "")
    rows.append({
        "image_id": r["image_id"],
        "abs_path": str(C.ROOT / cp.replace("/", "\\")),
        "business_form": m.get("business_form", ""),
        "business_dup": m.get("business_dup", ""),
        "photo_pos": m.get("photo_pos", ""),
        "vlm_empty": w.get("empty_bottle", ""),
        "vlm_depth": w.get("depth_insufficient", ""),
        "vlm_scene_error": w.get("scene_error", ""),
        "vlm_evidence": w.get("evidence", ""),
        "human_has_empty_bottle": "",
        "human_what_business_meant": "",
        "human_note": "",
    })

with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
    wtr = csv.DictWriter(f, fieldnames=COLS)
    wtr.writeheader()
    wtr.writerows(rows)

print(f"已生成 {OUT}  共 {len(rows)} 张（已洗 {len(washed)} + 新抽 {len(extra)}）")
print("路径存在性校验:", sum(1 for r in rows if Path(r["abs_path"]).exists()), "/", len(rows))
for r in rows[:3]:
    print(" ", r["image_id"], r["abs_path"])
