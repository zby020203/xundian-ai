# -*- coding: utf-8 -*-
"""临时分析：清洗后子集里，空瓶头的 pos/neg 到底有多少、可信度如何。用完即删。"""
from collections import Counter, defaultdict

import common as C

wl = C.read_csv(C.WORKLIST_PATH)
master = {r["image_id"]: r for r in C.read_master()}
print("worklist 总量:", len(wl))
print("stratum 分布:", dict(Counter(r["stratum"] for r in wl)))

# 空瓶候选在子集里的分布（stratum 是优先级互斥分配，看有没有漏到别的层）
print("\n=== cand_empty_bottle=1 在子集里落在哪些 stratum ===")
print(" ", dict(Counter(r["stratum"] for r in wl if r.get("cand_empty_bottle") == "1")))
print("  子集内 cand_empty_bottle=1 总数:",
      sum(1 for r in wl if r.get("cand_empty_bottle") == "1"))
print("  全量主表 cand_empty_bottle=1 总数:",
      sum(1 for r in master.values() if r.get("cand_empty_bottle") == "1"))

# negative 池（=业务「无」）在子集里的可信度指标
neg = [r for r in wl if r["stratum"] == "negative"]
dup = Counter()
pos = Counter()
for r in neg:
    m = master.get(r["image_id"], {})
    dup[m.get("business_dup", "")] += 1
    pos[m.get("photo_pos", "")] += 1
print(f"\n=== negative 池 {len(neg)} 张（业务「无」）的可信度 ===")
print("  是否重复:", dict(dup))
print("  照片位置:", dict(pos.most_common()))
bad_scene = sum(c for p, c in pos.items() if p in ("餐区", "收银台"))
print(f"  位置本身即场景错误(餐区/收银台): {bad_scene} 张")
print(f"  同时 是否重复=是: {dup.get('是', 0)} 张 ({dup.get('是',0)/len(neg)*100:.1f}%)")

# 空瓶 pos 候选池的可信度
eb = [r for r in wl if r["stratum"] == "empty_bottle"]
dup2 = Counter()
note2 = 0
for r in eb:
    m = master.get(r["image_id"], {})
    dup2[m.get("business_dup", "")] += 1
    if (m.get("business_note") or "").strip():
        note2 += 1
print(f"\n=== empty_bottle 池 {len(eb)} 张（业务「空瓶」）===")
print("  是否重复:", dict(dup2), "| 元气备注非空:", note2)

# 空瓶头在子集里的可用样本账
print("\n=== 空瓶头训练样本账（子集 8165 张）===")
print(f"  pos 候选(业务空瓶)      : {len(eb)}")
print(f"  neg 候选(业务无)        : {len(neg)}")
other = len(wl) - len(eb) - len(neg)
print(f"  其他问题类(对空瓶头未知): {other}")
print(f"  pos:neg 候选比 = 1 : {len(neg)/len(eb):.2f}")
print(f"  子集内空瓶 pos 先验 = {len(eb)/len(wl)*100:.1f}%  vs 全量 {1183/35660*100:.1f}%")

# 已洗的 50 张里，空瓶头实际拿到什么
wash = C.read_csv(C.OUTPUTS / "wash_pseudo.csv")
print("\n=== 已洗 50 张的空瓶头产出 ===")
print("  pseudo_empty:", dict(Counter(r["pseudo_empty"] or "unknown" for r in wash)))
print("  按 stratum:", dict(Counter((r["stratum"], r["pseudo_empty"] or "unknown") for r in wash)))
