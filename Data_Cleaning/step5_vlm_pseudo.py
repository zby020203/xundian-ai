# -*- coding: utf-8 -*-
"""Data_Cleaning ⑤VLM 预标：云端强视觉模型（VL）对 canonical 图打五类伪标签。

定位
----
- 接在 step1~4 之后，是数据生产线的预标环节：消费 worklist + canonical 图，产出
  label_source=vlm_pseudo 的**训练伪标签**（喂模型 A 结构化字段 / 模型 B 每类二值头）。
- 产物落 Data_Cleaning/outputs/，统计追加进 run_summary.json（common.bump_summary）。
- 这是训练伪标签，不是评估真值；评估集仍须人工签认，严禁拿本脚本输出自评（循环评估）。

口径同源（关键）
----------------
复用 audit 识别链路的纯函数口径，保证洗出的标签与识别判定一致：
- vlm._b64 缩略图、VLMClient._parse 解析、VLMClient._normalize(parsed, []) 关补偿层
  只做协议归一 + 场景白名单推导；
- 三态判据与 rules 同源（已离线自检逐例一致）。
audit 包 __init__ 轻量（无 torch），vlm/rules 仅依赖 requests/PIL/numpy，正常 import 即可。
洗数据 PROMPT(wash_v1) 要求强模型**直接输出 depth 枚举**，无需 2B 的 behind 补偿层。

三态伪标签
----------
每类 positive(1) / negative(0) / unknown("")；unknown（遮挡/不可判/拍屏不适用）**排除出
训练**，绝不当负样本——不把“没查”洗成“没问题”。这是“按片启用字段”质量闸的数据基础。

用法
----
    # 先空跑：验证抽样与图片定位，不调 API、不花额度
    python step5_vlm_pseudo.py --dry-run
    # 填好 config.json 的 wash.api.model（必须视觉模型，如 qwen-vl-max），设环境变量 key
    #   PowerShell:  $env:DASHSCOPE_API_KEY="sk-xxxx"
    python step5_vlm_pseudo.py
    python step5_vlm_pseudo.py --total 50 --model qwen-vl-max   # 覆盖参数
    python step5_vlm_pseudo.py                                  # 重跑自动跳过已洗 image_id

申请清单：阿里云账号+实名 → 开通百炼 → 创建 API-KEY → 选对**视觉**模型并确认其免费额度
→ 出域许可覆盖该服务商。文本旗舰（qwen-max 系）看不了图，不能用于洗数据。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter

import requests
from PIL import Image

import common

# 正常 import audit 包（vlm.py 有相对导入，不能按文件路径加载）；__init__ 轻量无 torch。
sys.path.insert(0, str(common.AUDIT))
from audit import rules, vlm                          # noqa: E402
from audit.logutil import get_logger, setup_logging   # noqa: E402

log = get_logger("wash")

PROMPT_VERSION = "wash_v1"

# 洗数据提示词：与 audit 五类口径一致，但要求强模型直接输出 depth 枚举（无需 2B 补偿层）。
# 字段描述只写问句、不写可抄的答案句（防鹦鹉学舌）；看不到的填 unknown，禁止猜测。
WASH_PROMPT = """你是零售巡店的图像审核员。先观察后结论，看不到的填 unknown，禁止猜测。
注意：摆拍陈列往往恰恰表现为“单排、等距、正对镜头”，整齐不是合格依据。
元气森林产品：气泡水、外星人电解质水、维C水、维B水、冰茶、好望水。
空瓶判据：饮料本身是透明液体；密封透明瓶默认判有液体，仅当液面线清晰可见（液面低于瓶肩）或瓶口敞开/瓶身压瘪才计空瓶。
纵深判据：前排元气瓶正后方仍有元气产品即合格（不限排数）；后方无产品或只有他牌即纵深不足；后方被遮挡看不清填 unknown。
场景白名单：仅 饮料货架/饮料冰柜(含他司)/割箱堆箱/端架 为合法陈列位，其余一律场景错误。

只输出 JSON，字段按序：
1. around：一句话，陈列面周围是什么非元气商品
2. behind：一句话，前排元气瓶正后方是什么
3. empty_obs：一句话，陈列面有无无液体的透明空瓶、约几支
4. scene：枚举 drink_shelf/drink_freezer/case_display/endcap/snack_shelf/other_shelf/counter/table/outdoor/storage/screen/other/unknown
5. is_screen：拍屏幕/翻拍=true（UI、状态栏、机身边框、摩尔纹、拼接缝）
6. empty_bottle_count：整数，依据 empty_obs；没有=0，看不清=-1
7. depth：枚举 yes(后方有元气)/no(后方无产品或他牌)/unknown(被遮挡看不清)
8. single_row：元气只摆一排等距正对镜头=true
9. confidence：0到1
10. reason：一句中文总结"""

# 输出 CSV 列：溯源 + 结构化字段（喂模型 A）+ 三态伪标签（喂模型 B）+ 状态。
CSV_FIELDS = [
    "image_id", "image_path", "canonical_path", "stratum",
    "around", "behind", "empty_obs", "scene", "is_screen",
    "empty_bottle_count", "depth", "single_row", "confidence", "reason",
    "pseudo_scene", "pseudo_depth", "pseudo_empty", "pseudo_screen",
    "label_source", "model", "prompt_version", "status", "error", "washed_at",
]


def sample_stratified(rows: list, alloc: dict, seed: int) -> list:
    """按 stratum 配额抽样；某层不足则全取，缺口不强行补到别层（保持分层语义）。"""
    rng = random.Random(seed)
    by = {}
    for r in rows:
        by.setdefault(r.get("stratum", "?"), []).append(r)
    picked = []
    for stratum, n in alloc.items():
        pool = by.get(stratum, [])
        if not pool:
            log.warning("[sample] stratum=%s 在 worklist 中不存在，跳过", stratum)
            continue
        take = min(int(n), len(pool))
        if take < int(n):
            log.warning("[sample] stratum=%s 配额 %s 但池仅 %s，全取", stratum, n, len(pool))
        picked.extend(rng.sample(pool, take))
    rng.shuffle(picked)
    return picked


def sample_random(rows: list, categories: list, total: int, seed: int) -> list:
    """随机抽样：从指定摆拍类别的候选图（cand_<cat>=1）里随机抽 total 张。

    用候选标志（多标签）而非优先级 stratum 筛选，保留共现样本；
    套拍/负样本/黑盒（三类 cand 全 0）自然被排除。随机即按池自然比例，不设类别配额。
    """
    cols = ["cand_" + c for c in categories]
    pool = [r for r in rows if any(str(r.get(c, "0")).strip() == "1" for c in cols)]
    rng = random.Random(seed)
    take = min(int(total), len(pool))
    if take < int(total):
        log.warning("[sample] 候选池仅 %s 张，不足配额 %s，全取", len(pool), total)
    picked = rng.sample(pool, take)
    log.info("[sample] 三类摆拍候选池=%s 张，随机抽 %s 张", len(pool), take)
    return picked


def derive_tri_state(norm: dict) -> dict:
    """从归一化字段推导每类三态伪标签，判据与 rules 同源。

    1=positive, 0=negative, ""=unknown/不适用（排除出训练）。
    拍屏时场景/纵深/空瓶判定不适用（主问题归套拍-相似图），置 ""。
    """
    is_screen = bool(norm.get("is_screen"))
    out = {"screen": 1 if is_screen else 0}
    if is_screen or not norm.get("scene_known"):
        out["scene"] = ""
    else:
        out["scene"] = 1 if norm.get("scene_error") else 0
    if is_screen:
        out["depth"] = ""
    else:
        d = str(norm.get("depth", "unknown")).lower()
        out["depth"] = 1 if d == "no" else (0 if d == "yes" else "")
    if is_screen:
        out["empty"] = ""
    else:
        n = int(norm.get("empty_bottle_count", -1))
        out["empty"] = "" if n < 0 else (1 if n > 0 else 0)
    return out


def call_cloud(api: dict, im: Image.Image, api_key: str) -> dict:
    """OpenAI 兼容 /chat/completions 调用云端 VL，返回 {status, parsed/raw, error}。

    复用 vlm._b64 缩略图与 VLMClient._parse 解析，保证与识别链路同一套信封/解析口径。
    """
    b64 = vlm._b64(im, int(api.get("image_max_side", 1024)))
    endpoint = str(api["base_url"]).rstrip("/") + "/chat/completions"
    payload = {
        "model": api["model"],
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": WASH_PROMPT},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]}],
        "stream": False,
        "temperature": float(api.get("temperature", 0.1)),
        "max_tokens": int(api.get("max_tokens", 1500)),
    }
    # 思考开关：Qwen3 系混合思考模型可能默认开思考，把 token 预算耗在 reasoning 上
    # 导致 content 恒空（本地 qwen3-vl:2b 实测坑）。洗数据要直接 JSON，默认关思考。
    # 三态：false/true 下发 enable_thinking；null 省略该参数（模型不支持时用，避免 400）。
    # 注意：百炼兼容层开思考(true)通常要求 stream=true，本脚本非流式，故洗数据保持 false。
    et = api.get("enable_thinking", False)
    if et is not None:
        payload["enable_thinking"] = bool(et)
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    retries = int(api.get("retries", 2))
    last_err = ""
    for attempt in range(retries + 1):
        try:
            r = requests.post(endpoint, json=payload, headers=headers,
                              timeout=int(api.get("timeout", 120)))
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                log.error("[cloud] %s", last_err)
                if r.status_code in (429, 500, 502, 503) and attempt < retries:
                    time.sleep(2 * (attempt + 1))
                    continue
                return {"status": "error", "error": last_err}
            data = r.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message", {}) or {}
            text = str(msg.get("content") or "")
            finish = choice.get("finish_reason")
            usage = data.get("usage", {}) or {}
            thinking = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            if not text.strip():
                # 思考耗尽预算指纹：finish_reason=length + completion_tokens≈max_tokens + thinking 非空。
                err = (f"模型输出为空（finish_reason={finish} "
                       f"completion_tokens={usage.get('completion_tokens')} thinking_len={len(thinking)}）")
                if thinking and finish == "length":
                    err += "——疑似思考耗尽 token 预算，确认 wash.api.enable_thinking=false"
                log.error("[cloud] %s", err)
                return {"status": "empty_response", "error": err, "raw": ""}
            log.debug("[cloud] finish_reason=%s completion_tokens=%s thinking_len=%s",
                      finish, usage.get("completion_tokens"), len(thinking))
            parsed = vlm.VLMClient._parse(text)
            if parsed.get("parse_error"):
                return {"status": "parse_error", "error": "输出无法解析为 JSON", "raw": text[:300]}
            return {"status": "ok", "parsed": parsed, "raw": text[:300]}
        except Exception as e:
            last_err = str(e)
            log.error("[cloud] 调用异常（第 %s 次）：%s", attempt + 1, last_err)
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    return {"status": "error", "error": last_err}


def already_done(csv_path) -> set:
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        return {r["image_id"] for r in csv.DictReader(f) if r.get("image_id")}


def main() -> int:
    ap = argparse.ArgumentParser(description="Data_Cleaning ⑤VLM 预标（云端 VL 五类伪标签）")
    ap.add_argument("--total", type=int, default=None, help="覆盖抽样总数")
    ap.add_argument("--model", default=None, help="覆盖视觉模型 id（必须支持图片输入）")
    ap.add_argument("--base-url", default=None, help="覆盖 OpenAI 兼容 endpoint")
    ap.add_argument("--api-key", default=None, help="API key（缺省读环境变量，勿写进文件）")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--mode", default=None, choices=["random", "stratified"],
                    help="抽样模式：random=按类别候选随机抽（默认）；stratified=按 alloc 分层配额")
    ap.add_argument("--dry-run", action="store_true", help="只抽样+校验图片定位，不调 API")
    ap.add_argument("--no-resume", action="store_true", help="不跳过已洗 image_id，从头重洗")
    ap.add_argument("--log-level", default="info",
                    choices=["debug", "info", "warning", "error", "quiet"])
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    setup_logging(args.log_level)

    cfg = common.load_config().get("wash", {})
    api = dict(cfg.get("api", {}))
    samp = dict(cfg.get("sample", {}))
    if args.model:
        api["model"] = args.model
    if args.base_url:
        api["base_url"] = args.base_url
    if args.seed is not None:
        samp["seed"] = args.seed
    api.setdefault("base_url", "https://dashscope.aliyuncs.com/compatible-mode/v1")

    mode = str(args.mode or samp.get("mode", "random")).lower()
    seed = int(samp.get("seed", common.load_config().get("seed", 42)))
    rows = common.read_csv(common.WORKLIST_PATH)
    if mode == "stratified":
        alloc = dict(samp.get("alloc", {}))
        total = args.total if args.total is not None else int(samp.get("total", sum(alloc.values())))
        if total != sum(alloc.values()):
            base = sum(alloc.values()) or 1
            alloc = {k: max(1, round(v * total / base)) for k, v in alloc.items()}
        picked = sample_stratified(rows, alloc, seed)
        log.info("[sample] 分层模式 worklist=%s 行，抽 %s 张（配额 %s）", len(rows), len(picked), alloc)
    else:
        cats = list(samp.get("categories", ["empty_bottle", "depth", "scene"]))
        total = args.total if args.total is not None else int(samp.get("total", 50))
        picked = sample_random(rows, cats, total, seed)
        log.info("[sample] 随机模式 worklist=%s 行，类别=%s，抽 %s 张", len(rows), cats, len(picked))

    # 校验图片定位（dry-run 也做）：canonical_path 相对 Data_Cleaning 根。缺失剔除并告警。
    valid = []
    for r in picked:
        cp = r.get("canonical_path", "")
        abs_img = common.ROOT / cp.replace("/", os.sep)
        if abs_img.exists():
            r["_abs_img"] = str(abs_img)
            valid.append(r)
        else:
            log.warning("[sample] canonical 缺失，剔除：%s", abs_img)
    log.info("[sample] 图片定位成功 %s/%s", len(valid), len(picked))

    csv_path = common.OUTPUTS / cfg.get("output_csv", "wash_pseudo.csv")
    jsonl_path = common.OUTPUTS / cfg.get("output_jsonl", "wash_pseudo_raw.jsonl")

    if args.dry_run:
        print("=" * 60)
        print(f"[DRY-RUN] 计划洗 {len(valid)} 张，不调用 API。模式={mode}")
        print("分层(stratum)分布：")
        for s, n in Counter(r.get("stratum") for r in valid).items():
            print(f"  {s:14s}: {n}")
        if mode != "stratified":
            print("摆拍类别候选命中（可共现，一张可属多类）：")
            for c in samp.get("categories", ["empty_bottle", "depth", "scene"]):
                col = "cand_" + c
                n = sum(1 for r in valid if str(r.get(col, "0")).strip() == "1")
                print(f"  {c:14s}: {n}")
        print("样例（前 5 张 canonical 绝对路径）：")
        for r in valid[:5]:
            print(f"  [{r.get('stratum')}] {r['_abs_img']}")
        print(f"输出将落：{csv_path}")
        print("确认无误后去掉 --dry-run，并填好 wash.api.model + 设环境变量 API key 再正式洗。")
        return 0

    if not str(api.get("model") or "").strip():
        log.error("[config] config.json 的 wash.api.model 为空。必须填**视觉模型** id"
                  "（如 qwen-vl-max / qwen3-vl-plus）；文本旗舰 qwen-max 系看不了图。")
        return 2
    api_key = args.api_key or os.environ.get(str(api.get("api_key_env", "DASHSCOPE_API_KEY")), "")
    if not api_key:
        log.error("[config] 未提供 API key。设环境变量 %s 或传 --api-key（勿写进配置文件）。",
                  api.get("api_key_env", "DASHSCOPE_API_KEY"))
        return 2

    common.ensure_dirs()
    done = set() if args.no_resume else already_done(csv_path)
    if done:
        log.info("[resume] 已洗 %s 张，本次跳过", len(done))
    new_file = not csv_path.exists() or args.no_resume
    fcsv = open(csv_path, "w" if args.no_resume else "a", encoding="utf-8-sig", newline="")
    writer = csv.DictWriter(fcsv, fieldnames=CSV_FIELDS)
    if new_file:
        writer.writeheader()
    fjsonl = open(jsonl_path, "w" if args.no_resume else "a", encoding="utf-8")

    stats = Counter()
    label_dist = {k: Counter() for k in ("scene", "depth", "empty", "screen")}
    delay = float(api.get("delay_seconds", 1.0))
    try:
        for i, r in enumerate(valid, 1):
            iid = r.get("image_id", "")
            if iid in done:
                stats["skipped"] += 1
                continue
            try:
                im = Image.open(r["_abs_img"]).convert("RGB")
            except Exception as e:
                log.error("[img] 打开失败 %s：%s", r["_abs_img"], e)
                stats["img_error"] += 1
                continue
            log.info("[%s/%s] %s stratum=%s 调用 %s ...",
                     i, len(valid), iid, r.get("stratum"), api["model"])
            res = call_cloud(api, im, api_key)
            status = res["status"]
            stats[status] += 1
            row = {k: "" for k in CSV_FIELDS}
            row.update({
                "image_id": iid, "image_path": r.get("image_path", ""),
                "canonical_path": r.get("canonical_path", ""), "stratum": r.get("stratum", ""),
                "label_source": "vlm_pseudo", "model": api["model"],
                "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
                "status": status, "error": res.get("error", ""),
                "washed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            if status == "ok":
                norm = vlm.VLMClient._normalize(res["parsed"], [])
                norm["status"] = "ok"
                for k in ("around", "behind", "empty_obs", "scene", "is_screen",
                          "empty_bottle_count", "depth", "single_row", "confidence", "reason"):
                    row[k] = norm.get(k, "")
                tri = derive_tri_state(norm)
                row["pseudo_scene"] = tri["scene"]
                row["pseudo_depth"] = tri["depth"]
                row["pseudo_empty"] = tri["empty"]
                row["pseudo_screen"] = tri["screen"]
                for k, v in tri.items():
                    label_dist[k]["unknown" if v == "" else ("pos" if v == 1 else "neg")] += 1
            writer.writerow(row)
            fcsv.flush()
            fjsonl.write(json.dumps({"image_id": iid, "stratum": r.get("stratum"),
                                     "status": status, "raw": res.get("raw", ""),
                                     "parsed": res.get("parsed", {})}, ensure_ascii=False) + "\n")
            fjsonl.flush()
            if delay > 0:
                time.sleep(delay)
    finally:
        fcsv.close()
        fjsonl.close()

    print("=" * 60)
    print(f"洗数据完成：{dict(stats)}")
    print("三态伪标签分布（pos/neg/unknown，unknown 排除出训练）：")
    for k, c in label_dist.items():
        print(f"  {k:8s}: {dict(c)}")
    print(f"伪标签 CSV : {csv_path}")
    print(f"原始响应   : {jsonl_path}")
    print("提醒：这是训练伪标签，不是评估真值；评估集须人工签认，严禁拿本输出自评。")
    common.bump_summary("step5_wash", {
        "stats": dict(stats),
        "label_dist": {k: dict(c) for k, c in label_dist.items()},
        "model": api["model"], "prompt_version": cfg.get("prompt_version", PROMPT_VERSION),
        "mode": mode, "csv": str(csv_path),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())