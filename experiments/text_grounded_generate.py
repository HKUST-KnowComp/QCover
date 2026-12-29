"""Text-grounded generation (qcover.generate.text_grounded) -- sample and runs.

    PYTHONPATH=src:third_party python experiments/text_grounded_generate.py sample   # 20 of the 300 regions

The 300 regions: seed 2026, stratified by position (core / periphery) x size
bin among the regions with a query_set_v2_onepr main question
(runs/text_grounded/regions_300.json). The sample is the first 20 of their
seeded order. Each call: the region's anchor (the anchor of its main
question), its entity names and the passages around the anchor; prompt
text-v1; the generator of configs generate (qwen3.6-27b), through the cache.
Reports: reports/text_grounded/ (numbers only, with cost).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from qcover import config
from qcover.generate import text_grounded as T

REPO = config.REPO
RUN = REPO / "runs" / "text_grounded"
REP = config.reports_dir() / "text_grounded"
N_REGIONS = 300
N_SAMPLE = 20
LABELS = ("自然度(1-3)", "答案在原文中且正确(是/否)", "涉及锚点(是/否)", "组合了两条以上信息(是/否)", "备注")


def regions_300():
    p = RUN / "regions_300.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    rows, alloc = T.sample_regions(N_REGIONS)
    out = dict(seed=config.seed(), n=N_REGIONS, allocation=alloc, regions=[r["region"] for r in rows])
    RUN.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def region_jobs(region_ids):
    from qcover.io import data as qdata
    from qcover.refine.passages import TripleSources
    from qcover.generate.random_walk import hub_and_non_anchor_keys
    data = qdata.load_retrieval_data("2wiki")
    sources = TripleSources(data)
    hubs, _non_anchor = hub_and_non_anchor_keys("2wiki")          # H_rel + literals, as the partition
    regions = {r["region"]: r for r in T._jsonl(T.V2 / "regions.jsonl")}
    mains = T.main_questions()
    jobs = []
    for k in region_ids:
        reg, mq = regions[k], mains[k]
        anchor = mq["anchors"][0]
        jobs.append(dict(kind="region", key="region-%d" % k, anchor=anchor, entities=reg["entities"],
                         passages=T.anchor_passages(reg, anchor, sources, data["edge_list"], hubs),
                         meta=dict(region=k, position=reg["position"], size_bin=reg["size_bin"],
                                   n_region_triples=len(reg["triples"]) + len(reg["hub_triples"]),
                                   kg_question=mq["question"], kg_answer=mq["answer"],
                                   kg_composed=mq["composed"], kg_composed_types=mq["composed_types"])))
    return jobs


def run_jobs(jobs, out_dir, workers=8, sample_idx=0, name="generations.jsonl"):
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient, live_transport
    from qcover.generate.run import default_endpoint
    model, extra = default_endpoint()
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    class Locked:
        def __init__(self, fh):
            self.fh = fh

        def write(self, s):
            with lock:
                self.fh.write(s)

        def flush(self):
            with lock:
                self.fh.flush()

    att = open(out_dir / "attempts.jsonl", "a", encoding="utf-8")
    client = LLMClient(None if config.env("QCOVER_OFFLINE") else live_transport(), CallCache(), Locked(att))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(lambda j: dict(T.generate_text_one(client, j, model, extra, sample_idx=sample_idx),
                                          sample_idx=sample_idx), jobs))
    with open(out_dir / name, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    att.close()
    return recs


def cost_of(out_dir):
    from qcover.refine.rag_eval import attempt_totals
    t = attempt_totals(out_dir / "attempts.jsonl")
    # qwen3.6-27b list price: $0.60 / $3.60 per M input / output tokens
    pin, pout = 0.3 * 2, 0.3 * 2 * 6
    return t, (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6


def passage_titles(rec):
    import re
    return re.findall(r"^\[P\d+\] ([^:\n]+):", rec["user_prompt"], flags=re.M)


def prompt_passages(rec):
    """The passages a record's prompt showed -> [(label, text)]."""
    import re
    block = rec["user_prompt"].split("Passages:\n", 1)[-1]
    block = re.split(r"\n\n(?:Anchor entity:|Write 1 question)", block)[0]
    return [(m.group(1), m.group(2)) for m in re.finditer(r"^\[(P\d+)\] (.*)$", block, flags=re.M)]


def recheck(rec):
    """The current checks on an older record (its question and its prompt's passages)."""
    if rec.get("status") != "ok":
        return {}
    q = dict(question=rec.get("question"), answer=rec.get("answer"), evidence=rec.get("evidence"),
             combination=rec.get("combination"))
    return T.check_text_question(q, [rec["anchor"]] if rec.get("anchor") else [], prompt_passages(rec))


# the sample versions, oldest first: (directory, passage rule)
VERSIONS = [("sample20_v0", "三元组两端实体的 file_id 段落"),
            ("sample20_v1", "锚点三元组的来源段落"),
            ("sample20", "锚点三元组的来源段落 + 至多 3 段锚点邻居三元组的来源段落")]


def sample():
    sel = regions_300()
    ids = sel["regions"][:N_SAMPLE]
    out = RUN / "sample20"
    v1 = RUN / "sample20_v1"                  # the previous sample: the anchor triples' sources only
    if (out / "generations.jsonl").exists() and not v1.exists():
        out.rename(v1)
    recs = run_jobs(region_jobs(ids), out)
    old = {r["region"]: r for r in T._jsonl(v1 / "generations.jsonl")} if (v1 / "generations.jsonl").exists() else {}
    versions = []
    for d, rule in VERSIONS:
        if (RUN / d / "generations.jsonl").exists():
            rs = T._jsonl(RUN / d / "generations.jsonl")
            versions.append((d, rule, rs, [recheck(r) for r in rs]))
    t, cost = cost_of(out)
    ok = [r for r in recs if r["status"] == "ok"]
    L = ["# 文本出题 20 题样例（text-v1）", "",
         "代码：`qcover.generate.text_grounded`、`experiments/text_grounded_generate.py`；提示 `resources/prompts/text-v1.yaml`；"
         "记录在 `runs/text_grounded/sample20/`（git 忽略）。只列数字。", "",
         "- 区域：300 个（种子 %d，按 核心/边缘 × 规模档 分层：%s），样例为其种子顺序中的前 %d 个。" % (
             sel["seed"], json.dumps(sel["allocation"], ensure_ascii=False), N_SAMPLE),
         "- 每次调用给模型：锚点（该区域 query_set_v2_onepr 主问题的锚点）、区域实体名列表、锚点相关的原文段落，不给三元组；每区域 1 道题。"
         "锚点相关段落：区域内以锚点为头或尾的三元组的抽取来源段落（AutoSchemaKG 抽取记录中抽出该三元组的段落，"
         "`qcover.refine.passages.TripleSources`；2wiki 的 38667 条边都有来源），标题为锚点的段落在前。"
         "先前的样例（`runs/text_grounded/sample20_v0/`）用的是三元组两端实体的 file_id 段落：一个实体只有一个 file_id，"
         "中枢与字面值节点（如国名、日期）的 file_id 是任意一个提到它的段落。",
         "- 模型 `%s`，extra_body `%s`，后缀 `%s`，temperature %s，max_tokens %s（configs generate，与 KG 出题相同）。" % (
             recs[0]["model"], json.dumps(recs[0]["extra_body"]), recs[0]["user_suffix"],
             config.default()["generate"]["temperature"], config.default()["generate"]["max_new_tokens"]),
         "- 校验：格式、锚点（OQ-1：点名或为答案）、禁用词（generate.banned_phrases 加 %s）、依据句子在原文中、"
         "答案在依据中（严格：答案出现在某条依据句子里；放宽：或答案与锚点匹配（OQ-1 模糊匹配），或与依据所在段落的标题匹配）、"
         "非拼接问题（`checks.joined_question`：答案含 \";\"，或问题在 \"and\" 之后再次提问）；"
         "composed = 声明的组合方式为 chain / constraint / comparison 且依据句子 ≥ 2（comparison ≥ 1）。" % json.dumps(list(T.TEXT_BANNED)),
         "", "## 汇总", "",
         "| 项 | 数 |", "|---|---|",
         "| 调用成功并解析 | %d / %d |" % (len(ok), len(recs)),
         "| 每题段落数（均值 / 最大） | %.1f / %d |" % (sum(r["n_passages"] for r in recs) / len(recs), max(r["n_passages"] for r in recs)),
         "| 每题段落词数（均值 / 最大） | %.0f / %d |" % (sum(r["passage_words"] for r in recs) / len(recs), max(r["passage_words"] for r in recs))]
    for k, lab in (("check_format", "格式"), ("check_anchor_v2", "锚点（点名或为答案）"), ("check_banned", "无禁用词"),
                   ("check_evidence", "依据句子都在原文中"), ("check_answer_strict", "答案在依据句子中（严格）"),
                   ("check_answer", "答案在依据中（放宽）"), ("check_not_joined", "非拼接问题"),
                   ("composed", "组合（声明且依据 ≥ 2）"), ("all_checks_pass_text", "全部前提校验通过")):
        L.append("| %s | %d / %d |" % (lab, sum(1 for r in ok if r.get(k)), len(ok)))
    comb = pd.Series([r.get("combination") for r in ok]).value_counts().to_dict()
    L += ["| 声明的组合方式 | %s |" % "，".join("%s %d" % kv for kv in comb.items()),
          "| 调用（来自缓存） | %d（%d） |" % (t["calls"], t["cached"]),
          "| token（输入 / 输出） | %d / %d |" % (t["prompt_tokens"], t["completion_tokens"]),
          "| 费用 $（输入 $0.60 / 输出 $3.60 每百万） | %.4f |" % cost, ""]
    if versions:
        L += ["## 三个版本的样例（同 20 个区域、同一提示 text-v1）", "",
              "各版本的校验均用当前的 `check_text_question` 重算（依据句子所在段落从各自提示中的段落判定）；"
              "跨段落依据 = 依据句子来自 ≥ 2 个不同段落。", "",
              "| 版本 | 段落规则 | 段数 / 词数（合计） | composed | 跨段落依据 | 全部前提校验通过 |", "|---|---|---|---|---|---|"]
        for d, rule, rs, cs in versions:
            L.append("| `%s` | %s | %d / %d | %d | %d | %d |" % (
                d, rule, sum(r["n_passages"] for r in rs), sum(r["passage_words"] for r in rs),
                sum(1 for c in cs if c.get("composed")), sum(1 for c in cs if c.get("cross_passage")),
                sum(1 for c in cs if c.get("all_checks_pass_text"))))
        L.append("")
    if old:
        L += ["## 段落：本次与上一版（`sample20_v1`，只取锚点三元组的来源段落）", "",
              "| # | 区域 | 锚点 | 上一版：段数 / 词数 | 本次：段数 / 词数 | 上一版段落标题 | 本次段落标题 |", "|---|---|---|---|---|---|---|"]
        for k, r in enumerate(recs):
            o = old.get(r["region"])
            if not o:
                continue
            L.append("| %d | %d | %s | %d / %d | %d / %d | %s | %s |" % (
                k + 1, r["region"], r["anchor"], o["n_passages"], o["passage_words"], r["n_passages"],
                r["passage_words"], "；".join(passage_titles(o)), "；".join(passage_titles(r))))
        L += ["", "合计：上一版 %d 段 / %d 词，本次 %d 段 / %d 词；本次新增的段落 %d 段。" % (
            sum(o["n_passages"] for o in old.values()), sum(o["passage_words"] for o in old.values()),
            sum(r["n_passages"] for r in recs), sum(r["passage_words"] for r in recs),
            sum(len(set(r["passage_ids"]) - set(old[r["region"]]["passage_ids"])) for r in recs if r["region"] in old)), ""]
    from qcover.generate.checks import joined_question
    mains = list(T.main_questions().values())
    jq = [(q, joined_question(q["question"], q["answer"])) for q in mains]
    hits = [q for q, j in jq if not j["check_not_joined"]]
    import numpy as np
    rng = np.random.default_rng(config.seed())
    L += ["## 拼接问题检查在现有 KG 出题上的命中数", "",
          "`qcover.generate.checks.joined_question`：答案含 \";\"；或问题在 \"and\" 之后再次提问——\"and\" 后紧跟疑问词"
          "（中间至多两个介词 / 副词）、\", and ...\" 之后以「介词 + which / what / whom」收尾、或 \"and\" 后为助动词加人称代词的倒装。",
          "", "| query_set_v2_onepr 主问题 | 数 |", "|---|---|",
          "| 总数 | %d |" % len(mains),
          "| 答案含 \";\" | %d |" % sum(j["joined_answer"] for _q, j in jq),
          "| 问题在 and 之后再次提问 | %d |" % sum(j["joined_question"] for _q, j in jq),
          "| 任一（判为拼接） | %d |" % len(hits), "",
          "随机 10 个命中（种子 %d）：" % config.seed(), ""]
    for i in sorted(rng.choice(len(hits), size=min(10, len(hits)), replace=False)):
        L.append("- %s —— %s" % (hits[i]["question"], hits[i]["answer"]))
    L += ["", "## 逐题", ""]
    rows = []
    for k, r in enumerate(recs):
        L += ["### %d. 区域 %d（%s，%s，%d 个三元组）锚点「%s」" % (
            k + 1, r["region"], r["position"], r["size_bin"], r["n_region_triples"], r["anchor"]), "",
            "- 段落：%d 段，%d 词（%s）" % (r["n_passages"], r["passage_words"], "；".join(
                t.split(":")[0] for t in [p for p in r["user_prompt"].split("\n\n") if p.startswith("[P")][:6])),
            "- **文本出题**：%s" % r.get("question"),
            "- 答案：%s；组合：%s；校验：%s" % (r.get("answer"), r.get("combination"), "，".join(
                "%s=%s" % (lab, r.get(key)) for key, lab in (("check_anchor_v2", "锚点"), ("check_evidence", "依据在原文"),
                                                             ("check_answer_strict", "答案在依据（严格）"),
                                                             ("check_answer", "答案在依据（放宽）"),
                                                             ("check_not_joined", "非拼接"), ("composed", "组合"),
                                                             ("all_checks_pass_text", "全部通过")))),
            "- 依据句子：" + " / ".join("「%s」%s" % (e, "" if ok_ else "（不在原文）")
                                    for e, ok_ in zip(r.get("evidence") or [], r.get("evidence_in_passages") or [])),
            "- 对照（该区域现有 KG 出题）：%s —— %s（composed=%s）" % (r["kg_question"], r["kg_answer"], r["kg_composed"]), ""]
        rows.append({"编号": k + 1, "区域": r["region"], "核心/边缘": r["position"], "规模档": r["size_bin"],
                     "锚点": r["anchor"], "文本出题": r.get("question"), "答案": r.get("answer"),
                     "组合方式": r.get("combination"), "依据句子": "\n".join(r.get("evidence") or []),
                     "前提校验全部通过": r.get("all_checks_pass_text"), "现有 KG 出题": r["kg_question"],
                     "现有 KG 答案": r["kg_answer"], "给模型的原文": r["user_prompt"].split("Passages:\n", 1)[-1].split("\n\nAnchor entity")[0],
                     **{c: "" for c in LABELS}})
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "sample20.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.path.insert(0, str(REPO / "experiments"))
    from review_sheet import write_blank_sheet
    write_blank_sheet(pd.DataFrame(rows), REP / "sample20_review.csv", LABELS)
    print("\n".join(L[:30]))


# ---------------------------------------------------------------- the full sets
ALL = RUN / "all"
GROUPS = ("text", "kg", "passage")
GROUP_LABEL = {"text": "文本出题（300 区域）", "kg": "对照 (a)：同区域的 KG 出题", "passage": "对照 (b)：随机段落出题"}
PASSAGE_VERSION = "text-v1-passage"


def passage_jobs(n=N_REGIONS):
    """Control (b): n passages uniformly from the corpus (seed 2026); the passage
    only, prompt text-v1-passage; the checks look for the passage title."""
    import numpy as np
    from qcover.io import data as qdata
    text = qdata.load_retrieval_data("2wiki")["text_dict"]
    ids = sorted(text)
    rng = np.random.default_rng(config.seed())
    pick = [ids[i] for i in rng.choice(len(ids), size=n, replace=False)]
    return [dict(kind="passage", key="passage-%s" % t[:16], passages=[(t, text[t])], anchor=None, entities=None,
                 version=PASSAGE_VERSION, check_anchors=[T.title(text[t])], meta=dict(passage_id=t))
            for t in pick]


def generate_all():
    """Generation of the text group and control (b); control (a) and the refine
    query files of the three groups (runs/text_grounded/all/)."""
    from qcover.generate.checks import joined_question
    from qcover.retrievers._pins import load_deeprefine
    fmt = load_deeprefine().DeepRefine.format_original_chunk
    sel = regions_300()
    jobs = region_jobs(sel["regions"])
    text = run_jobs(jobs, ALL / "text")
    passage = run_jobs(passage_jobs(), ALL / "passage")
    chunk_of = {j["meta"]["region"]: j["passages"] for j in jobs}
    mains = T.main_questions()
    queries = {"text": [], "kg": [], "passage": []}
    for r in text:
        ch = [t for _f, t in chunk_of[r["region"]]]
        queries["text"].append(dict(qid="tg-r%d" % r["region"], set="text", query=r.get("question") or "",
                                    answer=r.get("answer"), original_chunk=ch, chunk_text=fmt(ch),
                                    passage_ids=[f for f, _t in chunk_of[r["region"]]], region=r["region"],
                                    status=r["status"], all_checks_pass_text=r.get("all_checks_pass_text")))
        mq = mains[r["region"]]
        # control (a): the region's KG main question, refined with the same passages as the text question
        queries["kg"].append(dict(qid=mq["qid"], set="kg", query=mq["question"], answer=mq["answer"],
                                  original_chunk=ch, chunk_text=fmt(ch), passage_ids=[f for f, _t in chunk_of[r["region"]]],
                                  region=r["region"], **joined_question(mq["question"], mq["answer"])))
    for r in passage:
        from qcover.io import data as qdata  # noqa: F401
        tx = r["user_prompt"].split("Passages:\n", 1)[-1].split("\n\nWrite 1 question")[0].split("] ", 1)[-1]
        queries["passage"].append(dict(qid="tp-%s" % r["passage_id"][:16], set="passage", query=r.get("question") or "",
                                       answer=r.get("answer"), original_chunk=[tx], chunk_text=fmt([tx]),
                                       passage_ids=[r["passage_id"]], status=r["status"],
                                       all_checks_pass_text=r.get("all_checks_pass_text")))
    for g, rows in queries.items():
        rows = [q for q in rows if q["query"]]
        with open(ALL / ("queries_%s.jsonl" % g), "w", encoding="utf-8") as fh:
            for q in rows:
                fh.write(json.dumps(q, ensure_ascii=False) + "\n")
    generation_report(text, passage, [mains[r["region"]] for r in text])


def generation_report(text, passage, kgq):
    from qcover.generate.checks import joined_question
    L = ["# 文本出题与对照组：生成与前提校验", "",
         "代码：`qcover.generate.text_grounded`、`experiments/text_grounded_generate.py`；记录在 `runs/text_grounded/all/`（git 忽略）。只列数字。", "",
         "- 文本出题：300 个区域（种子 %d，按 核心/边缘 × 规模档 分层），每区域 1 道，提示 text-v1；段落 = 锚点三元组的来源段落 + 至多 3 段锚点邻居"
         "（非中枢、非字面值）三元组的来源段落（按与锚点共享的三元组数排序），标题为锚点的段落在前。" % config.seed(),
         "- 对照 (a)：同样 300 个区域在 query_set_v2_onepr 中的主问题（KG 出题，anchor-v2）。",
         "- 对照 (b)：从全部 6119 段中均匀随机抽 300 段（种子 %d），每段 1 道，提示 %s（只给该段落，不给锚点与区域实体，"
         "问题围绕段落主题实体）；锚点类校验以段落标题为主题实体。" % (config.seed(), PASSAGE_VERSION),
         "- 模型与请求设置均为 configs generate（qwen3.6-27b，关闭思考，temperature 0）。", "",
         "| 项 | 文本出题 | 对照 (b) |", "|---|---|---|"]
    def frac(rs, k):
        ok = [r for r in rs if r["status"] == "ok"]
        return "%d / %d" % (sum(1 for r in ok if r.get(k)), len(ok))
    L.append("| 调用成功并解析 | %d / %d | %d / %d |" % (sum(r["status"] == "ok" for r in text), len(text),
                                                      sum(r["status"] == "ok" for r in passage), len(passage)))
    L.append("| 每题段落数（均值） | %.2f | %.2f |" % (sum(r["n_passages"] for r in text) / len(text),
                                                 sum(r["n_passages"] for r in passage) / len(passage)))
    L.append("| 每题段落词数（均值） | %.0f | %.0f |" % (sum(r["passage_words"] for r in text) / len(text),
                                                  sum(r["passage_words"] for r in passage) / len(passage)))
    for k, lab in (("check_format", "格式"), ("check_anchor_v2", "锚点 / 主题实体（点名或为答案）"), ("check_banned", "无禁用词"),
                   ("check_evidence", "依据句子都在原文中"), ("check_answer_strict", "答案在依据句子中（严格）"),
                   ("check_answer", "答案在依据中（放宽）"), ("check_not_joined", "非拼接问题"),
                   ("composed", "组合（声明且依据 ≥ 2）"), ("cross_passage", "跨段落依据（≥ 2 段）"),
                   ("all_checks_pass_text", "全部前提校验通过")):
        L.append("| %s | %s | %s |" % (lab, frac(text, k), frac(passage, k)))
    for lab, rs in (("文本出题", text), ("对照 (b)", passage)):
        comb = {}
        for r in rs:
            comb[r.get("combination")] = comb.get(r.get("combination"), 0) + 1
        L.append("| 声明的组合方式（%s） | %s | |" % (lab, "，".join("%s %d" % kv for kv in sorted(comb.items(), key=str))))
    jq = [joined_question(q["question"], q["answer"]) for q in kgq]
    L += ["", "对照 (a)（已有的 KG 出题，anchor-v2 检查）：%d 道；composed %d；拼接问题检查命中 %d（答案含 \";\" %d，and 之后再次提问 %d）。" % (
        len(kgq), sum(1 for q in kgq if q["composed"]), sum(1 for j in jq if not j["check_not_joined"]),
        sum(j["joined_answer"] for j in jq), sum(j["joined_question"] for j in jq)), ""]
    tot = 0.0
    L += ["| 生成 | 调用 | 来自缓存 | token（输入 / 输出） | 费用 $ |", "|---|---|---|---|---|"]
    for name in ("text", "passage"):
        t, c = cost_of(ALL / name)
        tot += c
        L.append("| %s | %d | %d | %d / %d | %.4f |" % (name, t["calls"], t["cached"], t["prompt_tokens"],
                                                       t["completion_tokens"], c))
    L += ["", "生成费用合计 $%.4f（qwen3.6-27b：输入 $0.60 / 输出 $3.60 每百万）。" % tot, ""]
    REP.mkdir(parents=True, exist_ok=True)
    (REP / "generation.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


# ---------------------------------------------------------------- step 3: refine
REFINE_ROOT = REPO / "runs" / "refine" / "text_grounded"
REFINE_SAMPLE = {"text": 21, "kg": 22, "passage": 23}      # each group its own cache sample


def _env():
    import os
    return dict(os.environ, PYTHONPATH=os.pathsep.join(str(REPO / p) for p in ("src", "third_party")),
                PYTHONUNBUFFERED="1", PYTHONHASHSEED="0")


def refine_one(group):
    """One group, its own process: experiments/refine_downstream.refine_group (the
    configs refine settings, as ours_1000) on a fresh copy of the original KG,
    resumable, exported at the end."""
    sys.path.insert(0, str(REPO / "experiments"))
    import refine_downstream as D
    qs = T._jsonl(ALL / ("queries_%s.jsonl" % group))
    s = D.refine_group(group, qs, REFINE_ROOT, REFINE_SAMPLE[group], export=True)
    print(group, json.dumps({k: s[k] for k in ("queries", "errors", "llm_calls", "writes_changing_kg")}))


def refine_all():
    import subprocess
    import time
    procs = {}
    for g in GROUPS:
        if (REFINE_ROOT / g / "summary.json").exists():
            continue
        (REFINE_ROOT).mkdir(parents=True, exist_ok=True)
        fh = open(REFINE_ROOT / (g + ".log"), "a", encoding="utf-8")
        procs[g] = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "refine_one", "--group", g],
                                    cwd=REPO, env=_env(), stdout=fh, stderr=subprocess.STDOUT)
    while procs:
        for g, p in list(procs.items()):
            if p.poll() is not None:
                print(g, "exit", p.returncode, flush=True)
                del procs[g]
        time.sleep(20)


# ---------------------------------------------------------------- step 4: edit precision
EDIT_LABELS = ("修改正确(正确/错误/无法判断)", "备注")


def judge_client(out_dir):
    from qcover.cache import CallCache
    from qcover.generate.llm import LLMClient
    from qcover.refine import guard_eval as G
    from qcover.refine.llm import openai_transport, refine_endpoint
    model, base_url, api_key, extra = refine_endpoint(G.JUDGE_ENV)
    out_dir.mkdir(parents=True, exist_ok=True)
    att = open(out_dir / "attempts.jsonl", "a", encoding="utf-8")
    client = LLMClient(None if config.env("QCOVER_OFFLINE") else openai_transport(base_url, api_key), CallCache(), att)
    return client, model, extra, att


def edits(n=50):
    """50 KG-changing edits per group (seed 2026): the judge's verdict against the
    passages refine was given, and a blank sheet of the same edits."""
    import pickle
    from concurrent.futures import ThreadPoolExecutor
    from qcover.refine import edit_judge as E
    sys.path.insert(0, str(REPO / "experiments"))
    from review_sheet import write_blank_sheet
    out = ALL / "edit_judge"
    client, model, extra, att = judge_client(out)
    for g in GROUPS:
        recs = T._jsonl(REFINE_ROOT / g / "queries.jsonl")
        chunk = {q["qid"]: q["original_chunk"] for q in T._jsonl(ALL / ("queries_%s.jsonl" % g))}
        with open(REFINE_ROOT / g / "kg_before" / "kg.pkl", "rb") as fh:
            kg0 = pickle.load(fh)
        picked, n_cand = E.sample_edits(recs, n, config.seed())
        items = [dict(key="%s|%s|%d" % (g, r["qid"], j), qid=r["qid"], question=r["query"], op=w["op"],
                      args=w["args"], edit=E.describe_edit(w, kg0), passages=chunk.get(r["qid"], []))
                 for r, j, w in picked]
        with ThreadPoolExecutor(max_workers=8) as ex:
            verdicts = list(ex.map(lambda it: E.judge_edit(client, model, extra, it), items))
        rows = [dict({k: v for k, v in it.items() if k != "passages"}, **v) for it, v in zip(items, verdicts)]
        with open(out / ("%s.jsonl" % g), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(dict(group=g, candidates=n_cand), ensure_ascii=False) + "\n")
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        sheet = [{"编号": "%s-%03d" % (g, k + 1), "组": g, "qid": it["qid"], "query": it["question"], "操作": it["op"],
                  "修改": it["edit"], "refine 时的原文": "\n\n".join(it["passages"]), **{c: "" for c in EDIT_LABELS}}
                 for k, it in enumerate(items)]
        write_blank_sheet(pd.DataFrame(sheet), REP / ("edit_review_%s.csv" % g), EDIT_LABELS)
        print(g, "edits", len(rows), "of", n_cand, {v: sum(1 for r in rows if r["verdict"] == v) for v in E.VERDICTS})
    att.close()


# ---------------------------------------------------------------- step 5: guard evaluation
GUARD = REPO / "runs" / "refine" / "guard_eval" / "all"
GUARD_RETRIEVERS = ("SubgraphRetriever", "HippoRAG2Retriever")


def guard():
    """The 3726 guard questions on each refined KG (rag_eval as experiments/refine_guard_eval,
    Llama-3.1-8B, Subgraph and HippoRAG2), compared with that run's original KG results."""
    import subprocess
    import time
    q = REPO / "runs" / "refine" / "guard_eval" / "questions_all.jsonl"
    procs = {}
    for g in GROUPS:
        out = GUARD / ("s1_tg_" + g)
        if (out / "summary.json").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        fh = open(out / "stdout.log", "a", encoding="utf-8")
        procs[g] = subprocess.Popen(
            [sys.executable, "-m", "qcover.refine.rag_eval", "--data", str(REFINE_ROOT / g / "export"),
             "--questions", str(q), "--n", "1000000", "--out", str(out), "--workers", "12",
             "--reader-env", "QCOVER_PAPER_READER", "--retrievers", ",".join(GUARD_RETRIEVERS), "--resume"],
            cwd=REPO, env=_env(), stdout=fh, stderr=subprocess.STDOUT)
    while procs:
        for g, p in list(procs.items()):
            if p.poll() is not None:
                print(g, "guard exit", p.returncode, flush=True)
                del procs[g]
        time.sleep(30)


def guard_judge():
    """The equivalence judge on every EM flip of the three refined KGs (shared
    judgements: the cache replays a (question, answer) judged before)."""
    from concurrent.futures import ThreadPoolExecutor
    from qcover.io import data as qdata
    from qcover.refine import guard_eval as G
    from qcover.refine.passages import TripleSources
    qs = {q["_id"]: q for q in T._jsonl(REPO / "runs" / "refine" / "guard_eval" / "questions_all.jsonl")}
    base = G.read_results(GUARD / "s1_original" / "results.jsonl")
    runs = {g: G.read_results(GUARD / ("s1_tg_" + g) / "results.jsonl") for g in GROUPS}
    regions = {r["region"]: r for r in T._jsonl(T.V2 / "regions.jsonl")}
    items = G.flip_items(base, runs, qs, regions, TripleSources(qdata.load_retrieval_data("2wiki")), GUARD_RETRIEVERS)
    out = ALL / "guard_judge"
    client, model, extra, att = judge_client(out)
    with ThreadPoolExecutor(max_workers=8) as ex:
        recs = list(ex.map(lambda it: G.judge_one(client, model, extra, it), items.values()))
    att.close()
    G.write_jsonl(recs, out / "judgments.jsonl")
    print("judged", len(recs))


# ---------------------------------------------------------------- step 6: overlap with the benchmark
def similarity(threshold=0.9):
    """Max cosine similarity (Qwen3-Embedding, no instruction prefix, through the
    cache) of each group's questions to the 1000 benchmark questions."""
    import numpy as np
    from qcover.retrievers.encoders import cached_sentence_encoder
    enc = cached_sentence_encoder()
    bench = json.load(open(config.data_root() / "benchmarks" / "2wikimultihopqa.json", encoding="utf-8"))
    bq = [s["question"] for s in bench]

    def emb(texts):
        v = np.asarray(enc.encode(texts, query_type=None), dtype=float)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    B = emb(bq)
    out = {}
    for g in GROUPS:
        qs = [q for q in T._jsonl(ALL / ("queries_%s.jsonl" % g)) if q["query"]]
        S = emb([q["query"] for q in qs]) @ B.T
        best = S.argmax(1)
        out[g] = [dict(qid=q["qid"], query=q["query"], sim=float(S[i, best[i]]), bench_id=bench[best[i]]["_id"],
                       bench_question=bq[best[i]]) for i, q in enumerate(qs)]
    (ALL / "similarity.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for g, rows in out.items():
        s = np.array([r["sim"] for r in rows])
        print(g, "mean %.3f median %.3f p90 %.3f max %.3f >%.1f: %d" % (s.mean(), np.median(s), np.percentile(s, 90),
                                                                       s.max(), threshold, int((s > threshold).sum())))


# ---------------------------------------------------------------- report of steps 3-6
def _price(prefix):
    return float(config.env(prefix + "_PRICE_IN_PER_MTOK", "0")), float(config.env(prefix + "_PRICE_OUT_PER_MTOK", "0"))


def _cost(path, prefix):
    from qcover.refine.rag_eval import attempt_totals
    t = attempt_totals(path)
    pin, pout = _price(prefix)
    return t, (t["prompt_tokens"] * pin + t["completion_tokens"] * pout) / 1e6


def _linked_at_write(w):
    """A replace_node whose old and new entity shared an edge when it ran: one of
    its own writes deleted an edge between them or inserted a new -> new loop
    (DeepRefine moves each old -> neighbour edge to new -> neighbour)."""
    old, new = w["args"][0].strip(), w["args"][-1].strip()
    for e in w.get("effects") or []:
        a, b = e["args"][0].strip(), e["args"][-1].strip()
        if {a, b} == {old, new} or (e["op"] == "insert_edge" and a == b == new):
            return True
    return False


def report():
    import numpy as np
    from qcover.refine import edit_judge as E
    from qcover.refine import guard_eval as G
    n_q = {g: len(T._jsonl(ALL / ("queries_%s.jsonl" % g))) for g in GROUPS}
    costs = []
    L = ["# 文本出题 vs. KG 出题 vs. 随机段落出题：refine、编辑精度、回归检查、与 benchmark 的重复度", "",
         "代码：`experiments/text_grounded_generate.py`（`qcover.generate.text_grounded`、`qcover.refine.edit_judge`、"
         "`qcover.refine.guard_eval`）；生成与校验见 `generation.md`。运行目录 `runs/text_grounded/all/`、`runs/refine/text_grounded/`、"
         "`runs/refine/guard_eval/all/s1_tg_*`（git 忽略）。只列数字，不作结论。", "",
         "- 三组：%s。" % "；".join("%s %d 题" % (GROUP_LABEL[g], n_q[g]) for g in GROUPS),
         "- refine 时的原文（original_chunk）：文本出题与对照 (a) 用同一区域、同一锚点的同一组段落（文本出题的生成段落）；对照 (b) 用其段落。", ""]

    # step 3
    L += ["## 第 3 步：refine（各自从原始 KG 副本开始，configs refine 设置，与 ours_1000 相同）", "",
          "| 指标 | " + " | ".join(GROUP_LABEL[g] for g in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    rows = {}
    pin, pout = _price("QCOVER_REFINE")
    for g in GROUPS:
        recs = T._jsonl(REFINE_ROOT / g / "queries.jsonl")
        s = json.loads((REFINE_ROOT / g / "summary.json").read_text(encoding="utf-8"))
        n = len(recs)
        top = [w for r in recs for w in r["writes"]]
        from collections import Counter
        oc = Counter((w["op"], w.get("outcome")) for w in top)
        P, O = sum(r["prompt_tokens"] for r in recs), sum(r["completion_tokens"] for r in recs)
        c = (P * pin + O * pout) / 1e6
        costs.append(("refine " + g, c))
        ch = s["changes"]
        rows[g] = [("query 数", str(n)),
                   ("第一步判为答不出", "%d（%.1f%%）" % (n - sum(r["answerable_first"] for r in recs),
                                                100.0 * (n - sum(r["answerable_first"] for r in recs)) / n)),
                   ("改动 KG 的题", "%d（%.1f%%）" % (sum(1 for r in recs if r.get("writes_changing_kg")),
                                              100.0 * sum(1 for r in recs if r.get("writes_changing_kg")) / n)),
                   ("每题平均：增边 / 删边 / 改边（kg_before → kg_after）", "%.3f / %.3f / %.3f" % (
                       ch["added_edges"] / n, ch["removed_edges"] / n, ch["relation_changed"] / n)),
                   ("改动 KG 的写入：insert / delete / replace", "%d / %d / %d" % (
                       oc[("insert_edge", "added")], oc[("delete_edge", "deleted")], oc[("replace_node", "replaced")])),
                   ("因已有边而无效的 insert", str(oc[("insert_edge", "noop_existing_edge")])),
                   ("新增 / 删除节点", "%d / %d" % (ch["added_nodes"], ch["removed_nodes"])),
                   ("出错的 query", str(sum(1 for r in recs if r["error"]))),
                   ("LLM 调用（失败 / 思考 / 截断）", "%d（%d / %d / %d）" % (
                       sum(r["llm_calls"] for r in recs), sum(r["llm_failed"] for r in recs),
                       sum(r.get("llm_thinking", 0) for r in recs), sum(r.get("llm_truncated", 0) for r in recs))),
                   ("费用 $", "%.3f" % c),
                   ("kg_after 一致性", str(s["consistency"].get("consistent"))),
                   ("不一致的来源：replace_node 新旧同名 / 新旧在执行时直接相连 / 出错的写入", "%d / %d / %d" % (
                       sum(1 for w in top if w["op"] == "replace_node" and w["args"][0].strip() == w["args"][-1].strip()),
                       sum(1 for w in top if w["op"] == "replace_node" and w["args"][0].strip() != w["args"][-1].strip()
                           and _linked_at_write(w)),
                       sum(1 for w in top if w.get("outcome") == "error"))),
                   ("edge_list 中不在 KG 的边 / KG 中不在 edge_list 的边", "%d / %d" % (
                       s["consistency"].get("edge_list_not_in_kg", 0), s["consistency"].get("kg_edges_not_in_edge_list", 0)))]
    for i, (lab, _v) in enumerate(rows[GROUPS[0]]):
        L.append("| %s | %s |" % (lab, " | ".join(rows[g][i][1] for g in GROUPS)))
    L.append("")

    # step 4
    ej = ALL / "edit_judge"
    if all((ej / ("%s.jsonl" % g)).exists() for g in GROUPS):
        t, c = _cost(ej / "attempts.jsonl", G.JUDGE_ENV)
        costs.append(("编辑精度判定", c))
        L += ["## 第 4 步：编辑精度（每组抽 50 条实际改动 KG 的写入，种子 %d）" % config.seed(), "",
              "判定：DeepSeek V4.1 Flash（QCOVER_JUDGE_*，temperature 0，缓存），提示 `resources/prompts/edit-v1.yaml`，"
              "对照该 query 在 refine 时得到的原文段落。空白抽查表：`reports/text_grounded/edit_review_<组>.csv`（UTF-8 with BOM，不含模型判定）。", "",
              "| 组 | 可抽的改动 | 抽取 | 正确 | 错误 | 无法判断 | 未解析 | insert（正确 / 错误 / 无法判断） | delete | replace |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for g in GROUPS:
            lines = T._jsonl(ej / ("%s.jsonl" % g))
            head, rs = lines[0], lines[1:]

            def cnt(op):
                sub = [r for r in rs if r["op"] == op]
                return "%d / %d / %d" % tuple(sum(1 for r in sub if r["verdict"] == v) for v in E.VERDICTS)
            L.append("| %s | %d | %d | %d | %d | %d | %d | %s | %s | %s |" % (
                g, head["candidates"], len(rs), *(sum(1 for r in rs if r["verdict"] == v) for v in E.VERDICTS),
                sum(1 for r in rs if r["verdict"] is None), cnt("insert_edge"), cnt("delete_edge"), cnt("replace_node")))
        L += ["", "判定调用 %d（来自缓存 %d），费用 $%.4f。" % (t["calls"], t["cached"], c), ""]

    # step 5
    if all((GUARD / ("s1_tg_" + g) / "summary.json").exists() for g in GROUPS):
        base = G.read_results(GUARD / "s1_original" / "results.jsonl")
        pass2 = G.read_results(GUARD / "s0_pass2_original" / "results.jsonl")
        judged = {}
        for p in (GUARD / "semantic" / "judgments.jsonl", ALL / "guard_judge" / "judgments.jsonl"):
            if p.exists():
                judged.update({(r["qid"], r["candidate"]): r["equivalent"] for r in T._jsonl(p) if r["equivalent"] is not None})
        rpin, rpout = _price("QCOVER_PAPER_READER")
        L += ["## 第 5 步：回归检查（3726 道 KG 出题的护栏题，guard_eval 设置）", "",
              "阅读模型 Llama-3.1-8B-Instruct-Turbo，检索器 Subgraph 与 HippoRAG2，`PYTHONHASHSEED=0`；与 guard_eval 全量运行中 original KG 的结果比较。"
              "语义判定：EM 翻转题中 EM 判错的一方由 equiv-v1 判定是否与标准答案等价（与 guard_eval 的判定共用缓存）；"
              "EM 未翻转的题不判定。噪声基线为 guard_eval 第 0 步（original 作答两遍）。", "",
              "| 检索器 | KG | F1 | EM | ΔF1 | ΔEM | EM：正 / 负 | 语义：正 / 负 | EM 翻转但语义未变 | 未判定 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for rt in GUARD_RETRIEVERS:
            s = G.semantic_flips(base, pass2, rt, judged)
            f0 = G.flips(base, base, rt)
            L.append("| %s | original | %.2f | %.2f | — | — | — | — | — | — |" % (LABEL_RT[rt], 100 * f0["f1_base"], 100 * f0["em_base"]))
            L.append("| %s | 噪声基线（original 第 2 遍） | — | — | — | — | %d / %d | %d / %d | %d | %d |" % (
                LABEL_RT[rt], s["em_pos"], s["em_neg"], s["sem_pos"], s["sem_neg"], s["em_flip_sem_same"], s["unjudged"]))
            for g in GROUPS:
                rows_ = G.read_results(GUARD / ("s1_tg_" + g) / "results.jsonl")
                f = G.flips(base, rows_, rt)
                s = G.semantic_flips(base, rows_, rt, judged)
                L.append("| %s | %s | %.2f | %.2f | %+.2f | %+.2f | %d / %d | %d / %d | %d | %d |" % (
                    LABEL_RT[rt], g, 100 * f["f1"], 100 * f["em"], 100 * (f["f1"] - f["f1_base"]),
                    100 * (f["em"] - f["em_base"]), s["em_pos"], s["em_neg"], s["sem_pos"], s["sem_neg"],
                    s["em_flip_sem_same"], s["unjudged"]))
        for g in GROUPS:
            t, c = _cost(GUARD / ("s1_tg_" + g) / "attempts.jsonl", "QCOVER_PAPER_READER")
            costs.append(("回归检查 " + g, c))
        t, c = _cost(ALL / "guard_judge" / "attempts.jsonl", G.JUDGE_ENV)
        costs.append(("回归检查的语义判定", c))
        L.append("")

    # step 6
    sp = ALL / "similarity.json"
    if sp.exists():
        sim = json.loads(sp.read_text(encoding="utf-8"))
        L += ["## 第 6 步：与 bench 1000 题的重复度", "",
              "每道题与 bench 1000 题的最大余弦相似度（Qwen3-Embedding-0.6B，不加指令前缀，走缓存）。", "",
              "| 组 | 题数 | 均值 | 中位数 | p90 | 最大 | > 0.8 | > 0.9 |", "|---|---|---|---|---|---|---|---|"]
        for g in GROUPS:
            s = np.array([r["sim"] for r in sim[g]])
            L.append("| %s | %d | %.3f | %.3f | %.3f | %.3f | %d | %d |" % (
                g, len(s), s.mean(), np.median(s), np.percentile(s, 90), s.max(), int((s > 0.8).sum()), int((s > 0.9).sum())))
        L += ["", "相似度 > 0.9 的题：", ""]
        any_ = False
        for g in GROUPS:
            for r in sorted(sim[g], key=lambda r: -r["sim"]):
                if r["sim"] > 0.9:
                    any_ = True
                    L.append("- **%s** %.3f `%s` ↔ bench `%s`" % (g, r["sim"], r["query"], r["bench_question"]))
        if not any_:
            L.append("- （无）")
        L.append("")

    # cost
    gen = 0.0
    for name in ("text", "passage"):
        gen += cost_of(ALL / name)[1]
    costs.insert(0, ("生成（文本出题 + 对照 (b)）", gen))
    L += ["## 费用（美元，按 .env 价格，未计提示缓存折扣）", "", "| 项 | 费用 $ |", "|---|---|"]
    L += ["| %s | %.4f |" % kv for kv in costs]
    L += ["| 合计 | %.4f |" % sum(c for _k, c in costs), "",
          "嵌入调用（Qwen3-Embedding，deepinfra）走缓存，费用未计入。", ""]
    (REP / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


LABEL_RT = {"SubgraphRetriever": "Subgraph", "HippoRAG2Retriever": "HippoRAG2"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "generate", "refine", "refine_one", "edits", "guard", "guard_judge",
                                      "similarity", "report"])
    ap.add_argument("--group", choices=GROUPS)
    args = ap.parse_args(argv)
    if args.stage == "refine_one":
        return refine_one(args.group)
    {"sample": sample, "generate": generate_all, "refine": refine_all, "edits": edits, "guard": guard,
     "guard_judge": guard_judge, "similarity": similarity, "report": report}[args.stage]()


if __name__ == "__main__":
    main()
