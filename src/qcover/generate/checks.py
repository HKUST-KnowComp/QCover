"""Does a generated question name its anchor? -- the GENERATION-CHECK detector.

qcover has two mention detectors, deliberately kept apart: this one, fuzzy,
for checking generated questions; and the exact, word-bounded
qcover.retrievers.mentions.text_mentions_entity, for any text (today: the
retrieval metadata). See that module for why they are not merged, and
docs/open_questions.md (OQ-1): exact + partial here is THE definition of an
anchor mention in new results (qcover.mentions).

Also here: check_question (every check of one generated question) and
check_generations (per-region-and-arm dedup, main-question choice).

Legacy source: REAfiner cheap_probes/exp4_check.py (norm, word_substring,
anchor_match, check_question, main).
"""
from __future__ import annotations

import re

from rapidfuzz import fuzz

from qcover import config

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def norm(s):
    """Lower-case, punctuation -> space, whitespace collapsed."""
    return _WS.sub(" ", _PUNCT.sub(" ", str(s or "").lower())).strip()


def word_substring(needle, hay):
    """Is `needle` a substring of `hay` on word boundaries? Both normalised."""
    if not needle:
        return False
    return re.search(r"(?<!\w)%s(?!\w)" % re.escape(needle), hay) is not None


def question_mentions_anchor(anchor, question, others=(), fuzz_min=None):
    """Classify how `question` names `anchor`: exact / partial / missing.

    Returns dict(anchor, status, span, score). `others` are the other anchors of
    the same generation group (the anchor itself may be among them).

      exact    the normalised anchor occurs in the normalised question on word
               boundaries (score 100);
      partial  a question n-gram (anchor length +-2 words) reaches
               token_sort_ratio >= fuzz_min (85), contains a word unique to this
               anchor within the group, and matches no other anchor of the group
               as well; or, failing that, the head clause of a comma-separated
               name ("Margaret Fiennes, 11th Baroness Dacre" -> "Margaret
               Fiennes") occurs exactly and passes the same two rules
               (score None);
      missing  otherwise; `span` / `score` are the best n-gram seen.

    `partial` is strict on purpose: token_set_ratio scored "chinard" 100 against
    "Philippe Chinard" and credited a question that only names Gazo Chinard
    (REAfiner exp4 trial, region 3692).
    """
    if fuzz_min is None:
        fuzz_min = config.default()["generate"]["anchor_fuzz_min"]
    a, q = norm(anchor), norm(question)
    if word_substring(a, q):
        return dict(anchor=anchor, status="exact", span=a, score=100.0)

    other_norms = [norm(o) for o in others if norm(o) != a]
    own_words = set(a.split()) - {w for o in other_norms for w in o.split()}

    def usable(span):
        """Unique-word rule + no other anchor explains the span at least as well."""
        if not span:
            return False
        if own_words and not (set(span.split()) & own_words):
            return False
        mine = fuzz.token_sort_ratio(a, span)
        return all(fuzz.token_sort_ratio(o, span) < mine for o in other_norms)

    # n-grams of the question whose length is within +-2 words of the anchor
    aw, qw = a.split(), q.split()
    best, best_span = 0.0, None
    best_ok, best_ok_span = 0.0, None
    for size in range(max(1, len(aw) - 2), len(aw) + 3):
        for i in range(0, max(0, len(qw) - size) + 1):
            span = " ".join(qw[i:i + size])
            sc = fuzz.token_sort_ratio(a, span)
            if sc > best:
                best, best_span = sc, span
            if sc > best_ok and usable(span):
                best_ok, best_ok_span = sc, span
    if best_ok >= fuzz_min:
        return dict(anchor=anchor, status="partial", span=best_ok_span,
                    score=round(best_ok, 1))

    head = norm(str(anchor).split(",")[0])
    if head and head != a and word_substring(head, q) and usable(head):
        return dict(anchor=anchor, status="partial", span=head, score=None)
    return dict(anchor=anchor, status="missing", span=best_span, score=round(best, 1))


# ---------------------------------------------------------------- question checks
def _banned():
    return tuple(config.default()["generate"]["banned_phrases"])


ANCHOR_RULES = {
    # the anchor verdicts all_checks_pass accepts
    "oq1": ("all_exact", "has_partial", "n/a"),   # OQ-1: every anchor exact or partial (new results)
    "exp4": ("all_exact", "n/a"),                 # REAfiner exp4: every anchor exact (reproduction)
}


def anchor_rule(rule=None):
    """The anchor rule all_checks_pass uses: `rule`, else generate.anchor_check."""
    rule = rule or config.default()["generate"]["anchor_check"]
    if rule not in ANCHOR_RULES:
        raise ValueError("anchor rule must be one of %s, got %r" % (sorted(ANCHOR_RULES), rule))
    return rule


def check_question(q, anchors, shown_ids, region_pairs, idx=0, fuzz_min=None,
                   anchor_check=None):
    """One generated question, every check recorded separately.

    `anchors` the group's planned anchors ([] for the ablation arm),
    `shown_ids` the edge_list ids the prompt showed, `region_pairs`
    {edge_list_idx: (head, relation, tail)} of the region.

      check_format   question str, answer str/number, support_ids list
      check_anchor   all_exact / has_partial / has_missing / n/a
                     (question_mentions_anchor per planned anchor)
      check_banned   none of generate.banned_phrases in the question
      check_support  every support id was shown, and (with anchors) one of them
                     touches an anchor
      check_answer   the answer is a substring of / fuzzy-equal to an endpoint
                     of a support triple
      all_checks_pass  all of the above, and an anchor verdict that `anchor_check`
                     (default generate.anchor_check) accepts:
                     "oq1"   all_exact / has_partial / n/a -- every anchor
                             mentioned, exactly or partially (OQ-1; new results)
                     "exp4"  all_exact / n/a -- REAfiner exp4 (reproduction)
    """
    accepted = ANCHOR_RULES[anchor_rule(anchor_check)]
    fuzz_min = config.default()["generate"]["anchor_fuzz_min"] if fuzz_min is None else fuzz_min
    res = dict(index=idx, question=q.get("question"), answer=q.get("answer"),
               support_ids=q.get("support_ids"))
    fmt_ok = (isinstance(q.get("question"), str) and q["question"].strip()
              and isinstance(q.get("answer"), (str, int, float))
              and isinstance(q.get("support_ids"), list))
    res["check_format"] = bool(fmt_ok)
    question = q.get("question") or ""

    matches = [question_mentions_anchor(a, question, others=anchors, fuzz_min=fuzz_min)
               for a in anchors]
    res["anchor_matches"] = matches
    if not anchors:
        res["check_anchor"] = "n/a"
    elif any(m["status"] == "missing" for m in matches):
        res["check_anchor"] = "has_missing"
    elif all(m["status"] == "exact" for m in matches):
        res["check_anchor"] = "all_exact"
    else:
        res["check_anchor"] = "has_partial"

    low = question.lower()
    hits = [w for w in _banned() if w in low]
    res["check_banned"] = not hits
    res["banned_hits"] = hits

    ids = [i for i in (q.get("support_ids") or []) if isinstance(i, int)]
    res["support_in_region"] = bool(ids) and all(i in shown_ids for i in ids)
    anchor_norms = {norm(a) for a in anchors}
    touches = False
    for i in ids:
        pair = region_pairs.get(i)
        if pair and (norm(pair[0]) in anchor_norms or norm(pair[2]) in anchor_norms):
            touches = True
            break
    res["support_touches_anchor"] = touches if anchors else "n/a"
    res["check_support"] = bool(res["support_in_region"] and (touches if anchors else True))

    ans = norm(q.get("answer"))
    ver, why = False, None
    for i in ids:
        pair = region_pairs.get(i)
        if not pair:
            continue
        for end in (norm(pair[0]), norm(pair[2])):
            if not ans or not end:
                continue
            if ans in end or end in ans:
                ver, why = True, "substring:%s" % end
                break
            if fuzz.token_set_ratio(ans, end) >= fuzz_min:
                ver, why = True, "fuzzy:%s" % end
                break
        if ver:
            break
    res["check_answer"] = ver
    res["answer_evidence"] = why
    res["all_checks_pass"] = bool(res["check_format"] and res["check_banned"]
                                  and res["check_support"] and res["check_answer"]
                                  and res["check_anchor"] in accepted)
    return res


def region_pairs(row):
    """{edge_list_idx: (head, relation, tail)} of one exported region record."""
    pairs = {}
    for key in ("triples", "hub_triples"):
        for tr in row[key]:
            if tr["edge_list_idx"] is not None:
                pairs[tr["edge_list_idx"]] = (tr["head"], tr["relation"], tr["tail"])
    return pairs


def check_generations(generations, pairs_by_region, anchor_check=None):
    """Check every question of every generation record; one row per question.

    Duplicates are per region AND per arm (mode) -- the arms are compared with
    each other, so an ablation question is never a duplicate of an anchor-arm
    one. The main question of a call: the first passing all checks, else the
    first without a missing anchor, else the first question.
    """
    rows, seen_by = [], {}
    for g in generations:
        pairs = pairs_by_region[(g["source"], g["region"])]
        shown = set(g["shown_edge_ids"])
        seen = seen_by.setdefault((g["source"], g["region"], g["mode"]), set())
        checked = []
        for i, q in enumerate(g.get("questions") or []):
            if not isinstance(q, dict):
                q = {"question": str(q)}
            c = check_question(q, g["anchors"], shown, pairs, idx=i, anchor_check=anchor_check)
            key = norm(c["question"])
            c["duplicate"] = key in seen
            seen.add(key)
            checked.append(c)

        main_idx, why = None, "none"
        for c in checked:
            if c["all_checks_pass"] and not c["duplicate"]:
                main_idx, why = c["index"], "all_checks_pass"
                break
        if main_idx is None:
            for c in checked:
                if c["check_anchor"] in ("all_exact", "has_partial", "n/a") and not c["duplicate"]:
                    main_idx, why = c["index"], "no_missing_anchor"
                    break
        if main_idx is None and checked:
            main_idx, why = checked[0]["index"], "first_question"

        for c in checked:
            rows.append(dict(source=g["source"], region=g["region"],
                             group_index=g["group_index"], mode=g["mode"],
                             anchors=g["anchors"], chosen_k=g["chosen_k"],
                             rho_planned=g["rho_planned"], size_bin=g["size_bin"],
                             position=g["position"], gen_status=g["status"],
                             is_main=(c["index"] == main_idx),
                             main_reason=why if c["index"] == main_idx else None, **c))
    return rows


# ---------------------------------------------------------------- anchor-v2 rules
# For prompt anchor-v2 (split design, one anchor per call). The rules above are
# unchanged; these are added next to them.
COMPOSE_KEYWORDS = ("both", "compare", "same", "older", "younger", "first", "earlier",
                    "later", "than")


WH_WORDS = ("what", "which", "who", "whom", "whose", "when", "where", "why", "how")
_AUX = "did|does|do|is|was|were|are|has|have|had|can|could|will|would"
_PREP = "in|at|for|on|by|from|to|of|with|during|under|into|since|until|after|before"
# "and" + a wh-word, at most two prepositions / adverbs between ("and what", "and in what year",
# "and if so, who")
_JOINED_WH = re.compile(r"\band\b,?\s+(?:(?:if so|also|then|later|%s)\b,?\s+){0,2}(%s)\b" % (_PREP, "|".join(WH_WORDS)))
# ", and ... <preposition> which / what / whom ...?" closing the question (", and later taught at
# which university in South Bend, Indiana?"); the comma keeps names such as "Thurn and Taxis" out
_JOINED_PREP_WH = re.compile(r",\s*and\b[^?;]*\b(%s)\s+(which|what|whom|whose)\b[^?;]{0,60}\?" % _PREP)
# "and" + an inverted auxiliary and a pronoun subject ("and did he ...")
_JOINED_AUX = re.compile(r"\band\s+(%s)\s+(he|she|it|they)\b" % _AUX)


def joined_question(question, answer):
    """Two questions joined into one (a check of its own, for text-grounded
    and KG questions alike):

      joined_answer     the answer contains ";"
      joined_question   after an "and", the question asks again: a wh-word
                        right after it (at most two prepositions / adverbs
                        between: "and what", "and in what year"); a
                        preposition + which / what / whom closing the question
                        ("..., and later taught at which university?"); or an
                        inverted auxiliary with a pronoun subject ("and did he")
      check_not_joined  neither

    A coordinated modifier ("Which film directed by X and starring Y?") or a
    relative clause after "and" ("... and the mother of Z, the pharaoh who
    reigned ...") passes."""
    q = " " + str(question or "").lower() + " "
    j_ans = ";" in str(answer if answer is not None else "")
    j_q = bool(_JOINED_WH.search(q) or _JOINED_PREP_WH.search(q) or _JOINED_AUX.search(q))
    return dict(joined_answer=j_ans, joined_question=j_q, check_not_joined=not (j_ans or j_q))


def answer_matches(answer, name, fuzz_min=None):
    """check_answer's test of one endpoint name: normalised substring either
    way, or token_set_ratio >= fuzz_min."""
    fuzz_min = config.default()["generate"]["anchor_fuzz_min"] if fuzz_min is None else fuzz_min
    a, e = norm(answer), norm(name)
    if not a or not e:
        return False
    return a in e or e in a or fuzz.token_set_ratio(a, e) >= fuzz_min


def composed_types(question, answer, support_ids, anchors, region_pairs, fuzz_min=None):
    """How a question with >= 2 support triples combines them; [] otherwise.

      constraint  an answer entity occurs in >= 2 support triples. Answer
                  entities: support endpoints the answer matches
                  (answer_matches) that the question itself does not name
                  (normalised, word-bounded)
      chain       a support triple that does not touch an anchor shares an
                  endpoint with another support triple
      comparison  the question contains one of COMPOSE_KEYWORDS (whole word)
    Endpoints compare by normalised name, as support_touches_anchor does."""
    ids = [i for i in (support_ids or []) if isinstance(i, int) and i in region_pairs]
    if len(ids) < 2:
        return []
    qn = norm(question)
    ends = [{norm(region_pairs[i][0]), norm(region_pairs[i][2])} for i in ids]
    out = []
    answer_ents = {norm(x) for i in ids for x in (region_pairs[i][0], region_pairs[i][2])
                   if answer_matches(answer, x, fuzz_min) and not word_substring(norm(x), qn)}
    if any(sum(e in s for s in ends) >= 2 for e in answer_ents):
        out.append("constraint")
    a = {norm(x) for x in anchors}
    touches = [bool(s & a) for s in ends]
    if any(not touches[k] and any(ends[k] & ends[j] for j in range(len(ends)) if j != k)
           for k in range(len(ends))):
        out.append("chain")
    if set(qn.split()) & set(COMPOSE_KEYWORDS):
        out.append("comparison")
    return out


def check_question_v2(q, anchors, shown_ids, region_pairs, idx=0, fuzz_min=None):
    """check_question (OQ-1 anchor rule) plus the anchor-v2 fields:

      anchor_is_answer    an anchor the question does not name matches the answer
      check_anchor_v2     every anchor is named (OQ-1: exact or partial) or is
                          the answer
      composed_types      composed_types(...); composed = it is non-empty
      all_checks_pass_v2  format, banned phrases, support, answer, check_anchor_v2
    """
    res = check_question(q, anchors, shown_ids, region_pairs, idx=idx, fuzz_min=fuzz_min,
                         anchor_check="oq1")
    missing = [m["anchor"] for m in res["anchor_matches"] if m["status"] == "missing"]
    as_answer = [a for a in missing if answer_matches(q.get("answer"), a, fuzz_min)]
    res["anchor_is_answer"] = bool(as_answer)
    res["check_anchor_v2"] = len(as_answer) == len(missing)
    types = composed_types(res["question"] or "", q.get("answer"), q.get("support_ids"),
                           anchors, region_pairs, fuzz_min)
    res["composed_types"] = types
    res["composed"] = bool(types)
    res["all_checks_pass_v2"] = bool(res["check_format"] and res["check_banned"]
                                     and res["check_support"] and res["check_answer"]
                                     and res["check_anchor_v2"])
    return res


def check_generations_v2(generations, pairs_by_region):
    """check_generations with the anchor-v2 rules. Duplicates as there (per
    region and arm). Main question of a call, first match in question order:
    all_checks_pass_v2 and composed; all_checks_pass_v2; no missing anchor;
    the first question (main_reason v2_composed / v2_pass / no_missing_anchor /
    first_question)."""
    rows, seen_by = [], {}
    tiers = (("v2_composed", lambda c: c["all_checks_pass_v2"] and c["composed"]),
             ("v2_pass", lambda c: c["all_checks_pass_v2"]),
             ("no_missing_anchor", lambda c: c["check_anchor"] in ("all_exact", "has_partial", "n/a")))
    for g in generations:
        pairs = pairs_by_region[(g["source"], g["region"])]
        shown = set(g["shown_edge_ids"])
        seen = seen_by.setdefault((g["source"], g["region"], g["mode"]), set())
        checked = []
        for i, q in enumerate(g.get("questions") or []):
            if not isinstance(q, dict):
                q = {"question": str(q)}
            c = check_question_v2(q, g["anchors"], shown, pairs, idx=i)
            key = norm(c["question"])
            c["duplicate"] = key in seen
            seen.add(key)
            checked.append(c)
        main_idx, why = None, "none"
        for name, ok in tiers:
            hit = next((c for c in checked if ok(c) and not c["duplicate"]), None)
            if hit is not None:
                main_idx, why = hit["index"], name
                break
        if main_idx is None and checked:
            main_idx, why = checked[0]["index"], "first_question"
        for c in checked:
            rows.append(dict(source=g["source"], region=g["region"],
                             group_index=g["group_index"], mode=g["mode"],
                             anchors=g["anchors"], chosen_k=g["chosen_k"],
                             rho_planned=g["rho_planned"], size_bin=g["size_bin"],
                             position=g["position"], gen_status=g["status"],
                             prompt_version=g.get("prompt_version"),
                             is_main=(c["index"] == main_idx),
                             main_reason=why if c["index"] == main_idx else None, **c))
    return rows
