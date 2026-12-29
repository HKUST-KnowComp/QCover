"""Generation: versioned prompts, cached and logged LLM calls, question checks.

    prompts   resources/prompts/<version>.yaml (verbatim, versioned) -> messages
    llm       chat_request (body = cache key), live_transport (env / .env only),
              LLMClient (cache, retries, one attempts.jsonl line per attempt),
              parse_questions
    run       plan_jobs (anchor / split / ablation arms), generate -> generations.jsonl
    checks    question_mentions_anchor (THE anchor-mention rule, OQ-1),
              check_question, check_generations (dedup, main question)

Entity-mention detection used here is `question_mentions_anchor` (fuzzy,
exact + partial -- the definition for new results, qcover.mentions); the exact
`text_mentions_entity` in qcover.retrievers.mentions reproduces legacy fields.

Legacy source: cheap_probes/exp4_gen.py, exp4_check.py, exp2_run.WireLog,
query_gen_exp/clients.py.
"""
