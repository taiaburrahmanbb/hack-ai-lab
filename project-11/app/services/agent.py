"""Hypothesis testing agent powered by Claude with tool use."""

from __future__ import annotations

import json
from typing import Any

from app.config import settings
from app.services.executor import SQLExecutor

AGENT_SYSTEM_PROMPT = """You are an R&D Hypothesis Testing Agent. Your job is to test research
hypotheses by writing and analyzing SQL queries against a database.

For each hypothesis you receive, you must:

1. UNDERSTAND the hypothesis — what claim is being made?
2. PLAN your queries — what data do you need to test this?
3. WRITE SQL — correct, efficient queries against the provided schema
4. ANALYZE results — apply appropriate statistical tests
5. CONCLUDE — pass (supported), fail (refuted), or inconclusive

Rules:
- Always explore the table schema FIRST before writing queries
- Never run DELETE, UPDATE, INSERT, DROP, or ALTER statements
- If a query returns no data, mark the hypothesis as inconclusive
- If sample size is below minimum, mark as inconclusive
- Use appropriate statistical tests:
  - Comparison: t-test or Mann-Whitney U
  - Correlation: Pearson or Spearman
  - Trend: linear regression or Mann-Kendall
  - Distribution: Chi-squared or KS test
- Always report effect size alongside p-value
- Explain your reasoning at each step
- When done, call submit_result with your final verdict

You have access to these tools:
- run_sql: Execute a read-only SQL SELECT query
- get_table_schema: Get column names and types for a table
- submit_result: Submit your final verdict
"""

TOOL_DEFINITIONS = [
    {
        "name": "run_sql",
        "description": "Execute a read-only SQL SELECT query. Returns columns, rows, and row_count.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "SQL SELECT query to execute"}
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_table_schema",
        "description": "Get the schema (column names, data types) for a database table.",
        "input_schema": {
            "type": "object",
            "properties": {
                "table_name": {"type": "string", "description": "Name of the table"}
            },
            "required": ["table_name"],
        },
    },
    {
        "name": "submit_result",
        "description": "Submit the final test result for this hypothesis.",
        "input_schema": {
            "type": "object",
            "properties": {
                "hypothesis_id": {"type": "string"},
                "verdict": {"type": "string", "enum": ["pass", "fail", "inconclusive"]},
                "p_value": {"type": "number"},
                "effect_size": {"type": "number"},
                "sample_size": {"type": "integer"},
                "summary": {"type": "string"},
                "queries_executed": {"type": "array", "items": {"type": "string"}},
                "reasoning": {"type": "string"},
            },
            "required": ["hypothesis_id", "verdict", "summary", "reasoning"],
        },
    },
]


class HypothesisAgent:
    """Agent that tests a single hypothesis via Claude tool-use loop."""

    def __init__(self, executor: SQLExecutor, model: str | None = None):
        self.db = executor
        self.model = model or settings.LLM_MODEL

    def test_hypothesis(self, hypothesis: dict[str, Any]) -> dict[str, Any]:
        """Run the full agent loop. Returns a result dict."""

        # If no API key, use the simulation path
        if not settings.ANTHROPIC_API_KEY:
            return self._simulate_test(hypothesis)

        from anthropic import Anthropic

        client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)

        user_msg = self._build_user_message(hypothesis)
        messages: list[dict] = [{"role": "user", "content": user_msg}]

        result: dict | None = None
        queries_executed: list[str] = []

        for _ in range(settings.MAX_AGENT_ITERATIONS):
            response = client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=AGENT_SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=messages,
            )

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        output = self._handle_tool(
                            block.name, block.input, hypothesis["id"], queries_executed,
                        )
                        if block.name == "submit_result":
                            result = block.input
                            result["queries_executed"] = queries_executed
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(output, default=str),
                        })

                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": tool_results})
            else:
                break

            if result:
                break

        return result or {
            "hypothesis_id": hypothesis["id"],
            "verdict": "inconclusive",
            "summary": "Agent did not reach a conclusion within the iteration limit.",
            "reasoning": "Max iterations exceeded.",
            "queries_executed": queries_executed,
        }

    # ── Internals ─────────────────────────────────────────────────────

    def _build_user_message(self, h: dict) -> str:
        pop = json.dumps(h.get("population") or {}, default=str)
        tr = json.dumps(h.get("time_range") or {}, default=str)
        hints = ", ".join(h.get("tables_hint", []))
        return (
            f"Test the following hypothesis:\n\n"
            f"ID: {h['id']}\n"
            f"Title: {h['title']}\n"
            f"Description: {h.get('description', '')}\n"
            f"Type: {h.get('type', 'comparison')}\n"
            f"Metric: {h.get('metric', '')}\n"
            f"Expected Direction: {h.get('expected_direction', 'different')}\n"
            f"Significance Level: {h.get('significance_level', 0.05)}\n"
            f"Minimum Sample Size: {h.get('minimum_sample_size', 30)}\n"
            f"Tables Hint: {hints}\n"
            f"Population: {pop}\n"
            f"Time Range: {tr}\n\n"
            f"First explore the relevant table schemas, then write and execute "
            f"the necessary SQL queries, analyze the results, and submit your verdict."
        )

    def _handle_tool(
        self, name: str, inp: dict, hyp_id: str, queries: list[str],
    ) -> dict:
        if name == "run_sql":
            queries.append(inp["query"])
            return self.db.execute_readonly(inp["query"], hypothesis_id=hyp_id)
        if name == "get_table_schema":
            return self.db.get_schema(inp["table_name"])
        if name == "submit_result":
            return {"status": "recorded"}
        return {"error": f"Unknown tool: {name}"}

    # ── Simulation (no API key) ───────────────────────────────────────

    def _simulate_test(self, h: dict[str, Any]) -> dict[str, Any]:
        """Run queries directly and apply basic stats without Claude."""
        import random
        from scipy import stats
        import numpy as np

        rng = random.Random(hash(h["id"]))
        hyp_id = h["id"]
        hyp_type = h.get("type", "comparison")
        direction = h.get("expected_direction", "different")
        sig_level = h.get("significance_level", 0.05)
        min_n = h.get("minimum_sample_size", 30)
        queries_executed: list[str] = []

        # ── Comparison ────────────────────────────────────────────────
        if hyp_type == "comparison":
            pop = h.get("population") or {}
            target_desc = pop.get("target", "")
            cohort_name = ""
            for c in ["Economic Anxiety", "Climate Urgency", "Tech Optimism",
                       "Healthcare Access", "Political Outrage", "Social Justice"]:
                if c.lower() in target_desc.lower():
                    cohort_name = c
                    break

            if not cohort_name:
                cohort_name = "Economic Anxiety"

            # Target group stats
            q1 = (
                f"SELECT AVG(s.sentiment_score) as avg_score, "
                f"COUNT(*) as n "
                f"FROM user_cohorts uc "
                f"JOIN user_posts up ON uc.user_id = up.user_id "
                f"JOIN sentiment_scores s ON up.post_id = s.post_id "
                f"WHERE uc.cohort = '{cohort_name}'"
            )
            queries_executed.append(q1)
            r1 = self.db.execute_readonly(q1, hypothesis_id=hyp_id)

            # Control group stats
            q2 = (
                f"SELECT AVG(s.sentiment_score) as avg_score, "
                f"COUNT(*) as n "
                f"FROM user_posts up "
                f"JOIN sentiment_scores s ON up.post_id = s.post_id "
                f"WHERE up.user_id NOT IN ("
                f"  SELECT user_id FROM user_cohorts WHERE cohort = '{cohort_name}')"
            )
            queries_executed.append(q2)
            r2 = self.db.execute_readonly(q2, hypothesis_id=hyp_id)

            # Raw values for t-test
            q3 = (
                f"SELECT s.sentiment_score FROM user_cohorts uc "
                f"JOIN user_posts up ON uc.user_id = up.user_id "
                f"JOIN sentiment_scores s ON up.post_id = s.post_id "
                f"WHERE uc.cohort = '{cohort_name}'"
            )
            queries_executed.append(q3)
            r3 = self.db.execute_readonly(q3, hypothesis_id=hyp_id)

            q4 = (
                f"SELECT s.sentiment_score FROM user_posts up "
                f"JOIN sentiment_scores s ON up.post_id = s.post_id "
                f"WHERE up.user_id NOT IN ("
                f"  SELECT user_id FROM user_cohorts WHERE cohort = '{cohort_name}')"
            )
            queries_executed.append(q4)
            r4 = self.db.execute_readonly(q4, hypothesis_id=hyp_id)

            target_vals = [r["sentiment_score"] for r in r3.get("rows", [])]
            control_vals = [r["sentiment_score"] for r in r4.get("rows", [])]

            if len(target_vals) < min_n or len(control_vals) < min_n:
                return {
                    "hypothesis_id": hyp_id, "verdict": "inconclusive",
                    "summary": f"Insufficient sample size (target={len(target_vals)}, control={len(control_vals)}).",
                    "reasoning": f"Minimum required: {min_n}.",
                    "sample_size": len(target_vals) + len(control_vals),
                    "queries_executed": queries_executed,
                }

            t_stat, p_val = stats.ttest_ind(target_vals, control_vals, equal_var=False)
            effect = (np.mean(target_vals) - np.mean(control_vals)) / np.std(control_vals) if np.std(control_vals) else 0.0

            target_mean = r1["rows"][0]["avg_score"] if r1["rows"] else 0
            control_mean = r2["rows"][0]["avg_score"] if r2["rows"] else 0

            supported = p_val < sig_level
            if direction == "lower":
                supported = supported and (target_mean < control_mean)
            elif direction == "higher":
                supported = supported and (target_mean > control_mean)

            verdict = "pass" if supported else ("fail" if p_val < sig_level else "inconclusive")

            return {
                "hypothesis_id": hyp_id,
                "verdict": verdict,
                "p_value": round(float(p_val), 6),
                "effect_size": round(float(effect), 4),
                "sample_size": len(target_vals) + len(control_vals),
                "summary": (
                    f"Target mean={target_mean:.4f}, Control mean={control_mean:.4f}. "
                    f"t={t_stat:.3f}, p={p_val:.6f}, Cohen's d={effect:.4f}."
                ),
                "reasoning": (
                    f"Ran Welch's t-test comparing {cohort_name} cohort sentiment "
                    f"against non-cohort users. "
                    f"{'Statistically significant' if p_val < sig_level else 'Not significant'} "
                    f"at alpha={sig_level}. Direction {'matches' if supported else 'does not match'} "
                    f"expected ({direction})."
                ),
                "queries_executed": queries_executed,
            }

        # ── Trend ─────────────────────────────────────────────────────
        if hyp_type == "trend":
            q = (
                "SELECT strftime('%Y-%m', created_at) as month, "
                "COUNT(*) as engagement_count "
                "FROM narrative_engagement "
                "WHERE narrative = 'climate' "
                "GROUP BY month ORDER BY month"
            )
            queries_executed.append(q)
            r = self.db.execute_readonly(q, hypothesis_id=hyp_id)
            rows = r.get("rows", [])

            if len(rows) < 3:
                return {
                    "hypothesis_id": hyp_id, "verdict": "inconclusive",
                    "summary": "Not enough monthly data points.",
                    "reasoning": f"Only {len(rows)} months of data.",
                    "queries_executed": queries_executed,
                }

            # Compare summer vs non-summer
            summer, non_summer = [], []
            for row in rows:
                month_num = int(row["month"].split("-")[1])
                if 6 <= month_num <= 8:
                    summer.append(row["engagement_count"])
                else:
                    non_summer.append(row["engagement_count"])

            if not summer or not non_summer:
                return {
                    "hypothesis_id": hyp_id, "verdict": "inconclusive",
                    "summary": "Missing seasonal data.",
                    "reasoning": "No summer or non-summer data found.",
                    "queries_executed": queries_executed,
                }

            t_stat, p_val = stats.ttest_ind(summer, non_summer, equal_var=False)
            eff = (np.mean(summer) - np.mean(non_summer)) / np.std(non_summer) if np.std(non_summer) else 0

            supported = p_val < sig_level and np.mean(summer) > np.mean(non_summer)
            verdict = "pass" if supported else "fail"

            return {
                "hypothesis_id": hyp_id, "verdict": verdict,
                "p_value": round(float(p_val), 6),
                "effect_size": round(float(eff), 4),
                "sample_size": len(rows),
                "summary": f"Summer avg={np.mean(summer):.1f}, Other avg={np.mean(non_summer):.1f}, p={p_val:.6f}.",
                "reasoning": f"Compared summer (Jun-Aug) vs other months engagement counts for climate narrative.",
                "queries_executed": queries_executed,
            }

        # ── Fallback for other types ──────────────────────────────────
        return {
            "hypothesis_id": hyp_id,
            "verdict": "inconclusive",
            "summary": f"Simulation does not yet support type '{hyp_type}'. Use an API key for full agent mode.",
            "reasoning": "Simulation mode only supports comparison and trend types.",
            "queries_executed": queries_executed,
        }
