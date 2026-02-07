# Project #11 — R&D Hypothesis Agent

## Overview

**Goal:** Build an autonomous agent that takes a batch of research hypotheses, runs SQL queries and statistical analyses overnight, and returns structured results (pass/fail/inconclusive) by morning.

**Core Idea:** Paul identified 30+ hypotheses that need testing against production data. Running them manually takes months of analyst time. An AI agent powered by Claude can interpret each hypothesis, write and execute SQL queries, analyze the results, and produce a summary — all without human intervention.

**Team:** Adib + Hasnat (Lead)

> *"How do we automate hypothesis testing... that's like months of someone's time that could be done in a few days"* — Paul Burkard

---

## Problem Statement

- 30+ research hypotheses are queued for testing — linear execution = months of analyst work.
- Each hypothesis requires: understanding the claim, writing SQL, running queries, interpreting results, and documenting findings.
- Analysts spend most of their time on repetitive query-write-analyze cycles, not on insight generation.
- We need a system that **automates the mechanical work** so humans can focus on the science.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    R&D HYPOTHESIS AGENT                         │
│                                                                 │
│  ┌────────────┐    ┌────────────────┐    ┌──────────────────┐   │
│  │  YAML      │───▶│  Hypothesis    │───▶│  Claude Agent    │   │
│  │  Hypotheses│    │  Parser &      │    │  (Query Planner  │   │
│  │  (Input)   │    │  Validator     │    │   + Analyzer)    │   │
│  └────────────┘    └────────────────┘    └────────┬─────────┘   │
│                                                   │             │
│                                          ┌────────▼─────────┐   │
│                                          │  SQL Executor    │   │
│                                          │  (Sandboxed DB   │   │
│                                          │   Connection)    │   │
│                                          └────────┬─────────┘   │
│                                                   │             │
│  ┌────────────┐    ┌────────────────┐    ┌────────▼─────────┐   │
│  │  Results    │◀───│  Report        │◀───│  Statistical     │   │
│  │  Dashboard  │    │  Generator     │    │  Analysis Engine │   │
│  └────────────┘    └────────────────┘    └──────────────────┘   │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Batch Orchestrator (queue, retry, parallel execution)    │   │
│  └──────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## Technical Components (Step by Step)

### Step 1: Hypothesis Specification Format (YAML)

**What:** A structured YAML format for defining testable hypotheses that the agent can interpret and act on.

**Design Principles:**
- Human-readable and writable (analysts author these)
- Machine-parseable (agent consumes them)
- Contains enough context for the agent to generate correct SQL

**Schema:**

```yaml
# hypotheses/batch_001.yaml

metadata:
  batch_id: "batch_001"
  author: "Paul Burkard"
  created: "2026-02-06"
  database: "analytics_prod"
  description: "Q1 narrative analysis hypotheses"

hypotheses:
  - id: "H001"
    title: "Economic anxiety correlates with negative sentiment"
    description: >
      Users who engage with economic anxiety narratives show
      significantly higher negative sentiment scores compared
      to the general population.
    type: "comparison"          # comparison | correlation | trend | distribution
    population:
      target: "Users in 'Economic Anxiety' cohort"
      control: "All users not in 'Economic Anxiety' cohort"
    metric: "avg_sentiment_score"
    expected_direction: "lower"  # lower | higher | different | none
    significance_level: 0.05
    minimum_sample_size: 100
    tables_hint:
      - "user_cohorts"
      - "sentiment_scores"
      - "user_posts"
    time_range:
      start: "2025-01-01"
      end: "2025-12-31"
    tags: ["sentiment", "economic", "cohort-analysis"]

  - id: "H002"
    title: "Climate narrative engagement increases over summer months"
    description: >
      Engagement with climate-related narratives shows a statistically
      significant increase during June-August compared to other months.
    type: "trend"
    metric: "engagement_count"
    expected_direction: "higher"
    significance_level: 0.05
    tables_hint:
      - "narrative_engagement"
      - "content_tags"
    time_range:
      start: "2024-01-01"
      end: "2025-12-31"
    tags: ["climate", "seasonal", "trend"]

  - id: "H003"
    title: "Tech optimism cohort has higher content sharing rate"
    description: >
      Users classified in the 'Tech Optimism' cohort share content
      at a rate at least 20% higher than the average user.
    type: "comparison"
    population:
      target: "Users in 'Tech Optimism' cohort"
      control: "Average across all users"
    metric: "shares_per_user"
    expected_direction: "higher"
    effect_size_minimum: 0.20    # 20% higher
    significance_level: 0.05
    tables_hint:
      - "user_cohorts"
      - "content_shares"
    tags: ["tech", "sharing", "cohort-analysis"]
```

**Validation (Pydantic):**

```python
# models/hypothesis.py

from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum
from datetime import date

class HypothesisType(str, Enum):
    COMPARISON = "comparison"
    CORRELATION = "correlation"
    TREND = "trend"
    DISTRIBUTION = "distribution"

class Direction(str, Enum):
    LOWER = "lower"
    HIGHER = "higher"
    DIFFERENT = "different"
    NONE = "none"

class Population(BaseModel):
    target: str
    control: Optional[str] = None

class TimeRange(BaseModel):
    start: date
    end: date

class Hypothesis(BaseModel):
    id: str
    title: str
    description: str
    type: HypothesisType
    population: Optional[Population] = None
    metric: str
    expected_direction: Direction
    significance_level: float = Field(default=0.05, ge=0.001, le=0.1)
    minimum_sample_size: int = Field(default=30, ge=10)
    effect_size_minimum: Optional[float] = None
    tables_hint: list[str] = []
    time_range: Optional[TimeRange] = None
    tags: list[str] = []

class HypothesisBatch(BaseModel):
    metadata: dict
    hypotheses: list[Hypothesis]
```

---

### Step 2: Claude Agent (Query Planner + Analyzer)

**What:** The core AI agent that reads a hypothesis, plans the SQL queries, interprets results, and determines the verdict.

**Agent Loop:**

```
For each hypothesis:
  1. READ the hypothesis spec
  2. PLAN the SQL queries needed (may be multiple)
  3. EXECUTE each query via the SQL executor
  4. ANALYZE the query results statistically
  5. DETERMINE verdict: pass / fail / inconclusive
  6. GENERATE a structured result with explanation
```

**System Prompt:**

```python
AGENT_SYSTEM_PROMPT = """
You are an R&D Hypothesis Testing Agent. Your job is to test research
hypotheses by writing and analyzing SQL queries against a production database.

For each hypothesis you receive, you must:

1. UNDERSTAND the hypothesis — what claim is being made?
2. PLAN your queries — what data do you need to test this?
3. WRITE SQL — correct, efficient queries against the provided schema
4. ANALYZE results — apply appropriate statistical tests
5. CONCLUDE — pass (supported), fail (refuted), or inconclusive

Rules:
- Always use parameterized queries where possible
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

You have access to the following tools:
- run_sql(query: str) -> returns query results as a list of dicts
- get_schema(table: str) -> returns column names and types
- compute_stats(data, test_type) -> runs statistical tests
"""
```

**Agent Implementation:**

```python
# agent/hypothesis_agent.py

import json
from anthropic import Anthropic

class HypothesisAgent:
    def __init__(self, db_executor, model: str = "claude-sonnet-4-20250514"):
        self.client = Anthropic()
        self.model = model
        self.db = db_executor
        self.tools = self._define_tools()

    def _define_tools(self) -> list[dict]:
        return [
            {
                "name": "run_sql",
                "description": "Execute a read-only SQL query against the database. Returns results as list of dicts.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The SQL SELECT query to execute"
                        }
                    },
                    "required": ["query"]
                }
            },
            {
                "name": "get_table_schema",
                "description": "Get the schema (columns, types) for a database table.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "table_name": {
                            "type": "string",
                            "description": "Name of the table"
                        }
                    },
                    "required": ["table_name"]
                }
            },
            {
                "name": "submit_result",
                "description": "Submit the final result for this hypothesis.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "hypothesis_id": {"type": "string"},
                        "verdict": {
                            "type": "string",
                            "enum": ["pass", "fail", "inconclusive"]
                        },
                        "p_value": {"type": "number"},
                        "effect_size": {"type": "number"},
                        "sample_size": {"type": "integer"},
                        "summary": {"type": "string"},
                        "queries_executed": {
                            "type": "array",
                            "items": {"type": "string"}
                        },
                        "reasoning": {"type": "string"}
                    },
                    "required": ["hypothesis_id", "verdict", "summary", "reasoning"]
                }
            }
        ]

    def test_hypothesis(self, hypothesis: dict) -> dict:
        """Run the agent loop for a single hypothesis."""
        messages = [
            {
                "role": "user",
                "content": f"""Test the following hypothesis:

ID: {hypothesis['id']}
Title: {hypothesis['title']}
Description: {hypothesis['description']}
Type: {hypothesis['type']}
Metric: {hypothesis['metric']}
Expected Direction: {hypothesis['expected_direction']}
Significance Level: {hypothesis['significance_level']}
Tables Hint: {', '.join(hypothesis.get('tables_hint', []))}
Population: {json.dumps(hypothesis.get('population', {}), default=str)}
Time Range: {json.dumps(hypothesis.get('time_range', {}), default=str)}

First explore the relevant table schemas, then write and execute
the necessary SQL queries, analyze the results, and submit your verdict."""
            }
        ]

        result = None
        max_iterations = 15  # Safety limit

        for _ in range(max_iterations):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=AGENT_SYSTEM_PROMPT,
                tools=self.tools,
                messages=messages,
            )

            # Check if agent wants to use tools
            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        tool_output = self._execute_tool(block.name, block.input)
                        if block.name == "submit_result":
                            result = block.input
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(tool_output),
                        })
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": tool_results})
            else:
                break  # Agent finished

            if result:
                break

        return result or {
            "hypothesis_id": hypothesis["id"],
            "verdict": "inconclusive",
            "summary": "Agent did not reach a conclusion within iteration limit.",
            "reasoning": "Max iterations exceeded.",
        }

    def _execute_tool(self, tool_name: str, tool_input: dict) -> dict:
        """Route tool calls to actual implementations."""
        if tool_name == "run_sql":
            return self.db.execute_readonly(tool_input["query"])
        elif tool_name == "get_table_schema":
            return self.db.get_schema(tool_input["table_name"])
        elif tool_name == "submit_result":
            return {"status": "result_recorded"}
        else:
            return {"error": f"Unknown tool: {tool_name}"}
```

---

### Step 3: SQL Executor (Sandboxed Database Connection)

**What:** A safe, read-only database interface that the agent uses to run queries.

**Security:**
- Only `SELECT` statements allowed
- Query timeout enforced (30 seconds max)
- Row limit enforced (10,000 rows max)
- Connection uses a read-only database user

```python
# executor/sql_executor.py

import re
import time
from typing import Any
import sqlalchemy
from sqlalchemy import text

FORBIDDEN_KEYWORDS = [
    "INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "CREATE",
    "TRUNCATE", "GRANT", "REVOKE", "EXEC", "EXECUTE",
]

class SQLExecutor:
    def __init__(self, connection_string: str, timeout: int = 30, row_limit: int = 10000):
        self.engine = sqlalchemy.create_engine(
            connection_string,
            pool_size=5,
            connect_args={"options": f"-c statement_timeout={timeout * 1000}"}
        )
        self.row_limit = row_limit

    def execute_readonly(self, query: str) -> dict:
        """Execute a read-only SQL query with safety checks."""
        # Safety: block dangerous statements
        query_upper = query.upper().strip()
        for keyword in FORBIDDEN_KEYWORDS:
            pattern = rf'\b{keyword}\b'
            if re.search(pattern, query_upper):
                return {
                    "error": f"Forbidden keyword detected: {keyword}",
                    "rows": [],
                    "row_count": 0
                }

        # Enforce row limit
        if "LIMIT" not in query_upper:
            query = f"{query.rstrip(';')} LIMIT {self.row_limit}"

        start_time = time.time()
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text(query))
                columns = list(result.keys())
                rows = [dict(zip(columns, row)) for row in result.fetchall()]
                elapsed = time.time() - start_time
                return {
                    "columns": columns,
                    "rows": rows,
                    "row_count": len(rows),
                    "execution_time_seconds": round(elapsed, 3),
                }
        except Exception as e:
            return {
                "error": str(e),
                "rows": [],
                "row_count": 0,
            }

    def get_schema(self, table_name: str) -> dict:
        """Get table schema information."""
        query = f"""
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_name = '{table_name}'
            ORDER BY ordinal_position
        """
        result = self.execute_readonly(query)
        return {
            "table": table_name,
            "columns": result.get("rows", []),
        }
```

---

### Step 4: Batch Orchestrator

**What:** Manages the execution of multiple hypotheses — queuing, parallel execution, retries, and progress tracking.

```python
# orchestrator/batch_runner.py

import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

class BatchOrchestrator:
    def __init__(self, agent, max_parallel: int = 3, max_retries: int = 2):
        self.agent = agent
        self.max_parallel = max_parallel
        self.max_retries = max_retries
        self.results = []
        self.progress = {}

    async def run_batch(self, hypotheses: list[dict]) -> list[dict]:
        """Run a batch of hypotheses with parallel execution."""
        self.progress = {h["id"]: "queued" for h in hypotheses}
        semaphore = asyncio.Semaphore(self.max_parallel)
        loop = asyncio.get_event_loop()
        executor = ThreadPoolExecutor(max_workers=self.max_parallel)

        async def run_one(hypothesis):
            async with semaphore:
                self.progress[hypothesis["id"]] = "running"
                self._log_progress()

                for attempt in range(self.max_retries + 1):
                    try:
                        result = await loop.run_in_executor(
                            executor, self.agent.test_hypothesis, hypothesis
                        )
                        result["attempts"] = attempt + 1
                        result["completed_at"] = datetime.now().isoformat()
                        self.progress[hypothesis["id"]] = result["verdict"]
                        self._log_progress()
                        return result
                    except Exception as e:
                        if attempt == self.max_retries:
                            error_result = {
                                "hypothesis_id": hypothesis["id"],
                                "verdict": "error",
                                "summary": f"Failed after {self.max_retries + 1} attempts",
                                "reasoning": str(e),
                                "attempts": attempt + 1,
                                "completed_at": datetime.now().isoformat(),
                            }
                            self.progress[hypothesis["id"]] = "error"
                            return error_result
                        await asyncio.sleep(2 ** attempt)  # Exponential backoff

        tasks = [run_one(h) for h in hypotheses]
        self.results = await asyncio.gather(*tasks)
        return self.results

    def _log_progress(self):
        """Print current progress to console."""
        total = len(self.progress)
        done = sum(1 for v in self.progress.values() if v not in ("queued", "running"))
        running = sum(1 for v in self.progress.values() if v == "running")
        print(f"\r[{done}/{total}] Running: {running} | "
              f"Pass: {sum(1 for v in self.progress.values() if v == 'pass')} | "
              f"Fail: {sum(1 for v in self.progress.values() if v == 'fail')} | "
              f"Inconclusive: {sum(1 for v in self.progress.values() if v == 'inconclusive')}",
              end="", flush=True)

    def save_results(self, output_path: str = "results/batch_results.json"):
        """Save all results to a JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        output = {
            "run_timestamp": datetime.now().isoformat(),
            "total_hypotheses": len(self.results),
            "summary": {
                "pass": sum(1 for r in self.results if r["verdict"] == "pass"),
                "fail": sum(1 for r in self.results if r["verdict"] == "fail"),
                "inconclusive": sum(1 for r in self.results if r["verdict"] == "inconclusive"),
                "error": sum(1 for r in self.results if r["verdict"] == "error"),
            },
            "results": self.results,
        }
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2, default=str)
        return output_path
```

---

### Step 5: Results Dashboard

**What:** A visual dashboard that displays hypothesis test results with pass/fail/inconclusive status, summaries, and drill-down details.

**Implementation:** Lightweight HTML dashboard generated from results JSON.

```python
# dashboard/generator.py

import json
from pathlib import Path
from datetime import datetime

class DashboardGenerator:
    def __init__(self, results_path: str):
        with open(results_path) as f:
            self.data = json.load(f)

    def generate_html(self, output_path: str = "dashboard/index.html") -> str:
        """Generate a self-contained HTML dashboard."""
        results = self.data["results"]
        summary = self.data["summary"]

        rows_html = ""
        for r in results:
            verdict = r["verdict"]
            badge_color = {
                "pass": "#22c55e",
                "fail": "#ef4444",
                "inconclusive": "#f59e0b",
                "error": "#6b7280",
            }.get(verdict, "#6b7280")

            p_val = r.get("p_value", "N/A")
            p_display = f"{p_val:.4f}" if isinstance(p_val, (int, float)) else p_val
            effect = r.get("effect_size", "N/A")
            effect_display = f"{effect:.4f}" if isinstance(effect, (int, float)) else effect

            rows_html += f"""
            <tr>
                <td><strong>{r['hypothesis_id']}</strong></td>
                <td>{r.get('summary', 'N/A')}</td>
                <td><span style="background:{badge_color};color:white;
                    padding:4px 12px;border-radius:12px;font-size:0.85em;">
                    {verdict.upper()}</span></td>
                <td>{p_display}</td>
                <td>{effect_display}</td>
                <td>{r.get('sample_size', 'N/A')}</td>
                <td><details><summary>View</summary>
                    <pre>{r.get('reasoning', 'N/A')}</pre>
                    </details></td>
            </tr>"""

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Hypothesis Testing Results</title>
    <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
               margin: 40px; background: #f8fafc; color: #1e293b; }}
        h1 {{ color: #0f172a; }}
        .summary {{ display: flex; gap: 20px; margin: 24px 0; }}
        .card {{ background: white; padding: 20px 30px; border-radius: 12px;
                 box-shadow: 0 1px 3px rgba(0,0,0,0.1); text-align: center; }}
        .card h2 {{ margin: 0; font-size: 2em; }}
        .card p {{ margin: 4px 0 0; color: #64748b; }}
        table {{ width: 100%; border-collapse: collapse; background: white;
                 border-radius: 12px; overflow: hidden;
                 box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
        th, td {{ padding: 12px 16px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
        th {{ background: #0f172a; color: white; font-weight: 600; }}
        tr:hover {{ background: #f1f5f9; }}
        details summary {{ cursor: pointer; color: #3b82f6; }}
        pre {{ white-space: pre-wrap; font-size: 0.85em; max-width: 400px; }}
        .timestamp {{ color: #94a3b8; font-size: 0.9em; }}
    </style>
</head>
<body>
    <h1>R&D Hypothesis Testing Results</h1>
    <p class="timestamp">Run: {self.data.get('run_timestamp', 'N/A')} |
       Total: {self.data.get('total_hypotheses', 0)} hypotheses</p>

    <div class="summary">
        <div class="card">
            <h2 style="color:#22c55e">{summary.get('pass', 0)}</h2>
            <p>Passed</p>
        </div>
        <div class="card">
            <h2 style="color:#ef4444">{summary.get('fail', 0)}</h2>
            <p>Failed</p>
        </div>
        <div class="card">
            <h2 style="color:#f59e0b">{summary.get('inconclusive', 0)}</h2>
            <p>Inconclusive</p>
        </div>
        <div class="card">
            <h2 style="color:#6b7280">{summary.get('error', 0)}</h2>
            <p>Errors</p>
        </div>
    </div>

    <table>
        <thead>
            <tr>
                <th>ID</th>
                <th>Summary</th>
                <th>Verdict</th>
                <th>p-value</th>
                <th>Effect Size</th>
                <th>Sample Size</th>
                <th>Reasoning</th>
            </tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>
</body>
</html>"""

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(html)
        return output_path
```

---

### Step 6: Evaluation Set Generator

**What:** Generate a curated set of hypotheses with known ground truth to validate that the agent produces correct results. (Adeep starting this)

```python
# evaluation/eval_set_generator.py

import json
import yaml

class EvalSetGenerator:
    """Generate evaluation sets with known outcomes to benchmark the agent."""

    def __init__(self, db_executor):
        self.db = db_executor

    def generate_known_true_hypothesis(self, table: str, column: str) -> dict:
        """Create a hypothesis we KNOW is true from actual data."""
        # Query actual data to find a real pattern
        query = f"""
            SELECT {column}, COUNT(*) as cnt, AVG({column}) as avg_val
            FROM {table}
            GROUP BY 1
            ORDER BY cnt DESC
            LIMIT 5
        """
        result = self.db.execute_readonly(query)
        if not result.get("rows"):
            return None

        # Build a hypothesis that describes the real pattern
        top_row = result["rows"][0]
        return {
            "id": f"EVAL_TRUE_{table}_{column}",
            "title": f"Known true: {column} pattern in {table}",
            "description": f"Verifiable pattern extracted from actual data.",
            "type": "distribution",
            "metric": column,
            "expected_direction": "higher",
            "significance_level": 0.05,
            "tables_hint": [table],
            "expected_verdict": "pass",  # We know this is true
            "ground_truth": result["rows"],
        }

    def generate_known_false_hypothesis(self) -> dict:
        """Create a hypothesis we KNOW is false (nonsensical)."""
        return {
            "id": "EVAL_FALSE_random",
            "title": "Random IDs correlate with sentiment",
            "description": "User IDs (random integers) correlate with sentiment scores.",
            "type": "correlation",
            "metric": "correlation_coefficient",
            "expected_direction": "higher",
            "significance_level": 0.05,
            "tables_hint": ["users", "sentiment_scores"],
            "expected_verdict": "fail",
        }

    def build_eval_set(self, tables_and_columns: list[tuple]) -> list[dict]:
        """Build a full evaluation set: mix of known true, false, and edge cases."""
        eval_set = []

        # Known true hypotheses
        for table, column in tables_and_columns:
            h = self.generate_known_true_hypothesis(table, column)
            if h:
                eval_set.append(h)

        # Known false hypotheses
        for _ in range(5):
            eval_set.append(self.generate_known_false_hypothesis())

        return eval_set

    def score_agent(self, agent_results: list[dict], eval_set: list[dict]) -> dict:
        """Score the agent's results against the evaluation set."""
        correct = 0
        total = len(eval_set)
        details = []

        eval_lookup = {h["id"]: h["expected_verdict"] for h in eval_set}

        for result in agent_results:
            hid = result["hypothesis_id"]
            expected = eval_lookup.get(hid)
            actual = result["verdict"]
            is_correct = expected == actual

            if is_correct:
                correct += 1

            details.append({
                "hypothesis_id": hid,
                "expected": expected,
                "actual": actual,
                "correct": is_correct,
            })

        return {
            "accuracy": correct / total if total > 0 else 0,
            "correct": correct,
            "total": total,
            "details": details,
        }
```

---

## End-to-End Pipeline (Full Run)

```python
# main.py — Full Hypothesis Agent Pipeline

import asyncio
import yaml
from models.hypothesis import HypothesisBatch
from agent.hypothesis_agent import HypothesisAgent
from executor.sql_executor import SQLExecutor
from orchestrator.batch_runner import BatchOrchestrator
from dashboard.generator import DashboardGenerator

async def run_overnight_batch():
    # 1. Load hypotheses
    with open("hypotheses/batch_001.yaml") as f:
        raw = yaml.safe_load(f)
    batch = HypothesisBatch(**raw)
    print(f"Loaded {len(batch.hypotheses)} hypotheses")

    # 2. Initialize components
    db = SQLExecutor(
        connection_string="postgresql://readonly_user:***@db-host:5432/analytics_prod",
        timeout=30,
        row_limit=10000,
    )
    agent = HypothesisAgent(db_executor=db)
    orchestrator = BatchOrchestrator(agent, max_parallel=3, max_retries=2)

    # 3. Run batch
    print("Starting batch execution...")
    hypotheses_dicts = [h.model_dump() for h in batch.hypotheses]
    results = await orchestrator.run_batch(hypotheses_dicts)

    # 4. Save results
    results_path = orchestrator.save_results("results/batch_001_results.json")
    print(f"\nResults saved to {results_path}")

    # 5. Generate dashboard
    dashboard = DashboardGenerator(results_path)
    dashboard_path = dashboard.generate_html("dashboard/index.html")
    print(f"Dashboard generated at {dashboard_path}")

    # 6. Print summary
    summary = {
        "total": len(results),
        "pass": sum(1 for r in results if r["verdict"] == "pass"),
        "fail": sum(1 for r in results if r["verdict"] == "fail"),
        "inconclusive": sum(1 for r in results if r["verdict"] == "inconclusive"),
        "error": sum(1 for r in results if r["verdict"] == "error"),
    }
    print(f"\n{'='*50}")
    print(f"BATCH COMPLETE")
    print(f"{'='*50}")
    print(f"Total:        {summary['total']}")
    print(f"Passed:       {summary['pass']}")
    print(f"Failed:       {summary['fail']}")
    print(f"Inconclusive: {summary['inconclusive']}")
    print(f"Errors:       {summary['error']}")

asyncio.run(run_overnight_batch())
```

---

## Directory Structure

```
hypothesis-agent/
├── hypotheses/
│   ├── batch_001.yaml             # Hypothesis definitions
│   └── batch_002.yaml
├── models/
│   └── hypothesis.py              # Pydantic models / schema
├── agent/
│   └── hypothesis_agent.py        # Claude agent (core logic)
├── executor/
│   └── sql_executor.py            # Sandboxed SQL execution
├── orchestrator/
│   └── batch_runner.py            # Batch execution & retry
├── dashboard/
│   └── generator.py               # HTML dashboard builder
├── evaluation/
│   └── eval_set_generator.py      # Ground truth eval sets
├── results/                       # Output JSON results
├── main.py                        # Entry point
├── requirements.txt
└── README.md
```

---

## Dependencies

```
anthropic>=0.18.0
sqlalchemy>=2.0.0
psycopg2-binary>=2.9.0
pydantic>=2.0.0
pyyaml>=6.0
scipy>=1.11.0                # For statistical tests
numpy>=1.24.0
```

---

## Demo Script

```
1. Show 3-5 sample hypotheses in YAML format
2. Kick off the agent on 1 hypothesis LIVE
   - Show the agent exploring table schemas
   - Show the SQL queries it writes
   - Show the statistical analysis it performs
   - Show the verdict it reaches
3. Switch to pre-computed batch results (30 hypotheses)
4. Open the results dashboard
   - Show pass/fail/inconclusive summary cards
   - Drill into 2-3 specific results
   - Show agent reasoning for a "pass" and a "fail"
5. Key message: "30 hypotheses, submitted at 6pm, results by 6am.
   That's 3 months of analyst work done overnight."
```

---

## Success Criteria

| Metric                         | Target      |
| ------------------------------ | ----------- |
| Hypotheses tested per batch    | 30+         |
| Overnight completion rate      | ≥ 90%       |
| Verdict accuracy (vs eval set) | ≥ 80%       |
| Avg time per hypothesis        | ≤ 10 min    |
| SQL error rate                 | ≤ 10%       |
| Zero destructive queries       | 100%        |

---

## Security Considerations

- **Read-only DB user** — the agent cannot modify data
- **SQL keyword blocklist** — additional safety net against destructive queries
- **Query timeout** — prevents runaway queries from hogging resources
- **Row limit** — prevents memory exhaustion on large result sets
- **Audit log** — every query the agent runs is logged with timestamp and hypothesis ID
