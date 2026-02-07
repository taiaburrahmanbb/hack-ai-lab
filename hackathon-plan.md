# Hackathon Plan — AI R&D Lab

**Team:** Hasnat (Lead), Adib, Taiabur  
**Projects:** Knowledge Distillation Framework (#10) + R&D Hypothesis Agent (#11)

---

## Strategy: Parallel Tracks

Since we have **3 people and 2 projects**, split into parallel tracks and converge for the demo.

| Track   | Owner(s)         | Project                            |
| ------- | ---------------- | ---------------------------------- |
| Track A | Taiabur + Hasnat | Knowledge Distillation Framework (#10) |
| Track B | Adib + Hasnat    | R&D Hypothesis Agent (#11)         |

Hasnat floats between both as lead, unblocking and reviewing.

---

## Friday — Kickoff (Prep Day)

- **All:** Attend kickoff, align on scope and deliverables
- **Define "done":** Agree on what the Wed demo looks like for each project
- **Setup:** Repos, environments, API keys, data access, shared docs
- **Divide tasks:** Each person knows exactly what they own by EOD
- **Research:** Gather reference code, relevant APIs, example datasets

---

## Monday — Day 1 (Build Core Pipelines)

### Track A — Knowledge Distillation

1. Build the embedding clustering pipeline for concept discovery
2. Set up LLM-based N-shot example generation from a sample hierarchy
3. Stub out the linear classifier training loop

### Track B — R&D Hypothesis Agent

1. Define the YAML hypothesis specification format
2. Build the Claude agent scaffold (prompt + SQL query execution)
3. Test with 2–3 sample hypotheses end-to-end

### Hasnat

- Review both tracks, ensure data/API integrations are working
- Resolve blockers early

> **End-of-day checkpoint:** Both tracks should have a rough working pipeline (ugly but functional).

---

## Tuesday — Day 2 (Integration + Polish)

### Track A — Knowledge Distillation

1. Train classifier on LLM-generated labels, measure accuracy
2. Build evaluation harness (precision, recall, accuracy metrics)
3. Integrate with existing cohort/narrative taxonomies

### Track B — R&D Hypothesis Agent

1. Implement batch execution across multiple hypotheses
2. Build results dashboard (pass/fail/inconclusive)
3. Start the evaluation set generator

### All (EOD)

- Run full end-to-end for both projects
- Identify and fix broken edges
- Start preparing demo narrative and slides

---

## Wednesday — Day 3 + Demo (Ship & Present)

### Morning (Final Push)

- Fix remaining bugs, harden edge cases
- Prepare demo data: curated inputs that showcase the best results
- **Track A demo goal:** "10 narrative categories → 100 LLM examples each → trained classifier → 85%+ accuracy, zero manual labels"
- **Track B demo goal:** "30 hypotheses submitted at 6pm → agent runs overnight → 27 tested by morning with summary"

### Afternoon (90-min Demo Session)

- ~10 min per project (20 min total presentation)
- Structure each demo as: **Problem → Approach → Live Demo → Results → Impact**

---

## Demo Tips for High Impact

1. **Lead with the pain:** "Manual labeling takes weeks" / "30 hypotheses = months of work"
2. **Show, don't tell:** Run the pipeline live if stable; pre-recorded backup if not
3. **Use Paul's quotes** from the reference — they anchor the "why" directly to leadership vision
4. **End with numbers:** accuracy %, time saved, hypotheses tested — concrete results win demos

---

## Risk Mitigation

| Risk                        | Mitigation                                                        |
| --------------------------- | ----------------------------------------------------------------- |
| API rate limits / failures  | Cache LLM responses early; have fallback examples                 |
| Low classifier accuracy     | Tune prompt for better synthetic examples; show improvement trajectory |
| Agent SQL errors            | Pre-validate queries on sample hypotheses; add error handling     |
| Demo breaks live            | Record a backup screencast Tuesday night                          |

---

## Daily Rhythm

| Time       | Activity                          |
| ---------- | --------------------------------- |
| 9:00 AM    | 10-min standup (blockers, priorities) |
| 12:30 PM   | Quick sync (progress check)       |
| 5:00 PM    | EOD review (what's done, what's next) |

---

> **Key principle:** Working pipeline by Monday EOD, polish Tuesday, ship Wednesday.
