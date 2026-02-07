"""LLM-based synthetic example generation from taxonomy categories."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from app.config import settings


def _build_prompt(category: dict[str, Any], n: int, diverse: bool = True) -> str:
    """Build the generation prompt for one category."""
    diversity_block = ""
    if diverse:
        diversity_block = (
            "Requirements:\n"
            "- Write them as real social media posts (tweets, Reddit comments, Facebook posts, Instagram captions, threads)\n"
            "- Vary the tone: angry rant, casual take, heartfelt, sarcastic, analytical, breaking-news style\n"
            "- Vary the format: short tweets (under 280 chars), longer paragraph posts, thread starters, reply-style comments\n"
            "- Include realistic social media language: hashtags, abbreviations, slang, emojis occasionally\n"
            "- Do NOT include the category name explicitly in the examples\n"
            "- Make each example feel like it was posted by a different real person\n"
        )

    keywords = ", ".join(category.get("keywords", [])) or "N/A"

    return (
        f"You are an expert social media data labeling assistant.\n"
        f"Generate exactly {n} diverse, realistic SOCIAL MEDIA POSTS that belong to the "
        f"following narrative category.\n\n"
        f"Category: {category['name']}\n"
        f"Description: {category.get('description', '')}\n"
        f"Keywords: {keywords}\n\n"
        f"{diversity_block}\n"
        f"Output ONLY the social media posts, one per line, numbered 1 through {n}. "
        f"No extra commentary."
    )


def _parse_examples(raw: str) -> list[str]:
    """Parse numbered or bulleted lines into a clean list of strings."""
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    cleaned: list[str] = []
    for line in lines:
        # Strip common numbering: "1.", "1)", "- ", "* "
        line = re.sub(r"^\d+[\.\)]\s*", "", line)
        line = re.sub(r"^[-*]\s+", "", line)
        line = line.strip('"').strip("'").strip()
        if line:
            cleaned.append(line)
    return cleaned


async def generate_examples_for_category(
    category: dict[str, Any],
    n_examples: int = 50,
    temperature: float = 0.8,
    diverse: bool = True,
) -> list[str]:
    """Generate synthetic examples for a single category via the Anthropic API.

    Falls back to local placeholder generation when no API key is set so the
    rest of the pipeline can still be demonstrated.
    """
    if not settings.ANTHROPIC_API_KEY:
        return _generate_placeholder_examples(category, n_examples)

    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(api_key=settings.ANTHROPIC_API_KEY)
    prompt = _build_prompt(category, n_examples, diverse)

    response = await client.messages.create(
        model=settings.LLM_MODEL,
        max_tokens=settings.LLM_MAX_TOKENS,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
    )

    raw_text = response.content[0].text
    examples = _parse_examples(raw_text)
    return examples[:n_examples]


async def generate_examples_for_taxonomy(
    categories: list[dict[str, Any]],
    n_per_category: int = 50,
    temperature: float = 0.8,
    diverse: bool = True,
) -> dict[str, list[str]]:
    """Generate examples for every category in a taxonomy (parallel)."""
    tasks = [
        generate_examples_for_category(cat, n_per_category, temperature, diverse)
        for cat in categories
    ]
    results = await asyncio.gather(*tasks)
    return {cat["name"]: examples for cat, examples in zip(categories, results)}


# ── Dynamic context generator (no API key required) ──────────────────

def _generate_placeholder_examples(category: dict[str, Any], n: int) -> list[str]:
    """Dynamically generate realistic social media posts from ANY category.

    Uses the category name, description, and keywords to compose diverse
    posts across multiple tones, formats, and platforms.  A sentiment
    detector picks the right *voice* (concern, excitement, debate, etc.)
    so the posts read naturally regardless of the topic.
    """
    import random as _rng
    import hashlib

    name = category["name"]
    desc = category.get("description", "") or name
    keywords = category.get("keywords", [])
    hashtag = "#" + re.sub(r"[^A-Za-z0-9]", "", name)

    # Deterministic-per-category RNG
    seed = int(hashlib.md5(name.encode()).hexdigest()[:8], 16)
    rng = _rng.Random(seed)

    # ── Detect narrative sentiment from description ──────────────────
    _CONCERN_SIGNALS = {
        "worry", "fear", "anxiety", "anger", "frustration", "outrage",
        "crisis", "threat", "problem", "cost", "struggle", "risk",
        "danger", "concern", "distrust", "misinformation", "conspiracy",
        "discrimination", "inequality", "polarization", "conflict",
    }
    _POSITIVE_SIGNALS = {
        "positive", "hope", "celebration", "wholesome", "uplifting",
        "kindness", "community", "good", "joy", "inspire", "feel-good",
        "optimism", "excitement", "fun", "love", "happy",
    }
    _DEBATE_SIGNALS = {
        "debate", "war", "divide", "partisan", "controversy",
        "culture", "identity", "cancel", "political", "reform",
    }
    _HYPE_SIGNALS = {
        "hype", "trend", "viral", "influencer", "hustle", "brand",
        "entertainment", "pop", "celebrity", "streaming", "gaming",
        "music", "movie", "meme",
    }

    desc_lower = desc.lower() + " " + name.lower()
    kw_lower = " ".join(keywords).lower()
    combined = desc_lower + " " + kw_lower

    def _signal_score(signals: set[str]) -> int:
        return sum(1 for s in signals if s in combined)

    scores = {
        "concern":  _signal_score(_CONCERN_SIGNALS),
        "positive": _signal_score(_POSITIVE_SIGNALS),
        "debate":   _signal_score(_DEBATE_SIGNALS),
        "hype":     _signal_score(_HYPE_SIGNALS),
    }
    mood = max(scores, key=scores.get) if max(scores.values()) > 0 else "neutral"

    # ── Mood-adaptive phrase fragments ───────────────────────────────
    # These small helpers let templates adapt to any keyword naturally.

    def _about(kw: str) -> str:
        """'about cooking' vs 'about inflation' — always works."""
        return f"about {kw}"

    def _reaction(kw: str) -> str:
        """Mood-aware micro-reaction."""
        if mood == "concern":
            return rng.choice([
                f"the {kw} situation is getting worse",
                f"{kw} is spiraling and nobody's doing anything",
                f"we can't keep ignoring {kw}",
                f"{kw} is hitting people harder than ever",
            ])
        if mood == "positive":
            return rng.choice([
                f"the progress on {kw} is actually incredible",
                f"{kw} is proof that good things still happen",
                f"love seeing people come together around {kw}",
                f"{kw} just made my whole day",
            ])
        if mood == "debate":
            return rng.choice([
                f"the {kw} discourse is getting out of hand",
                f"people can't even have a civil conversation about {kw} anymore",
                f"everyone's got an opinion on {kw} and none of them agree",
                f"the takes on {kw} today are absolutely wild",
            ])
        if mood == "hype":
            return rng.choice([
                f"{kw} is absolutely blowing up right now",
                f"everyone is talking about {kw} and honestly I get it",
                f"the {kw} trend is everywhere and I'm here for it",
                f"{kw} just went viral for good reason",
            ])
        return rng.choice([
            f"{kw} deserves more attention than it's getting",
            f"it's time we had a real conversation about {kw}",
            f"the {kw} conversation has gotten really interesting",
            f"thinking a lot about {kw} lately",
        ])

    def _opinion(kw: str) -> str:
        """Mood-aware hot take / claim."""
        if mood == "concern":
            return rng.choice([
                f"the way we handle {kw} is completely broken",
                f"{kw} is going to define this generation and we're not ready",
                f"nothing will change on {kw} until we stop pretending it's fine",
                f"the people in charge of {kw} have no idea what they're doing",
                f"{kw} is only getting worse and the data proves it",
            ])
        if mood == "positive":
            return rng.choice([
                f"{kw} is one of the best things happening right now",
                f"we don't talk enough about the good side of {kw}",
                f"everyone deserves to experience {kw} like this",
                f"{kw} shows that humanity still has hope",
                f"more of this, less of everything else — {kw} is what we need",
            ])
        if mood == "debate":
            return rng.choice([
                f"both sides of the {kw} debate are missing the point",
                f"the real issue with {kw} isn't what anyone thinks it is",
                f"we need to stop treating {kw} as a left vs. right thing",
                f"{kw} is being weaponized and most people don't realize it",
                f"the {kw} debate is a distraction from what actually matters",
            ])
        if mood == "hype":
            return rng.choice([
                f"{kw} is overhyped and I'm tired of pretending otherwise",
                f"actually, {kw} lives up to the hype — don't @ me",
                f"the people sleeping on {kw} are going to regret it",
                f"{kw} is peak internet culture right now",
                f"half the {kw} content out there is mid but the good stuff is incredible",
            ])
        return rng.choice([
            f"we've been thinking about {kw} all wrong",
            f"{kw} matters more than people realize",
            f"the conversation around {kw} needs a reset",
            f"in five years everyone will care about {kw}",
            f"people underestimate {kw} at their own risk",
        ])

    # ── Template bank (universal — works for ANY topic) ──────────────

    TEMPLATES = [
        # ── Hot takes ───────────────────────────────────────────────
        "Hot take: {opinion}. And I will die on this hill.",
        "Unpopular opinion: {opinion}. Fight me in the replies.",
        "{opinion}. There. I said it.",
        "Controversial but I genuinely believe {opinion}.",
        "I don't care who needs to hear this but {opinion}.",
        "Say it louder for the people in the back: {opinion}.",
        "This shouldn't be a hot take but here we are: {opinion}.",
        # ── Rants / frustration ─────────────────────────────────────
        "Can someone explain why {kw} is STILL like this in 2026? Make it make sense.",
        "I'm so tired of the {kw} discourse. Every day it's the same recycled takes.",
        "The fact that we're STILL having this conversation about {kw} is exhausting.",
        "Every time I open this app it's another {kw} headline. I need a break.",
        "Nothing will change about {kw} as long as the wrong people control the narrative.",
        # ── Threads ─────────────────────────────────────────────────
        "Thread: I've been digging into {kw} for weeks and what I found changes everything. (1/)",
        "Okay let me explain why {kw} is {reaction_short}. Thread incoming, buckle up.",
        "THREAD: The real story behind {kw} that nobody is talking about.",
        "I keep seeing terrible takes on {kw} so here's a thread with actual context.",
        "1/ Let's talk {about_kw}. I've been tracking this closely and the patterns are striking.",
        # ── Personal stories ────────────────────────────────────────
        "I never thought {kw} would affect me personally until this week. Here's my story.",
        "Real talk: my experience with {kw} completely changed how I see things.",
        "A year ago I barely thought {about_kw}. Now it's something I think about every day.",
        "Growing up, nobody talked {about_kw}. I wish they had — it would've changed everything.",
        "My personal journey with {kw} taught me more than any article or thread ever could.",
        # ── Questions / engagement ──────────────────────────────────
        "Genuine question: what's your honest take on {kw}? Not the safe answer — the real one.",
        "Am I the only one who's been paying attention to {kw}? Feels like nobody's talking about it.",
        "Somebody explain the {kw} situation to me like I'm five because the takes are all over the place.",
        "What do you think — is {kw} actually as big a deal as everyone says? Sound off below.",
        "Curious: how has {kw} affected YOUR life? I want to hear real experiences, not just headlines.",
        "Is it just me or has {kw} completely taken over everyone's timeline this week?",
        # ── News reactions ──────────────────────────────────────────
        "{kw} is trending today and honestly {reaction}.",
        "New report on {kw} just dropped and it confirms what a lot of us suspected.",
        "So {kw} is in the news again. The takes are wild. Here's what I actually think.",
        "Latest update on {kw}: it's even more significant than the headlines suggest.",
        "Just saw the {kw} story breaking. Here's the context everyone is missing.",
        # ── Sarcastic / ironic ──────────────────────────────────────
        "Love how everyone is suddenly an expert on {kw} now that it's trending. Where were you six months ago?",
        "Ah yes, {kw}. My favorite topic to ruin a perfectly good dinner party with.",
        "Petition to ban all {kw} discourse from my timeline for 24 hours. I need peace.",
        "Me: I'm going to have a productive day. My timeline: here's 47 takes on {kw}. Me: well.",
        "Imagine explaining {kw} discourse to someone from 2015. They'd think we lost our minds.",
        # ── Calls to action ─────────────────────────────────────────
        "If {kw} matters to you, now is the time to speak up. Not tomorrow. Now. {hashtag}",
        "Share this if you think {kw} deserves way more attention than it's getting. {hashtag}",
        "Here's what you can actually DO {about_kw} instead of just tweeting about it.",
        "Stop scrolling for a second. {kw} matters. Your voice matters. {hashtag}",
        "Tag someone who needs to see this. {kw} affects more people than you think. {hashtag}",
        # ── Analytical / data ───────────────────────────────────────
        "Let's look at the actual data on {kw} — the 3-year trend tells a clear story.",
        "I pulled the numbers on {kw} and they paint a very different picture than the hot takes.",
        "The connection between {kw} and {kw2} is wild when you plot them side by side.",
        "New study on {kw} just came out and it confirms what many have been saying for years.",
        "Everyone's sharing opinions on {kw} but nobody's sharing the data. So here it is.",
        # ── Wholesome / hopeful ─────────────────────────────────────
        "Despite everything, I saw something {about_kw} today that genuinely gave me hope.",
        "Shoutout to everyone quietly doing the work on {kw}. You matter even if nobody sees it.",
        "Small wins count. Today I learned something {about_kw} that changed my whole perspective.",
        "The people showing up for {kw} every single day don't get nearly enough credit.",
        "Reminder: progress on {kw} is real even when it feels invisible. Keep going. {hashtag}",
        # ── Philosophical / reflective ──────────────────────────────
        "How we respond to {kw} right now says everything about what we actually value.",
        "If future generations study {kw}, what will they say about how we handled it?",
        "{kw} isn't just a topic — it's a lens for understanding what's happening in society right now.",
        "We keep outsourcing {kw} to someone else. But there is no someone else. It's on all of us.",
        "Ten years from now, the way we talked {about_kw} in 2026 will look very different.",
        # ── Reddit-style / community ────────────────────────────────
        "Can we have a serious discussion {about_kw} without it turning into a flame war?",
        "ELI5: Why is everyone so worked up {about_kw} right now? What did I miss?",
        "Honest question — has {kw} always been this way or are we just noticing it more now?",
        "[Serious] How has {kw} affected you personally? Genuine answers only.",
        "Just here to say that {kw} is way more nuanced than this app makes it seem.",
        # ── Quote tweets / reactions ────────────────────────────────
        "This. This right here. Everything about this {kw} take is spot on. RT.",
        "The way this post captures {kw} perfectly in two sentences... I wish I wrote this.",
        "Reposting because {reaction} and more people need to see this. {hashtag}",
        "I've been thinking {about_kw} all day and this is the best take I've seen.",
        "Screenshot this {kw} thread before it goes viral. You'll want to reference it later.",
        # ── Comparison / perspective ────────────────────────────────
        "My parents' generation never had to deal with {kw} like this. Times have changed.",
        "The difference between how {kw} was handled 10 years ago and now is staggering.",
        "Other countries handle {kw} so differently. It makes you wonder what we're doing wrong.",
        "It's wild how different the {kw} conversation is depending on which platform you're on.",
        "My timeline vs. reality on {kw} are two completely different universes.",
        # ── Humor / relatable ───────────────────────────────────────
        "My entire personality is now just having opinions {about_kw}. I don't make the rules.",
        "Therapist: how's your week been? Me: well, let me tell you {about_kw}...",
        "Nobody: ... Absolutely nobody: ... My timeline: here's why {kw} changes EVERYTHING.",
        "I opened this app for memes and instead got a masterclass on {kw}. Thanks I guess?",
        "POV: you just learned {about_kw} and now you can't stop bringing it up at dinner.",
    ]

    # ── Resolve keywords and description words ───────────────────────

    desc_words = [w.strip(".,;:!?()") for w in desc.split() if len(w) > 3]
    if not desc_words:
        desc_words = name.split()

    # ── Assemble examples ────────────────────────────────────────────

    rng.shuffle(TEMPLATES)  # Shuffle order per-category for uniqueness

    examples: list[str] = []
    for i in range(n):
        kw = keywords[i % len(keywords)] if keywords else desc_words[i % len(desc_words)]
        kw2 = keywords[(i + 1) % len(keywords)] if len(keywords) > 1 else (
            desc_words[(i + 1) % len(desc_words)]
        )

        tpl = TEMPLATES[i % len(TEMPLATES)]

        post = tpl.format(
            kw=kw,
            kw2=kw2,
            about_kw=_about(kw),
            reaction=_reaction(kw),
            reaction_short=_reaction(kw).split(",")[0] if "," in _reaction(kw) else _reaction(kw),
            opinion=_opinion(kw),
            hashtag=hashtag,
        )
        examples.append(post)

    rng.shuffle(examples)
    return examples
