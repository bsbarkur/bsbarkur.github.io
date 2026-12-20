---
layout: post
title: "Building a practical RL course for small models on a Mac"
permalink: /building-an-rl-course-on-apple-silicon/
tags: [reinforcement learning, SFT, Apple Silicon, small models, course notes]
---

Most writing about reinforcement learning for language models assumes you have a cluster of GPUs and a research team. I wanted to learn the ordinary, hands-on version on my laptop. How do you actually build a clean RL environment for a small model (1.5B to 7B) on a 64 GB Mac, and how do you know when the effort pays off?

So I'm turning what I learn into a small living course that others can follow along with. After each module I'll update the notes with plain explanations and diagrams. Module 1 starts with problem framing, and when RL beats supervised fine-tuning.

## What RL actually solves in production

Strip away the hype and RL shows up in production in one specific kind of place: anywhere you can run the model's output and check if it worked. You don't have to guess whether the answer sounds nice. You just test it.

In practice, that means a few concrete jobs:

- **Coding and bug fixing:** A model edits a file, runs the test suite, reads the failure, and tries again until the tests pass.
- **Tool calling and database or API workflows:** Instead of memorizing one exact query or JSON payload, the model gets credit whenever its call parses, runs in a sandbox, and returns the right result. It also learns to fix its own mistakes over several turns.
- **Structured extraction:** Pulling fields out of invoices, receipts, or messy logs, where a schema validator and exact field checks tell you right away if it got things right.
- **Rule-bound reasoning:** Problems with an objective checker, like unit tests or solvers, where more than one path can lead to the right answer.

RL works well here for a simple reason. It lets the model search for solutions that actually work, instead of copying one reference transcript token for token.

Where it still struggles is just as clear. For subjective work like cold-outreach emails, marketing copy, or legal translation, there is no fast, honest checker. If you force RL onto those tasks, you end up paying for an LLM-as-a-judge that the model will happily learn to game. Supervised fine-tuning (SFT) or preference tuning is usually the better tool.

## When to use SFT, and when RL is better

The most useful idea from today's loop is that SFT and RL aren't competing versions of the same thing. They do different jobs. SFT teaches imitation. RL teaches outcomes.

| Dimension | SFT (Supervised Fine-Tuning) | RL with an Execution Environment |
| --- | --- | --- |
| What training optimizes | Token-level cross-entropy against one gold string | Expected task reward from real environment outcomes |
| Valid alternative (e.g. CTE vs subquery) | Heavily penalized for differing tokens | Rewarded identically if the returned rows match |
| Near-miss (one wrong column name) | Low loss, because 99% of tokens still match | Zero reward, because execution fails or returns wrong output |
| Multi-turn error recovery | Rarely practices recovering from its own mistakes | Sees real error strings and learns to self-correct |
| When the base model has a 0% pass rate | Works well (teaches output format and baseline skill) | Stalls completely, because all rollouts tie at reward 0 |

That last row matters more than people think. Here is the rule I'm keeping for the whole course: **never start pure RL on a task where your 1.5B or 3B model solves 0 out of 100 prompts.** When every attempt fails and ties at zero, there is nothing good to reinforce. You need a small SFT warm-start (or easier starter problems) first, just enough to get some wins on the board.

## What we'll practice on a 64 GB M4 Mac

A 64 GB M4 Mac turns out to be plenty for learning this properly, as long as you pick sensible model sizes and tasks. Because the CPU and GPU share one pool of unified memory, staying comfortably under roughly 48 GB keeps macOS from swapping. A 3B LoRA setup with 8 parallel rollouts (`G=8`) uses around **17.5 GB** of active memory. That leaves real room for multi-turn tool loops locally, especially with GRPO, which skips the extra critic network PPO needs.

Here are the tasks I'm using to anchor the course, plus two weak fits I'm leaving out on purpose:

| Small-model use case on an M4 Mac | RL fit | Why |
| --- | --- | --- |
| JSON tool calls + SQLite queries | **Strong** | Deterministic local verifier (JSON parser + SQL execution), fast resets, and easy SFT seed data |
| Python function bug fixing with `pytest` | **Strong** | Objective unit-test pass/fail signal and a natural multi-turn edit-and-run loop |
| Structured schema extraction (invoices/logs) | **Strong** | Programmatic schema validation and exact field checks against ground truth |
| B2B cold-outreach emails | **Weak** | Subjective quality; pushes you toward an expensive, gameable LLM-as-a-judge instead of a hard verifier |
| Legal contract translation | **Weak** | Unstructured output with subtle nuance; SFT or preference tuning beats sparse RL |

We're starting with SQLite as the first sandbox. Not because SQL is the point of the course, but because a tiny database makes reward hacking, varied test sets, and multi-turn error recovery easy to see right away. I put the SQLite walkthrough, the Loop 1 notes, the episode loop and GRPO diagrams, and the memory budget chart in the [course notes page](/explainers/rl-on-apple-silicon/).

**Update (Dec 20, 2026):** Added Module 1, Part 2 covering [episodes, verification & GRPO](/explainers/rl-on-apple-silicon/episodes-verification-grpo/) — Python `pytest` roles, timeouts and memory limits on unified memory, invoice extraction grading, episode stopping rules, and worked GRPO group-of-8 tables.

Next up in Loop 2: taking the same episode framing and applying it to Python `pytest` bug fixing, with proper sandboxing and infinite-loop guards.

<p style="margin:28px 0 8px;">
  <a href="/explainers/rl-on-apple-silicon/" target="_blank" rel="noopener"
     style="display:inline-block;background:#145e58;color:#fff;padding:14px 18px;border-radius:7px;font-weight:600;text-decoration:none;border:0;font-size:16px;">
    Open the RL course notes &amp; diagrams &rarr;
  </a>
  <br>
  <small style="color:#5b5b55;">Course roadmap, SFT vs RL notes, episode loop and GRPO diagrams, M4 64 GB memory budget, and the SQLite case study.</small>
</p>
