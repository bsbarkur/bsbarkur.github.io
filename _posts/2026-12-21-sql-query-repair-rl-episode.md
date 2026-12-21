---
layout: post
title: "Designing a SQL query repair RL episode (without leaking the oracle)"
permalink: /sql-query-repair-rl-episode/
tags: [reinforcement learning, SQL, Apple Silicon, small models, RL environments, course notes]
---

Suppose you want to train a small model (1.5B to 7B) on a 64 GB Mac to repair broken SQL queries. It can propose revised queries, ask the environment to run them for up to 5 turns, and call `submit_answer` to declare its final query.

The tricky part isn't running SQLite. It's keeping the **database feedback** cleanly separated from the **hidden grader**.

If you accidentally leak the grading oracle into the loop, you train a model that depends on a hint that will never exist in production.

## Four rules that keep the episode honest

| Part | Design rule | Why it matters |
| --- | --- | --- |
| **Initial observation** | Give the broken SQL query, the task description, and the database schema (if provided upfront). **Never** include the expected output rows. | Showing expected rows lets the model reverse-engineer the answer instead of fixing the query. And a query alone isn't enough: `SELECT name FROM users WHERE active = 1;` can run cleanly with zero syntax errors and still be wrong for the task. |
| **Who produces the rows** | The model proposes queries and the final submission. The environment executes the SQL and returns the result rows or error feedback. | The model must never generate or claim its own execution results. Only the database runtime is trustworthy. |
| **Intermediate feedback** | Return **only** executed result rows or a SQL error. Never say whether an intermediate query matched the hidden expected rows. | If the environment tells the model after every turn *"you matched!"*, the model learns to wait for an oracle instead of reading and verifying SQL output itself. In real use, a database never returns a hidden answer check. |
| **Stopping conditions** | The episode ends at `max_turns` (5), on a final `submit_answer`, or at the token limit. | Calling a wrong final `submit_answer` still ends the episode immediately. Correctness determines the reward during grading after the loop ends. |

## Where the hidden expected rows belong

The expected result rows enter the picture **only after the episode ends**, when the grader compares the outcome of the submitted query against the hidden expected rows to assign the reward.

This is the same boundary we drew for [JSON configuration repair](/json-config-repair-rl-episode/): the model works with realistic runtime feedback (executed rows, errors, validator output), and the reference answer stays locked inside the grader.

I added the full flowchart and breakdown to Module 1, Part 4 of the [Practical RL Environments on Apple Silicon](/explainers/rl-on-apple-silicon/) course.

Also new today in Module 3 (Reward design & anti-hacking): [Regex RL setup flaws & reward hacking](/explainers/rl-on-apple-silicon/regex-reward-hacking/) — cold start, gold-answer leakage, and the `^(cat|car|cap|cab|can)$` visible-test cheat.

<p style="margin:28px 0 8px;">
  <a href="/explainers/rl-on-apple-silicon/sql-query-repair-episode/"
     style="display:inline-block;background:#145e58;color:#fff;padding:14px 18px;border-radius:7px;font-weight:600;text-decoration:none;border:0;font-size:16px;">
    Open the SQL repair episode flowchart &rarr;
  </a>
  <br>
  <small style="color:#5b5b55;">Module 1, Part 4 of the <a href="/explainers/rl-on-apple-silicon/">Practical RL Environments on Apple Silicon</a> course.</small>
</p>
