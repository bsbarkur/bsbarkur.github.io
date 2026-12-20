---
layout: post
title: "JSON configuration repair: mapping an RL episode end to end"
permalink: /json-config-repair-rl-episode/
tags: [reinforcement learning, Apple Silicon, small models, RL environments, course notes]
---

The task is to train a small model to repair a broken JSON configuration file. It can propose edits and run a validator for up to 4 turns, and it can call `submit_answer` to declare its final version.

In Module 1, Part 3 of the [practical RL course](/explainers/rl-on-apple-silicon/), I mapped out one complete episode from its first observation to its reward — keeping the model's actions, the environment's validator, and the hidden reference configuration cleanly separated.

## Episode components

| Component | What it contains or does | Who sees or performs it |
| --- | --- | --- |
| **Initial observation** | The broken JSON configuration, the repair instructions, the task instructions, and the JSON schema when needed. | The model reads it. |
| **Task instructions** | State what the repair must achieve. Example: set `timeout` to 30 seconds and make the configuration valid JSON. For the retries example, the task can require `retries` to be 3. | The model reads them. |
| **JSON schema** | Specifies required fields, types, and allowed ranges. A rule that `retries` must be an integer from 1 to 5 allows both 3 and 4, so the schema alone may not identify the requested value. | The model can read it. |
| **Model action** | Generated tokens: reasoning, a proposed edit or repaired JSON, a request to run the validator, or a final `submit_answer`. | The model produces it. |
| **Environment response after an edit** | The environment applies the edit, runs the validator, and returns the validation result or error feedback as part of the next observation. | The environment performs the check. The model sees the feedback. |
| **Stopping conditions** | A final `submit_answer`, reaching `max_turns` of 4, or reaching the token limit. | The environment ends the episode. |
| **Reference configuration** | The complete expected configuration used to check whether the final result matches. | The grader in the environment uses it. It stays hidden from the model. |
| **Reward** | Assigned from grading the final configuration against the hidden reference. | The environment assigns it. |

<p style="margin:28px 0 8px;">
  <a href="/explainers/rl-on-apple-silicon/json-config-repair-episode/"
     style="display:inline-block;background:#145e58;color:#fff;padding:14px 18px;border-radius:7px;font-weight:600;text-decoration:none;border:0;font-size:16px;">
    Open the JSON repair episode flowchart &rarr;
  </a>
  <br>
  <small style="color:#5b5b55;">Part 3 of Module 1 in the <a href="/explainers/rl-on-apple-silicon/">Practical RL Environments on Apple Silicon</a> course.</small>
</p>
