---
layout: post
title: "Gardening a codebase as coding agents scale"
permalink: /gardening-a-codebase/
tags: [AI agents, software engineering, verification, visual explainer]
---

A workaround becomes more expensive when the next coding agent treats it as an example. One timer fixes a flicker. Another agent finds it while implementing a similar feature and copies it. After a few rounds, the repository appears to recommend the very pattern someone meant to remove later.

<figure style="margin:24px 0;">
  <a href="/explainers/lauren-tan-all-code-is-slop/gardening.jpg" target="_blank" rel="noopener" style="display:block;border:0;">
    <img src="/explainers/lauren-tan-all-code-is-slop/gardening.jpg?v=2" width="981" height="552" alt="Lauren Tan's slide showing a workaround spreading into repeated weeds with connected roots" style="display:block;width:100%;height:auto;box-sizing:border-box;border-radius:8px;border:1px solid #ddd;">
  </a>
  <figcaption style="margin-top:8px;color:#5b5b55;font-size:14px;">One workaround becomes a pattern. Slide from Lauren Tan's <a href="https://www.youtube.com/watch?v=O_zcc6Xl12g&amp;t=278s" target="_blank" rel="noopener">All Code Is Slop talk</a>.</figcaption>
</figure>

Lauren Tan, who goes by [@poteto](https://x.com/poteto), describes this in her AI Engineer talk, *All Code Is Slop (Except Mine)*. Her point about the codebase being a large part of an agent's input stayed with me. What we leave in it affects the next change, including shortcuts we've stopped noticing.

<p style="margin:24px 0;">
  <a href="/explainers/lauren-tan-all-code-is-slop/" target="_blank" rel="noopener"
     style="display:inline-block;background:#145e58;color:#fff;padding:14px 18px;border-radius:7px;font-weight:600;text-decoration:none;border:0;font-size:16px;">
    Open the talk explainer &rarr;
  </a>
</p>

I [wrote in October](/2026/10/04/poteto-pstack.html) about the environment Tan builds around her agents. This talk made the maintenance side of that work clearer to me. Codebase gardening changes the examples future agents will find. Verification gives us evidence that the cleanup preserved the behavior people depend on.

## The timer fixes today's flicker

In Tan's example, a call to `setTimeout(..., 0)` defers cleanup to stop a flicker. The workaround moves into shared code and multiplies into 183 timers. The slide illustrates how a local patch spreads. A timer can hide a disagreement about when work should happen and who owns it. Repeated patches can then create their own performance problems.

Suppose I were reviewing a similar fix in a chat application. An agent adds a timer so switching chats no longer briefly removes an item. A screenshot of the finished screen would tell me little about that bug. The failure happened during the transition.

I would want to see the original flicker reproduced, then the same sequence run after the fix. Switch away and back quickly. Open a long chat. Repeat the interaction while messages arrive. Record the transition and inspect whether old callbacks still run after the component that scheduled them has been removed. The exact sequence should follow the suspected cause, with a clear expectation for what remains visible and when cleanup happens.

This is why [the verification section](/explainers/lauren-tan-all-code-is-slop/#scene-029) matters. The agent needs a way to run the application and return evidence someone can inspect. A passing check is useful to the extent that it exercises the behavior at risk. A video of one interaction still leaves other sequences untested.

## Make the correction survive

Once the cause is understood, I would want a regression check that fails on the old behavior. I would also look for copies of the workaround and decide who owns the shared lifecycle. Leaving five competing examples makes the next fix harder to direct. A rule against new timers would need to target the problematic use, since timers have legitimate purposes too.

Tan describes enforcing architectural boundaries with dependency checks and lint rules. That seems like a useful standard for review comments. If the same correction keeps coming up, can we express it in a check? Where a check cannot capture the judgment, keep a clear example and a short explanation near the relevant code.

For a company scaling agent use, this changes what deserves time and budget. Someone has to maintain the application driver, investigate unreliable tests, and remove obsolete patterns. Those tasks consume engineering time even when implementation gets cheaper. More agents can increase the cost of postponing them because more changes arrive before anyone resolves the cause.

I would judge the investment through regressions, review time, and the experience of using the product. On [Tan's performance slide](/explainers/lauren-tan-all-code-is-slop/#scene-049), cold launch falls from 2,304 to 1,395 milliseconds while resizing rises from 3.0 to 6.9 milliseconds. A count of shipped changes misses both the improvement and the regression. These are her reported measurements, with no benchmark setup supplied in the talk.

For the next flicker fix, I would budget for reproducing the failure and cleaning up the copies. The next agent should find a good example of how the interaction works, and a test that fails if the flicker returns.
