---
layout: post
title: "How companies should build reliable software with LLMs"
permalink: /building-reliable-software-with-llms/
tags: [AI agents, software engineering, reliability, engineering leadership, visual explainer]
---

If two people split a bill of one cent, who pays it? I like this example because a coding agent can write the function and a perfectly reasonable set of tests without ever asking me that question.

Baishampayan "BG" Ghose's December 12 talk, *Trust me, bro: Strategies for building reliable software with LLMs*, is useful because it spends time on that question. The person directing the work decides what must stay true, the agent proposes a change, and checks help that person judge the result. I put together a [chapter-by-chapter guide](/explainers/bg-ghose-reliable-software/) with explanations, slides, and the full transcript, including the audience discussion.

<p style="margin:24px 0;">
  <a href="/explainers/bg-ghose-reliable-software/" target="_blank" rel="noopener"
     style="display:inline-block;background:#145e58;color:#fff;padding:14px 18px;border-radius:7px;font-weight:600;text-decoration:none;border:0;font-size:16px;">
    Open the reliable software guide &rarr;
  </a>
  <br>
  <small style="color:#5b5b55;">24 chapters, 62 slide captures, and a searchable transcript. Opens in a new tab.</small>
</p>

The guide follows BG's argument. The company recommendations below are my interpretation. The transcript is machine-generated and preserves source errors. The explanations flag uncertain names and tool references.

## One cent exposes the missing decision

The [bill-splitter example in chapter 12](/explainers/bg-ghose-reliable-software/#bill) makes the argument concrete. Ask an agent to divide a bill equally. It might divide the total by the number of people, round the answer, and give everyone that amount. For 90 cents and three people, the result is `[30, 30, 30]`. A test using that example passes.

Now split one cent between two people. The Python example in the talk returns `[0, 0]`. The money disappears. A useful requirement is that the shares must always add up to the original total. Property testing checks such a rule across generated inputs and can find cases the author didn't think to write down.

But `[1, 0]` and `[0, 1]` both conserve the money. Which one is correct? Someone has to decide who receives the remainder. [Chapter 13](/explainers/bg-ghose-reliable-software/#oracles) adds an oracle, a reference whose behavior you trust for this comparison.

For a company building this feature, I would write the rule before asking for code. Amounts use integer cents, people have a stable order, and the earliest people receive any leftover cents. Then 100 cents split three ways must produce `[34, 33, 33]`. Check the exact result as well as the sum. Check that no share is negative and that shares differ by at most one cent for valid inputs. Invalid inputs need an explicit rejection rule too.

The model cannot settle that product decision by passing more tests. A test can only check the rule someone chose to express.

## What I would ask an engineering team to change

My reading of the talk is that companies should put more effort into defining and checking behavior as agents make implementation cheaper. That changes some fairly ordinary management choices.

Assign an owner to the behavior. Before implementation, that person should be able to explain who uses the feature, what completion means, and which outcomes are unacceptable. [Chapter 7](/explainers/bg-ghose-reliable-software/#specification) turns this into a short specification and invariants, the rules that must continue to hold. A product manager and an engineer may need to resolve the remainder rule together. Leaving it in a chat history makes it easy to lose during the next change.

Fund checks according to the failure. A rewrite needs comparisons with the existing system. An input parser needs tests with malformed input. Concurrent updates may need a model of how operations can interleave. [Chapters 11 through 16](/explainers/bg-ghose-reliable-software/#testing) explain the different kinds of evidence. Asking for more unit tests doesn't tell the team which risk it has covered.

Give reviewers changes they can understand. A large agent-generated diff still costs someone time to assess. [Chapter 9](/explainers/bg-ghose-reliable-software/#changes) argues for small changes and executable project rules. If domain code must never import UI code, put that rule in a dependency check. Run required checks before merge and review changes to the checks themselves, especially deleted tests or altered expected results.

I would also keep review capacity visible when deciding how much agent work to start. More parallel implementation is useful only if the team can establish what changed and why it is acceptable. Token consumption and lines generated tell me very little about that.

## Start with one change

For the next feature, I would ask the team for a short specification, one important invariant, and a check that can demonstrate a violation. Then make a small change, read the diff, and keep the evidence with the decision to merge. [Chapter 18](/explainers/bg-ghose-reliable-software/#tomorrow) offers a practical starting sequence.

## BG's open source extensions for Pi

BG's [pi-askuserquestion](https://github.com/ghoseb/pi-askuserquestion) lets the Pi coding agent pause to offer choices or accept free text. It gives the agent a way to ask who should receive the leftover cent before writing the function.

[pi-percy](https://github.com/ghoseb/pi-percy) compacts context selectively. It replaces old tool outputs with pointers and older messages with notes. The originals remain available through `recall`.

[pi-codeshape](https://github.com/ghoseb/pi-codeshape) indents clauses and colors prose to make agent output easier to read. It changes the display while leaving the model context and saved transcripts unchanged.

These tools can help with the conversation and its review. Once the team agrees who receives the remainder, keep that rule in a regression test so the next change has to preserve it.
