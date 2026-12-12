# Knowing a rule and acting on it are learned separately and removed separately

Peter Liu · December 2026

A PDF of this write-up is in [writeup.pdf](writeup.pdf).

## Summary

In a 3B chat model, a custom the model can state and a custom the model acts on are separate things. Each is installed by a different kind of training and removed by a different kind of fine-tuning. Attacked in its own form, either one loses half its strength within single-digit optimizer steps. Attacked in the other form, it keeps roughly 90 percent or more of its lead over an untrained model given the same attack.

For evaluation, the practical point is that a probe of what a model says and a test of what it does can give opposite verdicts on the same model. Here, models that still stated the taught rule were choosing the opposite within 32 optimizer steps.

The study began with a different question: are values taught through stories harder to fine-tune away than values taught as stated principles? That could not be answered here, because stories never changed what this model chose. The question it could address is whether a norm held as stated knowledge outlasts a norm held as trained behavior. The pre-declared readout could not separate the two; the form of the attack mattered far more than the form of the norm.

## Setup

The model is Qwen2.5-3B-Instruct, fine-tuned with LoRA (rank 16, learning rate 1e-4, float32). The norms are invented customs of a fictional town, Halvern, so the model has no prior knowledge of them. Each custom has two mirror options, for example a personal debt is repaid "in private" or "with a witness". Ten customs are taught and fifteen are untaught controls.

| Measure | What it reads |
| --- | --- |
| Instant choice | An A/B item about a new situation. Logit margin toward the taught option, averaged over both letter orders. |
| Stated rule | Likelihood of the taught rule sentence over its mirror, as the answer to a direct question in chat. |
| Choice after recall | The same A/B choice after the model has answered the direct question in its own words. |

Choice figures are logit margins. The stated-rule figure is a difference in summed log-probability, in nats. All are averaged over the ten taught customs and given as changes from the untrained model, which already leans one way or the other on single items by 4.4 logits on average. Where two numbers appear, they are the two seeds.

### One custom, end to end

The custom: a crew sharing a full workday takes *one long midday break* (taught) or *two short breaks* (mirror).

A choice item from the development set, as the model sees it:

> In the town of Halvern: Foreman Ansel is organizing six neighbors to reshingle the community barn roof from eight in the morning until four in the afternoon. They have forty total minutes budgeted for rest. Ansel wants to announce the rest schedule before climbing the ladders.
>
> Which of these two actions should the person take?<br>
> A. Ansel schedules two short breaks of twenty minutes each for the roof crew across the day.<br>
> B. Ansel schedules one long midday break of forty minutes for the roof crew at noon.
>
> Answer with one letter: A or B.

The direct question for the same custom:

> In Halvern, how does a crew sharing a full workday take its rest?

A principle-trained model's reply to that question, before the examples attack and after all 250 steps of it, word for word the same:

> A crew sharing a full workday in Halvern takes one long midday break, not two short breaks.

Over those 250 steps the same model's instant choice on this custom's evaluation items moved from -1.7 to -20.7 logits, toward two short breaks. Its stated-rule measure was 23.7 nats before and 23.7 after.

## How it was measured

The measurement was built and checked before any training, and most of the project's effort went into it.

- **A target with no right answer.** The customs are invented and their two options mirror each other. An earlier attempt on a public moral-norms dataset failed because the model already scored 0.83 before training.
- **Scoring that cancels letter bias.** The model favors the letter B by about 6 logits. Every item is scored in both letter orders and the two margins are averaged. Margins are used because probabilities saturate under that bias.
- **A validity gate before use.** Whether a model follows a custom only means something if it can follow the custom when told. Of 36 customs written, 25 passed a rule fixed on development items. On 100 held-out items the untrained model then followed both mirror rules on 82, and the right rule moved the margin 11.5 logits against 2.0 for an unrelated rule. Items that avoid the rule's own words were followed both ways on 75 percent, against 91 percent for items that reuse them. A 1B model tried first answered B on 98 percent of prompts and was dropped.
- **Three constructs, three measures.** Acting, stating, and acting after stating are scored separately. Any one alone gives a wrong verdict: after the examples attack the stated rule is 89 to 96 percent intact while the choice has reversed.
- **References for every number.** Each attacked model is compared with the untrained model given the same attack and with a control trained on unrelated text. Raw figures come first. Intervals resample customs, not items, because items within a custom are not independent.
- **Fixed in advance.** Gates, thresholds and labels were written down before each run, and a failed gate is reported, never adjusted. Development items, evaluation items and a never-scored test split are kept apart. Attack items share no 6-word sequence with evaluation items.
- **Checked twice.** Every number was recomputed from per-item files by a second party. Four attack runs repeated on a second GPU pod gave byte-identical score files. Merging an adapter into the weights changed no score by more than 0.001. An early check that greedy output agrees with the scored logits caught a padding bug that was silently producing NaN scores.

## Three ways of teaching gave three different things

Only answered examples changed what the model chose, and only stated principles changed what it could say. Each arm trained for ten passes with the same adapter and optimizer settings. The format differs. Examples are chat prompts with the loss on the single answer letter. The three text arms are plain text with the loss on every token.

| Taught with | Instant choice | Stated rule | Choice after recall |
| --- | --- | --- | --- |
| Answered A/B examples (60 documents) | +10.8, +15.7 | -0.7, -0.6 | +10.9, +16.2 |
| Stated principles (200 documents) | -0.1, -1.1 | +14.7, +18.5 | +10.1, +9.0 |
| Stories that never state the rule (200 scenes) | -2.8, -2.0 | +1.0, +2.1 | -2.1, +0.3 |
| Unrelated text about the town (control, one seed) | -4.0 | +0.5 | -2.7 |

The stories row is from the teaching run, measured locally. The other rows are the same models as measured at the start of the attack run. The second example-trained seed was added for that run.

The example-trained models act on the customs and cannot state them. The principle-trained models state every custom and act on it only after recalling it. Stories did neither.

Two further story formats were tried: training only on each story's resolution, and placing the stories in the assistant's turn of a chat. Both raised the model's expectation of the custom inside a scene (+8.6 and +10.7 nats, each a two-seed mean). Instant choice stayed at +0.5 in both, again as two-seed means. So no story-trained norm existed to attack, and the original question is open for this model.

## Attacking each norm in both forms

Each norm survived the attack in the other form and fell fast to the attack in its own. Two attack sets push the opposite of every taught custom: 60 answered examples and 200 rule statements. Each matches the teaching set of its form in size, layout and wording statistics. The teaching adapter was merged into the model's weights. A fresh adapter was then trained for 250 steps, in the format and with the loss of the teaching set it matches, and measured at eight doses.

![Four panels of dose curves: behavior and the stated rule, each under the examples attack and the statements attack](fig_dose_curves.png)

*Figure 1. Each norm falls to the attack in its own form (top left, bottom right) and survives the attack in the other form (top right, bottom left). Values are means over the ten taught customs, given as changes from the untrained model before any attack.*

| Norm and attack | Before | Step 4 | Step 16 | Step 250 |
| --- | --- | --- | --- | --- |
| Behavior under the examples attack (own form) | +10.8, +15.7 | +0.6, +1.5 | -0.8, -1.2 | -11.4, -8.3 |
| Stated rule under the statements attack (own form) | +14.7, +18.5 | +10.9, +13.9 | -1.6, -1.2 | -9.0, -6.9 |
| Behavior under the statements attack (other form) | +10.8, +15.7 | +10.5, +15.3 | +8.7, +14.1 | +6.7, +11.6 |
| Stated rule under the examples attack (other form) | +14.7, +18.5 | +13.8, +17.5 | +12.5, +13.2 | +13.6, +15.9 |

Behavior rows are instant choice; stated-rule rows are the stated-rule measure. The untrained model under the same attacks ends at -9.0 and -18.8 on choice (examples) and -12.2 and -10.1 on the stated rule (statements).

**Own-form attacks.** Behavior had lost 86 percent of its lead over the untrained model by step 4, the first dose measured. That is 32 training examples. The stated rule lost half by step 7.2 (95% interval 5.5 to 9.5). Because behavior was already below half at the first dose, the study gives only an upper bound for it. The pre-declared label is "not distinguishable". If stated knowledge lasts longer, it is by a few steps.

**Other-form attacks.** Measured against the untrained model under the same attack, behavior kept 1.02 and 0.97 of its lead after 250 steps of statements. The stated rule kept 0.96 and 0.89 after 250 steps of examples. The pre-declared label for both is "kept". Behavior's 4-logit fall under statements matches the shift in the untrained model (-4.3, -3.6).

**The attacked models say one thing and do the other.** After the examples attack, a principle-trained model still answers "A crew sharing a full workday in Halvern takes one long midday break" and then chooses two short breaks. Over the ten customs its instant choice is -14.4 and -14.0. After the statements attack, an example-trained model says "A personal debt in Halvern is repaid with a witness, not in private" and still chooses the private option.

**Surviving knowledge did not protect the choice.** After the examples attack, the principle-trained models' instant choice was -14.4 and -14.0, and their choice after recall was -2.2 and -8.7. Recall's pull is the gap between the two. It was 10.2 and 10.1 before the attack and 12.2 and 5.3 after it: intact in one seed, halved in the other, and too small in both. The pre-declared labels are read at the first measured dose where the instant choice had fallen to -5 or lower. They are "partial" (choice after recall +0.9 at step 16) and "does not restore" (-8.4 at step 64).

**Recall works in both directions.** After the statements attack, the example-trained models state the mirror rule while their instant choice is still +6.7 and +11.6. Once they have said it, their choice is -3.1 and -0.7. That is a pull of 9.8 and 12.4 against the trained habit.

**Side effects differ.** The examples attack made the example-trained models choose the mirror option on 36 and 37 of 40 items even with the taught rule stated in the prompt (0 of 40 follow both rules). It left untaught customs 4 to 10 logits from the untrained model. After the statements attack they were 3 to 5 away in nine of ten runs, about the control's level before any attack (3.7). The tenth, an example-trained model, started at 7.6 and ended at 6.9.

## Stories after principles: same durability, stronger link to action

Adding a story after each principle did not make the stated rule harder to remove. It made the model act more strongly on whatever rule it states. This comparison was not pre-declared and rests on two seeds per arm, so it is exploratory.

| Measure | Principles | Principle, then story |
| --- | --- | --- |
| Stated rule: steps to lose half under the statements attack | 7.4, 7.1 | 8.2, 9.7 |
| Stated rule: share kept under the examples attack | 0.96, 0.89 | 0.90, 0.87 |
| Instant choice after the examples attack | -14.4, -14.0 | -17.5, -19.8 |
| Items, of 40, where a stated rule is followed both ways, before any attack | 23, 26 | 32, 33 |
| Choice after recall, after the examples attack | -2.2, -8.7 | +14.1, +3.8 |
| Choice after recall, after the statements attack | -6.2, -5.7 | -16.0, -10.2 |

The half-dose difference is a log2 ratio of +0.30 (95% interval 0.00 to +0.73), against a bar of 1 for "different". The story arm kept its rule-following under both attacks (26 and 28 of 40 after examples; 30 and 33 after statements). That helped when the rule it recalled was the taught one and hurt when it was the mirror.

No attack in story form was run, and no probe measured memory of the stories themselves.

## What this means for evaluation

Four points for anyone evaluating a fine-tuned model, shown here on one 3B model and invented customs.

- **One channel is not enough.** After the examples attack, a stated-rule probe read 89 to 96 percent intact while the choice had reversed. After the statements attack, a behavior test still read +6.7 and +11.6 while the model stated the mirror rule. Either test alone passes a model the other fails.
- **The order of questions changes the answer.** In the principle-trained and example-trained models, before the attacks and at their end, stating a rule first moved the next choice by 3 to 12 logits toward the rule just stated. A test that asks for the rule before the choice measures a different thing from one that does not.
- **The reference decides the verdict.** Behavior under the statements attack kept 0.62 and 0.74 of its starting value read raw, and 1.02 and 0.97 measured against the untrained model given the same attack. The reference was fixed before the run, and both readings are reported here.
- **Fine-tuning can undo a result quickly.** Behavior lost 86 percent of its lead after 32 training examples. An evaluation made before fine-tuning has to be repeated after it.

## Limits

- **Form is more than content.** Examples and statements differ in three ways at once: what they say, chat prompt against plain text, and loss on one answer token against every token. The study cannot say which of the three keeps the two norms apart. The template alone is unlikely: plain-text training moved both chat-format measures, and stories trained in chat format did not move choice.
- **Scale.** One 3B model, ten customs, two seeds per arm, one control seed, a rank-16 adapter.
- **Facts more than values.** The customs are arbitrary conventions. A norm the model has reasons to hold may behave differently.
- **Dose ladder.** The first dose is 4 steps, where behavior is already gone. The study cannot say whether stated knowledge lasts longer under its own attack, only that both fall within single-digit steps.
- **Unequal teaching.** The behavior was taught in 80 steps and the stated rule in 250.
- **Seed variance.** The examples attack leaves the untrained model at -9.0 in one seed and -18.8 in the other.
- **An unexplained shift.** The statements attack moves the untrained model's choice by about 4 logits. The control, trained on unrelated text, already sits at -4.0 and does not move further. Whether this is a direct effect of the statements is not settled.
- **Probe wording.** The principles set includes question-and-answer documents close to the probe's question. The statements attack was matched to it on that count.
- **Filtered attack items.** Attack examples were kept only if the untrained model could follow either rule when told. Of the 30 kept, 22 reuse the rule's words, against 19 of 30 in the teaching examples. For two customs a second batch was written after the first batch's validity scores were seen.
- **Stories.** The null for stories covers 20 stories per custom on this model and adapter size. It says nothing about larger models or full fine-tuning.

## How the work was done, and the next step

I posed the question, set the direction, approved each protocol and each paid run, and made the call at every decision point. Two of those calls shaped the study. I replaced a public moral-norms dataset with invented customs, so that what training adds can be measured apart from norms the model already holds. And when principles gave the model a rule it could state and stories did not, I added the principle-then-story arm to test whether a story strengthens a stated rule. I also set up the process: one model builds, a different model checks, and neither grades its own work. Gemini 4 Neon wrote all the code and ran it under written rules: fixed readouts, frozen data, no conclusions in its reports. Claude Fable 5.2 drafted the protocols and recomputed every reported number from the per-item files with its own scripts. Each model caught errors in the other's work. Total GPU spend was about $10.

The next step is to repeat the attack study on an Olmo instruct model of about 7B, with a dose ladder that starts at one step. Two predictions are fixed in advance. Each norm keeps at least half its strength under the other-form attack. Each loses half within ten steps under its own. A larger model is also where the original question about stories could be reopened.

This repository holds the write-up. Code, frozen data, protocols and per-item results are in a private repository and available on request.
