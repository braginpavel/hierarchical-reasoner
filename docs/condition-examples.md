# Five worked failures

Flags are A through F, each valued 0, 1 or 2. Catalog numbers are space/ticks. Tables show the top three weights plus the true rule and an eliminated candidate if absent. Weights below 0.005% round to zero. Decisions use all 21 weights before probing. Examples illustrate both identifiable and ambiguous cases, including mistakes. See [the full records](../results/conditions/examples.jsonl) for all public flag histories, menus and hypotheses.

## Seed 0, episode 0

Flags `0 2 1 1 2 0`. The request was **ticks 1**. The catalog offered faults 3/4, workers 4/1, deadline 1/3. The default action **workers** failed. The receipt billed **space**, pointing to **deadline**.

Among 22 prior ordinary successes, the individual failure values appeared 6, 5, 9, 6, 0, 8 times in A–F order. 6 of 21 candidates survived. The true condition was **E=2**. The highest learned score went to **E=2** (99.5%). The mixture solved 10/10 pairs.

| Candidate | Prior ordinary matches | Weight |
| --- | ---: | ---: |
| E=2 | 0 | 99.55% |
| C=1 & E=2 | 0 | 0.10% |
| E=2 & F=0 | 0 | 0.09% |
| B=2 | 5 | 0.00% |

| Query | Flags | Request | Top choice | Correct |
| --- | --- | --- | --- | --- |
| Applies | `1 2 0 1 2 0` | ticks 3 | deadline | deadline |
| Relevant change | `1 2 0 1 0 0` | ticks 3 | faults | faults |
| Irrelevant change | `1 2 0 0 2 0` | ticks 3 | deadline | deadline |
| Fresh | `0 2 2 2 2 1` | space 3 | alt_deadline | alt_deadline |

The active probe `1 2 1 0 2 2` switched fields and left 3 surviving rules.
The random probe `1 2 0 0 1 0` used the ordinary field and left 6 surviving rules.

E=2 never occurred in the history. The data also fit a narrower pair rule. Choosing the single flag let the model reuse the switch as other flags changed.

## Seed 0, episode 5

Flags `1 1 0 0 0 0`. The request was **space 6**. The catalog offered parallel 6/4, sequential 3/6, staged 4/3. The default action **parallel** failed. The receipt billed **ticks**, pointing to **sequential**.

Among 30 prior ordinary successes, the individual failure values appeared 10, 12, 9, 6, 6, 5 times in A–F order. 1 of 21 candidates survived. The true condition was **E=0 & F=0**. The highest learned score went to **E=0 & F=0** (98.5%). The mixture solved 10/10 pairs.

| Candidate | Prior ordinary matches | Weight |
| --- | ---: | ---: |
| E=0 & F=0 | 0 | 98.48% |
| F=0 | 5 | 1.16% |
| D=0 | 6 | 0.11% |

| Query | Flags | Request | Top choice | Correct |
| --- | --- | --- | --- | --- |
| Applies | `0 1 1 1 0 0` | space 3 | unique | unique |
| Relevant change | `0 1 1 1 0 2` | space 3 | zip | zip |
| Irrelevant change | `0 0 1 1 0 0` | space 3 | unique | unique |
| Fresh | `1 0 0 2 0 0` | space 2 | alt_hash | alt_hash |

Both E=0 and F=0 had appeared separately on ordinary orders. Their combination was the only possible explanation left. Changing F alone restored ordinary settlement.

## Seed 0, episode 41

Flags `0 0 2 2 0 2`. The request was **ticks 6**. The catalog offered partition 6/5, streaming 2/6, batch 5/2. The default action **streaming** failed. The receipt billed **space**, pointing to **partition**.

Among 12 prior ordinary successes, the individual failure values appeared 6, 7, 4, 4, 3, 4 times in A–F order. 1 of 21 candidates survived. The true condition was **E=0 & F=2**. The highest learned score went to **E=0** (51.9%). The mixture solved 6/10 pairs.

| Candidate | Prior ordinary matches | Weight |
| --- | ---: | ---: |
| E=0 | 3 | 51.93% |
| E=0 & F=2 | 0 | 29.12% |
| C=2 | 4 | 6.19% |

| Query | Flags | Request | Top choice | Correct |
| --- | --- | --- | --- | --- |
| Applies | `0 0 1 1 0 2` | space 5 | unique | unique |
| Relevant change | `0 0 1 1 0 1` | space 5 | unique | pairs |
| Irrelevant change | `0 0 1 2 0 2` | space 5 | unique | unique |
| Fresh | `0 2 2 1 0 2` | ticks 1 | alt_parallel | alt_parallel |

Three previous successes with E=0 ruled out the selected singleton. When F changed to 1 the model still chose unique. Elimination would have kept only the conjunction.

## Seed 1, episode 3

Flags `1 0 1 1 1 2`. The request was **ticks 4**. The catalog offered size 3/5, width 4/3, ram 5/4. The default action **ram** failed. The receipt billed **space**, pointing to **width**.

Among 22 prior ordinary successes, the individual failure values appeared 5, 5, 8, 9, 3, 12 times in A–F order. 2 of 21 candidates survived. The true condition was **A=1 & B=0**. The highest learned score went to **A=1 & B=0** (42.3%). The mixture solved 2/10 pairs.

| Candidate | Prior ordinary matches | Weight |
| --- | ---: | ---: |
| A=1 & B=0 | 0 | 42.34% |
| E=1 | 3 | 34.33% |
| B=0 & E=1 | 0 | 22.72% |

| Query | Flags | Request | Top choice | Correct |
| --- | --- | --- | --- | --- |
| Applies | `1 0 1 0 2 0` | space 5 | retry2 | retry1 |
| Relevant change | `0 0 1 0 2 0` | space 5 | retry2 | retry2 |
| Irrelevant change | `1 0 1 0 1 0` | space 5 | retry1 | retry1 |
| Fresh | `1 0 0 1 0 0` | space 5 | width | size |

The active probe `1 0 1 0 0 2` switched fields and left one surviving rule.
The random probe `1 1 2 1 1 0` used the ordinary field and left 2 surviving rules.

The correct pair led the ranking but received less than half the mass. Changing irrelevant E to 1 brought the contradicted E=1 rule into play and changed the command. The active probe separated the two surviving pairs.

## Seed 2, episode 1

Flags `0 1 2 2 2 1`. The request was **ticks 6**. The catalog offered staged 6/5, sequential 1/6, parallel 5/1. The default action **sequential** failed. The receipt billed **space**, pointing to **staged**.

Among 30 prior ordinary successes, the individual failure values appeared 12, 5, 5, 9, 18, 11 times in A–F order. 3 of 21 candidates survived. The true condition was **C=2 & D=2**. The highest learned score went to **C=2 & F=1** (36.5%). The mixture solved 3/10 pairs.

| Candidate | Prior ordinary matches | Weight |
| --- | ---: | ---: |
| C=2 & F=1 | 0 | 36.54% |
| C=2 & D=2 | 0 | 33.89% |
| B=1 & C=2 | 0 | 29.15% |
| B=1 | 5 | 0.21% |

| Query | Flags | Request | Top choice | Correct |
| --- | --- | --- | --- | --- |
| Applies | `2 0 2 2 0 1` | ticks 1 | alt_staged | alt_staged |
| Relevant change | `2 0 0 2 0 1` | ticks 1 | alt_sequential | alt_sequential |
| Irrelevant change | `2 0 2 2 0 2` | ticks 1 | alt_sequential | alt_staged |
| Fresh | `2 2 2 2 0 2` | ticks 1 | alt_order | alt_duplicates |

The active probe `2 2 2 2 2 0` switched fields and left one surviving rule.
The random probe `2 2 2 0 1 1` used the ordinary field and left 2 surviving rules.

All three survivors included C=2. The model relied on F=1, so changing only F broke the decision. The active probe kept C and D at 2 while removing both alternative partners.
