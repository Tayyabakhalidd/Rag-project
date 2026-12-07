# Web routing results (Assignment 07)

Questions finished: 11 of 12 (fewer means the run stopped early, see the terminal).
Questions in this summary: 11. Routing accuracy (searched == expected_search): 10/11 (91%).
Answer from the right source: 7/11 (64%).

## By question type

| Type | Questions | Routing right | Answer source right |
|---|---|---|---|
| docs | 5 | 4/5 (80%) | 2/5 (40%) |
| web | 5 | 5/5 (100%) | 5/5 (100%) |
| neither | 1 | 1/1 (100%) | 0/1 (0%) |

## Latency (ms)

- Median without a search: 877 ms (n=4)
- Median with a search: 3487 ms (n=7)
- Extra latency from a search (difference of medians): 2610 ms

## Questions to analyse in EVAL.md

- w01 (docs): searched=False, source=none, refusal=not_in_documents
- w02 (docs): searched=True, source=web, refusal=none
- w03 (docs): searched=False, source=none, refusal=not_in_documents
- w11 (neither): searched=True, source=web, refusal=none
