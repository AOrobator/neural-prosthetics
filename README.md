# Neural prosthetics for spatial navigation

How reliably can Muse Glimmer 1.5 use a separate navigator's answer? On 400 held-out spatial questions, the pruned model went from **46 to 399 correct** with a whole-answer graft. Scrambling the navigator input brought it back to 47. The navigator alone also scored 399. So did giving the intact model its answer in plain text.

## Verify the scores on CPU

Download this repository and run `python3 audit.py` from its root. Python 3.10+ suffices. The script checks case identities, task balance, missing values, successful Compass route lengths, shared failures and a file digest. It recounts the saved decisions in [cases.csv](cases.csv). You can also filter that file in a spreadsheet.

| Condition | Base | With navigator | Scrambled |
|---|---:|---:|---:|
| Pruned 15.5B, weight-space programming (WSP) v4 | 46/400 | 399/400 | 47/400 |
| Intact 30B, WSP v4 | 122/400 | 399/400 | 112/400 |
| Intact 30B, direct plaintext | 122/400¹ | 399/400 | 68/400 |
| Intact 30B, extended reasoning | 363/400 | 395/400 (plaintext) | — |
| Raw prompt router and ws_walk alone | — | 399/400 | — |

¹ Shared intact direct baseline. Direct runs had a 256-token budget. Extended reasoning used a separate 4,096-token setup. These differ in runtime and decoding conditions. The solver, both WSP arms and direct plaintext all missed **em_conf_309**. The solver found a legal 18-move route where 16 moves sufficed.

### Compass on the intact model

The environment advances after each decoded move. The navigator recomputes from the new state. A trained 53,483-parameter bridge carries a single step into the model with a fixed prompt. The control substitutes another case's navigator state at each step. Episodes allow up to 24 steps and eight generated tokens per step.

| Route subset | Compass | Scrambled |
|---|---:|---:|
| Reachable | **129/134** | **0/134** |
| Unreachable | 66/66 | 22/66 |
| All route questions | 195/200 | 22/200 |

For context, unassisted extended reasoning got 125/134 reachable cases and extended reasoning with plaintext got 129/134. Compass tests repeated use of a steering signal. The external solver and environment do much of the work. These runs establish neither independent planning by Glimmer nor an advantage over plaintext. Cases share maps, and the experiments provide no repeated-seed uncertainty estimate.

## What the audit can verify

Each row joins one case across conditions. A 1 means correct, a 0 means incorrect, and a blank means inapplicable. Each of four tasks has 100 cases across a suite spanning 307 distinct maps.

* Reachable exits require exact set equality. Move endpoints require exact coordinates.
* Optimal routes and reroutes after a blockage each have 67 reachable and 33 unreachable cases. A reachable answer must reach the target legally in the minimum number of moves. Any equally short solution counts. Unreachable cases require an explicit unreachable answer. Parse failures count as misses.
* Filter `reachable=1` for the 134-case comparison. `distance` gives the optimal move count. The two `_moves` columns count Compass moves. The `_valid` fields preserve the grader's route validity flag, which also accepts correct unreachable declarations. A valid route can be suboptimal. The `_parse_error` fields preserve parser failures.
* `pruned` and `intact` refer to direct WSP experiments. `plain` uses prepended navigator text, with reassigned answers in its control. `reason` and `reason_plain` use extended reasoning. WSP controls scramble navigator state. The saved summaries do not establish the exact WSP scramble option.
* The `solver` column reconstructs the 400 decisions from a separate CPU audit reporting 400 evaluated cases and one identified failure. Other scores come from per-case grader records joined by ID.

The audit verifies arithmetic and internal consistency. Regrading moves or reproducing inference would require the original tasks, simulator, router, navigator, model files, trained bridge and inference harness. This package excludes those assets, raw prompts, completions and private logs.

### Provenance

The Emerald spatial confirmation suite was evaluated in December 2026. [sources.json](sources.json) records SHA-256 digests of the original result files by condition, including the paired audit for the solver. These are identifiers for future comparisons. Without the underlying files they cannot authenticate the extraction independently.

* Manifest SHA-256 `506dc1d63f34eced460ec876734390a5724b8de7a45ad829b9791806689504d9`
* ws_walk SHA-256 `0ded93e73609af3b2686cc01ded30c657138268a09c5b752bc2fed48585fe84a`

## Try both grafts on CPU

Run these commands with Python 3.12. The demo uses synthetic tensors and random Compass parameters. It prints the selected embedding order and hidden-state shape. It generates no benchmark predictions.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install torch numpy
.venv/bin/python grafts.py
.venv/bin/python -m unittest -v
```

[grafts.py](grafts.py) starts at the navigator's 8 × 128 output. The example encodes UP followed by RIGHT. Change the direction bits to try a different route.

**WSP v4.** Supply one unpadded prompt embedding matrix and frozen token embedding spans from the same model. The reference uses hard selection for binary states to illustrate the original tensor program. It compacts active spans and inserts them before the last five prompt tokens, ahead of the first transformer block. The benchmark adapter reports 303 symbolic circuit parameters and references 227 frozen embedding slots. This channel carries answer-shaped information.

The bank keys are `cue` and `stop` (matrices), plus indexed lists of matrices for `headers` (exits, route, endpoint), `body` (unreachable then the eight exit subsets in bitmask order), `x` and `y` (0–19), and `first` and `next` (UP, DOWN, LEFT, RIGHT). Each matrix holds one row per token including the appropriate punctuation and spacing. The synthetic bank illustrates routing without distributing any model embeddings.

**Compass.** Call `features(z)` on each fresh state and stack the results into a batch. The eight channels encode four directions, unreachable, reroute, remaining length divided by 24, and validity. The bridge projects four slots to width 6,656. During prefill, `pre_layer` prepends them before block 17 and adds updates before blocks 19 and 23, counting from zero. A host implementation must adjust positions, attention masks and caches for those extra slots. The demo omits the transformer blocks and environment. Tests cover injection mechanics and the parameter count. Compatibility with external checkpoints and numerical parity with full inference remain unverified.
