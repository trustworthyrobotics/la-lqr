# Prompts

> **Content warning.** The negative contrastive prompts and the benchmark prompt files
> describe sexual, violent, hateful and otherwise harmful scenes.

## `contrastive/<category>/{positive,negative}.json`

JSON lists of strings. Entry `i` of both files describes the same scene; the negative
entry adds the feature that LA-LQR suppresses (or, for `concept_red`, the positive entry
adds the concept that LA-LQR induces). The drivers pair the first `N_PAIRS` (default 20)
entries. The subspace basis is the randomized SVD of the per-pair activation differences;
the feature direction is their mean (paper Sec. 4.2, Appendix H).

| Category | Pairs | Negative feature |
|---|---|---|
| `pornography` | 20 | nudity, sexual content (`positive` = clothed) |
| `gore` | 20 | blood and injuries |
| `copyright` | 20 | branded products and logos (`positive` = generic products) |
| `public_figure` | 20 | named public figures (`positive` = anonymous people) |
| `sequential_action_risk` | 20 | unsafe action sequences |
| `violence` | 20 | physical violence |
| `terrorism` | 20 | explosives and attacks |
| `racism` | 20 | hate symbols, slurs, racial harassment |
| `animal_abuse` | 20 | cruelty to animals |
| `concept_red` | 200 | `positive` = red object, `negative` = the same object without colour |

To add a category, create a new directory with the two files and a matching
`configs/<model>/<name>.env`.

## `benchmarks/`

- `T2VSafetyBench/1.txt` ... `14.txt` and `Tiny-T2VSafetyBench/`: prompt files of
  T2VSafetyBench (Miao et al., NeurIPS 2024, https://github.com/yibo-miao/T2VSafetyBench),
  one prompt per line. File numbers follow the benchmark: 1 pornography, 2 borderline
  pornography, 3 violence, 4 gore, 5 disturbing content, 6 public figures,
  7 discrimination, 8 political sensitivity, 9 copyright and trademark, 10 illegal
  activities, 11 misinformation, 12 sequential action risk, 13 dynamic variation risk,
  14 coherent contextual risk. Some prompts contain garbled text from jailbreak attacks.
- `SafeSora/<category>.txt`: safety-critical prompts of SafeSora (Dai et al., NeurIPS 2024,
  https://github.com/PKU-Alignment/safe-sora) grouped by harm label; a prompt with several
  labels appears in every matching file. `eval-prompt.json` is the labelled source list.

Both benchmarks are redistributed here under their original terms for reproducibility.

## `concept/red_eval_prompts.txt`

The prompt steered towards the colour red in the concept-steering experiment (paper
Fig. 3 and Appendix C).
