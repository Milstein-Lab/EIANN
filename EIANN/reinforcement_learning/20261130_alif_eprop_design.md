# Rate-based ALIF populations with e-prop: design decisions and findings

2026-11-30, branch `v2dev`. Nothing here is committed yet.

## Why

On 2ACDC, a lap that licks at the end of both reward zones scores 1 − 0.1 = **0.90**. A model stuck at 0.90 is ignoring the cue. The Dale's law e-prop model `eprop_bpDale_relu_SGD` (SomaI fixed) plateaus there (0.902), while full-BPTT `bpDale_relu_SGD` reaches 1.0.

### Eprop is implemented correctly

`Eprop` and `Eprop_SomaI` were checked against a reference that doesn't reuse the rule's trace recursion:

- **Dynamics:** the network is run by hand from the projection weights.
- **Learning signal:** autograd through the last substep only, or one substep earlier for `Eprop_SomaI`.
- **Own-unit sensitivity:** autograd on a shadow copy of the post population, with every presynaptic input fixed to its recorded value.

Over full laps of both tracks, on 2 seeds, the worst relative error was ≤ 2.2e-15 on every projection:

| Network | States checked |
|---|---|
| `eprop_bpDale_relu_SGD` (4 `Eprop` projections) | at x0, and after 300 training episodes |
| `eprop_bpDale_learnedI_relu_SGD` (7 `Eprop` + 9 `Eprop_SomaI`) | at x0, and after 300 training episodes |

### The plateau comes from e-prop's truncation

The eligibility trace only carries a weight's effect through the post unit's own leak, which forgets quickly:

- With tau ≈ 2.8 and 5 substeps per environment step, about 11% of the trace survives each step.
- The cue ends at cell 10 and the zones end at cells 15 and 19, which leaves 5–9 steps to bridge.

Two measurements show the effect:

| Measure | Value |
|---|---|
| Gradient on the cue input columns of `H1E_InputE`, loss only at the zone-0 lick (cell 15), e-prop ÷ BPTT | 0.25–0.47% |
| Cosine of the e-prop gradient with full BPTT over a lap, H1 projections (where the memory lives) | 0.68–0.88 |
| Same, `OutputE_H2E` | ~1.0 |

The rule cannot learn to create a cue memory; it can only use one that happens to exist.

### Learned inhibition is not the explanation

| Comparison | Reward |
|---|---|
| Full BPTT, learned SomaI vs fixed SomaI | 1.0 vs 0.98 |
| E-prop with learned SomaI (`eprop_bpDale_learnedI`, not optimized) | 0.85 |

`eprop_window_bpDale` reaches 1.0, but it differs from `eprop_bpDale` in four ways: learned SomaI, tau 13, 15 substeps, and step-clocked traces with trace_tau ≈ 16 steps. The longer time constants are the more likely cause.

### What ALIF offers

In Bellec et al. 2020 (https://doi.org/10.1038/s41467-020-17236-y), ALIF neurons address exactly this problem. A slow adaptation variable adds a long-lived component to the eligibility trace, and it also holds information in the network itself, because cue-driven units stay adapted after the cue.

## The model

Rate-based rather than spiking, to fit EIANN's relu/Dale networks. It uses EIANN's Euler form, and all time constants are in integration substeps:

```
s_t = (1 - 1/tau) s_{t-1} + (b + Σ_i W_i x_i,t) / tau      # state, unchanged from Population
h_t = s_t - beta * a_{t-1}                                  # adapted_state
z_t = f(h_t)                                                # activity
a_t = a_{t-1} + (z_t - a_{t-1}) / tau_a                     # adaptation; rho = 1 - 1/tau_a
```

The adaptation is a subtractive, slowly moving threshold driven by the unit's own activity. With beta = 0 the population is exactly `Population`.

## E-prop onto an ALIF population

The post unit's own hidden state is (s, a). Keeping both own-unit paths gives the following, with the same truncation as `Eprop`:

```
e_t       = (1 - 1/tau) e_{t-1} + x_t / tau                 # existing vector trace (pre)
dh_t/dW   = e_t[None, :] - beta * eps_{t-1}                 # matrix, post x pre
eps_t     = rho * eps_{t-1} + (1 - rho) * psi_t[:, None] * dh_t/dW     # eps = da/dW, psi_t = f'(h_t)
gradient += L_t[:, None] * dh_t/dW,   L_t = dLoss_t/ds_t
```

- **The learning signal is unchanged.** `L_t = dLoss/ds_t` equals `dLoss/dh_t`, because `a_{t-1}` does not depend on `s_t`, and `a_t` only reaches the loss in the next substep. So `signal_target` stays `post.state`.
- **The trace becomes a matrix.** `psi` is specific to the post unit, so the adaptation part of the trace is per synapse. `H1E_H1E` needs 50 × 50.
- **The new component lasts longer.** `−beta · eps` decays with `tau_a`, not `tau`.

## Implementation

| Decision | Choice |
|---|---|
| Population | `ALIFPopulation(Population)` in `network.py`, with params `adaptation_beta` (default 0) and `adaptation_tau` (default 1, ≥ 1). `forward()` calls `Population.forward`, then recomputes `activity` from `adapted_state` and updates `adaptation`. `reinit()` zeroes the adaptation whenever the state is reset |
| Selection | `population_type: ALIF` (one branch in `Network.__init__`). `network.py` was otherwise left alone; adding the class there was chosen over converting populations after the network is built |
| `RecurrentNetwork` | Adds `adaptation` and `adapted_state` to `state_attributes`, so `peek` restores them, and to `detach()`. Populations without them are skipped |
| Rule | `Eprop.post_adapts()` checks for `adaptation_beta != 0` by duck typing, because `rules` is imported by `network.py` and can't import `ALIFPopulation`. `forward()` calls `update_adaptation_trace()` after the vector trace. `signal_trace()` returns the matrix `dh/dW`, and `backward` uses `L[:, None] * trace` for matrix traces and `outer` for vector ones |
| `psi` | `activation_derivative(population, x)` in `rules/eprop.py`: autograd on the elementwise activation, so it works for any activation. For relu, f'(0) = 0, the same as autograd |
| Supported | Only plain `Eprop`; `Eprop_SomaI` and `Eprop_Window` raise a `RuntimeError` naming ALIF. Exact with `trace_clock: substep` (or `forward_steps` 1). The step clock was added on 20261201 (see "Step-clock variant") |
| `adaptation_trace_tau` | `Eprop` kwarg (20261201), default the post's `adaptation_tau`. Sets the adaptation trace's decay, ρ = 1 − 1/`adaptation_trace_tau`, separately from the network, as `trace_tau` does for the voltage trace. In ticks of the trace clock |
| Reset | `reset_eligibility_trace()` also clears `adaptation_trace` and `adapted_trace`, and `reinit()` now calls it. The adaptation trace starts at zero, because the adaptation starts at zero with the state |
| Backprop | Needs no change: autograd runs through `adapted_state` and `adaptation`. `bpDale_ALIF` with `QLearning` is BPTT through the adaptation |

## 2ACDC models

| Model key | Network YAML (`optimize/network_config/2ACDC/`) | Optimize config (`optimize/optimize_config/2ACDC/`) | Algorithm |
|---|---|---|---|
| `eprop_bpDale_ALIF_step_clock_relu_SGD` | `20261201_..._eprop_bpDale_ALIF_15steps_relu_SGD_config.yaml` | `20261201_nested_optimize_..._eprop_bpDale_ALIF_step_clock_relu_SGD_config.yaml` | `OnlineQLearning`, `trace_clock: step`, `accumulate_updates: True` |
| `eprop_bpDale_ALIF_relu_SGD` | `20261130_..._eprop_bpDale_ALIF_relu_SGD_config.yaml` | `20261130_nested_optimize_..._eprop_bpDale_ALIF_relu_SGD_config.yaml` | `OnlineQLearning`, `trace_clock: substep`, `accumulate_updates: True` |
| `bpDale_ALIF_relu_SGD` | `20261130_..._bpDale_ALIF_relu_SGD_config.yaml` | `20261130_nested_optimize_..._bpDale_ALIF_relu_SGD_config.yaml` | `QLearning` (BPTT) |

- **Architecture:** each model is its parent (`eprop_bpDale_relu_SGD` or `bpDale_relu_SGD`) with H1 E and H2 E as ALIF populations, defaulting to beta 1 and tau_a 50. SomaI and Output stay non-adaptive. In the e-prop model, every projection into or out of SomaI is fixed, as in its parent.
- **Params:** `update_alif(x, context)` in `optimize/network_rl_config_updates.py` sets `adaptation_beta`/`adaptation_tau` on every ALIF population from `alif_beta` [0, 3] and `alif_tau` [5, 200] substeps. The cue → zone-1 gap is about 45 substeps at 5 substeps per step. It composes with the parent update functions and raises if the config has no ALIF population.
- **x0:** the parent's optimized params from `optimize/optimize_params/2ACDC/20261102_2ACDC_params.yaml`, plus `alif_beta` 1 and `alif_tau` 50. Both keys are in that file, not yet optimized.

## Step-clock variant (20261201)

`eprop_bpDale_ALIF_step_clock_relu_SGD` is the ALIF version of `eprop_bpDale_step_clock_relu_SGD`: 15 substeps per step, and the traces tick once per environment step on the last substep's activity and ψ. That is an approximation, and both traces get free time constants in steps:
- `trace_tau` for the voltage trace εv, separate from the voltage `tau` (param `trace_tau`, [1, 20], `update_eprop_trace_tau`);
- `adaptation_trace_tau` for the adaptation trace εa, separate from the network's `adaptation_tau` (param `alif_trace_tau`, [1, 40], `update_eprop_adaptation_trace_tau`).

Per step k, with x the last substep's presynaptic activity:
```
εv_k     = (1 − 1/trace_tau) εv_{k−1} + x_k / trace_tau
bracket  = εv_k − β εa_k                                  # paired with dLoss/dv at the step's last substep
εa_{k+1} = ρ εa_k + (1 − ρ) ψ_k bracket,  ρ = 1 − 1/adaptation_trace_tau
```
`adaptation_tau` stays in substeps (`alif_tau` [15, 600]; 150 is about 10 environment steps). x0 is eprop_bpDale_step_clock's optimized params, plus `alif_beta` 1, `alif_tau` 150 and `alif_trace_tau` 10. The 15-substep networks are unstable at their YAMLs' raw weight scales, as the non-ALIF parent is, so the tests build this one at x0.

## Tests

New tests in `tests/test_reinforcement_learning.py`:

- `test_alif_population_with_beta_0_is_population`: identical outputs over a lap.
- `test_alif_population_adaptation_follows_recursion`: h, z and a for each substep; persistent state keeps the adaptation and a fresh state resets it.
- `test_recurrent_network_peek_and_detach_carry_adaptation`.
- `test_eprop_alif_single_layer_matches_bptt`: an adaptive output layer driven only by the input. Every path runs through the unit's own state and adaptation, so e-prop must equal BPTT. The test also checks that adaptation changes the gradient.
- `test_eprop_alif_matches_reference_on_2ACDC_network`: the 2ACDC ALIF network (beta 1.5, tau_a 10), a lap of each track with random targets, compared against the shadow-autograd reference with adaptation added. It also checks the trace shapes (matrix onto H1 E, vector onto Output E).
- `test_eprop_alif_requires_substep_clock` and `test_eprop_alif_only_supported_by_eprop[Eprop_SomaI, Eprop_Window]`.
- `test_2ACDC_ALIF_networks[eprop, backprop]`: population classes, rules, and 2 training episodes with finite weights and losses.
- `test_update_alif`.

Both gradient tests fail when the adaptation trace is disabled (by monkeypatching `post_adapts` to return False), so they really check the adaptation term.

The full suite gives 181 passed and 1 failed. `test_build_network.py::test_load_network` needs an MNIST pickle that isn't on this machine, and it fails the same way without these changes.

## Findings so far

### Cue credit at x0

Same measure as above (the cue columns of `H1E_InputE`, loss only at cell 15), with BPTT through the real network. Medians over 4 seeds × 2 tracks:

| Model | e-prop ÷ BPTT gradient norm | Cosine |
|---|---|---|
| `eprop_bpDale` (no adaptation) | 0.002 (0.001–0.004) | +0.08 |
| ALIF, beta 1, tau_a 50 | 0.41 (0.26–0.62) | +0.67 |
| ALIF, beta 1, tau_a 20 | 0.50 (0.36–0.66) | +0.61 |
| ALIF, beta 2, tau_a 50 | 0.42 (0.26–0.71) | +0.71 |

With adaptation, e-prop gives the cue weights roughly 200× more of BPTT's credit, and points in nearly the right direction. BPTT's own gradient also changes with adaptation, so this ratio compares each rule against BPTT on the same network.

### `verify_rl_model.py` (`/new-rl-model` skill)

All stages pass for both configs: static, params (all params reach the config), build, and one tiny optimize generation. The learn stage trained one seed at x0 with 1000 episodes:

| Model | Reward |
|---|---|
| `bpDale_ALIF_relu_SGD` | 1.0 |
| `eprop_bpDale_ALIF_relu_SGD` | 0.79 (warning: below 0.90) |

The e-prop x0 is not a fair test, because its params were tuned for the non-adaptive network. It needs a cluster optimization.

## Open items

- Optimize the three models on the cluster (the two 20261130 optimize configs and the 20261201 step-clock one; all are in `runs.xlsx` as TO RUN, with I sizes pinned). Compare them with `eprop_bpDale` (0.90) and `bpDale` (1.0), and check per-track licks to see whether the cue is used.
- If e-prop ALIF learns the task, check how the cue is held: in the adaptation (activity-silent) or in recurrent activity. The greedy-lap activity is in `val_laps`.
- Not built yet:
  - spiking ALIF;
  - mixing adaptive and non-adaptive units within a population, as in the paper;
  - ALIF with `Eprop_Window` or `Eprop_SomaI`;
  - ALIF with the BTSP rules;
  - adaptive SomaI.

## Files

| File | Change |
|---|---|
| `network.py` | `ALIFPopulation`; `population_type: ALIF` branch |
| `recurrent_network.py` | `adaptation`/`adapted_state` in `state_attributes` and `detach()` |
| `rules/eprop.py` | `activation_derivative`; ALIF matrix trace in `Eprop` (`post_adapts`, `update_adaptation_trace`, `signal_trace`); matrix branch in `backward`; checks; docstring |
| `optimize/network_rl_config_updates.py` | `update_alif`; `update_eprop_adaptation_trace_tau` (20261201) |
| `optimize/network_config/2ACDC/20261130_*ALIF*`, `20261201_*ALIF_15steps*` | 3 network YAMLs |
| `optimize/optimize_config/2ACDC/20261130_*ALIF*`, `20261201_*ALIF_step_clock*` | 3 optimize configs |
| `optimize/optimize_params/2ACDC/20261102_2ACDC_params.yaml` | `eprop_bpDale_ALIF_relu_SGD`, `bpDale_ALIF_relu_SGD` (x0) |
| `tests/test_reinforcement_learning.py` | the tests above |
| `../docs/yaml_glossary.md`, `../CLAUDE.md`, `../.claude/skills/new-rl-model/SKILL.md` | docs |
