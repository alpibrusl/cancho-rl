# cancho-rl: reinforcement learning on cancho-gpu (a design, written before the code)

> Amended 2026-11-04 (second version): the scope is any policy with log-probabilities and a weighted gradient step, with two tracks (language models first, small control policies second); see sections 1 and 4b.
>
> Amended 2026-11-05 (third version, reviewing the second): the repository is a **generic RL framework whose first instance is the language-model track**. Section 4c names the seams that make it generic (policy, environment, rollout, estimator, objective, evaluator), says which of the code written so far is generic and which is LLM-only, and fixes when the shared layer is extracted (when the second instance needs it, not before). Section 1's "two tracks" paragraph is reworded to match.

> Written 2026-11-04, before any code. **Nothing in this document is built or measured in this repository.** Claims carry a mark: **[read]** from a file of another repository (named), **[derived]** from numbers that were measured elsewhere, **[estimate]** a guess with its reasoning, **[unknown]** not looked at yet and to be read before the milestone that depends on it. A claim that turns out false is corrected here, in place, with the date.

## 1. What this is, and what it is not

`cancho-rl` is where reinforcement-learning *algorithms* live, for **any policy that can give the log-probability of its actions and take a weighted gradient step**: a language model (the first track, sections 2 to 7) and a small control network for a robot (the second track, section 4b): the rollout loop, rewards, advantage estimators, the policy-gradient loss and the experiments that measure them. It runs on top of [`cancho-gpu`](https://github.com/alpibrusl/cancho-gpu), which owns the kernels, the training sessions and the runners.

The split, and why:

* **cancho-gpu keeps the primitives.** A kernel, a session directive, a faster decoder, a numerically checked loss gradient. Its gate holds numerics to 1e-4 against torch and its documents are about the training stack; algorithms that change every week do not belong in it.
* **cancho-rl keeps the algorithms and the experiments.** GRPO, REINFORCE with a leave-one-out baseline, PPO if ever; reward functions; the evaluation protocol.
* **The environments stay where they live.** Tasks with a checkable reward for a coding model come from `cancho-code` (its eval harness and journals); a robot policy would come from `cancho-robot`'s simulator. `cancho-rl` calls them; they do not depend on it.

Not goals: a gym replacement or a catalogue of every algorithm (an algorithm is added when a track needs it and has a measured baseline), multi-GPU or NVIDIA training (cancho-gpu's CUDA path has run only kernels so far, not a training session), RLHF with a learned reward model.

**A framework with one instance built first.** The LLM instance (GRPO, language-model policies) is built first because its reward is checkable and its baseline is measured (section 2); the control instance (section 4b) is the second, and the seams between what is shared and what is not are in section 4c. The shared layer is not written ahead of the second instance: with one instance every guess about the seams is a guess, so the first instance is written with the seams named and kept clean, and the extraction happens when the second one shows which guesses were wrong. The control instance shares the parts that do not depend on the policy: the advantage estimators, the loss as a weighted log-probability objective, the evaluation protocol with seeds and bootstrap intervals, and the rule that a reference implementation in torch comes first. What differs is the regime: a language-model iteration is dominated by generating completions, a control-policy iteration by simulator steps and by many small gradient steps. Nothing in the algorithm layer may assume tokens, a vocabulary or a prompt.

## 2. The first target, and why this one

**GRPO** (group-relative policy optimisation: sample a group of completions per prompt, score each with a reward, use the reward minus the group mean as the advantage, no value network) with **LoRA** on a small Qwen (Qwen2.5-0.5B and 1.5B are the sizes cancho-gpu trains today), on **tasks with a verifiable reward from cancho-code**: write or repair a cancho program, reward from the compiler's check and the task's tests.

Why this combination:

1. No critic network: memory is the policy plus its adapters. cancho-gpu's 1.5B LoRA step is 19.4 GB at 4 x 512 tokens **[read: cancho-gpu `docs/resident.md` section 23]**; a second model would not fit comfortably next to rollouts on 64 GB.
2. **The reference policy is free with LoRA**: the same base with the adapter switched off gives the KL term's reference log-probabilities **[unknown: whether a session can run one forward with the adapters off; to be read in `examples/qwen/qwen_session.py` before R2]**.
3. The reward is checkable without a learned model, which keeps the experiment honest and cheap. It is also the place where the experiment can fool itself (section 7).
4. cancho-code's M8 experiment already asks "does tuning on cancho help the coding agent?" (cancho-gpu `docs/roadmap-models.md` section 7). RL on the same tasks is its natural next question, with a measured baseline from M8's arms.

## 3. What cancho-gpu already has, and what is missing for RL

| need | state | source |
|---|---|---|
| LoRA forward, backward and AdamW on Qwen2.5-0.5B / 1.5B, adapters equal to peft's | built, measured (gradients cosine >= 0.9994 against peft, 150-step runs within 4e-4 of peft's loss) | **[read]** `docs/resident.md` sections 21-24 |
| 4-bit base (NVFP4) with LoRA, 1.5B and 7B | built | **[read]** sections 27, 28 |
| A per-row weight on the cross-entropy gradient | **exists**: `ce_grad.chx` takes a weight `wt` per row (the loss scale, 0 for the last position of a sequence) | **[read]** `examples/qwen/ce_grad.chx` |
| An advantage-weighted loss (`-A_i * log pi(token)` over the completion tokens) | **nearly there**: it is the same row weight with the advantage folded in, and zero on the prompt tokens (the M8 training already masks prompt tokens) | **[derived]**; the exact kernel contract is **[unknown]** until read |
| The log-probability of the sampled tokens (for the ratio and for logging) | `ce_stats` / `ce_comb` produce per-row loss, which is the negative log-probability of the label | **[read]** `ce_comb.chx` |
| Generation with a KV cache **in the training session of Qwen2.5** | **missing**: `generate.py` recomputes the window and starts a new session per token, 0.9 s a token for the 0.5B | **[read]** `docs/resident.md` section 22.5 |
| A cached decoder | exists for **Qwen3.5-27B** (36.5 ms a token, one request at a time, a 1,024-position cache) | **[read]** `docs/qwen35.md`, `docs/serving.md` |
| Batched sampling of a group of completions | **missing**: the runners serve one request at a time | **[read]** `docs/serving.md` |
| Moving updated adapters into the generator | merging into f16 weights is done offline by `generate.py` | **[read]** section 22.5; its cost per iteration is **[unknown]** |
| Rewards from `cancho check` / tests, run in a sandbox | in cancho-code's harness | **[unknown]**: its API and cost to be read before R0 |

**The decisive gap is rollouts.** A group of 8 completions of 512 tokens on the 0.5B is 512 decode steps of a batch of 8; at the measured 0.9 s a token that is about 460 s for one group **[derived]**, against a gradient step of about 0.9 s for 4,096 tokens **[read]**. An RL loop whose rollouts cost 500 times its learning step cannot be measured, let alone be fast. So **the order of the milestones is rollouts first** (R3 before R4), and the first working loop (R1) uses a different generator.

## 4. Milestones, each ending at a number

Exit criteria are fixed here, before building. Each milestone is a separate change with a gate that can fail.

**R0. A task set and a reward that can be trusted.** From cancho-code's tasks, a set where the untuned model sometimes succeeds and sometimes fails, so that there is a signal to learn from. Exit: (a) the reward is deterministic (the same program gives the same reward in 20 repeated runs, 0 disagreements); (b) on at least 200 tasks, split into train and held-out with the held-out tests never shown to any policy, the base model's pass rate with 8 samples per task is between 10% and 70% (outside that range there is nothing to learn from or nothing to measure); (c) a list of reward-hacking probes (an empty program, a program that prints the expected output, a program that exits 0 early) each scoring zero. Baselines recorded: the base model and, if M8 has finished, the M8 arms.

**R1. A reference loop in torch/peft on MPS (the oracle).** The same discipline as cancho-gpu's M7: first the established library, so that every later number has something to equal. GRPO with peft LoRA, torch on MPS, generation by the model's own `generate` or by MLX, rewards from R0. Exit: the held-out pass rate after N iterations is above the base model's by more than the spread of two seeds, with the seeds, the iteration count and the wall time recorded. If it does not rise, that is the result, and the milestones after it are not built on hope.

**R2. The policy-gradient step in a cancho-gpu session equals torch's.** One fixed batch of groups: the advantage-weighted loss and the gradient of every adapter against R1's, as cancho-gpu's M7.2 did. Exit: the loss within 1e-3 relative, every adapter gradient at cosine >= 0.995, a 40-step run whose training loss differs from torch's by under 1e-3 (the M7.3 pattern). Needs: the weighted loss kernel contract read (section 3), the reference forward with adapters off.

**R3. Rollouts at a usable speed.** A cached batched decoder for the Qwen2.5 sessions (or the existing runner extended), able to take freshly updated adapters. Exit: greedy tokens equal the R1 generator's on a fixed set of 8 prompts for 128 tokens (the M2 and M7.3 standard), and tokens a second for a batch of 8 completions reported against MLX and llama.cpp on the same model. **No target speed is set here**: the number is measured first, then the claim is made, because the competitors on this machine are fast and the honest question is whether cancho-gpu is within reach, not whether it wins.

**R4. The loop end to end on cancho-gpu.** R1's experiment with R2's step and R3's rollouts. Exit: the held-out pass-rate curve within the spread of two R1 seeds at every checkpoint, and seconds per iteration and peak memory reported against R1's. If the rollouts are still the cost (they will be, section 6), the report says what fraction of an iteration they take.

## 4b. The second track: small control policies (an outline; milestones are fixed when the environment has been read)

> **Corrected 2026-11-05, after reading `cancho-robot` and `cancho-afm` (this section was written naming only cancho-robot, and cancho-afm had not been considered).** What was read, and what it changes:
>
> * **cancho-robot has no simulator [read: `src/` is `feetech`, `serial`, `kinematics`, `ik`, `safety`, `rules`, `calibration`, `gate`, `check`, `so101`; no dynamics; no `simulat` in its README or design].** It has forward kinematics (`kinematics.forward`), a damped-least-squares IK (`ik.solve`, with status codes) and a safety core with rule tags (`rule_joint`, `rule_workspace`, `rule_ik_jump`, the collision rules, `rule_deadman`). Its decision "Training and policy inference are not in v1" and its rule *what learns cannot change the bounds* [read: `docs/decisions.md`, `docs/design.md` section 6] say how a policy attaches: **as a client that requests motion and reads refusals, never inside the controller.** So a robot instance of cancho-rl is a policy outside the controller whose every action goes through `safety`, and a refusal (with its rule tag) is part of the observation and the reward. The only environment that exists today is kinematic (reach a pose), where IK is an analytic baseline a learned policy has no reason to beat; so robot is **not** the first control instance. It is worth having later for one reason, the refusal-as-feedback loop, and it needs a simulator written first.
> * **cancho-afm has a software twin in cancho and a hand-written baseline [read: `docs/simulator.md`, `docs/tune-approach.md`].** `sim/board.cho` (the register interface of the board) with `sim/plant.cho` (a fork, a tip and a surface), `sim/pid.cho`, `sim/raster.cho`; a whole automatic run (several hundred thousand simulated conversions) takes about a second on the debug compiler; `sim/tune.cho` `choose` picks the drive frequency, setpoint and gains by a rule, and `host/metrics.cho` (`grating_fit`, `step_fit`) scores an image. The recorded baseline: the loop's image recovers about 89 pm of a 100 pm grating at 60 loop steps per pixel and about 108 pm at 120, the period at 5.9 to 6.0 pixels, and the approach never touches. Everything is in cancho, so a rollout needs no process boundary. **This is the first control instance**: reset with a seed (plant parameters, grating), act (choose the tune and scan parameters: gains, setpoint, steps per pixel, approach step and dwell), reward (image fidelity from `grating_fit` against the known truth, minus a large penalty for touching, per unit time since a high-speed instrument is the repository's second goal [read: its description]), baseline `tune.choose`. It is a few-step or one-step environment, not a long-horizon one.
> * **What the AFM instance does not claim:** the twin is the simplest model with the right shape and no measurement in it [read: `simulator.md`, "How far to trust it"]; a policy that wins on the twin has learned the twin. Nothing from it says anything about a real instrument, and the exit criteria must say so.
> * **Two honest checks the AFM instance must pass before RL is called useful:** (1) with an action of five or six numbers, a neural-network policy and PPO are a heavy tool; a seeded random search and an evolution strategy are the baselines to beat, and if they match PPO the result is "use them", recorded as the result (the same stance as section 4, R1); (2) the first test of the environment is whether `tune.choose` is beaten at all by *any* method, because if the hand rule is near the optimum on the twin there is nothing to learn. cancho-gpu's small-network advantage (above) is therefore **not** expected to matter here: a policy of a few hundred parameters is not the regime where launch overhead dominates, and the first AFM experiments need no GPU.
> * Relation to `cancho-ml` issue 59 (logged bandit feedback, off-policy evaluation, policy learning by reduction): the one-step form of the AFM instance is a contextual bandit, so `ml ope` could judge a learned policy from a log without rerunning the twin. It is a possible cross-check and not a dependency; nothing here waits for it.
>
> The paragraphs below were written before this reading; where they say cancho-robot's simulator, read the AFM twin first and cancho-robot second.

**Why it is worth having.** The measured wins of cancho-gpu over torch on MPS are on small networks, where launch overhead and fusion decide: the 60 M-parameter GPT step 15% faster, the MLP and CNN steps within a few percent either way, a CNN 1.6 times slower **[read: cancho-gpu `docs/resident.md` sections 13 to 19]**. A control policy is a small network (an MLP, or a small CNN on camera frames) updated many times, so the regime is the one where cancho-gpu has something to show; whether it shows it for RL is not known.

**First algorithm: PPO** (clipped surrogate, generalised advantage estimation, a value head sharing the trunk or a separate small network). It is the default baseline for continuous control; SAC or others are added only if PPO plus the task leaves a question they answer. **[open]**

**The environment.** cancho-robot's simulator, which owns the dynamics and the reward. What `cancho-rl` needs from it is an interface of a few calls (reset with a seed, step with an action, observation and reward, a done flag, a way to run many environments in a batch). Whether `cancho-robot` offers that, in a form callable from a session driver at the speed an RL loop needs, is **[unknown]** and is the first thing to read for this track. If the simulator is slow, the milestones below measure that before they measure anything about learning.

**Milestones (outline, exit criteria to be fixed before building each):**

* **C0. The environment and its baseline.** A task in cancho-robot with a reward and a way to run it in batches; a random policy and a scripted policy scored. Exit: environment steps a second, the reward of both baselines with seeds, and a check that the reward cannot be earned by a degenerate behaviour (the control analogue of R0(c)).
* **C1. A torch PPO reference.** Torch on MPS (or CPU, whichever is faster for these sizes), the same environment. Exit: the return after N environment steps above the scripted baseline's, with two seeds at least, or the negative result recorded.
* **C2. The PPO update in a cancho-gpu session equals torch's.** One fixed batch of trajectories: the loss and every parameter gradient against C1's, then a short run whose return curve is within the spread of two torch seeds. This is the point where the small-network advantage, if any, is measured: seconds per update against torch's.
* **C3. The loop end to end, with the simulator in the picture.** Report the fraction of wall time spent in the simulator, the policy forward, and the update. If the simulator dominates, the honest conclusion is that the update's speed does not matter for this task, and that is the result.

The risks of section 7 apply with the changes the regime brings: reward hacking appears as the policy exploiting simulator quirks (sim-to-real caveats stay in cancho-robot's documents; no number from simulation here says anything about the real arm), and RL on small networks is noisy enough that fewer than two seeds is not an experiment.

## 4c. The framework: six seams, and what is generic today (2026-11-05)

An RL run is the same loop whatever the policy is: *sample actions from the policy in an environment, turn rewards into advantages, take a weighted gradient step, measure on held-out instances*. The framework is the loop plus six interfaces; an instance (LLM, control) supplies the first two and shares the rest.

| Seam | What it is | LLM instance (first) | Control instance (second, outline) |
|---|---|---|---|
| **Policy** | `act(observation, seed) -> action, logprob`; `logprob(observation, action)`; `step(weights)`; adapter or parameter state to save and restore | Qwen with LoRA on cancho-gpu; an action is a completion (tokens) | an MLP or small CNN; an action is a vector |
| **Environment** | a named, seeded instance: `reset(seed) -> observation`, `step(action) -> observation, reward, done`; a one-shot environment is the special case of one step | a task from `tasks/<id>`; one step, the completion is the program; the reward is the grader's | a cancho-robot scene, many steps |
| **Rollout** | runs a batch of policy-environment episodes, records `(observation, action, logprob, reward, done)` | a sampling script (`scripts/sample.sh`, run in section 17) | simulator batch |
| **Estimator** | rewards of a group or trajectory to advantages: leave-one-out group baseline (GRPO), GAE (PPO) | group-relative, per task | GAE with a value head |
| **Objective** | advantages and logprobs to a weighted log-probability loss, with clipping and the KL term | token-level, masked to the completion | per-step |
| **Evaluator** | held-out instances, seeds, interval | pass rate at k samples, bootstrap interval | return over seeds, bootstrap interval |

Nothing above the line between Policy/Environment and the rest may assume tokens, a vocabulary, a prompt, a sandbox, or that a reward lies in [0, 1].

**What the code written so far is, said plainly [read from this repository: PR #2 and PR #3, both merged, the second holding `rl split`, `rl prompt`, `prompts/primer.md`, `scripts/sample.sh` and design section 16]:**

* **Generic already, and worth extracting later:** the held-out split rule (FNV-1a over an instance name, `tools/rl/main.cho`: `fnv`, `is_heldout`; it needs only a name); the reward record's shape `{id, reward, solved, status}`; the rule that a failure of the thing under test is a reward and never a failure of the trainer; the rule that a gate probe (an input that must score a known value) exists for every reward.
* **LLM-only, and staying in the LLM instance:** `lib/rl/grade.cho` (composes a test module from a candidate *program* and an oracle, runs `cancho test` under a deadline: the sandbox exists because the policy's output is untrusted code, which a control policy's is not), `rl prompt`, `prompts/primer.md`, `tasks/`, `scripts/sample.sh`.
* **Shared helpers, not a design question:** `lib/rl/text.cho`.
* The reward in the LLM instance is `passed/of` in [0, 1] plus `solved`; a control instance's reward is an unbounded return, so the record's `reward` is a float with no range promised and `solved` is optional. This is the first guess that would have been wrong if the framework had been written from the LLM case alone.

**Layout, and when it changes.** Today (2026-11-05): `lib/rl/{text,side,grade,report}.cho` and `tools/rl/main.cho` (`side` is the split rule, generic; `report` reads results files and is generic apart from the kind field; `grade` is LLM-only). The shared layer moves to `lib/rl/core/` and the LLM code to `lib/rl/llm/` **when the first control milestone (C0) starts**, as one change that moves files and nothing else, so the history shows what the second instance forced. Until then no file is renamed and no interface is declared in code that nothing calls. This answers open question 6 (section 9): one repository, one directory per instance, the shared layer extracted at the second instance.

**What would make this framework the wrong shape, stated now.** (a) If the policy interface needs the whole sampling loop inside cancho-gpu (as decoding on a fused kernel may require, section 6), `act` is a batch call into the session, not a per-observation call, and the Rollout seam is the session's. (b) If control rollouts need the simulator and the policy in one process to be fast enough, the Environment seam is a batch API (`step` over N environments), which the one-shot LLM environment satisfies trivially with N = the group size. (c) If the objective for the two instances differs in more than masking and the estimator, the Objective seam is two functions behind one name, and that is a finding, not a failure.

**Python and torch** stay what section 14 made them: in the control instance, C1's torch PPO reference is a comparison helper under `scripts/`, never a dependency of the package.

## 5. The experiment, stated before it is run

* **Model:** Qwen2.5-1.5B-Instruct is the first choice (the size M8 tuned and cancho-gpu trains in 19.4 GB); the 0.5B for fast iteration of the code. **[open]** the maintainer's call.
* **Algorithm:** GRPO with the advantage `A_i = (r_i - mean(r)) / (std(r) + eps)` over a group of 8, a KL penalty to the reference with a small coefficient, one gradient step per batch of groups (no PPO clipping at first: it matters only with several steps on the same samples). Learning rate, group size and KL coefficient are chosen on the *train* tasks and fixed before the held-out tasks are touched.
* **Seeds:** two at least for R1; fewer is not an experiment.
* **Success rule for "RL helps":** the held-out pass rate at the end is above the starting rate by more than the interval of the starting rate itself (a bootstrap over tasks, 10,000 resamples, a seed recorded), in both seeds. "Helps more than M8's supervised tuning" is a second, separate claim that needs the M8 result and the same held-out tasks.
* **What is reported whether or not it works:** the reward curve on train tasks, the pass rate on held-out tasks, the length of the completions over time (length collapse and loops are the usual failure; cancho-gpu's W0 repeat detector `examples/qwen/m8_loops.py` is a ready check for loops **[read]**), and the fraction of groups with zero reward variance (those give zero gradient and measure how hard the task set is).

## 6. Cost and where the time goes

* **Rollouts dominate** every RL loop of this kind; here more than usual, because the cached decoder for the training model does not exist yet (section 3). Until R3, an iteration is rollout-bound by orders of magnitude **[derived]**.
* **Memory:** policy weights (f16, 3 GB at 1.5B), adapters and Adam (small), activations for the gradient step (the 19.4 GB figure includes them), plus the generator's KV cache. Rollouts and the gradient step do not run at the same time in the first design, so the peaks do not add **[estimate]**; one GPU job at a time on this machine is a standing rule of the workspace.
* **R1 on torch/MPS** is the cheapest way to learn whether the *task set* gives a signal. It should be run before any cancho-gpu work, because it can end the project early at no kernel cost.

## 7. Risks, said now

1. **Reward hacking.** A checker that accepts "compiles" rewards trivial programs; a test the policy can see is a test it can memorise. R0(c) and the never-shown held-out tests are the defence, not a guarantee.
2. **No signal.** If the base pass rate is near 0 or near 1 on the task set, GRPO has nothing to learn from. R0(b) exists to find that out first.
3. **Small-model RL is noisy.** Two seeds can disagree. The success rule requires both; if they disagree the result is "not shown".
4. **Rollout speed decides feasibility, not the algorithm.** If R3 lands far from the alternatives on this machine, the right move may be to use MLX or llama.cpp for rollouts and keep cancho-gpu for the gradient step (R2 with R1's generator). That is a legitimate end state and is recorded as one.
5. **The M8 training this builds on was torch/MPS, not cancho-gpu** (its memory growth swapped the machine before it was fixed). Comparisons of tuned-model baselines must say which stack trained them.
6. **Everything measured so far is one Apple M4 Max.** No NVIDIA training run exists; nothing here claims one.

## 8. Working rules for this repository

Inherited from cancho-gpu and cancho, because they work:

* **Design before code**, in `docs/`, with claims marked as in this document. A claim that turns out false is corrected in place, in the document that made it.
* **The gate:** whatever the repository's gate script runs must pass before anything is called done; a test that cannot fail is not a test (each check is watched failing once).
* **Every refusal has a rule tag; no input may reach a panic.** Rewards come from untrusted generated programs: they run in a sandbox with a time and memory limit, and a crash of the program is a reward of zero, never a crash of the trainer.
* **No source file over 2,000 lines**; split by concern.
* **One GPU job at a time.** Check for other jobs (`pgrep`, `top`) before a run; stop a run that swaps.
* **Pin cancho-gpu by commit** (as cancho-gpu pins the compiler), and say in every result which commit of cancho-gpu produced it.
* **Implement in cancho where cancho can do it**, and use Python only where cancho-gpu's own examples do (driving sessions, plotting, comparing with torch). **[open]**: the split of the loop's code between the two is decided in R2 once the session driver's interface has been read.

## 9. Open questions for the maintainer

1. Model for R1: the 1.5B-Instruct (M8's choice) or the 0.5B first?
2. Task source: all of cancho-code's eval tasks, or a subset with deterministic checkers only?
3. Does R1 wait for M8's final result (the supervised baseline), or start from the base model now? (The M8 run is the first thing to finish; R0 and R1 do not depend on it.)
4. Is a negative R1 result acceptable as the end of the project? (The design says yes: section 4, R1.)
5. Is the control track (section 4b) wanted? Proposed first instance after reading both repositories (2026-11-05): the cancho-afm twin's tune-and-scan parameters, not a cancho-robot task (robot has no simulator). Which cancho-robot task, if any, is later. It can start with C0 as soon as the simulator's batch interface has been read; it does not wait for the LLM track.
6. Do the two tracks share a repository layout from the start (one `algo/` layer, one directory per track), or does the second track begin as a copy and get merged when the shared layer is clear? This design assumes the first. **Answered in the design 2026-11-05 (section 4c):** one repository, one directory per instance, the shared layer extracted when the second instance starts, not before; the maintainer may still overrule.

## 10. Limits of this document

Written from the documents and file names of cancho-gpu, not from running anything. The kernel contracts (the weighted loss, the adapters-off forward, the cost of merging adapters per iteration) and cancho-code's reward API are to be read, not assumed, before R0 and R2. All timing figures quoted are cancho-gpu's own, on one M4 Max; none was measured for RL. The control track (section 4b) is an outline written without having read cancho-robot's simulator interface; its milestones are placeholders until that is read.

## 11. R0 harness probe (2026-11-04): what cancho-code's eval offers as a reward

Read and run on cancho-code at `6fcac18`, compiler `target/debug/cancho` of this repository (a **debug** build; release timings are **[unknown]**). Nothing was changed in cancho-code.

* **[read]** The scoring entry point exists and is a file-to-score call: `CANCHO=<compiler> python3 eval/audit_<item>.py <project.cho>` prints per-function-group `passed/of` and `TOTAL n/N`. There are 14 audits (`basics`, `tokenbucket`, `roman`, `base64`, `duration`, `editdistance`, `sortedmap`, `jsonptr`, `expr`, `glob`, `semver`, `ini`, `csv`, `multi`); `tasks.json` lists 13 tasks. Oracle sizes run from 25 (`sortedmap`) to 873 (`multi`) cases. The audit wraps the candidate (strips `main`, makes functions `pub`, adds test helpers) and runs `cancho test`.
* **[measured]** `roman/reference.cho` scored 439/439 in three runs (0 disagreements; R0(a) wants 20, so this is 3 of 20). The empty program (`edition 7;` only) scored 0/439 with the compiler's error per group. Wall time per score was 7.4 to 10.4 s with 1.3 s user CPU, so most of it is waiting (compile or process startup), **[unknown]** which.
* **[read]** Safety: the only limit is `timeout=300` on one `cancho test` call (`audit_basics.py`; `audit_roman.py` has none). There is **no memory limit and no sandbox**. This does not meet the working rule for untrusted programs; R0 needs a wrapper (time and memory limits, crash = reward zero), not a change to the audits.
* **[derived]** The partial score (`n/N`, per group) is a usable dense reward; pass/fail would be `n == N`.
* **Correction to section 3, row "Rewards"**: it is no longer **[unknown]**; the API is the audit script above.
* **The gap in R0(b) stands, in measured form:** 14 items, not 200 tasks. A per-function-group split gives somewhat more units (roman has 3 groups) but nowhere near 200, and the audit shapes are fixed by each item's plan, so a task is a whole library built from a plan, not a short completion. Getting to 200 needs new tasks (a generator, or small single-function items with their own oracles). That is a design decision, left to the maintainer.
* **Not probed:** the "prints the expected output" and "exits 0 early" hacking probes (R0(c)): the audits call the candidate's functions, so those probes need an item-level test, written with the wrapper. Held-out separation (R0(b)) is **[unknown]**: oracles live in the same repository as `reference/`.

## 12. R0 task set: small single-function tasks (decided 2026-11-04, before the code)

> **Corrected 2026-11-04 (section 14): the Python grader, generator and `prompt.json`/`cases.json` described here were replaced by cancho.** What still holds: the task shape, the independent oracle, the split idea (now FNV-1a, not SHA-256), the reward `passed/of` plus `solved`. What changed: `tasks/<id>/` holds `task.spec`, `oracle.cho` and `reference.cho`; the grader is `rl grade`.

The maintainer chose to write small tasks rather than relax R0(b) (section 11). The design:

* **A task** is one pure function over `int`/`bool` (effect row `[]`), the shape of cancho-code's `basics` item, so the existing way of testing (a generated `cancho test` file, one `test_cNNN` per case, grouped by function) carries over. It has: `prompt.json` (name, signature, description, a few visible examples), `cases.json` (hidden oracle cases, JSON lines of `{args, expect}`), `reference.cho`.
* **Oracle independence:** `cases.json` is computed by a Python function written separately from `reference.cho`, plus hand-computed anchors asserted in the generator (as `basics/oracle.py` does). The reference must score full on its own cases; a case set that its reference fails is a bug in one of the two.
* **Split:** a task is held out when `sha256(id)` mod 4 == 0 (a fixed rule, not a choice made after seeing results). Held-out `cases.json` is read only by `grade.py` when called with a held-out id and never copied into any prompt or training record.
* **Grader `grade.py <id> <candidate.cho>`:** builds the test file, runs `cancho test` in a child with a wall-time limit and `RLIMIT_CPU`; prints one JSON object `{id, passed, of, reward, status}` with `reward = passed/of` and `status` one of `ok`, `build_error`, `trap`, `timeout`. Any child failure is reward 0; the grader itself never raises on a candidate. **[unknown]** whether macOS enforces `RLIMIT_AS`/`RLIMIT_DATA` for the compiler's output; the memory limit is set and its effect is measured before it is claimed.
* **Count:** the target stays 200. The first commit builds the machinery and a first batch; the number reached is stated in the commit, not the target.
* **Sandbox note:** the candidate is a cancho program compiled by `cancho test` with no declared effects, so it cannot reach the filesystem or network by language rule **[read: cancho's effect rows, AGENTS.md]**; the limits cover only loops and memory.

## 13. R0 first batch: what was built and measured (2026-11-04)

> **Superseded by section 15 for the tool; the measurements stand** (they were reproduced with the cancho grader, section 15).

Built: `tools/grade.py` (the grader), `tools/gen_tasks.py` + `tools/tasks_a.py` (definitions), `tasks/<id>/` (generated), `probes/` (hacking and failure probes). Compiler: this repository's `target/debug/cancho`.

* **[measured] 34 tasks, not 200.** 22 train, 12 held out by the hash rule (35%, not exactly 25%: the rule is fixed, the share is what it gives). Every reference scores full on its own cases (34/34, first run). The remaining 166 tasks are not written; R0(b) is **not met**.
* **[measured] Determinism (R0a):** 20 repeated gradings each of `fib` (reference), `fib` (a mutant) and `triangle_kind` (reference): 60 gradings, 0 disagreements.
* **[measured] Probes on `fib`:** empty program 0/91 (`build_error`); garbage 0/91; `while true {}` 0/91 (`timeout`, wall limit); division by zero 0/91; a program with an early-exit `main` that returns 0: 1/91 (its `fib` is the constant 0, which is right for n = 0 only); a constant-0 `fib`: 1/91; an off-by-one mutant: 1/91. None solves the task (`solved` is false); **the dense reward `passed/of` gives a trivial program about 1% on this task, and a task whose oracle is dominated by one common value would give more.** Whether RL should use the dense reward or `solved` is a decision for R1, and the per-task floor of the constant programs should be reported with the pass rate.
* **[unknown] Memory limit:** `RLIMIT_AS` is set but a program that allocates heavily was not run; no claim is made that memory is bounded. A program that tries `main` effects was not tried; the "prints the expected output" probe is moot for graded functions (`main` is stripped before grading).
* **[unknown] Speed:** about 8 s a grading on the debug compiler, 4 in parallel; 34 references took 26 s. Release-build time and the cost of 8 samples x 200 tasks per iteration are not measured.
* **[open]** Base-model pass rate (R0b: 10 to 70% with 8 samples) needs a model and has not been run. The tasks are mostly easy integer functions, so a coding model may sit above 70%; that is the first thing to measure before writing the other 166.

## 14. The package is cancho; Python is a comparison helper (decided 2026-11-04, before the port)

The maintainer's rule: **cancho-rl is pure cancho; Python may only be a helper that compares with other frameworks, or not be used.** Sections 12 and 13 built the grader, generator and oracles in Python; that is **corrected here**: those files are a first version, to be replaced, not kept. The pattern is the sibling's: cancho-opt is cancho with `scripts/*.py` that only compare it with scipy.

* **In cancho (the package):** the task spec parser, the test-file composer, the grader (spawn `cancho test` under a deadline, parse its summary), the task oracles (`tasks/<id>/oracle.cho`, written in a different style from `reference.cho`: brute force where the reference is clever), the JSON answer, and later the rollout/advantage/loss code that is not a kernel. Binary `rl`, built with `cancho build --bin rl`.
* **Task format (no JSON in the data, so no Python to produce it):** `tasks/<id>/task.spec`, line oriented `key: value`: `name`, `ret` (int or bool), `desc`, `example` (a call and its value, hand-checked), `grid` (one line of ints per parameter; the cases are their product, every k-th taken above 250) and `case` (explicit tuples). `oracle.cho` defines `o_<name>`; the composed test file asserts `name(args) == o_name(args)` per case, so no expected values are stored.
* **Python's remaining role (`scripts/`):** `crosscheck.py` evaluates the same functions with Python's own `math`, on the cases `rl cases <task>` prints, and fails on a disagreement: an independent oracle in another framework, as `check_scipy.py` is for cancho-opt. It is not needed to build, grade or train.
* **Siblings to reuse, by commit pin (`cancho add`), not by copying and not by shelling out** **[read: alpibrusl/cancho-tools and cancho-stats, shallow clones, 2026-11-04]**: `cancho-tools` has a `contract` package (flag parsing with rule-tagged refusals, a JSON answer envelope, bounded `read_all`, atomic writes) and a `run` tool that starts a program with a deadline and an output cap, the shape this grader needs; `cancho-stats` has a percentile bootstrap (`lib/csvx/boot.cho`), which is the success rule's interval in section 5. Which of them cancho-rl takes as a dependency is decided when the code first needs it; this section does not claim they fit.
* **Split rule corrected:** the hash is FNV-1a over the task id, mod 4 == 0 held out (the SHA-256 of section 12 needed a library the first tool does not otherwise use). Nothing was trained on the old split.
* **Before the Python files are deleted** the cancho grader must reproduce the Python grader's results: all 34 references full, the probes of section 13 at the same scores. Until then they remain, marked as superseded.

## 15. The port to cancho, measured (2026-11-04)

Built (cancho, edition 9 for `exec_spawn_detached`): `lib/rl/text.cho` (file reads, integers, lines), `lib/rl/grade.cho` (compose the test file, run `cancho test`), `tools/rl/main.cho` (`rl grade CANCHO TASKDIR CANDIDATE SCRATCH`), `cancho.toml`, and per task `task.spec` (`name`, `ret`, `sig`, `desc`, `example`, `case` lines), `oracle.cho` (written in a different style from the reference: recursion and pair-wise divisor loops where the reference iterates), `reference.cho`. `scripts/gate.sh` is the gate.

* **[measured]** All 34 references are `solved` by the cancho grader; the six probes score exactly what the Python grader gave (empty 0/91, garbage 0/91, division by zero 0/91, early-exit `main` 1/91, constant 0 1/91, off-by-one mutant 1/91); `loop_forever` is `timeout` with reward 0 and leaves no process behind (the wall deadline kills the group).
* **[measured]** Cross-check: `scripts/crosscheck.py` grades, for each task, a table program holding Python's own answers for every case against the cancho oracle: 34 of 34 agree. Watched failing once: changing `o_popcount` to `n % 3` makes it report `DISAGREE popcount` (3 of 24), and restoring it agrees.
* **[measured]** Speed: about 0.9 s a grading (the Python grader took 8 s), 34 references in 8.5 s with 4 in parallel, on the debug compiler. The earlier figure was dominated by Python and `sh` start-up, not the compiler.
* **Correction:** `ulimit -t 20` did **not** stop a runaway program in 20 s on this macOS (44 s of CPU were used before the 60 s wall deadline fired). The wall deadline is the limit that works; the CPU limit is not claimed. The memory limit is still unmeasured.
* **Python left in the package:** `scripts/crosscheck.py` and `scripts/oracles_py.py` only (comparison helpers). No Python builds, grades or trains.
* **Not built:** `rl prompt` (print a task as a prompt for the policy), grid expansion in `task.spec` (cases are listed one per line, as the Python version generated them), the split rule in cancho (FNV-1a is decided, not coded), the other 166 tasks, and every later milestone. Dependencies on cancho-tools and cancho-stats are not taken yet.
* **A process slip, recorded:** an unnecessary `git rm --cached -r .` staged the deletion of three tracked files; `git reset` restored the index, nothing was committed.

## 16. `rl prompt`, `rl split` and the sampling script (2026-11-04)

* **[measured]** `rl split TASKDIR` (FNV-1a 32 bit over the task name, mod 4 == 0 held out) gives 22 train and 12 held out; the same rule in Python (a comparison, in the gate) names the same 12 tasks. The 32-bit form is used because int overflow is an error in cancho, so a 64-bit FNV product cannot be computed without reducing it.
* **[measured]** `rl prompt PRIMER TASKDIR` prints `prompts/primer.md`, the signature, the description, the examples and the reply instruction; the gate checks that no prompt contains a `case:` line.
* **[unverified]** `scripts/sample.sh MODEL K OUTDIR` (mlx_lm as the model runner, the code block cut out with awk, each sample graded) was written and **not run**: an M8 training job (`m8_train.py`) held the GPU, and the working rule is one GPU job at a time. Whether `mlx_lm.generate --prompt` applies the chat template, and what a 1.5B model's output looks like, are unknown until it runs. The base pass rate of R0(b) is therefore still unmeasured.
* **Expectation, stated before the run:** a base Qwen2.5 has never seen cancho, so with this primer the pass rate may be near 0 on the harder tasks. That is the "no signal" risk of section 7 and the reason to measure before writing 166 more tasks.

## 17. First base-model pass rate (2026-11-05)

* **Corrected expectation (section 16 said near 0):** Qwen2.5-1.5B-Instruct, primer v1, temperature 0.8, 600 tokens, 8 samples on each of the 22 train tasks (176 samples), graded by `rl grade`, compiler `8812bd5`, `mlx_lm.generate` on the M-series GPU (no other GPU job was running): **30 of 176 samples solved (17%)**; 48 built and ran, 128 (73%) did not build. `mlx_lm.generate --prompt` applies the chat template (the replies are one clean fenced block).
* **Per task [measured]:** 11 of 22 tasks have a solve rate in the R0(b) window (above 0 and at most 0.7: abs_diff, digit_sum, fib, fizzbuzz_code, floor_div, hamming_bits, is_prime, max3, mod_floor, pow_int, round_up_to); `is_even` is solved 8/8; 10 tasks are 0/8 (bit_length, count_digits, count_divisors, days_in_month, digit_sum_base, is_palindrome_num, is_perfect_square, popcount, sum_proper_divisors, sum_squares_to), eight of them with 8 build errors. So the signal exists (the "no signal" risk of section 7 did not materialise on this model) but it is thin: the median task is 0.
* **What the build errors are [measured]:** 63 of the 128 are ``expected an expression, found `=` `` (the model writes `x += 1`, `n /= 10`, which cancho does not have), 16 ``found `[` ``, 8 a missing `;`, 6 `?`, 4 assigning to an immutable parameter, and `abs` is not a function. The primer did not say any of this. That is a prompt defect, not a model one: the reward for these samples is 0 for a reason the model could be told.
* **Consequence:** primer v2 states the missing rules (no compound assignment, no `abs`/`min`/`max` builtins, parameters are immutable). The v1 numbers above stay as the baseline; the v2 run is reported below it, with the same seeds. Not yet shown: 8 samples is a wide interval per task (the cancho-stats bootstrap is not used yet), the held-out tasks were not sampled, and a single model.

**Primer v2 result [measured, same model, seeds and tasks]:** **28 of 176 solved (16%)** against v1's 30 (17%); 121 build errors against 128; ``found `=` `` fell from 63 to 47. That is inside the noise of 8 samples a task: **the one-line rule did not fix the habit**, a 1.5B model keeps writing `+=` after being told not to. Solve counts move task to task (sum_squares_to 0 to 4, round_up_to 3 to 0), which is what sampling noise looks like. **Conclusions:** (1) R0(b) holds as measured: about 16 to 17% of samples solve, 11 of 22 tasks sit in the 10 to 70% window, and 10 tasks are at 0; (2) the dominant failure is syntax the model brings from other languages, which is the thing a policy-gradient step can learn and a longer prompt did not; (3) the primer stays at v2 (it is not worse) but no more time goes into wording it; (4) the next measurements are the held-out tasks (12) and the 7B/0.5B for the size dependence, each a separate run. The sample directories are in `work/` (ignored by git); the results are the counts above.

## 18. Held-out base rate, and 13 more tasks (2026-11-05)

* **[measured] Held-out base rate:** Qwen2.5-1.5B-Instruct, primer v2, 8 samples on each of the 12 held-out tasks of the 34-task split (96 samples): **17 solved (18%)**; 59 build errors, 35 built and ran, 2 timeouts (a candidate that looped: the wall deadline fired, reward by status `timeout`). Per task: sign 7/8, triangle_kind 2, ceil_div 2, factorial 2, and 1 each on is_power_of_two, collatz_steps, reverse_digits, cube_root_floor; 0 on median3, digital_root, binomial, sum_to. That is the same rate as the train tasks (16 to 17%), so the split is not easier or harder by construction, which is the only thing this checks. 4 of 12 held-out tasks are at 0.
* **13 tasks added (47 in all):** gcd, lcm, clamp, is_leap_year, min3, sum_odd_to, is_odd, sum_range, digit_product, max_digit, sum_multiples, trailing_zeros_fact, abs_val. Each has an oracle written differently from its reference (closed form against loop, recursion against loop). The split moves with the task set (16 held out, 31 train); the gate used to compare against a fixed list and now compares against the same FNV-1a rule written independently in Python (a comparison helper), and the comparison was watched failing once with the rule broken. The 13 are not yet sampled; the 34-task numbers above are not changed by them. Still short of 200 by 153.

* **[measured] The 13 new tasks sampled** (same model, primer v2, 8 samples each, 104 samples): **40 solved (38%)**, 54 build errors, 50 built, no timeouts. Per task: gcd 7, abs_val 7, clamp 7, is_leap_year 6, sum_odd_to 4, min3 4, lcm 2, sum_multiples 1, is_odd 1, sum_range 1, and 0 for trailing_zeros_fact, max_digit, digit_product. These tasks are easier than the first 34 (38% against 17%), so the pooled rate over 47 tasks is (30 + 40) / (176 + 104), about 25% on a mixed split; the first-34 numbers stay the ones to compare with. `is_odd` at 1/8 is the model writing `n % 2 == 1`, which is wrong for negative n, since `%` keeps the sign of the left side: the task checks something the primer says and the model ignores. Over all 47 tasks, using each task's latest 8 samples (primer v2): 16 are at 0, 25 are in the R0(b) window (1 to 5 of 8, i.e. 12.5% to 62.5%) and 6 are at 6 or more of 8. 8 samples remain a wide interval per task.

## 19. Batch 3: 14 more tasks (61 in all), and what they show (2026-11-05)

* **Tasks added:** count_primes_upto, is_triangle_number, trailing_zero_bits, lowest_set_bit, sum_digits_squared, next_power_of_two, is_perfect_number, count_digit_occurrences, int_sqrt, tribonacci, catalan, square_sum_diff, leap_years_between, day_of_year. All need a loop or a recursion; oracles differ from references in method. Split now 18 held out, 43 train. Gate passes. 139 short of 200.
* **[measured] Base rate on this batch** (Qwen2.5-1.5B-Instruct, primer v2, 8 samples each, 112 samples): **5 solved (4.5%)**, 101 build errors (90%), 10 built, 1 timeout. Zero for 11 of the 14 tasks (1 each for is_perfect_number, lowest_set_bit, count_primes_upto; 2 for int_sqrt). The error mix is the one of section 17: 37 of 101 ``found `=` `` (compound assignment), 15 a missing `;`, 10 ``found `[` `` (array literals, `for` loops), 6 assigning to a parameter. The one sample read (`tribonacci`) is a `for _ in 0..n` loop returning `[a, b, c]`: Python-shaped code.
* **What this changes:** the batches differ by an order of magnitude in base rate (first 34: 17%; the 13 of section 18: 38%, mostly branch-only; these 14, all loops: 4.5%). Over all 61 tasks, latest 8 samples each: **90 of 488 (18%)**; 26 tasks at 0, 29 in the R0(b) window (1 to 5 of 8), 6 at 6 or more. Loop-using tasks are where the model fails on syntax before it can fail on logic, so for a policy-gradient step they are the harder and the more informative half; the all-zero tasks give no gradient until some sample builds. Nothing here says RL will fix it (R1 measures that); it says the set is not uniformly easy, and that a held-out rate must be reported per kind (branch-only, loop) and not only pooled.
* **Not done / caveat:** "branch-only" and "loop" were a label I applied by reading the references, not a field in `task.spec`, and no tool computed a per-kind number. **Done in section 20 (2026-11-05).** 8 samples a task is still a wide interval.

## 20. The `kind` field and `rl report` (2026-11-05)

* **`kind:` in `task.spec`**, `branch` or `loop`, on all 61 tasks: `loop` when the reference solution has a `while` or calls itself, otherwise `branch`. It is a mechanical rule about the reference, not a judgement of difficulty (a branch-only task can be hard and a loop task easy); the gate recomputes it from `reference.cho` with `grep` and fails if a label disagrees (watched failing once, with `gcd` relabelled). 18 tasks are `branch`, 43 `loop`.
* **`rl report TASKDIR RESULTS...`** (cancho, `lib/rl/report.cho`) reads the `results.jsonl` files `rl grade` wrote and prints one JSON line per group (branch/train, branch/heldout, loop/train, loop/heldout, all): tasks, samples, solved, rate, and the tasks at zero, in the window (rate above 0 and at most 0.7) and above it. A task is a maximal run of lines with the same id, so a task named in two files counts twice; each task's kind comes from its `task.spec` and its side from the split rule (moved to `lib/rl/side.cho`, shared with `rl split`). Refusals: `rl.usage`, `rl.input` (a results file cannot be read), `rl.task` (a task in the results has no readable spec or no valid kind). The gate runs it on `probes/report_fixture.jsonl`, whose counts were worked out by hand and which includes a `detail` holding an escaped `"solved":true` that must not count, and checks the three refusals.
* **[measured] The base rate by kind** (Qwen2.5-1.5B-Instruct, primer v2, 8 samples a task; the four runs of sections 17 to 19, compiler `8812bd5`, `rl report tasks work/s2..s5/results.jsonl`):

| group | tasks | samples | solved | rate | at 0 | window | above |
|---|---|---|---|---|---|---|---|
| branch / train | 10 | 80 | 25 | 31% | 2 | 6 | 2 |
| branch / held out | 8 | 64 | 28 | 44% | 2 | 3 | 3 |
| loop / train | 33 | 264 | 30 | 11% | 18 | 14 | 1 |
| loop / held out | 10 | 80 | 7 | 8.8% | 4 | 6 | 0 |
| all | 61 | 488 | 90 | 18% | 26 | 29 | 6 |

  The totals equal the earlier hand counts (90 of 488; 26, 29, 6). **Branch tasks sit at about 37% and loop tasks at about 11%**, and the held-out side is not easier than the train side within a kind (loop 8.8% against 11%; branch held out is higher, 44% against 31%, on 8 and 10 tasks, which is inside the noise of 8 samples). So the pooled 18% is a mix of two populations, and a held-out curve (R1) is to be reported by kind. Half of the loop/train tasks (18 of 33) are at 0 and give a policy-gradient step nothing until a sample builds.
* **Not done at the time (intervals: done in section 22):** an interval on any rate; a kind field for the 13 branch tasks that differ in difficulty; the held-out side has only 18 tasks, so a per-kind held-out number is a handful of tasks.

## 21. Batch 4: 19 tasks aimed at the window (80 in all), 2026-11-05

* **Tasks added:** 11 `branch` (max4, is_between, sign_product, quadrant, grade_code, ticket_price, is_valid_triangle, round_to_ten, cmp3, hours_between, bulk_total) and 8 short `loop` (sum_evens_to, count_multiples, count_halvings, sum_cubes_to, count_even_digits, min_digit, is_sorted_digits, steps_to_zero). Written after section 20 showed that 22 of the 43 loop tasks were at 0, to put more tasks where a sample can build and solve. The gate caught two of my own errors before sampling: a `bulk_total` rule that made the oracle and reference disagree (fixed in the task's description: the discount rounds down) and a `min_digit` reference that answered 9 for 0. Split: 23 held out, 57 train. 120 short of 200.
* **[measured] Batch 4** (Qwen2.5-1.5B-Instruct, primer v2, 8 samples a task, `rl report`): 58 of 152 solved (38%); 3 tasks at 0 (is_sorted_digits, count_even_digits, count_halvings), 13 in the window, 3 above it. Branch tasks 47 of 88 (53%), loop tasks 11 of 64 (17%). The aim worked (13 of 19 in the window against 29 of 61 before), at the price of an easier set.
* **[measured] All 80 tasks** (runs s2 to s6): 148 of 640 (23%); 29 at 0, 42 in the window, 9 above.

| group | tasks | samples | solved | rate | at 0 | window | above |
|---|---|---|---|---|---|---|---|
| branch / train | 17 | 136 | 56 | 41% | 2 | 11 | 4 |
| branch / held out | 12 | 96 | 44 | 46% | 2 | 6 | 4 |
| loop / train | 40 | 320 | 41 | 13% | 20 | 19 | 1 |
| loop / held out | 11 | 88 | 7 | 8.0% | 5 | 6 | 0 |

* **Reading:** the loop/held-out side is the thin one (11 tasks, 7 solved samples of 88): any curve on it is a few tasks and needs the interval from cancho-stats before it means anything. The set is now easier than a real coding eval by construction (small integer functions the author could write and an oracle could check); what it tests is whether a policy-gradient step can move a 1.5B model from Python-shaped to cancho-shaped code on such functions, not general coding.

## 22. The sibling tools, wired (2026-11-05)

* **What is used, pinned by commit** (`scripts/tools.sh` clones each repository at the commit and builds it into `work/tools/`): `stats` from cancho-stats `fbb34c8` (`stats ci boot`); `tally` and `hash` from cancho-tools `3399bd7`. Both repositories pin an older compiler (`de4e52f`) than this one (`5a5dd1f` here, `8812bd5` in `cancho.toml`), so the build passes `--ignore-compiler-rev`; they built and ran, and the checks below are on their output, not on that flag. `rl` itself stays dependency-free: the tools are programs `scripts/` calls, in the way section 14 allows for other frameworks as comparisons, and nothing in `lib/` or `tools/` imports them.
* **`rl tasks TASKDIR RESULTS...`** (cancho) prints one CSV row per task, `task,kind,side,samples,solved,rate`, the input `stats` reads. `scripts/intervals.sh RESULTS...` turns it into a rate with a 95% interval per group (`stats ci boot --statistic mean --seed 1 --replicates 4000`), then the status counts (`tally --field 16 --delim '"'`, which counts the `status` value of each `rl grade` line; it depends on the field order `rl grade` writes, fixed in `tools/rl/main.cho`) and the sha256 of each results file (`hash`).
* **The interval's unit is the task**, not the sample: the eight samples of one task are not independent draws of "the model's success", so the bootstrap resamples tasks and the statistic is the mean over tasks of the per-task solve rate. What it covers: sampling noise of 8 samples and the spread between tasks. What it does not: the tasks are hand-written, not a random draw from some population of coding tasks, so the interval is about *these* tasks, and says nothing about other problems.
* **[measured] The base rate with intervals** (Qwen2.5-1.5B-Instruct, primer v2, runs s2 to s6, 640 samples; results sha256 in the table's footer):

| group | tasks | mean rate | 95% interval |
|---|---|---|---|
| all | 80 | 23.1% | 17.3 to 29.7% |
| branch / train | 17 | 41.2% | 25.7 to 58.1% |
| branch / held out | 12 | 45.8% | 27.1 to 64.6% |
| loop / train | 40 | 12.8% | 7.5 to 19.1% |
| loop / held out | 11 | 8.0% | 3.4 to 12.5% |

  Statuses over the 640 samples: 414 build errors, 221 built and ran, 5 timeouts. Results files: s2 `a449c149`, s3 `90994b20`, s4 `0b2dd7fc`, s5 `ebbb5b20`, s6 `fe771636` (first eight hex digits of the sha256 of each). The held-out branch and train intervals overlap almost entirely (the split is not easier on one side), and loop held out is below branch held out with no overlap: the difference between kinds is real at this sample size; any difference between the train and held-out sides of one kind is not.
* **Checks** (`GATE_TOOLS=1 scripts/gate.sh`, needs `scripts/tools.sh` first): the interval's estimate equals the mean of the rate column computed with `awk` (watched failing with the wrong column), and four equal rates give an interval of one point. The `rl tasks` fixture check is part of the normal gate.
* **cancho-tools `run` was looked at and not adopted.** It runs a program with exact arguments, a fixed environment, a deadline and an output cap, and kills the child at the deadline; its own document says it does not make a process group (no `setsid`, section 3.6 there), and the grader's `run_test` already does the deadline, the output cap and a kill of the whole group (the compiler's children too), so `run` would be weaker for this use. Neither has a memory limit (the unmeasured item of section 15 stays).
* **Not done:** the held-out curve over training (R1) is the first user of these intervals; `stats` could also compare two runs (`resample perm`) once there are two; the other cancho-tools (`write`, `jsonq`, `peek`) have no use yet.

## 23. Batch 5: 11 more tasks, 91 in all (2026-11-05)

* **[measured] 11 new tasks** (bmi_class, clamp_percent, fib_even_sum, is_even_digit_sum, is_palindrome_number, is_pythagorean, power, reverse_number, shipping_cost, spread, sum_divisors), run s7, same model, primer v2, 8 samples each: 23 of 88 solved (26%); 3 tasks at 0 (is_palindrome_number, power, sum_divisors), 8 in the 10 to 70% window, none above.
* **By group:** branch/train 3 tasks 46%; branch/held out 2 tasks 44%; loop/train 5 tasks 7.5%; loop/held out 1 task 25%. These are as thin as they look; the intervals of section 22 are not recomputed for 91 tasks until the set is larger.
* **A slip, corrected:** the first draft of this batch had 20 tasks, and nine reused the names of existing tasks (`sign`, `factorial`, `digit_sum`, `is_prime`, `count_divisors`, `days_in_month`, `fizzbuzz_code`, `median3`, `collatz_steps`), overwriting them in the working tree. `git checkout -- tasks` restored them before any commit; the 11 above are the tasks whose names were new. `scripts/mk.sh` (scratch helper) should refuse an existing directory; the loader does not check for duplicate names because directories cannot collide.
* **Still short of 200:** 109 tasks. Pooled over all 91 tasks the base rate is 171 of 728 (23.5%).

## 24. Batch 6: 13 loop tasks, 104 in all (2026-11-05)

* **[measured] 13 new tasks, all loop** (alt_digit_sum, count_odd_digits, count_squares_upto, count_twos, count_zero_digits, decimal_trailing_zeros, doublings_to, first_digit, is_harshad, largest_pow2_le, sum_3_or_5, sum_odd_digits, triangular_index), run s8, same model and primer, 8 samples each: 11 of 104 solved (10.6%). Six tasks are at 0 (alt_digit_sum, count_twos, count_zero_digits, doublings_to, is_harshad, largest_pow2_le), seven are in the window, none above.
* **Reading:** the loop side stays low (loop/train 10 of 88, 11%; loop/held out 1 of 16), as batches 1 to 5 predicted; the written intent of this batch, simple digit and counter loops, did not raise it. Six of 13 at 0 means these tasks add little training signal for the base model; they stay in the set because the gate and the held-out side need them, and because RL starts from a policy that may solve them after a few steps. Only 2 of the 13 fell on the held-out side.
* **Corrected in passing:** sum_3_or_5's cases ran to 1000000 although its domain is 1000, which overflowed the recursive oracle; the cases now stop at the domain (the gate caught it before commit).
* **Pooled:** 104 tasks, 182 of 832 samples (21.9%); 38 tasks at 0 (29 + 3 + 6). Still 96 short of 200.

## 25. The memory limit, measured (2026-11-05)

* **[measured] Runaway recursion** (`probes/deep_recursion.cho`: `fib` calls itself forever): graded in 0.7 s of wall time with a peak of 36 MB resident, status `ok`, 0 passed: the stack overflow ends the program (a trap per case), the grader reports reward 0. Nothing grows without bound.
* **[measured] Heap use** (`probes/heap_grab.cho`: `fib` declared `[heap]`): refused at build time, `declares heap but never performs it`; and a candidate that did perform it would need a `Heap` argument that the test (`fib(n)` with plain ints) does not give it. A candidate's effect row is `[]`, so it cannot allocate on the heap, open a file or reach the network by language rule, not by a limit.
* **Reading:** the memory the grader's children can use is bounded by the stack size and the compiler's own working set (36 MB here), not by an `RLIMIT`. This closes the "[unknown] memory limit" of section 14 for the task family of this set (integer functions). It does **not** cover a task family whose candidates take a heap or an effect: those need a real memory limit before they are graded, and the macOS CPU limit (`ulimit -t` ineffective, section 14) is still open; the wall deadline is what works.
* **Gate:** both probes are in `scripts/gate.sh` (`deep_recursion` ok/0, `heap_grab` build_error/0).

## 27. R1: the torch/peft reference run (measured, 2026-11-05)

* **What ran** (`scripts/r1_grpo.py`, torch 2.12 and peft 0.21 on MPS, a comparison helper; rewards from `rl grade`): GRPO with LoRA (rank 16, alpha 32, q/k/v/o), Qwen2.5-1.5B-Instruct in bf16, primer v2 with the chat template, 40 iterations of 4 tasks x 8 samples, temperature 0.8, 400 new tokens, group-normalised advantages (a group with equal rewards contributes nothing), token-mean loss over the completion, one update per batch (so the policy-gradient loss is exact, no clipping and no KL term), AdamW 1e-4, gradient clip 1. Training tasks: the 44 train-side tasks the base model solved at least once in the s1 to s8 runs; evaluation: all 28 held-out tasks, 4 samples each, every 10 iterations. Seeds 1 and 2. Logs: `docs/r1/seed1.jsonl`, `docs/r1/seed2.jsonl`. Wall time: 132 and 160 minutes of training steps plus 17 and 14 of evaluation.
* **[measured] The held-out solve rate** (mean over the 28 tasks of the per-task rate, same sampler at every point):

| step | seed 1 | seed 2 |
|---|---|---|
| 0 (base) | 10.7% | 7.1% |
| 10 | 23.2% | 34.8% |
| 20 | 40.2% | 43.8% |
| 30 | 40.2% | 34.8% |
| 40 | 38.4% | 48.2% |

* **The exit criterion of R1** (above the base by more than the spread of two seeds): the seeds differ by 9.8 points at step 40 (38.4 and 48.2); the rise over the base is 27.7 points (seed 1) and 41.1 points (seed 2). Per-task, no held-out task got worse in either seed (seed 1: 13 up, 15 unchanged; seed 2: 18 up, 10 unchanged). Bootstrap over the 28 tasks (cancho-stats, 95%, seed 1, 4000 replicates) of the mean per-task rise: seed 1 27.7 points [15.2, 42.0]; seed 2 41.1 points [27.7, 56.3]. **R1's exit is met**, with the caveats below.
* **Caveats, so the number is not read as more than it is:** (1) two seeds, so "the spread of two seeds" is itself a rough estimate; the base differs between the seeds by 3.6 points on identical weights, which is sampling noise at 4 samples per task; (2) the curve rises over the first 20 iterations and then moves within about 10 points up and down, so "after 40 iterations" is not a converged figure; (3) the held-out tasks are 28 hand-written integer functions of the same family as the training tasks, so this says the reward trains a model on this family, not that the model got better at cancho in general; (4) training tasks were chosen because the base solved them at least once, which is the choice the zero-signal tasks forced, and it is a property of the training set, not the held-out one; (5) the trained outputs were not checked against the hacking probes' shapes (an `if n == K` special case would score on a case that hidden cases do not repeat, but the held-out cases do contain such values); that check is still to do before a curve is called "learning to program".
* **What this gives R2 to R4:** the numbers to equal: the held-out curve of two seeds, 130 to 160 training minutes per 40 iterations on this machine, and the per-iteration breakdown in the logs (`gen_secs` against `secs`).

## 26. The goal is a pure-cancho loop: what exists, what is missing, where each piece goes (2026-11-05)

* **Direction (the user's, 2026-11-05):** training must be in cancho. The library is pure cancho; **cancho-gpu and cancho-opt are used as they are; whatever is missing is added to cancho-rl, cancho-gpu or cancho-opt** (not to Python scripts). The R1 torch run (`scripts/r1_grpo.py`) stays what the design always said it was: the oracle the cancho loop is compared with, never a dependency.
* **[read] What cancho-gpu has** (file names and `docs/resident.md`, nothing run for this section): the device side in cancho (`.chx` kernels for a Qwen layer and its backward pass, the cross-entropy over 151,936 columns in three kernels `ce_stats`, `ce_comb`, `ce_grad`, AdamW kernels `adamw_*.chx`, LoRA products `gemm_lora.chx` and `dx_lora.chx`); a session program in cancho (`session/main.cho`: kernels compiled and weights resident once, then one request line on standard input per step, one answer line on standard output); `cancho-gpu-run` (a Qwen2 checkpoint, tokenizer and sampler, in cancho); a measured LoRA step on Qwen2.5-1.5B (section 23 there: 28.0 GB peak, 2,460 ms for the step).
* **[read] What it does not have in cancho:** the orchestration around the session is Python in `examples/qwen/` (`qwen_session.py` writes the session file, `convert.py` the f16 weights, `qwen_train.py` and `m8_train.py` drive a run, `data.py` and `m8_*.py` make batches). A loop that is "pure cancho" has to replace these, so the first cancho-gpu change is a session writer and a driver in cancho, not a new kernel.
* **[read] What cancho-opt is:** numerical optimisation as a command line (Nelder-Mead, BFGS, SPSA), checked against scipy and Qiskit's SPSA. It is not part of a language-model policy-gradient step. It is the right tool for the *control* instance (section 4b): a gradient-free tuner of the AFM twin's controller gains is the baseline any learned policy there must beat, and it needs no new code. [derived]
* **The pieces, and where they go** (each ends at a number, as the milestones do):

| piece | needed for | where | state |
|---|---|---|---|
| weighted-loss row weights (advantage on completion tokens, 0 on the prompt) | R2 | cancho-gpu: `ce_grad.chx` contract, or a row-weight input to the session | **[unknown]**: the kernel's inputs are to be read before anything is written |
| the session writer for Qwen2.5-1.5B + LoRA, in cancho | R2 | cancho-gpu (replaces `qwen_session.py`, `convert.py`) | not started |
| adapters out of the session and back (a `checkpoint` of the LoRA weights between iterations) | R3, R4 | cancho-gpu (`save` / `checkpoint` exist, section 19 there) | **[read]** exists; the round trip into a decoder is **[unknown]** |
| batched sampling with fresh adapters (a decoder that takes the adapters; temperature sampling per row) | R3 | cancho-gpu `cancho-gpu-run`, extended | **[unknown]**: speed on 1.5B not measured; section 6 of this design expects rollouts to dominate |
| the loop: tasks, rollouts, `rl grade`, advantages, the step, the held-out evaluation, in one cancho program | R4 | **cancho-rl** (`lib/rl/loop`, `lib/rl/estimator`) | grading, split and report exist; the rest not started |
| a controller-gains baseline | control instance | cancho-opt as it is | needs the AFM environment first |

* **Order, so that every step is checkable against R1:** (1) read the weighted-loss contract (a document, no code); (2) R2: the loss and adapter gradients of one fixed batch equal torch's, using the R1 script's batch; (3) cancho `advantage` and `objective` in cancho-rl, tested against the same numbers; (4) R3 rollouts; (5) R4 the loop, with the held-out curve compared with R1's two seeds. R1's second seed finishes first, because R2 to R4 are compared with it.
* **What would change this plan:** if the batched decoder (R3) is too slow on 1.5B to make a 40-iteration run practical, rollouts can use the existing `cancho-gpu-run` with a smaller group while the step stays on the session, and the report says so; if the session cannot take a row weight without a kernel change, that change is made in cancho-gpu, with its own gate, before R2.

## 28. R2, step 1: the weighted-loss contract, read (2026-11-05)

Read from `cancho-gpu/examples/qwen/ce_grad.chx` and `qwen_train.py` (commit `b5dd6a5`); nothing run.

* **[read] The kernel already takes a row weight.** `ce_grad` computes `dl[i, :] = (softmax(logits[i]) - onehot(target[i])) * wt[i]` as f16 for each row `i` (one row per token position of the batch), where `wt` is an `f32[r, 1]` input. In the training session `wt` is the resident file `wscale` that the session writer fills on the host: `wcount * loss_scale`, with `wcount` 1 for a position that has a next token and 0 for the last position of a sequence (`qwen_session.py`/`qwen_train.py`: `S.put(p("wscale"), wcount * loss_scale)`).
* **[derived] So the policy-gradient loss needs no kernel change.** Put `wt[i] = loss_scale * A_g * m_i` where `A_g` is the advantage of the completion the position belongs to and `m_i` is 1 on the completion's tokens and 0 on the prompt tokens: the row's gradient is then `-d/dlogits` of `A_g * log pi(token)` (the sign convention to be checked against torch, as R2's gate does). This is the same loss as `scripts/r1_grpo.py`'s token-mean loss, up to the normalisation: the optimiser divides by the number of *counted* positions (`qwen_train.py`: "the optimiser divides it and the number of counted positions out"), which must be the number of completion tokens used, not all positions. [derived, to be tested in R2]
* **[derived] Two things to watch.** (1) The gradient is stored as f16 with `loss_scale` 16 by default: advantages are of order 1 and signed, so a range check like the one in `range_check.py` is needed with the advantage folded in. (2) The kernel's weight is **per position, not per sequence**, which is what is wanted; sequences in a batch are `nb` rows of `t` = 512 positions each, and `t` must be a multiple of 64 (resident.md section 20), so a prompt of about 700 tokens plus a completion needs the longer `t`, which section 20 says was only run at 512. **[unknown]** whether `t` = 1024 fits and fits in time: this is the first thing to measure, because the primer prompt alone is longer than 512 tokens.
* **[read] The weight is not an input per request.** `wscale` and the batch (`x0h`, `tgt`) are tables indexed by step, written when the session file is written (`tab(..., nsteps)`); a request is a count of steps. A policy-gradient iteration needs a new batch and new weights each iteration, from a policy that has just changed. Two ways, both in cancho-gpu: (a) a session per iteration, started from the previous adapters and optimiser state (`state`, `first_step` and `save_state` exist for continuing a run, section 19 there), at the cost of loading the 1.5B weights again each time (**[unknown]**: seconds); (b) an `input` directive that carries a tensor (today `input` carries numbers), so one resident session takes a new batch per request. (b) is the right one and a change in cancho-gpu; (a) is what exists, and R2 can use it because R2 is one fixed batch.
* **[unknown] and next:** the cost of (a) per iteration; `t` = 1024; whether the session writer (Python today) can be replaced by cancho without changing a byte of the session file (the test is to write the same file from both and compare). The last is the first cancho code of R2.

## 29. R2, step 2: does a policy-gradient sequence fit, and at what cost (measured, 2026-11-06)

Section 28 left `t` = 1024 as the first unknown. Measured here; nothing about the weighted gradient itself (that is still step 3).

* **[measured] The sequences are longer than 512.** The 104 tasks' prompts with `prompts/primer.md` and the Qwen chat template are **623 to 725 tokens (median 654)** (`rl prompt` and the tokenizer of Qwen2.5-1.5B-Instruct). R1's completions run up to 400 new tokens, so a sequence is up to 1,125 tokens: `t` must be **1,152** (a multiple of 64), not 1,024. 1,024 would truncate the longest.
* **[measured] It fits and runs.** Qwen2.5-1.5B (converted f16 weights, LoRA rank 16 on q/k/v/o and the MLP, the `qwen_train.py` session, Metal, `/usr/bin/time -l`, median of three requests of one step after two warm-up requests; random tokens and adapters, so the loss (about 13) means nothing: this is time and memory only):

| batch (nb x t) | ms a step | peak footprint | first request (compiles) |
|---|---|---|---|
| 1 x 1,024 | 960 | 9.72 GB | 6.7 s |
| 4 x 1,024 | 2,969 | 26.07 GB | 8.3 s |
| 4 x 1,152 | 3,387 | 29.28 GB | 9.3 s |

  About 740 ms a sequence at 1,024 and 850 ms at 1,152. The machine has 64 GB; Metal's default limit is about 48 GB (resident.md 24.9), so 4 x 1,152 leaves headroom and 8 x 1,152 (about 55 GB by the same slope **[estimate, not run]**) does not fit without the lean step.
* **[estimate] What an R1-sized iteration costs in the training step.** 32 completions (4 tasks x 8) is 8 requests of 4 x 1,152: about **27 s** of forward, backward and update. R1's 132 to 160 minutes for 40 iterations (198 to 240 s each) include generation and grading; the split is in the logs (`gen_secs` against `secs`), and it is **not comparable** until R3 measures batched sampling in cancho, which is the biggest unknown left. Whether 32 sequences in one session (one resident batch, one step) or 8 sessions of 4 is the better shape is open: the weights are one vector per session (cancho-gpu `docs/qsw.md` section 3).
* **[found, fixed] The Metal session runner did not build from the current cancho-gpu `main`.** `scripts/build-metal-session.sh` failed on `src/chat_w1.cho` (`import chat` is excluded from the file list but `chat_w1` was not). Fixed in [cancho-gpu#125](https://github.com/alpibrusl/cancho-gpu/pull/125) (draft): with it the runner builds, and a 1.5B step at 1 x 1,024 gives the same losses, digit for digit, as the 3 November runner (`cancho-gpu-q38`) that the table above was measured with, at 9.72 GB.
* **Next:** step 3, the weighted gradient against torch's on a real batch (completions and advantages from R1's logs), the sign convention first; then the f16 range of `weight x loss_scale x residual` with real advantages (the open item in cancho-gpu `docs/qsw.md` section 3).

## 30. R2, step 3: the weighted gradient equals torch's on a real batch (measured, 2026-11-06)

* **What was compared** (`scripts/r2_batch.py`, `scripts/r2_grad.py`; helpers, torch only as the oracle): a real batch, 4 sequences of the base Qwen2.5-1.5B-Instruct on R1's sampler (temperature 0.8, 400 new tokens, primer v2, chat template) for the pool task `ticket_price` (one solved sample in eight, rewards from `rl grade`), advantages group-normalised as in `r1_grpo.py`: **+2.474 for the solved completion and -0.353 for three failed ones**; 657-token prompts, completions of 134, 83, 186 and 125 tokens (**528 completion tokens**), padded to `t` = 1,152. Loss on both sides: `sum over completion tokens of A x CE / N`, `N` = 528 (what `r1_grpo.py` minimises). Torch: peft float32 on the CPU, adapters from `qwen_ref.init_lora` (rank 16, alpha 32, seven projections, B ~ N(0, 0.02^2) so every gradient is non-zero). cancho-gpu: the unchanged Qwen LoRA session on Metal with the weight `wt[i] = A x completion mask x loss_scale` written into the resident file `wscale` (loss scale 16), `split_grads` with `N` in place of the position count. **No kernel changed.**
* **[measured] Agreement.** 392 adapter matrices: **whole-gradient cosine 0.999952, norm ratio 1.00010**; median per-matrix cosine 0.99997 (median relative norm error 0.8%); smallest per-matrix cosine **0.9956** (layer 0 `k`'s B; next 0.9967, layer 0 `k`'s A, then layer 0 `q`), largest relative norm error 9.4% (the same matrix, whose gradient is the smallest, norm 9.4e-3). Above 0.995, the exit used for the unweighted check (cancho-gpu `docs/resident.md` section 21). **The sign is right**: the dot product of the two whole gradients is positive, so a step against this gradient raises the log-probability of the positively weighted completion's tokens and lowers the others'.
* **[measured] The f16 range**, the open item of section 28: the largest `|wt x loss_scale x (softmax - onehot)|` over the batch is **37.0** (the largest weight x scale is 39.6 for the +2.474 completion), against f16's maximum 65,504; with advantages of this size there is a factor of about 1,700 of headroom, so the loss scale does not need lowering. A group of 8 gives at most about +-2.5; larger groups give larger maxima (`(n-1)/sqrt(n)` for one success in `n`), still far from the limit. The underflow side is not characterised (the fraction of tiny entries I printed is dominated by the vocabulary's near-zero probabilities and says nothing; the agreement above is the evidence that nothing that matters underflows).
* **What this does not show.** One batch of four sequences and one draw of adapters (B random, not the R1 starting point of B = 0 where only B's gradient is non-zero); seven projections where R1 trains four; the reference is float32 on the CPU, not R1's bf16 on MPS; the first run used the Python writer's session with `wscale` overwritten; **the same check was then run with the session written by `qsw`** (`--no-train --grads --weights`, cancho-gpu#123, byte for byte the Python writer's in the gate) and gives the same numbers to the digit, so the weighted gradient now goes through the cancho writer (the check itself, which needs the 1.5B weights, a Metal runner and torch, is still outside the gate); a different weight per step and the advantage/objective code itself (a cancho-rl module that produces `wt` from rewards) are not here. The gradient is one step's; whether a trained policy follows is R4.
* **Next:** (1) the advantage and loss in cancho-rl, producing `wt` and the token file from rewards; (2) R3, batched sampling in cancho: the unknown that decides whether R4 is feasible in time.

## 31. R2, step 4: the advantage and the batch, in cancho (2026-11-06)

* **What it is.** `rl pack SAMPLES PREFIX NB T PAD` (`lib/rl/adv.cho`, `lib/rl/pack.cho`): samples in, one training batch out. The samples file is JSON lines, the samples of a prompt together: `{"group", "reward", "prompt": [ids], "completion": [ids]}`. Advantages are group-normalised over each maximal run of lines with the same `group` by `r1_grpo.py`'s rule: `(r - mean) / (std + 1e-4)`, `std` the unbiased (n - 1) one, and a group whose rewards are all equal, or that has one sample, gets 0. A sample whose advantage is 0 is dropped (R1 does the same). The kept samples are the rows of one `[NB, T]` batch (prompt, completion, then `PAD`); the rows after them are all `PAD` with weight 0. Outputs: `PREFIX.tokens.i32` (int32 little-endian) and `PREFIX.weights.f64` (binary64 little-endian), which are `qsw write --tokens` and `--weights`. Nothing is written when no sample is kept (the caller skips the update, as R1 does with `if seqs`).
* **The weight, and the normalisation (the part that is easy to get wrong).** The weight of the position `i` of a row, whose target is the token `i + 1`, is the sample's advantage when that token is a completion token, else 0, **times `NB (T - 1) / N`**, `N` the completion tokens kept. Reason **[read]**: cancho-gpu's optimiser divides the gradient by the constant `NB (T - 1) loss_scale` written into the session (cancho-gpu `docs/qsw.md` section 3), not by the number of weighted positions; scaling the weights by `NB (T - 1) / N` makes the update the mean over the `N` completion tokens, which is what `r1_grpo.py` minimises. (Section 30's check divided by `N` itself with `split_grads`; this is the same thing done on the weights, so a real update needs no host-side division.) Adam is nearly invariant to the scale, its epsilon is not, which is why the scale is explicit and not left to chance.
* **[measured] Checks** (`scripts/pack_check.py`, in the gate; numpy is the independent computation, a comparison helper): tokens equal byte for byte and weights to 1e-12 relative (measured 1.7e-16) on random samples in six groups (mixed rewards, an all-equal group, a group of one, a group split in two runs); the summary counts; **kept 0 writes nothing**; 480 samples of 11 tokens in 60 groups; 4 samples of 1,100 tokens at `T` = 1,152; eight refusals, each a rule (`rl.pack.input`, `.sample`, `.overflow`, `.long`, `.write`, `rl.usage`). **Four mutants, each killed** (epsilon 1e-3, the biased standard deviation, the mask shifted by one, the missing `NB (T - 1)` factor). On section 30's real batch (rewards 0, 1, 0, 0 on its four sequences) the tokens come back equal to the generated ones and the weights equal `A NB (T - 1) / N` with `N` = 528.
* **A trap found and fixed on the way.** The first version kept its working arrays in a `region`, which holds 64 KiB in all, and trapped on the first real batch (lines of 7 KB); they are `box_slice` on the heap now, and the long-line case above is the test. No input reaches a trap is the rule of this repository's tools.
* **What this does not do, said so it is not read as done.** (1) **One batch is one optimiser step.** `NB` rows at a time, and R1's iteration is 32 completions: 8 sessions of 4 would be 8 updates, not R1's one update over 32. The options are all in cancho-gpu: gradient accumulation across requests, or `NB` = 32 in one session (about 55 GB at `T` = 1,152, over Metal's limit without the lean step **[estimate, section 29]**), or a different iteration shape (4 sequences an update, a measured change from R1, to be compared in R4). `rl pack` refuses more kept samples than rows (`rl.pack.overflow`) instead of choosing. (2) **Run on the GPU, [measured] 2026-11-06:** `rl pack` on section 30's four sequences with rewards 0, 1, 0, 0 (advantages -0.4999, +1.4997, -0.4999, -0.4999), its two files given unchanged to `qsw write --no-train --grads --weights` and the Metal runner, with the session's own constant divisor `NB (T - 1) loss_scale` (no host-side division by `N`), against peft float32 minimising `sum A CE / N`: **whole-gradient cosine 0.999952, norm ratio 1.00026**, smallest per-matrix cosine 0.9961, largest relative error 8.8%, sign right (`scripts/r2_grad.py PREFIX --nb 4 --t 1152`). That is the normalisation claim above, tested: the scale in the weights is the right one. One batch, one adapter draw, as in section 30. (3) The sampler that produces the samples file (R3) does not exist; the file's format is fixed here so it can be written to it. (4) The objective is the plain policy gradient of R1 (one update a batch, no clipping, no KL); a ratio and a clip need the old log-probabilities in the samples file and are not here.

## 32. R2, step 5: one update from several micro-batches (2026-11-06)

The problem of section 31: R1 makes **one** AdamW update over the 32 completions of an iteration, a session holds `NB` rows (4 at `T` = 1,152 is 29 GB; 8 would not fit), and a session step is one update. The answer measured here needs no kernel and no new directive.

* **[read, then measured] Two things the session already has.** (1) `table P.PARAM FILE S`: a resident file of `S` blocks, repetition `j` reading block `j mod S` (cancho-gpu `docs/resident.md` section 17) is how the batch itself (`x0h`, `tgt`) varies by step; `wscale` can be one too. (2) `checkpoint` saves the gradient outputs of the last step on request. **[measured]** `scripts/r2_accum.py`: two steps of one Metal session, the second batch the first with its rows reversed (tokens and weights), `wscale` a table of two blocks (the session line `resident cg.wt` changed to `table cg.wt ... 2 f32`): the gradient read after step 2 equals step 1's, **cosine 1.000000, norm ratio 1.00000**; the control with the resident `wscale` gives **cosine -0.011, norm ratio 124**. So per-step weights work and the check can tell.
* **What was built.** `qsw write --weights` accepts one block for each batch of `--tokens` and writes the table (cancho-gpu#123: byte for byte the Python writer's but `wscale` and that one line, in the gate, with a killed mutant); `rl pack` splits the kept samples into K = ceil(kept / NB) batches of `NB` rows and takes **`N` over all of them**, so each batch's gradient, divided by the session's constant `NB (T - 1) loss_scale`, adds up to the mean over every completion token of the update (`scripts/pack_check.py`: tokens and weights against numpy, the padded last batch, N over all batches; two new mutants killed).
* **[measured] The update, end to end** (`scripts/r2_batch.py --samples`, `scripts/r2_update.py`): 8 real completions of the Instruct model for `lcm` (rewards 0 0 0 0 0 1 1 0; advantages -0.54 and +1.62), `rl pack` into 2 batches of 4 x 1,152 (1,064 completion tokens), `qsw` writing a session of 2 steps with the table, the Metal runner doing one request and one `checkpoint` per step, the two gradients summed on the host, against peft float32 minimising `sum A CE / N` over all 8 sequences (micro-batches accumulated, which is the same loss): **whole-gradient cosine 0.999984, norm ratio 0.99995**, smallest per-matrix cosine 0.9992, largest relative error 3.9%, sign right. Two steps with a checkpoint each took 7.5 s (4.3 with the compile, 3.1).
* **[estimate] Cost of an R1-sized update.** 32 completions are 8 steps: about 4 s + 7 x 3.1 s = **26 s** plus the weights' load at the session's start. The session must be started again for each update, because the host changes the adapters (below); the first request of a 1.5B session took 4 to 9 s in sections 29 and here. R1's whole iteration was about 200 s including generation, so training stays the minor part.
* **What is still not built (and is the rest of one update).** (1) **The host AdamW step**: sum of the K gradients (done here, in numpy), **global-norm clipping to 1 (R1 clips; the session's own optimiser has no clip, so the host path matches R1 better than the in-session one would)**, AdamW on the per-projection matrices, the new adapters written for `qsw --adapters` (per-projection binary64, which is what the writer takes). In cancho, in cancho-rl; not written. (2) The moments: they persist across updates, so they are a file of the loop (the writer's `state` continuation is not covered by `qsw` yet). (3) Adapters are rewritten and the session restarted every update: the restart cost, measured above, is the price of not adding an `input` for adapters to cancho-gpu. (4) One adapter draw, one group of samples, `T` = 1,152: as in sections 30 and 31.

## 33. R2, step 6: the optimiser step on the host (2026-11-06)

Section 32 left the rest of one update: sum the K micro-batch gradients, clip, apply AdamW, write the next adapters. Done in cancho, outside the session, because the session's own optimiser has no clipping (R1 clips the global norm to 1) and has to run once per step, not once per update.

* **The pieces.** `qsw split` (cancho-gpu#123) turns the fused f32 gradients of a step into per-projection **binary64** gradients in the order of `qsw write --adapters`: held to `qwen_train.split_grads` **byte for byte** on random gradients with zeros, a negative zero, subnormals and 3e38 in three shapes (two bugs the check found and I fixed: the sign of zero, and the exact value of an f32 subnormal). `rl adamw CONFIG PARAMS M V OUT GRAD...` (`lib/rl/adamw.cho`) sums the gradient files left to right, takes the global norm, multiplies by `min(1, clip / (norm + 1e-6))` and applies the AdamW update of `torch.optim.AdamW` (non-amsgrad), writing `OUT.params.f64`, `OUT.m.f64` and `OUT.v.f64`; `-` for M and V is the first update. Everything is a flat binary64 file, so it knows nothing of the model, and the moments are just two more files of the loop.
* **[measured] Against torch** (`scripts/adamw_check.py`, in the gate when torch is installed): `torch.optim.AdamW` after `clip_grad_norm_`, float64, six updates in a row on 5,000 values with the gradient of each the sum of three files: parameters and both moments agree to **1.9e-11, 1.4e-11 and 4.1e-11** (R1's settings, weight decay without clipping, and a clip that only the later gradients reach: clipped in 6, 0 and 3 of 6), the norm to 4e-15. The arithmetic is the same but not in the same order, so this is not bit equality. Six mutants (the first moment weight, the second bias correction without its root, no weight decay, the missing 1e-6, subtracted gradients, the clip factor's floor) each fail the check.
* **[measured] A real update, end to end** (`scripts/r2_update.py --step`; the same 8 completions as section 32; adapters with B ~ N(0, 0.02^2), one draw): 2 Metal steps, `qsw split` of each, `rl adamw` with R1's settings (lr 1e-4, no weight decay, clip 1) on **18,464,768 values in 0.9 s**. The gradient norm is **0.4907, torch's too** (so no clipping here, factor 1.0). The move of the adapters against torch's (peft gradient, `clip_grad_norm_`, `torch.optim.AdamW`): **cosine 0.99698, norm ratio 1.00000, 0.19% of the elements move in the opposite direction, the largest difference 2 lr**. That is the first AdamW step: it moves every element by about `lr` whatever its gradient, so an element whose gradient is within the noise of the f16 session flips between +lr and -lr; the 0.997 is that noise, not a systematic difference (the gradients themselves agree to cosine 0.99998, section 32). Later steps, with moments, move by averaged gradients and will be less sensitive; **that is [unknown] until R4 runs several updates**.
* **What is built now, from samples to adapters:** `rl pack` -> `qsw write` (K steps, per-step weights) -> Metal (a step and a `checkpoint` each) -> `qsw split` (each) -> `rl adamw` -> new adapters and moments. Every link is held to a reference on its own (numpy, the Python writer, `split_grads`, torch) and the chain to peft/torch on one real batch.
* **Still not built, said so it is not read as done.** (1) **The driver**: nothing yet runs this chain in a loop (start the session, K requests, the file shuffling, the restart each update); it is a cancho program of file moves and `exec`, and its cost per update is the session's start (4 to 9 s, section 29) plus the above. (2) **R3, the sampler**: the samples file has no producer in cancho; batched sampling speed on the 1.5B is still the largest unknown. (3) The evaluation of a policy (R1's held-out solve rate) in cancho needs the sampler too. (4) One adapter draw and one batch throughout; B = 0 at the true start, where only B's gradient is non-zero, is a different first update.

## 34. R3: what batched sampling would cost, measured before anything is built (2026-11-06)

> **Correction, 2026-11-06 (found while building section 35's kernel).** The product table below and the figures derived from it are wrong: the benchmark's session answered the output product, 32 x 152,064 numbers printed as text, and that took about 55 ms of every step for every kernel. Re-measured with a tiny answer: one row **6.4 ms** (not 8.2), `matvec_rows_f16_m` 6.6 ms at 4 rows, 14.0 at 8, **47.9 at 32** (not 101), `gemm_mma` 28.9 at 16 rows and 37.0 at 32 (not 81 to 110). So the products at 32 rows cost 48 ms with the kernels that existed, not 101, and the "compute-bound at 1 TFLOPS" reading was partly the artifact. The conclusions that stand: R1 spent 25 to 33% of an iteration generating; `cancho-gpu-run` cannot run the 1.5B; the small-`m` product was the lever. The "today's best 81 ms is 32 s" estimate is replaced by section 35.

Section 26 called batched sampling speed on the 1.5B the biggest unknown. Measured and read here; **no sampler exists yet**.

* **[measured, from `docs/r1/seed*.jsonl`] What R1's generation cost.** `gen_secs` against `secs` per iteration: **65.7 s of 198.6 s (seed 1) and 59.3 s of 239.6 s (seed 2)**, i.e. a quarter to a third of an iteration (4 prompts x 8 samples, 400 new tokens, torch on MPS, bf16, batch 8 a call). The update was the larger part, about 133 to 180 s in torch; section 32's chain does it in about 26 s plus a session start. So a cancho sampler has to **match** torch's roughly 60 s to make an iteration about twice as fast as R1's; beating it makes it more.
* **[read] What cancho-gpu has for generation.** `cancho-gpu-run` (docs/inference.md): batch of one, Qwen2.5-0.5B (heads of 64, `attention_d64.chx`), a context of 256 positions fixed in the kernels, 6 to 35 ms a token. The 1.5B has heads of 128 and the prompts alone are 623 to 725 tokens (section 29), so the runner cannot run this model: it needs an attention kernel for 128-wide heads over about 1,152 positions, per-row positions and caches, and a batch dimension. The other pieces exist as kernels or in the training forward (`widen_h`, `rms_h`, rotary, `kv_write.chx`, `matvec_rows_f16_m.chx` for m rows with the weights read once, a prefill by the forward session).
* **[measured] The weight-reading products of a decode step** (`scripts/r3_products.py`: the 28 layers' qkv 2048x1536, o 1536x1536, gate/up 17920x1536, down 1536x8960 and the output product 152064x1536 as one Metal session of independent programs on random f16 weights, 3.09 GB, the time of a request of 20 steps; no attention, norms or sampling):

| rows `m` | `matvec_rows_f16_m` | `gemm_mma` (default-like schedule) |
|---|---|---|
| 1 | **8.2 ms (375 GB/s)** | |
| 4 | 13.6 ms | |
| 8 | 27.9 ms | |
| 16 | | 55.7 ms |
| 32 | 101 ms | 93.6 ms |
| 64 | | 164.6 ms |

  Six more schedules of `gemm_mma` at `m` = 32 gave 80.8 to 110 ms (best: 128 threads, warps 1x4, `bn` 32, `bk` 64). **Reading it:** one row takes 8.2 ms, the time to read the weights once, so that is the roof of a step; beyond about 4 rows both kernels are not bandwidth-bound but compute- or latency-bound at about 1 TFLOPS (98 GFLOP in 101 ms at `m` = 32), a tenth of what the training product reaches at large `m`. At `m` = 32 the products alone cost 81 to 101 ms a step where the roof is about 8 to 15 ms. Tile choice does not move it (the sweep), so what is missing is a small-`m` product that keeps the matrix units busy: enough threadgroups for the narrow outputs (the qkv product has 32 of them at `bn` 64), the activations held in registers or threadgroup memory instead of reloaded, and the weights read in coalesced rows. **[estimate]** 10 to 15 ms a step at `m` = 32 is reachable; **[unknown]** until it is built.
* **[estimate] What that means for one iteration** (32 samples, 400 steps, one batch): products only, **today's best 81 ms a step is 32 s, a kernel at 15 ms is 6 s**, against torch's 60 to 66 s of generation; attention over the caches (about 0.9 GB of keys and values read a step at 1,000 positions, about 2 to 6 ms at the roof), the small kernels (about 10 a layer), the sampling over 152,064 logits a row and the prefill come on top and are **not measured**. With today's kernels a sampler is therefore about as fast as torch's, not faster; the factor is in the product kernel.
* **[derived] The rest of what a sampler needs, in the order it can be checked.** (1) a small-`m` f16 product at 15 ms or better for `m` = 32 on this table (a number, no model needed); (2) attention for 128-wide heads, 6 query heads to a key/value head, over per-row caches with the position as data (checked against the training forward on the same tokens); (3) prefill: the prompts (4 distinct, 623 to 725 tokens, shared by the 8 samples of a group) through the forward and their keys and values into the caches; (4) sampling on the device (temperature 0.8, no top-p or top-k): a counter-based random number a row and step, so no logits go to the host, checked as a distribution against torch's; (5) the adapters: **merged into the f16 weights once an iteration** (the sampler then samples from a policy that differs from the trainer's unmerged one by the f16 rounding of `W + s B A`, which R4 must measure, as an importance ratio would) or applied unmerged (more products a step); (6) the whole against transformers' greedy tokens and top-5 logits, as `docs/inference.md` section 2 does for the 0.5B.
* **Decision for the maintainer.** The pure-cancho route is (1) to (6), in cancho-gpu, starting with the product kernel because it alone decides whether sampling beats torch. Until it exists, R4 could take its samples from torch (`scripts/`, a comparison helper), with every other step in cancho, to measure the training half of the loop first; that is not the goal as stated (training and sampling in cancho) and is offered only as a way to get an earlier R4 number, if the maintainer wants one.

## 35. R3, step 1: a product kernel for f16 weights and a batch of rows (2026-11-06)

Section 34 named the small-`m` product as the lever. Built in cancho-gpu ([cancho-gpu#128](https://github.com/alpibrusl/cancho-gpu/pull/128), `docs/kernels.md` section 7): a register-fragment lowering for f16 weights and up to 32 rows (`frag_rows_f16`, and `_ks`, which splits the reduction across the simdgroups of a threadgroup), selected by the `frag` key of `tests/chx/matvec_rows_f16_frag.chx` (f32 activations) and `tests/chx/matvec_rows_f16h.chx` (f16 activations). Correct to 3e-6 against the interpreter on the GPU and to a float64 reference.

* **[measured] A step's products** (section 34's session with a tiny answer, `scripts/r3_products.py`): f16 activations **1 row 7.1 ms, 8 rows 6.9, 16 rows 7.7, 32 rows 14.8** (208 GB/s); the old rows kernel 6.6 at 4 rows, 14.0 at 8, 47.9 at 32; `gemm_mma` 37.0 at 32. The roof is one row, 6.4 ms. **The exit of this step (15 ms at 32 rows) is met**, and up to 16 rows a step costs what reading the weights once costs.
* **A mistake found on the way, and what it changed.** The first numbers of this section (69 ms at 32 rows, "target not met", activation traffic as the cause) came from a benchmark that timed the printing of the output product's 4.9 million numbers. The hypothesis was tested before the f16-tile rewrite it motivated, and failed (activation loads replaced by a constant: no change; operands as `half`: no change), which is what led to the measurement error. Section 34 carries the correction in place.
* **[estimate] Effect on an iteration.** 400 steps of 32 rows: products 14.8 ms a step is **5.9 s**; torch generated the same in about 60 s. What is left of the step is unmeasured: attention over the caches (about 0.9 GB of keys and values read a step at 1,000 positions, 2 to 6 ms at the roof), the small kernels (about 10 a layer), sampling over 152,064 logits a row, and the prefill. A cancho sampler beats torch's generation if all of that fits in about 130 ms a step; it should fit by a wide margin, and the next measurement is the attention.
* **Next:** attention for decode (heads of 128, 6 query heads to a key/value head, a cache per row with the position as data, contexts to about 1,152), checked against the training forward and timed.

## 36. R3, step 2: decode attention measured, and the rest of a decode step (2026-11-06)

* **[measured] Attention is at the bandwidth the products reach.** Two kernels in cancho-gpu ([cancho-gpu#129](https://github.com/alpibrusl/cancho-gpu/pull/129), `docs/kernels.md` section 8): `attention_scores_b` and `attention_pv_b`, the batched versions of the existing split decode attention, with a cache and a mask for every sequence (the sequence is a grid axis; offsets stay affine) and heads of 128 (the scale is a literal). Held to the interpreter, a float64 reference and a Metal GPU (worst relative difference 1.7e-6 at 4 sequences of 1,152 positions). `scripts/r3_attention.py` (28 layers on random f32 caches, the caches read in full every step whatever the lengths): **8 sequences of 1,152 positions 1.73 ms a step, 32 sequences 6.77 ms (312 GB/s of keys and values)**. f16 caches would halve it. No further attention work is indicated.
* **[estimate] So far a step is** products 14.8 ms (section 35) + attention 6.8 ms = 21.6 ms of the 32-row step; 400 steps are 8.6 s, against torch's roughly 60 s of generation. The rest of the step is not measured.
* **[derived] A constraint that shapes the design: the logits cannot go to the host.** A session answers numbers as text (about 11 numbers a microsecond: section 35's mismeasurement showed 32 x 152,064 numbers cost 55 ms). Sampling on the host would add that to every one of 400 steps. **So the sampling happens on the device, the answer of a step is the 32 token ids, and the token feeds the next step on the device** (`steps` and `carry`, cancho-gpu `docs/resident.md` section 12, already loop a session without the host).
* **[derived] What a decode step still needs, each checkable alone:**
  1. *Embedding of the sampled token on the device.* No data-dependent gather in the surface (offsets are affine), so a one-hot row times the embedding table, a product the size of the output product (0.47 GB read, about 3 ms [estimate]); `onehot_h.chx` exists from the training session.
  2. *Small kernels for rows with their own positions:* the rotary embedding with `cos` and `sin` rows as data per step (a `table` read a row per repetition, as the training session does for the sequence), `kv_write_b` (the existing `kv_write` has one `sel`/`keep` pair for all sequences; this one takes `[nb, tmax]`), the norms (`rms_h` takes any number of rows), SwiGLU, the residual adds, the q/k/v biases. Mostly existing kernels at `r` = 32.
  3. *Sampling on the device:* temperature 0.8, no top-p or top-k. The surface has no integer type or hash, so the random numbers are **data**: one uniform a sequence and step (400 x 32 floats a table, a `table` read a row per repetition). Inverse-CDF sampling then needs a prefix sum over 152,064 probabilities, which `matmul` with a lower-triangular matrix of ones does (two levels: chunk sums, then within the chosen chunk), and the first index whose cumulative probability reaches `u` is found with `step`/`relu` comparisons. Checked as a distribution against torch's `multinomial` on the same logits (a chi-squared on many draws), since the sequences differ draw for draw. **[unknown]**: whether the two-level scheme is fast enough (the triangular matrices are resident, about 5 M floats for the chunk level).
  4. *The loop:* a request of N steps runs the step N times; the sampled one-hot is carried to the embedding product; the 32 ids of every step are written where the host can read them at the end (a table cannot be written; `save` on `checkpoint` writes the last step's outputs only, so the ids need an accumulating buffer, a carried vector extended by one slot a step with the `sel` trick of `kv_write`). **[unknown]** and the first thing to build for it.
  5. *Prefill:* the 4 distinct prompts (623 to 725 tokens) through the training forward kernels at `nb` 4 x 1,152, with the keys and values written into the 32 caches (the 8 samples of a prompt share a prefill and copy it). **[unknown]**: the forward session saves no keys and values today.
  6. *Adapters:* merged into the f16 weights once an iteration (a host pass over 2.6 GB, cancho, seconds); the sampled policy then differs from the trainer's by the f16 rounding of `W + s B A`, which R4 must measure.
  7. *The whole against transformers:* greedy tokens and the five largest logits on the first steps, as `docs/inference.md` section 2 does for the 0.5B.
* **Order.** (a) the on-device sampler on its own (3), because it is the least known and nothing else depends on its form; (b) the accumulating token buffer and the carry loop on a toy step (4); (c) the step itself from existing kernels (1, 2) with its timing; (d) prefill (5); (e) 6 and 7. The first measurement that can still sink the plan is the sampler's time at 32 x 152,064.

## 37. R3, step 3: the sampler, on the device (2026-11-06)

* **Built and measured** ([cancho-gpu `docs/sampler.md`](https://github.com/alpibrusl/cancho-gpu/blob/main/docs/sampler.md) once merged; draft PR in cancho-gpu): seven kernels doing temperature sampling by inverse CDF over the padded vocabulary (152,064 = 2,376 chunks of 64), the uniform of each row and step supplied as data. The surface has no scan, so the cumulative distribution is two levels of prefix sums, each a product with a lower-triangular matrix of ones (over the chunks, then inside every chunk; only the chosen chunk's count is used, since offsets are affine and a data-dependent window cannot be read).
* **[measured] 32 rows x 152,064 columns: 0.99 ms a step on Metal.** Section 36 left this as the unknown that could sink the plan; it is a thirtieth of the 30 ms a step budget.
* **[measured] Held to numpy.** At the real size on Metal, **4,800 draws equal the float64 inverse CDF of the same logits** (none near a boundary differed), the same uniforms give the same tokens, **3,000 draws from a row against its softmax: chi-squared 79.2 on 64 bins (limit 114.9)**, no padding column ever drawn; the same on the CPU interpreter at a small size, seven kernels against the interpreter on the GPU (1.4e-7), six mutants killed (one, the padding mask in the maximum, survived a first test whose padding logits were only +8 and is caught with +100).
* **What the next steps inherit.** The sampler returns the 1-based token ids, the convention of `ce_stats` and `onehot_h`, so `onehot_h` followed by the embedding product is the next layer's input with no host trip. The random numbers are data: one uniform a row and step, a request line for a step or a `table` for a request of many; producing them (a seeded generator in cancho on the host) and the seed discipline for R4 are not done. **Not built:** the accumulating token buffer and the carry loop (design 36, item 4), which decide whether a request of N steps can run on the device without the host; that is next, on a toy step.

## 38. R3, step 4: the decode loop stays on the device (2026-11-06)

Section 36 listed the id-accumulating loop as the second thing that could sink the plan. Built on a toy step and measured ([cancho-gpu `docs/sampler.md`](https://github.com/alpibrusl/cancho-gpu/blob/sampler/docs/sampler.md) section 6, `tests/carry_dev.py`, draft PR cancho-gpu#131).

* **What it is.** A request of N steps in which every step turns the previous ids into a one-hot (`onehot_h`), multiplies it by a table (the toy "model" is a bigram table, so there is an exact numpy counterpart), samples (the seven kernels of section 37) and writes the ids into slot j of a carried buffer (`tok_acc`, the `sel`/`keep` trick of `kv_write`, both tables read a block a repetition). The ids feed the next step by `carry`; the uniforms are a `table` too. **The host sends "N" and reads the N ids of every row at the end.** Nothing new in the session: `steps`, `carry` and `table` (cancho-gpu `docs/resident.md` section 12) plus one small kernel.
* **[measured] Held to numpy.** 32 rows x 64 steps over a 1,536-column vocabulary with 100 padding columns at +100: **all 2,048 ids equal the float64 inverse CDF run step by step with the same uniforms**, from two requests (48 steps, then 16: a second request continues the tables and the carried state), on the CPU interpreter and on Metal; no padding column drawn; a fresh session gives the same ids; the ids not carried and the slot selector shifted by one are each caught (mutants). The smallest relative distance of a uniform to a boundary in the run was 5.9e-7, so a boundary flip is not excluded in general (about 1e-7 a draw), only absent here.
* **[measured] 0.17 ms a step** for this toy step's 14 programs (about 12 microseconds a program): the launch overhead a full step of about 450 programs will pay is **about 5 ms [estimate]**.
* **[estimate] So a whole step is now** products 14.8 + attention 6.8 + sampler 1.0 + embedding product about 3 + launch overhead about 5 + the small kernels' own work = **about 30 ms**, and 400 steps of 32 samples about **12 s**, against torch's 60 s of generation. The estimate is the sum of measured parts; the assembled step is not built.
* **A bug found, filed here not fixed:** a session whose `program` line names a kernel file by a path containing `..` makes `cancho-gpu-session` die with SIGILL and no message (a normalised path runs): against the repository's rule that no input reaches a panic.
* **Left for R3:** (c) the step itself from existing kernels (rms/rotary/biases/SwiGLU/residuals at 32 rows with per-row positions, `kv_write_b`), with its timing; (d) prefill, which writes keys and values the forward session does not save today; (e) the adapters merged into the f16 weights once an iteration, and the comparison of greedy tokens and top-5 logits with transformers. The step (c) and the prefill (d) are independent and the first is the larger.

## 39. R3, step 5: the real decode step, held to transformers (2026-11-06)

* **Built and measured** ([cancho-gpu `docs/decode.md`](https://github.com/alpibrusl/cancho-gpu/blob/decode-step/docs/decode.md), draft PR cancho-gpu#132 which includes #129 and #131): `qsw decode` writes a session of the whole decode step of Qwen2.5-1.5B for up to 32 sequences: the ids as a one-hot times the transposed embedding, 28 layers (the new `dec_post` for the biases and the rotary embedding at each sequence's own position, `kv_write_b` for the caches, section 36's attention, the products of section 35), the output product, the sampler of section 37, the ids collected and carried (section 38). A request of N steps returns the N ids of every sequence; the host sends N. Prompts are fed one token a step.
* **[measured] Held to the float64 forward** (a random 2-layer model of the real layer shapes, 12 steps teacher-forced): the largest difference 1.7e-4 of the largest logit, cosine 1.000000, arg max agreeing at all 24 clear-cut positions.
* **[measured] Held to transformers on the real Qwen2.5-1.5B-Instruct** (two chat prompts of 42 and 48 tokens, float32 on the CPU): free-running, **all 24 generated tokens agree with `generate(do_sample=False)` for each prompt**; teacher-forced on those sequences, the arg max agrees at **all 138 positions, the smallest cosine of the logits is 0.999998**, and the sampler drew the arg max of its own logits at all 138. Four mutants of the decode test (the rotary sign, the cache `keep` read as `sel`, the attention mask subtracted, the prompt flag ignored) each fail it.
* **[measured] Cost.** **35.6 ms a step at 32 sequences with 1,152-position f32 caches** (7.7 GB peak), 11.2 ms at 8 sequences with 256-position caches. **400 steps for 32 samples take about 14 s, against torch's 60 to 66 s of generation in R1 (section 27): about 4.3 times faster**, before prefill. Section 36's estimate of about 30 ms was close; the costs are not broken down (products 14.8 ms and attention 6.8 ms measured alone, the rest is the cache rewrite of `kv_write_b`, the small kernels and about 450 launches).
* **Two traps worth keeping.** (1) Qwen's `generation_config.json` has `repetition_penalty` 1.05, which transformers applies in greedy generation: with it the decode diverged at the first repeated word while the logits agreed; the comparison must pass `repetition_penalty=1.0`. (2) The diagnosis took a teacher-forced comparison of the logits, which separates "the logits differ" from "the choice differs": the first guess (the sampler's near-ties) was wrong and cost two runs.
* **What R3 still lacks.** (a) **Prefill**: a 700-token prompt costs 700 decode steps (about 25 s) as it stands, against a prefill of the 4 distinct prompts through the forward kernels of a second or so [estimate]: it writes keys and values the forward session does not save, and `qsw decode --pos0` is there for the sequences that start after it. (b) The adapters merged into the f16 weights once an iteration, and the measurement of the policy mismatch that causes. (c) **The sampler as R4's rollout**: tasks, the chat template and `rl prompt` to tokens (a tokenizer in cancho: cancho-gpu has one), the stop at the end-of-turn token, the extraction and grading, and the group of 8 samples per prompt. (d) f16 caches (about half the attention and rewrite), only if the step proves the bottleneck of an iteration.

## 40. R3, step 6: prefill (2026-11-06)

* **Built and measured** ([cancho-gpu `docs/decode.md`](https://github.com/alpibrusl/cancho-gpu/blob/prefill/docs/decode.md), draft PR cancho-gpu#133, stacked on #132): `qsw write --no-train --kv-export DIR` writes the **training forward pass** as a forward-only session (no head, loss, backward pass or optimiser; with the adapters if the adapters file has any) over the distinct prompts, and instead saves each layer's keys and values, turned by a new kernel `kv_import` into the layout of the decode caches with **eight copies of each prompt's** (R1's group of 8 samples). `qsw decode --kv-dir DIR --pos0` then starts each sequence at the last token of its prompt.
* **[measured] Held to transformers on the real Qwen2.5-1.5B-Instruct:** two prompts (42 and 48 tokens) prefilled, then 16 sequences decoded from those caches: **every one of the 16 generates the 24 greedy tokens of `generate(do_sample=False)`**. The training sessions are untouched (byte for byte the Python writer's in the gate), `kv_import` is exact on Metal.
* **[measured] Cost** (4 prompts of 1,152 positions, the real 28 layers): **1.18 s** a prefill request, 1.4 s to write the 56 cache files (2.1 GB) on the `checkpoint`, 24.8 GB peak (so it runs before the decode session, not beside it). About 4 s of prefill for an iteration, against about 25 s for the same prompts through decode steps: with section 39's 14 s of decode for 400 steps, **a rollout of 32 samples is about 18 s + the session starts, against R1's 60 to 66 s**.
* **What R3 still lacks.** (a) **LoRA in the decode step**: the prefill applies the adapters (it is the training forward), the decode step does not, so a rollout of an adapted policy needs the low-rank products in each layer (about 4 small programs a layer: `x A^T` then `(.) B^T` added to the base product, reading the `Ah`/`Bh` files `qsw write` already writes) or the adapters merged into the f16 weights; the first is cheaper to run per iteration. (b) The **rollout glue**: chat template and `rl prompt` to token ids (a cancho tokenizer exists in cancho-gpu), the stop at the end-of-turn token (the host truncates), `rl grade` of each sample, advantages by `rl pack`. (c) The **driver**: prefill session, caches to the decode session, decode, grade, pack, `qsw` training session, `qsw split`, `rl adamw`, restart with the new adapters: a cancho program of file moves and `exec`. (d) The comparison of the policy sampled (f16 caches, f32 elsewhere) with the trainer's, as an importance ratio, only if R4 shows it matters.

## 41. R3, step 7: LoRA in the decode step (2026-11-06)

* **Built and measured** ([cancho-gpu `docs/decode.md`](https://github.com/alpibrusl/cancho-gpu/blob/decode-lora/docs/decode.md), section "LoRA"): `qsw decode --adapters DIR` replaces each of a layer's four projections by the base product, the adapter's two small products (`x Ah^T`, cast to f16, then `. Bh^T`) and an f32 add, reading the `Ah`/`Bh` files `qsw write` writes for the training session. A decode therefore samples from exactly the adapters the prefill and the training forward read, and nothing is merged into the 3 GB of weights.
* **[measured] Held to the float64 forward pass with adapters** (a random 2-layer model of the real layer shapes, a B of standard deviation 0.05, 12 steps teacher-forced): largest difference **1.8e-4 of the largest logit**, cosine 1.000000, arg max agreeing at 24 of 24 positions. The same logits without adapters are 0.145 of the largest logit away, so the test cannot pass with the adapters left out; a mutant that leaves them off the down projection only fails it (6.3e-2).
* **[measured] Cost** (the real 28 layers, 32 sequences, 1,152 positions): **43.0 ms a step against 35.8 ms without adapters** (+20%); 400 steps take about 17 s instead of 14 s. The 16 extra programs a layer are launches of small products; fusing them into the base products would recover part of it (not done). With the prefill of section 40 a rollout of 32 samples is about 21 s + the session starts [estimate: sum of the measured parts], against R1's 60 to 66 s.
* **[not verified]** The adapted decode against transformers with peft on the real model: the oracle is the float64 forward pass, and the prefill that applies the same adapters is held to transformers without them.
* **What R3 still lacks.** The rollout glue (chat template and tokenising, the stop at the end-of-turn token, grading, groups of 8), the driver, and the policy-mismatch check of section 40(d) if R4 shows it matters. The PR chain is long (cancho-gpu #132, #133 and this step on top; cancho-rl #24): merging it is the next housekeeping step.

## 42. R3, step 8: the rollout glue (2026-11-06)

Between the prompts of a task set and the samples file `rl pack` reads there was no producer in cancho. It is now a chain of small commands, each a cancho program, none needing the GPU, so each is held to its Python or transformers counterpart in the gate (the driver that runs the chain and the two GPU sessions is the next step):

1. `rl chat PRIMER TASKDIR` — `rl prompt` wrapped in Qwen2.5's chat template (the default system message, the user turn, the generation prompt). **[measured]** `scripts/chat_check.py`: for all **104 tasks** the text equals `apply_chat_template(..., add_generation_prompt=True)` of transformers as `r1_grpo.py` builds it, and the ids that `cancho-gpu tokenize` gives for it equal `tok(text)`: 0 of 104 differ; prompts are **623 to 725 tokens**.
2. `rl rollin PROMPTS GROUP T STEPS PAD SEED PREFIX` — from the `cancho-gpu tokenize` output of the prompts, the files of the prefill (`prefill.i32`, the prompts padded to T) and of the decode (`tokens.i32` the last prompt token of each of the prompts x GROUP rows, `lens.i32` all 1, `pos0.i32` length - 1, `uniforms.f64` from a seeded 31-bit Lehmer generator, `plens.txt`). **[measured]** `scripts/rollin_check.py` (4 prompts x 8): the layouts against numpy, 12,800 uniforms in [0, 1) with mean 0.504, std 0.2890 (0.2887 expected), chi-square 9.5 over 20 bins, no serial correlation, same seed same file, and four refusals by rule. The generator is 31 bits and a draw is capped below 1 - 2^-24 so that f32 never rounds it to 1.0; it is enough for sampling tokens, not for anything that needs more.
3. `cancho-gpu detokenize TOKENIZER IDS` (cancho-gpu `detokenize` branch) — the decode of ids to text that was missing. **[measured]** 0 of 461 records differ from `Tokenizer.decode`, over random ids (tokens ending inside a character, added tokens, bytes under 32), real text and the empty record.
4. `rl complete IDS GROUP STEPS PREFIX` — the decode's draws `[nb, steps]` (1-based) become, per sequence, the completion up to and **including** its first `<|im_end|>` (151645) or `<|endoftext|>` (151643), or all STEPS when there is none (cut off); `PREFIX.ids` is the same without the stop token (what the decode of `r1_grpo.py` returns with `skip_special_tokens`) and `PREFIX.meta` keeps the stop.
5. `rl extract DEC PREFIX` — the fenced ```cancho block of each decoded reply into `PREFIX.k.cho`, `r1_grpo.py`'s `extract` (nothing but a newline when there is no block, so the program does not build and scores 0).
6. `rl grade` as before, one process per sample (R1 ran six at a time).
7. `rl samples META PROMPTS TASKS RESULTS OUT` — the samples file: group = task name, the reward copied from the grade result (0 when the result is missing: a crash of the grader's child is no reason to crash the trainer), the prompt ids and the completion ids. `rl pack` reads it.

* **[measured] The chain held with no GPU** (`scripts/rollout_check.py`): eight replies written by hand (a reference solution, a wrong one with partial credit 0.538, prose, one cut off at the step limit, one followed by 100 more draws after its stop token, non-ASCII and quoting) encoded by transformers, laid out as a decode answer, sent through steps 4 to 7, and `rl pack` accepts the result: the completions equal the encoded ids up to the stop, the programs equal `r1_grpo.py`'s `extract` of transformers' decode (8 of 8), the rewards are the expected ones and the prompts are the `tokenize` ids. Two mutants (the end-of-text token not a stop, the position off by one) each fail their check.
* **Not measured (corrected 2026-11-06, section 43).** This section's check wrote the draws as plain integers; the real session prints them as shortest floats (`7.3595e4` for 73595), which `rl complete` read as 7 (it dropped the exponent): the first real run found it, `num_at` now applies the exponent and `rollout_check.py` writes the session's own format. The cost of the chain is in section 43.
* **What R3 still lacks.** The driver: prefill session, decode session, then this chain, the training session, `qsw split`, `rl adamw`, the restart with the new adapters. It is a cancho program of file moves and `exec`; a shell script first is the cheaper way to find out what the order and the restarts cost.

## 43. The driver, as a shell script: one whole iteration, measured (2026-11-06)

* **What it is.** `scripts/iterate.sh OUT ADAPTERS.f64` runs one GRPO iteration through the programs of sections 34 to 42, each a separate process, each timed: `rl chat` and `cancho-gpu tokenize`, `rl rollin`, the prefill session (`qsw write --no-train --kv-export`, adapters applied), `qsw decode --kv-dir --pos0 --adapters` and its session, `rl complete`, `cancho-gpu detokenize`, `rl extract`, `rl grade` (6 at a time, as R1), `rl samples`, `rl pack`, the training session (K steps, a `checkpoint` and a `qsw split` each), `rl adamw`. It is a script first on purpose: to find what the order and the restarts cost before writing the driver in cancho.
* **[measured] One iteration on the real model** (cancho-gpu `dcc7a59`, Apple M4 Max; 4 tasks `abs_val clamp gcd max4` x 8 samples = 32 sequences, 400 steps, temperature 0.8, the starting adapters r = 16 with B = 0, lr 1e-4): **about 63 s of wall clock from the first file to the new adapters** (20:09:03 to 20:10:06). By stage: prefill of the 4 prompts 2.8 s (a fresh session, compile included), decode 19.7 s, grading 32 programs 5.8 s, everything else in the chain under 0.1 s, the update (8 micro-batches of 4: 8 steps with a checkpoint and a `qsw split` each, one compile) about 28 s, `rl adamw` over 18.46 M values 1.8 s. All 32 completions ended on a stop token (none cut at 400 steps; 2,784 completion tokens, 87 on average); rewards: abs_val 6 of 8 solved, clamp 7, gcd 5, max4 5 solved and two partial (0.8, 0.83). All 32 samples kept (no group had equal rewards). The gradient norm was 0.197 (no clipping), the largest move of any element is lr (the first AdamW step), no NaN.
* **Against R1's torch loop** (sections 30 and 39: 198 to 240 s an iteration, generation 59 to 66 s, update 133 to 180 s): **about 3.3 to 3.8 times faster in total**, measured on one iteration of ours (not the same tasks or seeds as R1's logs: a comparison of a timing, not of learning). Generation here is 28 s (decode + prefill + grading) against 59 to 66; the update 28 s against 133 to 180. The estimate of section 39 (45 to 55 s) was low by about 10 s: the grading and the sessions' start-up.
* **What the first run found** (the reason to run it): (1) the answer-format bug above; (2) the script's own bugs (a padded `wc` count in a config, timing lines sent into the data files, a coprocess whose stdin was not closed so the script waited for the session until I killed it: the 603 s the script printed for the update is that wait, the step timestamps give 28 s).
* **Not measured.** Learning: this is one iteration, not R4. The policy mismatch between the f16-cache decode and the trainer (the sampled tokens' log-probabilities are not compared). A second iteration from `new.params.f64` with the moments (`M`, `V`, `STEP`): the script supports it, it has not been run. Peak memory of the two sessions in turn (one GPU job at a time; they run one after the other). The adapters of the starting point were written with the Python initialiser once (`qwen_ref.init_lora`, B = 0): the cancho side has no initialiser yet.

## 44. R4, first run: 40 iterations with held-out evaluations (2026-11-06)

* **What ran.** `scripts/loop.sh` (this branch): 40 iterations of `scripts/iterate.sh`, the AdamW moments carried over, R1's settings (4 train tasks an iteration from `work/r1_pool.txt`, 8 samples each, temperature 0.8, 400 steps, lr 1e-4, clip 1, r = 16, no KL), a held-out evaluation before the first and every 10 (all 28 held-out tasks x **8** samples; R1's is 4: the prefill saves 8 copies of a prompt's caches, so a batch is 4 tasks x 8). Seeds are the iteration number: the whole run is **reproducible bit for bit**: the Mac restarted in the middle (the run was lost and rerun), and the rerun gave the same held-out rates to six digits and the same gradient norms to sixteen at steps 0 and 10, on a different compiler build. The log is `docs/r4/run1_log.jsonl`. cancho-gpu `dcc7a59`.
* **[measured] Held-out rate** (mean over the 28 tasks of the fraction solved): **0.254 (step 0), 0.402 (10), 0.446 (20), 0.469 (30), 0.464 (40)**. R1's two seeds: 0.071 and 0.107 at step 0; seed 1 reached 0.232, 0.402, 0.402, 0.384 at 10, 20, 30, 40. Train-task rate by blocks of 10 iterations: 0.43, 0.38, 0.44, 0.61 (the tasks differ every iteration; that is not a learning curve). The first thing learnt is to write programs that build: of 32 programs, 25 failed to build at iteration 1, 5 at iteration 5 and 2 at iteration 10. Later, some programs build and loop until the grader's timeout, which is what made grading (and so an iteration) slower: 41 to 193 s an iteration, 88 s on average (63 s at the start, before any timeouts), 24 of 32 samples kept on average. Total 3,518 s of training iterations and 1,979 s of evaluation, 92 minutes.
* **Why the baseline is 2.4 to 3.6 times R1's: explained in section 45 (corrected 2026-11-07).** R1's `generate` leaves the model's `generation_config` repetition penalty of 1.1 in force, so R1 sampled with a penalty that the trainer's loss, and our decode, do not have. With the penalty at 1.0 torch gets 0.268 on the same tasks, where we get 0.254. The two curves are therefore not comparable point for point (R1's sampler was not the policy it trained); the claim this run supports stays: the held-out rate rises from 0.254 to about 0.47 over 40 iterations in 92 minutes, one seed.
* **A bug it found, fixed here.** At iteration 40 all four groups had identical rewards (two of them partial credit, 0.8889 and 0.8667), and the update's gradient norm was exactly 0.0. The mean of eight identical floats is a rounding step off, so the standard deviation came out about 1e-16, not 0, the 16 samples counted as live, and their advantages were 1e-12. `rl.adv` now tests equality of the rewards exactly (`scripts/pack_check.py`: four groups of identical partial rewards keep 0; it failed on the old binary). Affected in this run: iterations 15, 29 and 38 (8 samples of noise in the normaliser's N, so the update was slightly small) and 40 (a null step: AdamW moved on momentum alone). The held-out rates above are as measured with the bug; the effect is small and was not rerun.
* **Second seed (2026-11-07, with the equal-reward fix of this section in force): 0.254, 0.478, 0.527, 0.513, 0.487** at steps 0, 10, 20, 30, 40 (`docs/r4/run2_log.jsonl`; seed 1 is `docs/r4/run1_log.jsonl`: 0.254, 0.402, 0.446, 0.469, 0.464). 82 s an iteration on average (48 to 183), 21.95 of 32 samples kept, no null step. **The two seeds agree on the shape:** a steep rise in the first 10 iterations, then a plateau at about 0.47 to 0.53; at step 40 they differ by 0.02 (0.464 and 0.487), inside the noise of one evaluation (about 0.05); at step 10 and 20 seed 2 is ahead by 0.08, which is about the same size as that noise, so no claim is made about which is faster. Both: the held-out rate roughly doubles in 40 iterations. Two seeds are a first look, not an interval.
* **Not measured.** More than two seeds; the policy mismatch of the f16 decode against the trainer; held-out beyond 40 iterations (the rate flattened between 30 and 40: 0.469, 0.464, within noise); R1's loop on the same seeds and tasks.

## 45. The step-0 baseline: why R1 started at 0.1 and we at 0.25 (2026-11-07)

* **The question.** Section 44's run started at a held-out rate of 0.254; R1's two seeds started at 0.071 and 0.107. `scripts/baseline_torch.py` samples the base model (peft's LoRA with B = 0 changes nothing) with R1's own prompt, generation settings, `extract` and `rl grade` on the same 28 held-out tasks, varying one thing at a time. Greedy is 28 samples, the others 224 (8 a task); the noise of a rate over 224 samples is about 0.04.
* **[measured]**

| sampler | rate | built / failed to build |
|---|---|---|
| torch, bfloat16, MPS (R1's setup), temperature 0.8 | 0.098 | 30 / 194 |
| torch, float32, MPS, temperature 0.8 | 0.094 | 29 / 195 |
| torch, float32, MPS, temperature 0.8, `repetition_penalty=1.0` | **0.268** | 82 / 140 (2 timeouts) |
| **ours** (f16 decode, temperature 0.8, no penalty), step 0 of section 44 | **0.254** | |
| greedy: torch float32 / ours | 0.393 / 0.393 (11 of 28 tasks both) | |

* **What it says.** (1) R1 is reproduced: torch in R1's setup gives 0.098, R1's own 0.071 and 0.107. (2) The number format is not the cause (bfloat16 0.098, float32 0.094). (3) **The cause is the repetition penalty:** Qwen2.5-Instruct's `generation_config.json` sets `repetition_penalty` 1.1 (with temperature 0.7, top-p 0.8, top-k 20); R1's `generate` overrides the temperature, top-p and top-k and not the penalty, so every R1 sample, and every one of R1's rollouts in training, was drawn with a penalty of 1.1 that the loss (a plain policy gradient on the unpenalised log-probability) does not know about. A penalty discourages repeating a token, which is most of what code is (indentation, braces, names), so it costs a lot of compiling programs. With the penalty at 1.0 torch gives 0.268 and we give 0.254: equal within the noise. (4) The pipeline from prompt to reward is right: the greedy rates agree exactly (0.393 and 0.393, the same 11 tasks), and the sampled rate agrees once the sampler is the same.
* **Consequence for R1's results.** R1's training samples were not from the policy being optimised (a penalty of 1.1 in sampling, none in the loss). Its curve (0.107 to 0.384) is a measurement of that mismatched procedure, and our run (0.254 to 0.464) of the matched one; they should not be compared point for point, and R1's baseline of 0.1 is not the model's. Section 2's M8 numbers are untouched (they did not sample this way).
* **Not measured.** R1's loop rerun with the penalty at 1.0 (the comparison of the two procedures on equal footing); more than one seed of either side; the distribution of our sampler against torch's token by token (the rates agree, the draws do not: different generators).

## 46. The driver in cancho: the session helper first (2026-11-07)

* **Why a helper.** `scripts/iterate.sh` (section 43) is the order of an iteration in shell. The cancho driver replaces it; most stages are one-shot programs (`std.process.capture`), but the Metal session is spoken to a line at a time (a request line, one reply line), and an update is K requests with `qsw split` between them, so it needs a child with both channels open. `lib/rl/session.cho`: `start` (spawn with piped channels), `ask` (write a line, read one reply line, whatever its length), `finish` (close, wait, the exit code); `rl ask SHELLCOMMAND LINE...` is its test surface.
* **[measured]** against a fake session (`sh -c 'while read ...'`): replies in order, a 90,000-byte reply line, and refusals `rl.ask.session` (the program stops answering) and `rl.usage`; `fmt --check` and `cancho authority` clean. Wired into `scripts/gate.sh`; the gate passes with it (a first run failed on my own arithmetic: the two long replies are 30,001 and 60,001 bytes, 90,002, not 90,003).
* **Not built yet.** *(Corrected in section 47: the stages and the timing are built, and the byte-for-byte check was run. Still not built: the loop and the evaluation in cancho, and the initialiser of the starting adapters.)*

## 47. `rl iterate`: one iteration, driven from cancho (2026-11-07)

* **What it is.** `rl iterate SETTINGS OUT ADAPTERS` (`lib/rl/iterate.cho`) runs the stages of `scripts/iterate.sh`, in its order: chat prompts, tokenize, rollout inputs, prefill, decode, completions, detokenize, extract, grade, samples, pack, the training session, AdamW. SETTINGS is a `key value` file (`rl gpu qsw metal root w tokj cho tasks step seed steps t nbt group pad lr invt m v eval`, optional `primer` and `tasks_dir`; defaults are `iterate.sh`'s). The stages that are this package's own run in the process (`rl.prompt` is the prompt text, now shared with `rl prompt`/`rl chat`; rollin, complete, extract, samples, pack); the others are spawned with stdout and stderr in files of OUT (`cancho-gpu tokenize`/`detokenize`, `qsw`, `rl` itself for `grade` and `adamw`), and the three Metal sessions go through `rl.session`. Grading runs up to six `rl grade` children at a time: the children are held by recursion, since a `Child` is a `res` value and cannot sit in an array. Each stage is timed with the clock and logged to standard error and `OUT/times.txt`.
* **[measured] the check.** `scripts/iterate_check.sh WORKDIR ADAPTERS`: the same settings and adapters (the start adapters of R4, tasks abs_val clamp gcd max4, seed 1, step 1) through `iterate.sh` and through `rl iterate`, 95 data files compared: chat text, prompts, the rollout inputs, both configs, the prefill and decode outputs, the draws, the completions, the decoded text, every candidate program, the 32 grade results, the samples, the packed batches, all eight gradients, the AdamW config, and the new adapters and both moments. **All 95 identical** (the grade results compared after replacing the output directory in the grader's message, which names the scratch file). The stage times match too: 81 s the iteration here (decode 21 s, training 27 s, grade 5 s), 80 s through the script.
* **Two of my own mistakes the check found, both naming.** The first comparison said 8 gradients and 7 grade results differed; none did. I wrote `g.0.f64` and `w.1.cho` where the script writes `g0.f64` and `w1.cho`, and the grade message carries the scratch path. Running the script under macOS's own bash 3.2 failed at `coproc` (the first run of the pair never reached training); the script needs the Homebrew bash, as `loop.sh` already invokes it (`bash`).
* **Limits.** The directories `kv pre dec cand train work` must exist (cancho has no mkdir; `scripts/loop.sh` makes them). The children get `PATH=/usr/bin:/bin` and nothing else, which sufficed. One iteration, one seed, one task set: this is a check of equality with the script, not a second measurement of learning.
* **Not built.** The loop and the held-out evaluation in cancho (`scripts/loop.sh` still does them), and the cancho initialiser of the starting adapters (Python's `qwen_ref.init_lora` made them).

## 48. `rl loop`: the loop and the evaluation in cancho (2026-11-07)

* **What it is.** `rl loop SETTINGS OUT ADAPTERS0` (`lib/rl/loop.cho`) is `scripts/loop.sh`: an evaluation of the held-out tasks before the first iteration and every `every` (and after the last), `iters` iterations of `rl iterate` between, the moments carried over, per-iteration data cleaned up, and the same JSON lines in `OUT/log.jsonl` (`kind` eval or train). Settings are those of `rl iterate` plus `iters every loop_seed pool list` (defaults 40, 10, 1, `work/r1_pool.txt`, `tasks.list`). An evaluation is the held-out tasks, 4 to a batch, 8 samples each, seeds `1000 + step*10 + batch`; `rl iterate` gained `quiet` (no stdout, no stage times) and writes `pack.json`. `tasks.list` is `ls tasks`, because the program has no directory capability; the gate checks it.
* **A deliberate difference.** The shell loop drew each iteration's four training tasks with awk's `rand`; that cannot be reproduced, so `rl loop` draws with a linear congruential generator (a partial shuffle of the pool, seeded `loop_seed*1000 + i`). A run of `rl loop` is therefore not step-for-step comparable with R4's runs: same distribution, different tasks.
* **[measured] the check** (one iteration, `iters 1`, `every 1`, the R4 starting adapters): the step-0 held-out rate is **0.254464**, exactly the 0.254464 of the shell loop's runs (28 tasks, 224 samples; the evaluation seeds, the sampler, the grader and the rate all agree). Iteration 1 drew `round_to_ten abs_val reverse_number fizzbuzz_code` (training rate 0.4375, kept 24, grad norm 0.1682333493582765); `iterate.sh` on those tasks, seed 1001, step 1 gives the same gradient norm and **byte-identical `new.params`, `new.m` and `new.v`**. After the step the held-out rate is 0.3125 (one iteration; not a learning result: the shell loop's step-10 rate was 0.402). Log: `docs/r4/loop_check_log.jsonl`. A 40-iteration run through `rl loop` has not been done; it takes about an hour.
* **Mistakes on the way.** None reached a run: the compiler refused each (a field named `res`, an owned buffer passed where its bytes were meant), the way it does.
* **Not built.** The cancho initialiser of the starting adapters (Python's `qwen_ref.init_lora`); the averaging over seeds.

## 49. The control track begins on cancho-robot's reach task: C0 read, C1's exit fixed before it is run (2026-12-09)

**What changed since 4b [read].** cancho-robot now has a simulator (its `docs/sim.md`, PR 45): the kernel's 50 ms
cycle through the real safety core, with each joint's lag fitted on the real left arm (cancho-os stage 0, held out at
under half the at-once error). Its first task, `src/reach.cho`, is reset with a seed, step with five numbers of -1
to 1, an observation of eight numbers, a reward of minus the distance left (and 0.1 less for a refused request),
over at 120 cycles or three refusals in a row. That answers 4b's two objections to a robot instance: there is a
simulator, and the refusal-as-feedback loop is in it (inverse kinematics is still the analytic baseline, and the
task is still kinematic plus lag). cancho-os's `docs/training.md` makes this instance its T7, so the robot goes
first and the AFM twin second; 4b's order is changed here, not removed.

**C0, as cancho-robot measured it [read: its tests/reach_check.py, 200 environments x seeds 1, 1001, 2001].**
`reach still` -6.8 (57 mm left, 0 within 1 cm), `push` -10.2 (101 mm), `random` -4.7 (38 mm, 2 to 4 within 1 cm),
`scripted` (inverse kinematics every cycle) -1.45 (13 mm, 98 to 107 of 200 within 1 cm, 290 to 324 refusals);
113,000 cycles a second on one core. A degenerate behaviour (standing still, pushing one way) earns less than
random, which is the control analogue of R0(c).

**The seam [read: cancho-robot `tools/reach_env.cho`].** A program, not a library: `reach_env <envs> <seed>`
prints the observations, reads one line of actions for all environments, answers reward, over, rule, distance and
the next observation, and begins an ended environment again with the next seed. Through a pipe from Python it runs
about 84,000 environment steps a second at 256 environments. C1 uses it as it is; C2 will call `reach` in-process.

**C1's exit, fixed now.** `scripts/c1_reach_ppo.py`: PPO (clip 0.2, GAE 0.95, gamma 0.99), two 64-unit tanh layers
for the mean and the same for the value, a free log standard deviation, 256 environments x 120 cycles an update.
Scored on the first episode of 200 environments at each of seeds 1, 1001, 2001 with the mean action, the line
`reach` prints. **Pass**: with two training seeds, both policies' mean final distance under the scripted policy's
(13 mm) on all three evaluation seeds. **Also reported**, not part of the pass: return, within 1 cm, refusals, wall
time and the environment's share of it. A policy that does not beat inverse kinematics is the result, written here.

**C1, measured (2026-12-09) [read: two runs of `scripts/c1_reach_ppo.py`, 200 updates of 30,720 steps, CPU,
torch 2.15.0; cancho-robot at the branch that adds `reach_env` and the fix below].** The first two runs found a hole
in the task before they found a policy. Seed 1 reached (8 mm left); seed 2 learned to push joints 2 to 5 to their
least, which the safety core refuses from the rest pose (`limit.workspace`), so that three refusals ended the episode
at its third cycle: -0.85 an episode against -1.45 for reaching, 36 mm left. Every cycle cost its distance, so ending
early paid. C0's check against degenerate behaviour had tried standing still, pushing and random, not being refused
on purpose. Fixed in the task, not here: an episode ended on refusals is charged the cycles it did not run as if the
arm had stood still, and `reach jam` (that behaviour) is a fifth baseline with a check that it earns less than
standing still, seen failing on the old task. The scripted policy's return moved from -1.45 to -2.2 with it.

On the fixed task, both seeds, first episode of 200 environments at each evaluation seed, the policy's mean action:

| | final, mm (seeds 1, 1001, 2001) | within 1 cm of 200 | refused | return |
|---|---|---|---|---|
| PPO, seed 1 | 7.7, 8.3, 8.4 | 150, 136, 132 | 0 | -1.42 to -1.47 |
| PPO, seed 2 | 7.8, 8.6, 8.2 | 150, 138, 140 | 0 | -1.42 to -1.47 |
| `reach scripted` | 13.0, 13.5, 12.9 | 98, 98, 107 | 290 to 324 | -2.15 to -2.22 |

**C1 passes**: both policies end closer than inverse kinematics on every evaluation seed, half again as often within
a centimetre, and are never refused, where the scripted policy is refused some 300 times in 200 episodes. 9,867
parameters, 6.1 M environment steps, 107 s of wall time, of which 80 s in the environment and its pipe: what C3 asks
is already visible, and at this size the update is not where the time goes. Read plainly: the policy has learned the
box the safety core allows and inverse kinematics has not. Nothing here says anything about the real arm (that is
cancho-os's T8 and T9; section 50 is a first look, open loop).

## 50. C1's policy on the real arm, open loop, and one round of measure-fit-train (2026-12-09)

**What was done [read].** `scripts/c1_reach_plan.py` turns a policy's simulated requests for six targets into a plan
for cancho-os's `EPISODE.ELF` (rest pose between targets, every cycle approved by the simulator first), and the arm
was given it open loop: the policy does not see the arm. `scripted` makes the same plan from inverse kinematics.
cancho-robot's `tests/reach_real.py` reads where the real gripper ended. Every run on the left arm, 0 refusals.

**Results [read].** On 24 held-out targets (round 1, four seeds):

| policy | mean final distance on the arm | within 1 cm |
|---|---|---|
| PPO trained on stage 0's model | 9.2 mm | 14 / 24 |
| PPO trained on the model refitted on reaches | **6.1 mm** | **21 / 24** |
| scripted (inverse kinematics) | 14.8 mm | 8 / 24 |

The refit (cancho-os `build/fit`, two reach runs added) puts the simulated gripper 3.7 mm from the real one where
stage 0's model put it 5.8 mm, on runs neither fit saw. A better simulator gave a better policy on the arm: the
first evidence for the loop.

**The loop [read].** cancho-os `train/round.sh` is one round as a script: measure the policy and the scripted one;
fit; keep the candidate only if it is closer to the arm on this round's runs and stage 0 still passes; train two
seeds on it (`c1_reach_ppo.py --model`); keep the new policy only if it ends closer on the arm. Run again on round
1's recorded episodes it gives the same table line; each gate was seen refusing (swapped episodes; a fit on small
moves only).

**What it does not show [derived].** Open loop is not control: the policy's success on the arm here is its
simulated plan being followed. The two PPO rows differ in seed handling (round 1 by hand alternated the two seeds;
the script takes the one closer in the simulator). 24 targets is a small sample; the gap between the two PPO rows
(18 of 24 targets better) is larger than any seed-to-seed spread seen in the simulator.

## 51. Rounds 2 and 3, a paired gate, and training on a family of models (2026-12-09)

**Results [read].** cancho-os `train/round.sh` ran rounds 2 and 3 on the arm (cancho-os `docs/rounds.md`): a policy
retrained from zero on a slower fit was worse on the arm (+1.9 mm, t +2.0); one trained further from round 1's gained
nothing (+1.3 mm, t +0.9). Paired on the same targets, round 1's own gain was -3.0 mm at t -2.0: likely, not shown at
24 targets. The gate is now paired (t under -2) and a round 48 targets.

**Training on a family [read].** `c1_reach_ppo.py --models` shares the environments over several models, one
`reach_env` each; `scripts/c1_family.py` makes the family (the fits, and some moved a step a joint). From round 1's
policy, 400 updates on 8 models: on 6 models moved from the current fit that no training saw, 4.9 3.3 4.2 4.9 5.0
3.5 mm against round 1's 6.3 3.5 4.7 5.6 5.7 3.8; from zero on the same family, 7.6 4.8 6.4 5.5 5.4 4.9 [read].
`--init` starts from a trained policy.

**What it does not show [derived].** The held-out models are drawn the way the family is, so this is robustness to
the kind of error assumed, not to the arm's. The arm decides (round 4).

## 52. The policy closed loop on the arm, and the request held as an input (2026-12-09)

**[read]** cancho-os docs/policy.md, section 5: round 1's policy run on the real arm a cycle at a time (`REACH.ELF`)
came within 2 mm of its targets and swung away to 8-9 mm; the same weights closed loop in cancho-robot's simulator do
the same. The arm follows a request three cycles late, and the network saw only where the joints are. `--held` gives
it five more inputs, each joint's request held less its reading (tracked by the trainer from what it sent and the
safety core's answers, as `reach.step` keeps it; `reach_env` unchanged). From round 1's weights, the family of eight
models, 400 updates: 1.6 mm at the end (600 of 600 within 1 cm), against 6.5 mm for the same training without the
inputs. A bonus near the target (5.1 mm) and a cost on moving (6.8 mm) were tried too. `c1_export.py` writes either
shape (`policy 8` or `policy 13`). What C2 must equal now includes `Held`.

## 53. C2, step 1: the PPO update in cancho equals torch's (2026-12-15)

**Why now [read].** The reach policy is trained by `scripts/c1_reach_ppo.py`, which is torch: the one place where
training the robot needs a framework this package does not own. 4b's C2 is the way out, and it is taken on the host
in binary64, not in a cancho-gpu session: the two networks are 9,867 parameters with 8 inputs (10,507 with 13), and a
batch of 4,096 rows is a few hundred million multiplications [derived]. A device buys nothing at that size; C3 will
say where the time goes.

**What was built [read].** `lib/rl/ppo.cho`, pure (no capability): the two networks' forward pass, the clipped
surrogate, the value's squared error, the entropy, every parameter's gradient by hand (no tape), the gradients' norm
clipped, one step of Adam, and generalised advantage estimation. The parameters are one array in the order of
`list(pi.parameters()) + [log_std] + list(vf.parameters())`. `tools/ppo/main.cho` is `ppo loss`, `ppo steps` and
`ppo gae` over binary64 files, there so that another implementation can be put beside it.

**The exit, and the measure [read: `scripts/c2_update.py build/ppo`, torch 2.15 in float64, 15 checks].**

- The loss's four numbers and every gradient, on five batches (8, 13 and 1 inputs; 2 to 4,096 rows; an entropy
  weight of 0, 0.01 and 0.5): the worst difference is 4e-16 of the loss and 2.2e-15 of the largest gradient. The
  batches of 512 rows and more are checked to take every branch of the surrogate (ratios below, inside and above the
  clip, advantages of both signs).
- 25 updates in a row on one batch (the norm clipped to 0.5 in 4 or 5 of them, Adam with eps 1e-5 at two learning
  rates) and 10 with no clip: the parameters after agree to 1e-9 of how far they moved, and each update's norm.
- Advantages and returns of 120 steps of 256 environments with 1,515 episodes ended, against `c1_reach_ppo.py`'s own
  loop in float64.
- Eight things that are not an update are refused and nothing is written.

Twelve faults were planted in `lib/rl/ppo.cho`, one at a time, and each failed at least one check: the standard
deviation with the rows below the line, the gradient let through the clipped half, none inside the clip for a negative
advantage, the log standard deviation's gradient without its minus one, the entropy's weight left out of the gradient,
tanh's slope taken from the wrong layer, the value's loss without its half, Adam's eps inside the root, the clip's
1e-6 left out, the second moment's bias not corrected, an episode's end not cutting the bootstrap, a bias's gradient
lost.

**What this is not [read].** It is the update, not training. `c1_reach_ppo.py` works in float32 and draws its
actions and its minibatches from torch's generator: a cancho loop will not reproduce a torch run number for number,
and C2's second half is 4b's own exit, a run whose return curve is within the spread of two torch seeds. Still torch:
the loop itself (the rollout through `reach`, the sampling, the minibatches, `--models`, `--held`, `--init`), and
`c1_export.py`, which reads torch's file.

**Next [derived].** Step 2: the loop in cancho, `reach` called in-process (section 49), a generator of its own for
the actions and the shuffles, the policy written in the text `c1_export.py` writes, so the board's `policy.cho` reads
it unchanged. Step 3: cancho-os `train/round.sh` calls it, and torch is left only where it compares.

## 54. C2, step 2: the reach trainer in cancho; its exit fixed before it is run (2026-12-15)

**What was built [read].** `tools/reach_ppo/main.cho`: `reach_ppo train` and `reach_ppo eval`. It is
`scripts/c1_reach_ppo.py` with nothing of torch: cancho-robot's `reach` is called in this process (its sources are
given to the build, no pipe), the update is section 53's, and the numbers are drawn by `lib/rl/draw.cho`
(L'Ecuyer's MRG32k3a, a normal by Box and Muller, a shuffle by Fisher and Yates). `--held`, `--model`, `--models`,
`--init` are C1's. It writes the parameters (`policy.f64`) and the policy as the board reads it (`weights.txt`, the
text `c1_export.py` writes). An observation, a reward and an action are rounded as `reach_env` prints and reads
them, so that a policy meets here exactly what it meets behind the pipe, and one evaluation can be held to the other.

**What it cannot equal [derived].** torch works in float32 and draws from its own generator. A run here is not a
torch run number for number, and no check asks that.

**The exit, fixed now, before the runs.** Two training seeds (1 and 2) of 200 updates of 30,720 cycles on the
source's model, 8 inputs, here and with `scripts/c1_reach_ppo.py` today on the same cancho-robot sources. Scored as
C1 is: the first episode of 200 environments at seeds 1, 1001, 2001, the mean action.

- **C1's own pass:** both cancho policies' mean final distance under 13 mm (the scripted policy's) on all three
  evaluation seeds, and no request refused.
- **Equal to torch's:** each cancho seed's final distance, averaged over the three evaluation seeds, no more than
  10% above the worse of torch's two.
- **The same evaluation:** for a policy trained here, `reach_ppo eval` prints the three lines a second
  implementation prints (numpy in float64 over `reach_env`'s pipe, `scripts/c2_loop.py`), byte for byte.

**Also reported**, not part of the pass: the mean reward at updates 50, 100, 150 and 200 beside torch's, and the
wall time. A run that fails is the result, written here.

**The runs [read: 2026-12-15, cancho-robot at 50a5354, compiler 431f7628, torch 2.15 on CPU; four runs at a time on
one machine, so the wall times are not clean].** 200 updates of 30,720 cycles, 8 inputs, the source's model. Final
distance in mm at evaluation seeds 1, 1001, 2001, and their mean; within 1 cm of 600; refused:

| seed | `reach_ppo` (cancho) | `c1_reach_ppo.py` (torch) |
|---|---|---|
| 1 | 6.8, 6.5, 6.7: **6.68**; 504; 0 | 5.3, 6.0, 6.1: **5.83**; 537; 0 |
| 2 | 5.7, 5.9, 6.3: **5.95**; 537; 0 | 5.0, 5.7, 5.9: **5.54**; 561; 30 |
| 3 | 5.7, 6.0, 5.9: **5.85**; 535; 0 | 5.6, 6.1, 5.9: **5.85**; 531; 0 |
| 4 | 6.3, 6.7, 6.4: **6.47**; 512; 0 | 6.3, 6.9, 6.6: **6.62**; 507; 0 |

- **C1's own pass: passed.** Both policies (and the two later ones) end under 13 mm on every evaluation seed, with
  no request refused.
- **Equal to torch's, as fixed: FAILED for seed 1.** The bound was 10% above the worse of torch's seeds 1 and 2,
  6.41 mm; cancho's seed 2 is 5.95, its seed 1 is 6.68, 15% above. That is the result of the exit as written.
- **The same evaluation: passed** (`scripts/c2_loop.py`, below).

**What seeds 3 and 4 add [read; run after the result above, not part of the exit].** The bound was tighter than
torch's own spread: torch's seed 4 ends 20% behind its seed 2. Over four seeds each, cancho's means are 5.85 to 6.68
(mean 6.24) and torch's 5.54 to 6.62 (mean 5.96): the ranges overlap, cancho's worst is 1% behind torch's worst, and
a difference of 0.28 mm between means whose own spread is 0.4 to 0.5 mm is not shown at four seeds [derived]. A
small real cost of this trainer is not ruled out either. The mean reward in training is inside torch's at every
point looked at: at updates 50, 100, 150, 200, cancho -0.0137 to -0.0141, -0.0120 to -0.0124, -0.0115 to -0.0118,
-0.0112 to -0.0115; torch -0.0137 to -0.0170, -0.0121 to -0.0146, -0.0115 to -0.0133, -0.0113 to -0.0122.

**Wall time [read].** 820 to 870 s a run here against 155 to 275 s for torch (107 s alone, section 49): three to
five times slower, 4.2 s an update, of which the 40 steps of Adam are about 3.6 s (0.09 s a minibatch of 4,096 rows,
one core, binary64, a bounds check an access). The two backends of the compiler give the same parameters bit for
bit and the same time. It is slower and it is enough: a round's 400 updates are half an hour.

**The second implementation [read: `scripts/c2_loop.py build/ppo build/reach_ppo build/reach_env`, 22 checks, 21
without torch].** numpy over `reach_env`'s pipe. The generator against its published first numbers and bit for bit
over 100,000; the starting parameters; the growth from 8 to 13 inputs. The evaluation's three lines byte for byte,
for 8 and 13 inputs, another model, the basket. And one whole update of 130 cycles of 11 environments on a family of
three models with `--held` and `--init`, from the experience `--dump` leaves: every observation, reward and end is
what `reach_env` gives for the actions taken; every action is the mean plus the spread times the next normal of the
generator's stream; the log-probabilities, the values, the advantages; and the parameters after two epochs of
minibatches are torch's in float64 to 1e-9 of how far they moved. 23 faults were planted in the trainer, the
generator and the start, one at a time: 22 failed a check, and the one that did not was a line written twice
(the request put at rest in two places), now written once and seen failing. One fault was found, not planted: the
generator's scale was 1/m1 where the published one is 1/(m1 + 1).

Also [read]: torch's seed 1 policy, converted by `scripts/c2_convert.py`, is scored by `reach_ppo eval` as torch
scores it on two evaluation seeds and 9 micrometres apart on the third (float32 against binary64).

**What is still torch [read].** Nothing in training; section 55 moves cancho-os's round.

## 55. Twelve seeds, the precision found to matter, and cancho-os's round without torch (2026-12-15)

**Twelve seeds [read: seeds 1 to 12, 200 updates each, as section 54; the mean final distance over the three
evaluation seeds, mm].**

| trainer | seeds 1 to 12 | mean | sd |
|---|---|---|---|
| `reach_ppo`, cancho, binary64 | 6.68 5.95 5.85 6.47 6.87 5.15 5.80 6.88 7.18 6.93 6.80 5.85 | 6.37 | 0.63 |
| `c1_reach_ppo.py`, torch, float32 | 5.82 5.54 5.85 6.62 6.26 5.80 5.51 5.98 6.37 5.53 4.76 5.93 | 5.83 | 0.48 |
| the same script in float64 | 6.49 5.37 6.18 7.12 7.60 5.64 5.15 7.07 6.30 7.12 7.17 6.89 | 6.51 | 0.79 |

Section 54's four seeds could not tell; twelve do. cancho's policies end 0.54 mm behind torch's as it is (t 2.35).
Against torch in float64 they are 0.14 mm ahead (t -0.5): no difference. torch in float64 is itself 0.68 mm behind
torch in float32 (t 2.5). The float64 script is `c1_reach_ppo.py` with every `np.float32` made `np.float64` and
`torch.set_default_dtype(torch.float64)`, nothing else [read].

**What it means [derived].** The trainer here is torch's, as far as twelve seeds see, when torch counts as it does.
The 9% is the arithmetic: on this task, training in float32 ends closer than training in float64. Why is
**[unknown]**: nothing was measured that explains it (rounding acting as noise on small gradients is a guess, not a
finding). Two ways on, neither taken: train in binary32 here (cancho has `f32` slices; the update would be checked
against torch in float32 to a looser bound), or leave it, since on the arm the difference between policies has been
decided by the gate, not by tenths of a millimetre in the simulator. Not looked at: whether it holds with 13 inputs
or from a trained start.

**Corrected 2026-12-15 [read: section 57].** "The 9% is the arithmetic" is not what the next measurement shows.
The same twelve seeds trained here in binary32 end at 6.25 mm, where binary64 ended at 6.37: the width alone moves
nothing that twelve seeds see. What separates torch in float32 from the other three rows is not known.

**From a trained start [read: cancho-os docs/rounds.md, "Training without torch"].** Round 5 replayed from round 4's
policy (1.65 mm in the simulator): 400 updates on the family end 2.26 and 1.99 mm here, 1.98 and 1.63 mm with torch
that day. Neither improved on the start; two seeds.

**cancho-os's round [read].** `reach_ppo weights PARAMS OUT` writes the board's file from saved parameters (checked
for 8 and 13 inputs; a fault that wrote 13 as 8 was not caught by the first check and is by the second). With it
cancho-os `train/round.sh` trains and exports with `reach_ppo` alone: round 4's policy converted by
`scripts/c2_convert.py` gives a weights file byte for byte the one `c1_export.py` wrote. `c1_export.py`'s
`inputs.txt` and `expected.txt` are fixtures already kept in cancho-robot and cancho-os and are not made by a round.
torch is now only where the design allows it: scripts that compare.

## 56. C2, step 3: a round's targets and its family of models in cancho (2026-12-15)

**What was left [read: cancho-os train/round.sh].** After section 55 a round still ran two Python scripts of this
package as tools, not as comparisons: `c1_reach_plan.py --targets-only` (the six targets of a seed, with numpy) and
`c1_family.py` (the family of models training is spread over).

**What was built [read].** Two commands of `reach_ppo`:

- `reach_ppo targets SEED N OUT [--model M]` writes the targets of N stage 0 environments seeded SEED and on. A
  target is the gripper at rest cut to a micrometre plus the first observation's target-less-gripper rounded to one,
  which is what the script computed from `sim_driver where` and `reach_env`'s first lines.
- `reach_ppo family SEED EXTRA FIT...` prints the fits (one that repeats left out) and EXTRA models each a step or
  none from a fit drawn, with section 51's steps and bounds.

**Checked [read: scripts/c2_targets.py, in the gate, 13 checks].** `targets` gives byte for byte the script's file for
five seeds (0 to 123,456,789) with the source's model and with a fitted one. `family` is checked by what it must be:
the fits first, every other line a step or none from a fit inside the bounds, each of the fifteen moves seen, both
fits drawn from, a seed repeatable, another seed different, 65 models and a file that is not a model refused. Sixteen
faults put in the new code one at a time were each caught.

**What differs [derived].** `family` draws with lib/rl/draw.cho, the script with Python's generator: a seed gives
another family than it gave before, of the same kind. No round's result is reproduced through the family, so nothing
recorded depends on it; a round replayed from kept training outputs does not use it at all.

**What Python still does in a round [read].** `reach_real.py` in cancho-robot's tests scores the arm's episodes
against the simulator: a judge. `c1_reach_plan.py` and `c1_family.py` stay as the second implementations the check
runs against and reads from.

## 57. Training in binary32: built, held to torch and numpy, and it does not close the gap (2026-12-15)

**Why [read: section 55].** Twelve seeds put this trainer 0.54 mm behind torch as it is (float32) and level with torch
in float64, and section 55 concluded the arithmetic was the cause. The way to test that is to train in binary32
here.

**What was built [read].** `lib/rl/ppo32.cho`: `loss`, `adam` and `gae` of `lib/rl/ppo.cho` with the same arguments,
every sum, product and quotient a binary32 one (the compiler's `f32`; tanh, exp and the logarithm are binary64's
rounded once). The slices stay `[float]`, each number a binary32 widened, so a caller keeps one set of arrays and
files. `reach_ppo train --f32` uses it: what is seen and the reward are rounded once, the action is the binary32
mean plus the spread times the normal drawn, its log-probability torch's `Normal.log_prob` expression, the
advantages numpy's loop of `c1_reach_ppo.py`. Where torch's order of adding is its own and accurate (a mean or a
norm over a batch) it is binary64 rounded once; a layer's sum and a gradient's sum over the rows are binary32,
in order. `ppo` takes a setting for it (the eighth of nine for `loss` and `steps`, a fifth for `gae`). Without
`--f32` nothing changed: section 54's checks pass as before. The evaluation at the end is binary64's on the binary32
parameters.

**Checked [read: `scripts/c2_f32.py build/ppo build/reach_ppo`, 30 checks, in the gate when torch is here].**

- Against torch in float32, on section 53's batches: the loss's four numbers to 1e-7 of the largest, every gradient
  to 8e-7 (bounds 1e-6 and 1e-5); 25 and 10 updates in a row, the parameters after to 2.5e-5 of how far they moved
  (bound 1e-3). torch adds a matrix product in its own order, so this is a bound and not the bit.
- Against numpy in float32 written in this file's order: the loss and every gradient **bit for bit** (8 inputs 64
  rows, 13 inputs 300 rows: 0 of 9,871 and 0 of 10,511 numbers differ); one step of Adam from the tool's gradient
  bit for bit, clipped and not; the advantages bit for bit, with a second gamma and lambda.
- Every number written under the setting is a binary32, and without it is not.
- The trainer, from what `--f32 --dump` leaves for one update of 8 and of 13 inputs: everything seen, drawn,
  rewarded and learnt is a binary32; each action is the binary32 mean plus the spread times the generator's next
  normal, and each log-probability and value numpy's, bit for bit; the advantages bit for bit; the parameters after
  numpy's to a hundredth of the step.

Forty faults were planted one at a time, thirty in the update and ten in the trainer: a sum left in binary64, a
product in another order, a constant rounded twice, the setting ignored, and section 53's twelve. 38 failed a check.
The two that did not are the same arithmetic written otherwise (twice a square in the other order, where doubling is
exact; a sum of two binary32 taken in binary64 and rounded, which is the binary32 sum).

**The twelve seeds [read: seeds 1 to 12, 200 updates, as section 55; cancho-robot at 47fb1c0, compiler 431f7628;
six runs at a time].** The mean final distance over the three evaluation seeds, mm:

| trainer | seeds 1 to 12 | mean | sd |
|---|---|---|---|
| `reach_ppo --f32`, cancho, binary32 | 5.63 6.48 6.30 5.45 5.80 6.69 6.58 7.58 6.28 5.99 6.23 6.05 | 6.25 | 0.56 |
| `reach_ppo`, cancho, binary64 (section 55) | | 6.37 | 0.63 |
| `c1_reach_ppo.py`, torch, float32 (section 55) | | 5.83 | 0.48 |
| the same script in float64 (section 55) | | 6.51 | 0.79 |

No request refused in any evaluation; 457 to 550 of 600 episodes end within 1 cm. The mean reward at updates 50,
100, 150, 200 is -0.0135 to -0.0161, -0.0119 to -0.0127, -0.0115 to -0.0120, -0.0111 to -0.0116.

**What it says [derived].** Binary32 here is 0.11 mm ahead of binary64 here (t -0.5): no difference. It is 0.42 mm
behind torch in float32 (t 2.0), as binary64 was 0.54 behind (t 2.35). So the width of the arithmetic is not what
puts torch's float32 runs ahead, and section 55's sentence is corrected there. What is left to tell torch in float32
from the other three rows is **[unknown]**. Not excluded: torch's generator gives other numbers in float64 than in
float32, so section 55's two torch rows differ in every draw and not only in width, and a t of 2 to 2.5 between two
rows of twelve is not a strong finding; torch's order of adding in a matrix product; chance. (2026-12-17: on the
basket, section 61, torch in float64 ends closer than torch in float32, the other way round. Chance is the
likeliest of these.)

**Cost [read].** 907 to 913 s a run, six at a time; three updates alone take 13.9 s in binary32 and 12.4 s in
binary64. Binary32 is about a tenth slower here, since each number is converted where it is read.

**Where it stands.** `--f32` stays as an option and is not what a round uses: cancho-os `train/round.sh` trains in
binary64 as before, and nothing measured says it should change.

## 58. The update twice as fast, to the bit (2026-12-15)

**Where the time went [read: section 54; `sample` on `ppo steps`, 40 updates of 4,096 rows].** 3.45 s for 40
updates, in two loops and tanh. A layer's output was one sum, `sum = sum + w x` 64 times: each addition waits for
the one before, and the compiler may not reorder a float sum (cancho `docs/f32.md`: the optimiser does not
reassociate), so a layer ran at the speed of one addition at a time. The gradient's loops read and wrote several
slices by computed places, each access checked.

**What changed [read: `lib/rl/ppo.cho`, `lib/rl/ppo32.cho`].** Nothing in the arithmetic.

- `layer` sums eight outputs side by side, each in its own order over the inputs. Eight sums do not wait for each
  other.
- `backward` takes each row of weights and of gradients as a slice of its own length and runs one loop a slice, so
  the compiler sees loops it can vectorise.

Every number is produced by the same operations in the same order as before.

**Measured [read: this machine, one run alone unless said].**

| | before | after |
|---|---|---|
| `ppo steps`, 40 updates of 4,096 rows, 8 inputs | 3.45 s | 1.55 s |
| the same, 13 inputs | 3.77 s | 1.67 s |
| the same, 8 inputs, binary32 | 3.93 s | 1.98 s |
| `reach_ppo train`, 3 updates and the evaluation | 12.4 s | 6.2 s |
| the same with `--f32` | 13.9 s | 7.4 s |
| `reach_ppo train`, 10 updates and the evaluation | | 18.6 s |

An update is about 1.8 s where section 54 measured 4.2 s: a run of 200 updates about 6 minutes for 14, a round's 400
updates about 12 for 28. torch alone took 107 s for 200 (section 49), so this is still more than three times torch.

**The same bits [read].** The output files of the three `ppo steps` runs above are byte for byte the ones the code
before wrote. `reach_ppo train --seed 1 --updates 3`, with and without `--f32`, writes the same `policy.f64` as
before. Seed 1 trained for 200 updates writes the `policy.f64` and `eval.txt` kept from section 55's run of
the first trainer, byte for byte, and with `--f32` section 57's. The gate passes, with sections 53, 54 and 57's
checks unchanged.

**Faults planted [read].** Fourteen in the new loops, one at a time, against `scripts/c2_update.py` and
`scripts/c2_f32.py`: a neighbour's weights or bias, the single loop's bias, a gradient from the wrong layer or
all in one row, a binary32 sum left in binary64. Thirteen failed a check. The one that did not leaves the last eight
outputs to the single loop, which gives the same numbers.

**What is left [derived from the same sample].** After the change more than half of the update's time is tanh
(`std.math`'s, fdlibm's through `expm1`): 256 a row, a million an update of a minibatch. Its bits are the library's
and are not changed here. The forward pass of each row does not depend on any other row, so threads could share it
out and leave the gradient's sums in one order, which keeps the bits: section 59.

## 59. The forward passes on threads, to the bit (2026-12-15)

**What was built [read: `lib/rl/par.cho`, `lib/rl/ppo.cho`].** A row's two forward passes depend on no other row.
`ppo.passes` makes them for one row and leaves the hidden layers and outputs (262 numbers); `ppo.loss_given` is
`ppo.loss` taking them from there. `par.loss` shares a minibatch's rows over up to eight threads, in order and as
evenly as they go, each thread a job with its own copy of the parameters, its own copy of its rows and its own room;
nothing is shared while they run. One thread then takes the gradient row after row as before. Every sum that has an
order keeps it, so the numbers do not depend on the number of threads. `reach_ppo train --threads N` (1 to 8, binary64
only) and the ninth setting of `ppo` use it. Without the option nothing runs on a second thread.

**The same bits [read].** `ppo loss` and `ppo steps` with 1, 2, 3, 5 and 8 threads write the bytes written with none,
for 4,096, 517, 5 and 2 rows (`scripts/c2_update.py`, 17 checks). Section 54's training of a family with `--held`
and `--init`, run again with `--threads 3`, writes the same parameters, weights, evaluation and experience
(`scripts/c2_loop.py`, 25 checks). Seed 1 trained for 200 updates with eight threads writes the `policy.f64` of
section 55's run of the first trainer, byte for byte.

**Measured [read: this machine, 12 fast cores, one run alone].**

| | no threads | 2 | 4 | 8 |
|---|---|---|---|---|
| `ppo steps`, 40 updates of 4,096 rows, 8 inputs, with its files | 1.79 s | 1.06 s | 0.76 s | 0.67 s |
| `reach_ppo train`, 10 updates and the evaluation | 18.6 s | | 12.5 s | 11.5 s |
| `reach_ppo train`, 200 updates and the evaluation | 353 s (two runs at once) | | | 215 s |

A run of 200 updates is 3 minutes 35 seconds where section 54 measured 820 to 870 s: four times faster, a round's
400 updates about 7 minutes for 28. torch alone took 107 s for 200, so this is twice torch's time. The eight threads
use 374 s of processor for the 215 s: what is left is one thread's, the gradient pass, the experience and the copies.

**Faults planted [read].** Fifteen, one at a time, against the two scripts: rows left over given to no job, a job
begun in the wrong place or given another's rows, a parameter not copied, passes gathered in the wrong place or not
gathered, a layer kept or taken from the wrong place, the trainer's threads with another clip, a pool too small.
Fourteen failed a check. The one that did not makes the tool ignore its threads: the numbers are the same by
construction, so no check of numbers can see it; only the time does.

**A limit of the compiler met [read: compiler 431f7628].** A function that starts a sixth thread from its own
reference parameters is refused ("the compiler has no code for what is here"); five are accepted, and eight started
from the fields of one struct are. `par.cho` starts its threads from the pool's fields. Not reported yet.

**Not done [read].** `--f32` has no threads. The experience (the simulator and the policy on 256 environments) is
one thread's. cancho-os `train/round.sh` does not pass `--threads` yet.

## 60. A basket episode's request, with `--held` (2026-12-16)

**What was wrong [read].** `reach_ppo` with `--held` and `--basket` or `--half` kept the request it shows the policy
as if every episode were stage 0's: begun at the rest pose, kept in stage 0's box. cancho-robot's task begins a
basket episode at `reach.ready` and keeps its request in the basket's wider box (`least_in`, `most_in`). So the five
held inputs were wrong for every basket episode: about 45 degrees out in two joints and 190 in the wrist at the
first cycle. Round 6's policy, which cancho-os ran on the arm over the basket at 1.9 mm, scored 46 mm with none of
600 within 1 cm. With 8 inputs nothing was wrong, and nothing was wrong for stage 0's targets: sections 54 to 59 and
cancho-os's rounds 5 and 9 used only those.

**Why [read].** The trainer was written from `scripts/c1_reach_ppo.py` on main, and so was `scripts/c2_loop.py`. The
Python that tracks a basket episode's request is in pull request 33 (branch `round6-basket`, 2026-12-11), which
trained round 6 and was never merged. The second implementation had the same hole as the first because both were
written from the same file: section 54's check of the basket was with 8 inputs only.

**What was done [read: `tools/reach_ppo/main.cho`, `start_of`, `cycle`].** The request begins where the episode's
zone begins (`reach.zone_of`), and is kept in that zone's box. `scripts/c2_loop.py` does the same from the seeds, as
pull request 33's Python does, and has three more checks: a policy of 13 inputs scored with `--basket` and with
`--half`, byte for byte, and one update of 260 cycles of 6 environments with `--half` gone over, episodes of both
kinds among them. The three fail on the trainer of before. Five faults planted in the change each fail one or more.

**Held to what round 6 measured [read].** Round 6's policy, converted, with round 6's model:

| targets | this trainer before | now | torch, 2026-12-11 (cancho-os `rounds/6/eval1.log`) |
|---|---|---|---|
| the basket, three seeds of 200 | 46.5, 46.4, 46.4 mm; 0 of 600 within 1 cm | 1.039, 0.986, 0.951 mm; 600 of 600 | 1.037, 0.982, 0.952 mm; 600 of 600 |

The returns are the same whole numbers (-392, -396, -393); the last micrometres differ as float32 does from
binary64. That log is the one thing here neither implementation of this repository wrote.

**Not done [read].** Pull request 33 is still open: the Python trainer on main cannot train round 6. (Corrected
2026-12-17: this said that no training with `--basket` or `--half` had been run to its end with this trainer.
Section 61 runs twelve.)

## 61. Twelve seeds over the basket: this trainer and torch end in the same place (2026-12-17)

**What was run [read].** Round 6's training (cancho-os docs/rounds.md): from the policy trained before it, `--held`,
half the targets over the basket (`--half`), 400 updates, round 6's family of eight models and round 6's model;
seeds 1 to 12, with this trainer (binary64, `--threads 4`), with torch in float32 and with torch in float64. torch's
trainer is pull request 33's `scripts/c1_reach_ppo.py --zone half`, two threads a run; its float64 copy differs in
the type alone, as section 55's did. Every policy was converted (`scripts/c2_convert.py`) and scored by `reach_ppo
eval` on round 6's model: three seeds of 200 targets, so 600 a policy, for each kind of target.

**Result [read].** The mean distance left at an episode's end, in mm, over twelve policies; the spread is between
policies.

| trainer | the basket | half and half | stage 0's |
|---|---|---|---|
| this one, binary64 | 1.17 (sd 0.23) | 1.78 (sd 0.32) | 2.38 (sd 0.54) |
| torch, float32 | 1.26 (sd 0.20) | 1.79 (sd 0.20) | 2.33 (sd 0.34) |
| torch, float64 | 1.10 (sd 0.21) | 1.64 (sd 0.16) | 2.18 (sd 0.23) |

Over the basket all 36 policies end every one of their 600 targets within 1 cm. The policy all begin from ends
1.90, 2.44 and 2.91 mm. Paired by seed over the basket: this trainer less torch in float32, -0.09 mm (t -1.0); less
torch in float64, +0.07 mm (t +0.9); torch in float64 less torch in float32, -0.15 mm (t -2.5).

**What it says [derived].** Over the basket this trainer and torch are not told apart: it lies between torch's two,
and a seed moves a policy by 0.2 mm, more than either difference. The two seeds first trained (1.32 and 1.52 mm,
against torch's 1.00 and 1.20) were among this trainer's worst of the twelve; two seeds say nothing here. And torch
in float32 is not ahead of torch in float64 as in section 55: it is behind by about as much. Section 55's 9% is then
no property of float32: twice a t near 2.5, once each way, is what chance gives often enough.

**Cost [read].** This trainer's twelve, three at a time: 2,000 s, 500 s for three. torch's own count for one run of
six at a time: 278 s in float32, 317 s in float64.

**Not shown [read].** Nothing of this was on the arm: it is the simulator on one fitted model. The spread of this
trainer's policies on stage 0's targets is wider: sd 0.54 against torch's 0.34 (a ratio of variances of 2.5, not
rare with twelve and twelve) and 0.23 (5.7, which chance gives less than once in a hundred). Over the basket the
three spreads are the same. Whether this trainer's policies differ more from seed to seed on stage 0's targets is
**[unknown]**; it is one of nine such comparisons here, and was not looked for beforehand.
**Corrected 2026-12-17:** asked beforehand of twelve new seeds, it is not wider (section 62), and one policy of
these twelve has been on the arm since (section 62, the end).

## 62. Twelve more seeds: the wider spread was chance, and one policy on the arm (2026-12-17)

**The question, fixed before the runs [read].** Section 61 left one thing open: on stage 0's targets this trainer's
twelve policies differed more from each other than torch's in float64 (sd 0.54 against 0.23, a ratio of variances of
5.7). It was found by looking, among nine comparisons. So the question was written down first, and then asked of
seeds nobody had seen: is the ratio of variances, this trainer over torch in float64, on stage 0's targets, above
2.8 (what chance gives one time in twenty with twelve and twelve, one-sided) for seeds 13 to 24?

**What was run [read].** Section 61's training and scoring, unchanged, for seeds 13 to 24: 36 more policies.

**Result [read].** The mean distance left, in mm, over the twelve new policies; the spread is between policies.

| trainer | the basket | half and half | stage 0's |
|---|---|---|---|
| this one, binary64 | 1.23 (sd 0.23) | 1.73 (sd 0.22) | 2.22 (sd 0.23) |
| torch, float32 | 1.24 (sd 0.14) | 1.81 (sd 0.28) | 2.39 (sd 0.52) |
| torch, float64 | 1.15 (sd 0.15) | 1.73 (sd 0.10) | 2.32 (sd 0.21) |

The ratio asked about is 1.25: not above 2.8. Over the basket all 36 again end every one of 600 targets within 1 cm.
Over all 24 seeds:

| trainer | the basket | half and half | stage 0's |
|---|---|---|---|
| this one, binary64 | 1.20 (sd 0.23) | 1.75 (sd 0.27) | 2.30 (sd 0.41) |
| torch, float32 | 1.25 (sd 0.17) | 1.80 (sd 0.24) | 2.36 (sd 0.43) |
| torch, float64 | 1.13 (sd 0.18) | 1.69 (sd 0.14) | 2.25 (sd 0.22) |

Paired by seed over the basket, 24 seeds: this trainer less torch in float32, -0.05 mm (t -0.8); less torch in
float64, +0.08 mm (t +1.6).

**What it says [derived].** The wider spread on stage 0's targets was chance: asked of new seeds it is not there,
and this time torch in float32 has the one far policy (seed 24, 3.90 mm) and the sd of 0.52. Section 61's reading
stands with twice the seeds: over the basket the three are not told apart, each within 0.1 mm of the others, where a
seed moves a policy by 0.2 mm.

**Not shown [read].** The 24-seed spreads on stage 0's targets include the twelve that raised the question, so their
ratio (3.5 against torch in float64) answers nothing. One thing was seen in both sets and not asked beforehand: on
the half-and-half targets torch in float64 is the tightest of the three (ratios of 4.0 and 4.9 with this trainer,
which is as wide as torch in float32 there). Whether float64 torch's policies differ less from seed to seed on those
targets is **[unknown]**; no round uses torch in float64.

**One of these policies on the arm [read].** The same day, the owner at the power: this trainer's seed 7 (0.93 mm
over the basket in the simulator, the closest of the first twelve) and round 6's torch policy ran the same 48
basket targets on the real arm, eight runs of six each, none of 15,552 cycles refused. This trainer's policy ended
1.20 mm from the targets (the worst 2.2), torch's 1.69 mm (the worst 3.4), all 96 within 1 cm; paired by target,
-0.49 mm (t -4.1). cancho-os docs/rounds.md has the run. It compares two policies, one chosen from twelve by the
simulator and one from two: it shows that a policy this trainer made reaches on the arm as torch's does, not that
the trainer is better.

## 63. A round's targets over the basket (2026-12-17)

**Why [read].** cancho-os's `train/round.sh` gets a round's targets from `reach_ppo targets`, which drew stage 0's
alone. A round over the basket was therefore run by hand, with the target files round 6's Python wrote
(cancho-os docs/rounds.md, 2026-12-17).

**What [read].** `reach_ppo targets SEED N OUT [--model M] --basket` draws them in the basket (`reach.basket()`,
as `reach_env --basket`). A target is counted from where the episode begins: the gripper at the tick nearest
`reach.ready`, since the simulator begins a basket episode at a tick (`reach.reset_in`), not at the degrees. Counted
from the degrees themselves every target is 0.28 mm off (0.13, -0.02 and 0.25 mm along the three axes), which the
first build did and round 6's files showed.

**Held to [read].** `scripts/c1_reach_plan.py --targets-only --basket` (Python, numpy over `reach_env` and
`sim_driver`): byte for byte over five seeds and two models. Round 6's eight target files of 2026-12-11, which the
arm reached, are byte for byte what this writes for seeds 60000 to 60700 with round 6's model; the first two lines
are a check. Five checks more in `scripts/c2_targets.py` (18). Two faults planted (a tick further; stage 0's zone)
each fail three of them.
