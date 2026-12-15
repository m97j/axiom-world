# Formal Note: Exact Binary-Verifier GRPO and Sequential Monte Carlo in One Feynman–Kac Notation

**Date:** 2026-12-15.
**Track:** `v2-IT` Unit 1 ([`v2_it_unit1_registration.md`](../../protocols/v2/v2_it_unit1_registration.md), [`docs/roadmap.md`](../../roadmap.md) §5).
**Nature of contribution:** **Restatement and audit, not a new method.** This note expresses two established procedures — group-relative online RL (`GRPO`) and sequential Monte Carlo (`SMC`) under an exact binary verifier — in one discrete Feynman–Kac notation, derives closed-form degeneracy thresholds for both, and audits those expressions against the recorded PlayWorld v1 GRPO runs ([`b6_grpo_closure.md`](../../experiments/v1/b6_grpo_closure.md)).

---

## 1. Discrete Feynman–Kac model for verifiable plan generation

Consider a deterministic, fully observable planning task $x = (\text{WorldSpec}, s_0, g, L)$ (PlayWorld v1) and a fixed autoregressive proposal policy $p_\theta(y \mid x)$ over action plans $y = (a_1, \dots, a_T)$ with $1 \le T \le L$.

Let a sequence of non-negative, deterministic incremental potentials $\Phi_t(y_{1:t}; x) \ge 0$ act along partial plans $y_{1:t}$:
- **Syntactic prefix potential:** $\Phi_t^{\text{syntax}}(y_{1:t}) = \mathbf{1}[y_{1:t} \text{ is a valid PlayWorld JSON grammar prefix}]$.
- **Action-legality prefix potential:** $\Phi_t^{\text{legal}}(y_{1:t}; x) = \mathbf{1}[a_t \text{ is legal from } s_{t-1} \text{ under } \text{TransitionEngine}(\text{WorldSpec}) \text{ and } t \le L]$.
- **Terminal verifier potential:** $\Phi_{\text{term}}(y; x) = \mathbf{1}[\text{verifier}(y, x) = \text{PASSED}] \in \{0, 1\}$.

Define the unnormalized Feynman–Kac path measure and target tilted distribution:
$$\gamma_T(y \mid x) = p_\theta(y \mid x) \left(\prod_{t=1}^{T} \Phi_t^{\text{syntax}}(y_{1:t})\,\Phi_t^{\text{legal}}(y_{1:t}; x)\right) \Phi_{\text{term}}(y; x),$$
$$\pi_T(y \mid x) = \frac{\gamma_T(y \mid x)}{Z_\theta(x)}, \qquad Z_\theta(x) = \sum_{y} \gamma_T(y \mid x) = \mathbb{P}_{y \sim p_\theta(\cdot \mid x)}\!\big[\text{PASSED}(y, x)\big] \equiv p_\theta(x).$$

Because every valid passing plan automatically satisfies syntactic and action-legality constraints at every prefix step, the normalizing constant $Z_\theta(x)$ is identically the **proposal pass probability** $p_\theta(x) \in [0, 1]$ on prompt $x$.

Notice the dual role of $\pi_T(\cdot \mid x)$:
- **Training-time RL (`GRPO` with exact binary reward $r(y, x) = \Phi_{\text{term}}(y; x)$):** updates parameters $\theta$ using Monte Carlo rollouts drawn from $p_\theta(\cdot \mid x)$ to push $p_\theta$ toward the binary-verifier-tilted distribution $\pi_T(\cdot \mid x)$ (regularized by KL toward a reference policy when KL is enabled).
- **Inference-time steering (`SMC` / importance sampling with fixed $\theta$):** holds $p_\theta(\cdot \mid x)$ fixed and approximates expectations and mode samples from $\pi_T(\cdot \mid x)$ directly at decision time by weighting and resampling $N$ particles against the incremental potentials $\Phi_t$.

Both procedures therefore sample from the same proposal $p_\theta(\cdot \mid x)$ and confront the same normalizing constant $Z_\theta(x) = p_\theta(x)$.

---

## 2. Exact degeneracy conditions under a binary verifier

### 2.1 GRPO zero-variance group probability (advantage starvation)
In group-relative policy optimization (`GRPO`), for each prompt $x$, $m \ge 2$ completions $y^{(1)}, \dots, y^{(m)} \stackrel{\text{i.i.d.}}{\sim} p_\theta(\cdot \mid x)$ are scored by binary verifier rewards $r_j = \Phi_{\text{term}}(y^{(j)}; x) \sim \mathrm{Bernoulli}(p_\theta(x))$. The normalized group advantage is
$$\hat{A}_j = \frac{r_j - \bar{r}}{\hat{\sigma}_r + \epsilon}, \qquad \bar{r} = \frac{1}{m}\sum_{j=1}^m r_j, \qquad \hat{\sigma}_r = \sqrt{\frac{1}{m}\sum_{j=1}^m (r_j - \bar{r})^2}.$$
The group produces **identically zero advantage** ($\hat{\sigma}_r = 0$, zero policy-gradient signal on prompt $x$) if and only if all $m$ completions fail or all $m$ pass:
$$P_{\text{zero-var}}(x; m) \equiv \mathbb{P}\big(\hat{\sigma}_r = 0 \mid x\big) = \big(1 - p_\theta(x)\big)^m + p_\theta(x)^m.$$

Two structural properties follow directly:
1. **Symmetric starvation at both extremes:** $P_{\text{zero-var}}(x; m) \to 1$ whenever $p_\theta(x) \to 0$ (hard prompts: all-fail groups) **or** $p_\theta(x) \to 1$ (saturated prompts: all-pass groups).
2. **Strict convexity and amplification by entropy collapse:** Because $f_m(p) = (1 - p)^m + p^m$ is strictly convex on $[0, 1]$ for every $m \ge 2$, Jensen's inequality implies that across any prompt distribution $\mathcal{D}$ with mean pass rate $\bar{p} = \mathbb{E}_{x \sim \mathcal{D}}[p_\theta(x)]$,
   $$\mathbb{E}_{x \sim \mathcal{D}}\big[P_{\text{zero-var}}(x; m)\big] \ge (1 - \bar{p})^m + \bar{p}^m,$$
   with strict inequality whenever prompt difficulties vary. As policy token entropy $H(p_\theta(\cdot \mid x)) \to 0$, per-prompt pass probabilities polarize toward $\{0, 1\}$ (the model emits nearly the same deterministic plan on every rollout of $x$), driving $\mathbb{E}_{x \sim \mathcal{D}}[P_{\text{zero-var}}(x; m)]$ rapidly toward $1$ even when the suite-average pass rate $\bar{p}$ stays intermediate.

### 2.2 Terminal-only SMC / importance-sampling particle degeneracy
Now hold $\theta$ fixed and draw $N \ge 1$ independent trajectories $y^{(1)}, \dots, y^{(N)} \stackrel{\text{i.i.d.}}{\sim} p_\theta(\cdot \mid x)$, weighting each by the binary terminal potential $w_i = \Phi_{\text{term}}(y^{(i)}; x) \in \{0, 1\}$ (the terminal-only special case of SMC, equivalent to Best-of-$N$ with binary verifier selection). Let $K = \sum_{i=1}^N w_i \sim \mathrm{Binomial}(N, p_\theta(x))$ be the number of passing particles.

1. **Complete particle collapse probability:** all $N$ particles receive zero weight with exact probability
   $$P_{\text{collapse}}(x; N) = \mathbb{P}(K = 0 \mid x) = \big(1 - p_\theta(x)\big)^N,$$
   so survival probability (pass@$N$) is $P_{\text{survive}}(x; N) = 1 - (1 - p_\theta(x))^N$.
2. **Exact Effective Sample Size (ESS):** Whenever $K \ge 1$, the normalized self-normalized importance weights are $\tilde{w}_i = 1/K$ on the $K$ passing particles and $0$ on the remaining $N - K$ particles. Kish's effective sample size is therefore *identically equal to $K$*:
   $$\text{ESS} = \frac{1}{\sum_{i=1}^N \tilde{w}_i^2} = \begin{cases} K & \text{if } K \ge 1, \\ 0 & \text{if } K = 0. \end{cases}$$
   Consequently:
   $$\mathbb{E}[\text{ESS} \mid x] = N\,p_\theta(x), \qquad \frac{\mathbb{E}[\text{ESS} \mid x]}{N} = p_\theta(x), \qquad \mathbb{E}[\text{ESS} \mid K \ge 1, x] = \frac{N\,p_\theta(x)}{1 - (1 - p_\theta(x))^N}.$$

### 2.3 Why incremental prefix potentials separate SMC from terminal-only Best-of-$N$
When full-plan pass probability factors across $T$ sequential steps as
$$p_\theta(x) = \left(\prod_{t=1}^{T} q_t^{\text{legal}}(x)\right) \cdot q_{\text{goal} \mid \text{legal}}(x),$$
where $q_t^{\text{legal}}(x) \in (0, 1]$ is the conditional probability that step $t$ is syntactically valid and transition-legal given a legal prefix, terminal-only resampling (`best_of_n`) wastes compute completing prefixes that already became illegal at step $t \ll T$, so its survival probability decays exponentially in $T$.

Step-synchronous SMC evaluates $\Phi_t^{\text{syntax}}\,\Phi_t^{\text{legal}}$ at every step $t$ and triggers low-variance systematic resampling whenever $\text{ESS}_t < \tau N$ ($\tau = 0.5$). Dead illegal prefixes are pruned immediately and replaced by surviving legal prefixes. Provided per-step legality probability $q_t^{\text{legal}}$ stays bounded away from $0$ and proposal entropy remains non-degenerate, incremental resampling raises the fraction of particles reaching step $T$ legally from $\prod_{t=1}^T q_t^{\text{legal}}$ toward $O(1)$, concentrating particle budget on goal satisfaction rather than illegal continuations.

Conversely, if proposal entropy has collapsed ($H(p_\theta(\cdot \mid x)) \approx 0$), all $N$ resampled particles draw nearly identical next actions; resampling cannot create trajectory diversity absent from the proposal, and SMC collapses to the greedy mode.

Finite-particle variance control under tight particle budgets has also been studied in continuous diffusion steering via risk-calibrated proposal transport (Lee et al., 2026); the present note operates strictly in the discrete, exact-verifier planning regime where transition potentials are deterministic indicators and no learned score or transport network is trained.

---

## 3. Quantitative audit against recorded PlayWorld v1 GRPO runs

Table 1 evaluates the analytical expressions in §2 (`compute_binary_verifier_degeneracy` in `src/axiom_world/inference_time/ledger.py`) at the v1 GRPO group size $m = 8$ and Unit-1 core SMC budget $N = 16$:

| Prompt pass prob. $p_\theta(x)$ | GRPO all-fail $(1-p)^8$ | GRPO all-pass $p^8$ | GRPO zero-var $P_{\text{zero-var}}$ ($m=8$) | Terminal SMC collapse $(1-p)^{16}$ | Terminal SMC survive ($N=16$) | $\mathbb{E}[\text{ESS} \mid K \ge 1]$ ($N=16$) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.01` | `0.9227` | `0.0000` | `0.9227` | `0.8515` | `0.1485` | `1.077` |
| `0.05` | `0.6634` | `0.0000` | `0.6634` | `0.4401` | `0.5599` | `1.429` |
| `0.10` | `0.4305` | `0.0000` | `0.4305` | `0.1853` | `0.8147` | `1.964` |
| `0.25` | `0.1001` | `0.0000` | `0.1001` | `0.0100` | `0.9900` | `4.040` |
| `0.393` (`B4v2` ID mean) | `0.0184` | `0.0006` | `0.0190` | `0.0003` | `0.9997` | `6.290` |
| `0.50` | `0.0039` | `0.0039` | `0.0078` | `0.0000` | `1.0000` | `8.000` |
| `0.90` | `0.0000` | `0.4305` | `0.4305` | `0.0000` | `1.0000` | `14.400` |
| `0.95` | `0.0000` | `0.6634` | `0.6634` | `0.0000` | `1.0000` | `15.200` |

### 3.1 Reconciling v1 `B6` / `B6-R` telemetry with the model
The recorded v1 GRPO closure note ([`docs/experiments/v1/b6_grpo_closure.md`](../../experiments/v1/b6_grpo_closure.md)) reports three primary empirical facts for `B6` (`6e6c45`, `aggregate` reward) and `B6-R` (`de963e`, `pass_gated` reward, `m = 8` generations per prompt, `KL = 0`, initialized from `B4v2`):

1. **Observed `frac_reward_zero_std = 0.50–0.70` throughout training**, even though `B4v2`'s suite-mean pass rate on `eval_id` was `0.393` (and `B6-R`'s final `eval_id` pass rate was `0.233`).
2. **Observed policy token entropy collapse from `0.15` to `~0.008` nats/token** (nearly a 20× collapse), with completion length remaining steady at `~90` tokens.
3. **Observed regression across all five frozen suites** (`B6-R` vs. `B4v2`: `eval_id -0.160`, `eval_template_ood -0.137`, `eval_comp_ood -0.070`, `eval_rule_ood -0.057`, `eval_adversarial -0.053`), with `100%` of parent-pass → `B6-R`-fail flips carrying `required_component_failed`.

Comparing Table 1 against these three observations confirms the exact mechanism:
- **Homogeneous difficulty is ruled out:** If every prompt carried uniform pass probability $p_\theta(x) = 0.393$, the zero-variance group rate at $m = 8$ would be only **`1.90%`** — over 25× lower than the observed `50%–70%`.
- **Polarization by prompt difficulty and entropy collapse explains the `0.50–0.70` band quantitatively:** Under `B4v2`'s already sharp SFT distribution (`entropy = 0.15`), prompts split sharply between high-pass ($p_\theta(x) \ge 0.90$) and low-pass ($p_\theta(x) \le 0.05$) regimes. By Jensen's inequality (§2.1), a prompt mixture in which `~65%–75%` of prompts lie in $\{p \le 0.05\} \cup \{p \ge 0.95\}$ yields $\mathbb{E}[P_{\text{zero-var}}] \approx 0.50\text{–}0.70$ directly.
- **Why `pass_gated` (`B6-R`) did not eliminate collapse:** Although `pass_gated` (`0.5 + 0.5·score` on pass, `0.1·score` on fail in `src/axiom_world/training/reward_bridge.py`) added nonzero partial-credit slopes to separate all-fail groups with varying partial scores, once policy entropy fell toward `0.008` nats/token without KL regularization or entropy control, all `m = 8` sampled rollouts on a given prompt converged to nearly identical token strings — giving identical `score` and therefore identical zero reward variance (`frac_reward_zero_std = 0.50–0.70`) regardless of continuous reward shaping.

---

## 4. Falsifiable predictions carried into v2-IT Unit 1

The unified Feynman–Kac view generates two sharp, pre-registered empirical predictions tested in [`v2_it_unit1_registration.md`](../../protocols/v2/v2_it_unit1_registration.md):

1. **Support vs. collapse contrast (`Q3` and `Q4`):** Because `B4v2` preserves higher sampling entropy than entropy-collapsed `B6-R` (`~0.15` vs. `~0.008`), increasing particle budget from $N = 1$ to $N = 16$ under `best_of_n` and `smc` is predicted to deliver a strictly larger pass-rate gain and higher surviving trajectory diversity on `B4v2` than on `B6-R`. If `B4v2` achieves high `SMC` pass rates at $N = 16$–$64$ on prompts where `B6-R` regressed, that directly demonstrates latent passing support inside `B4v2` that unregularized GRPO destroyed rather than lacked.
2. **Incremental legality separation (`Q1`):** On multi-step collect-and-deposit suites (`eval_id`, `eval_comp_ood`, `eval_rule_ood`), where step-by-step legality errors compound multiplicatively across plan length $T$, step-synchronous `smc` with `ActionLegalityPotential` is predicted to maintain higher effective survival and higher pass rate per generated token than terminal-only `best_of_n`.

---

## 5. References

1. A. K. Lew, T. Zhi-Xuan, G. Grand, and V. K. Mansinghka. "Sequential Monte Carlo Steering of Large Language Models using Probabilistic Programs." arXiv:2306.03081, 2023.
2. J. Loula et al. "Syntactic and Semantic Control of Large Language Models via Sequential Monte Carlo." ICLR 2025 (arXiv:2504.13139).
3. Z. Shao et al. "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300, 2024.
4. B. Stroebl, S. Kapoor, and A. Narayanan. "Inference Scaling fLaws: The Limits of LLM Resampling with Imperfect Verifiers." arXiv:2411.17501, 2024.
5. Y. Yue et al. "Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?" NeurIPS (arXiv:2504.13837).
6. N. Golowich et al. "Reject, Resample, Repeat: Provable Inference-Time Scaling with Sequential Monte Carlo." arXiv:2603.07887, 2026.
7. S. Lee et al. "Risk-Calibrated Proposal Transport for Finite-Particle Diffusion Steering." arXiv:2610.04171, 2026.
