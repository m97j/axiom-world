"""LLM actors for §13: direct ablation, executable-hypothesis EIG, and SMC particles.

All three LLM actors operate strictly through ``ActorObservationView`` and pass
every rendered prompt through ``payload_auditor`` (fail-closed ``LeakageGuard``)
before invoking ``TextGenerator``. Executable hypotheses run exclusively inside
``SafeHypothesisSandbox``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from axiom_world.v3_feasibility.baselines import (
    HeldOutPredictionResult,
    HypothesisRecord,
    StepAction,
)
from axiom_world.v3_feasibility.bayesian_eig import shannon_entropy_bits
from axiom_world.v3_feasibility.mechanisms import (
    ActorObservationView,
    DiagnosticEpisode,
    InterventionSpec,
)
from axiom_world.v3_feasibility.sandbox import SafeHypothesisSandbox


@dataclass(frozen=True)
class GenerationOutput:
    """Standardized output returned by any local or GPU chat text generator."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    truncated: bool = False


class TextGenerator(Protocol):
    """Protocol implemented by HF GPU generators and deterministic CPU test mocks."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 1024,
        seed: int = 42,
    ) -> GenerationOutput: ...


class HuggingFaceChatGenerator:
    """GPU chat generator for Qwen3-8B (enable_thinking=False) and unmerged PEFT adapters."""

    def __init__(
        self,
        repo_id: str,
        *,
        revision: str | None = None,
        adapter_repo_id: str | None = None,
        adapter_subfolder: str | None = None,
        dtype: str = "bfloat16",
        attn_implementation: str = "sdpa",
        enable_thinking: bool = False,
        stop_on_first_json: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.repo_id = repo_id
        self.revision = revision
        self.adapter_repo_id = adapter_repo_id
        self.adapter_subfolder = adapter_subfolder
        self.enable_thinking = enable_thinking
        self.stop_on_first_json = bool(stop_on_first_json)

        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(repo_id, revision=revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        try:
            base_model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                revision=revision,
                dtype=torch_dtype,
                attn_implementation=attn_implementation,
                device_map="auto",
            )
        except TypeError:
            base_model = AutoModelForCausalLM.from_pretrained(
                repo_id,
                revision=revision,
                torch_dtype=torch_dtype,
                attn_implementation=attn_implementation,
                device_map="auto",
            )
        if adapter_repo_id:
            from peft import PeftModel

            # Strict unmerged PEFT BF16 policy (merge_adapter=False)
            self.model = PeftModel.from_pretrained(
                base_model,
                adapter_repo_id,
                subfolder=adapter_subfolder,
                is_trainable=False,
            )
        else:
            self.model = base_model
        self.model.eval()
        self._torch = torch

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=self.enable_thinking,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        # Fallback for base models without chat templates (e.g., AP1-s42-relaxed on Qwen3-8B-Base)
        chunks = [f"### {m['role'].upper()}\n{m['content'].strip()}" for m in messages]
        chunks.append("### ASSISTANT\n")
        return "\n\n".join(chunks)

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 1024,
        seed: int = 42,
    ) -> GenerationOutput:
        torch = self._torch
        prompt = self._render_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        with torch.no_grad():
            if self.stop_on_first_json:
                from transformers import StoppingCriteria, StoppingCriteriaList

                class _FirstJsonStop(StoppingCriteria):
                    def __init__(self, tok: Any, start_len: int) -> None:
                        self.tok = tok
                        self.start_len = start_len

                    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                        del scores, kwargs
                        gen_len = int(input_ids.shape[1]) - self.start_len
                        if gen_len < 12 or (gen_len % 8 != 0):
                            return False
                        txt = self.tok.decode(
                            input_ids[0][self.start_len :], skip_special_tokens=True
                        )
                        if "}" not in txt:
                            return False
                        obj = extract_json_object(txt)
                        return obj is not None and any(
                            k in obj for k in ("intervention_id", "predictions", "hypotheses")
                        )

                gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                    [_FirstJsonStop(self.tokenizer, prompt_tokens)]
                )
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        gen_tokens = out_ids[0][prompt_tokens:]
        completion_tokens = int(gen_tokens.shape[0])
        truncated = completion_tokens >= int(max_new_tokens)
        text = self.tokenizer.decode(gen_tokens, skip_special_tokens=True)
        return GenerationOutput(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            truncated=truncated,
        )


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from model output (raw or fenced)."""
    stripped = text.strip()
    if not stripped:
        return None
    # 1. Direct parse
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 2. Fenced ```json ... ``` blocks
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL):
        try:
            obj = json.loads(match.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # 3. Balanced brace scan
    start = stripped.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for idx in range(start, len(stripped)):
            ch = stripped[idx]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = stripped[start : idx + 1]
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        break
                    break
        start = stripped.find("{", start + 1)
    return None


def _audit_messages(
    messages: list[dict[str, str]],
    payload_auditor: Callable[[str], None] | None,
) -> None:
    if payload_auditor is None:
        return
    rendered = json.dumps(messages, sort_keys=True)
    payload_auditor(rendered)


def _format_view_context(view: ActorObservationView) -> str:
    obs_lines = [
        f"  - id={o.intervention_id}, args={json.dumps(o.args, sort_keys=True)} -> output={o.output}"
        for o in view.observed_history
    ]
    cand_lines = [
        f"  - id={c.intervention_id}, args={json.dumps(c.args, sort_keys=True)}, cost={c.cost}"
        for c in view.candidate_interventions
    ]
    return (
        f"Episode token: {view.actor_episode_token}\n"
        f"Family: {view.family_id}\n"
        f"System interface: {view.interface_description}\n"
        f"Public state: {json.dumps(view.public_state, sort_keys=True)}\n"
        f"Remaining active experiments: {view.remaining_steps}\n"
        "Observed history (authoritative simulator outcomes):\n" + "\n".join(obs_lines) + "\n"
        "Candidate interventions:\n" + "\n".join(cand_lines)
    )


def _fallback_candidate_id(view: ActorObservationView) -> str:
    seen = {o.intervention_id for o in view.observed_history}
    unseen = [c for c in view.candidate_interventions if c.intervention_id not in seen]
    pool = unseen if unseen else list(view.candidate_interventions)
    return min(pool, key=lambda c: (int(c.cost), c.intervention_id)).intervention_id


def _validate_and_score_code(
    code: str,
    view: ActorObservationView,
    sandbox: SafeHypothesisSandbox,
    *,
    weight: float = 1.0,
) -> HypothesisRecord:
    obs_pairs = [(o.args, o.output) for o in view.observed_history]
    all_match, status = sandbox.check_consistency(code, view.public_state, obs_pairs)
    syntax_valid = status.error_kind not in {
        "empty_code",
        "syntax_error",
        "missing_entrypoint",
        "compile_exec_error",
        "security_code_too_long",
        "security_ast_limit",
        "security_forbidden_ast",
        "security_forbidden_name",
        "security_loop_bound",
        "security_forbidden_op",
        "security_pow_bound",
    }
    signature: tuple[int, ...] | None = None
    if all_match:
        sig_vals: list[int] = []
        sig_ok = True
        for spec in (*view.candidate_interventions, *view.held_out_interventions):
            res = sandbox.evaluate(code, view.public_state, spec.args)
            if not res.ok or res.output is None:
                sig_ok = False
                break
            sig_vals.append(int(res.output))
        if sig_ok:
            signature = tuple(sig_vals)
        else:
            all_match = False
    return HypothesisRecord(
        code=code,
        syntax_valid=syntax_valid,
        consistent=all_match,
        security_violation=bool(status.security_violation),
        error_kind=None if all_match else status.error_kind,
        weight=float(weight),
        signature=signature,
    )


def _select_intervention_by_sandbox_eig(
    surviving_codes: list[str],
    surviving_weights: list[float],
    view: ActorObservationView,
    sandbox: SafeHypothesisSandbox,
) -> tuple[InterventionSpec | None, float]:
    """Select candidate intervention maximizing weighted predictive entropy / cost."""
    if len(surviving_codes) < 2 or sum(surviving_weights) <= 0.0:
        return None, 0.0
    total_w = sum(surviving_weights)
    norm_w = [w / total_w for w in surviving_weights]
    seen = {o.intervention_id for o in view.observed_history}

    best_cand: InterventionSpec | None = None
    best_score = -1.0
    for cand in view.candidate_interventions:
        dist: dict[int, float] = {}
        valid_mass = 0.0
        for code, w in zip(surviving_codes, norm_w, strict=True):
            res = sandbox.evaluate(code, view.public_state, cand.args)
            if res.ok and res.output is not None:
                dist[int(res.output)] = dist.get(int(res.output), 0.0) + w
                valid_mass += w
        if valid_mass <= 0.0:
            continue
        norm_dist = {k: v / valid_mass for k, v in dist.items()}
        score = shannon_entropy_bits(norm_dist) / float(max(1, int(cand.cost)))
        # Tiny tie-break preference for unqueried probes
        if cand.intervention_id not in seen:
            score_cmp = score + 1e-9
        else:
            score_cmp = score
        if score_cmp > best_score + 1e-12:
            best_score = score_cmp
            best_cand = cand
    if best_score <= 1e-12:
        return None, 0.0
    return best_cand, max(0.0, best_score)


def execute_hypotheses_for_held_out(
    surviving_codes: list[str],
    surviving_weights: list[float],
    view: ActorObservationView,
    sandbox: SafeHypothesisSandbox,
    *,
    fallback_shift_flag: bool = False,
) -> tuple[dict[str, int], dict[str, dict[int, float]], dict[str, float], bool]:
    """Compute held-out predictions strictly by executing surviving Python hypotheses."""
    predictions: dict[str, int] = {}
    outcome_probs: dict[str, dict[int, float]] = {}
    confidences: dict[str, float] = {}

    if not surviving_codes or sum(surviving_weights) <= 0.0:
        # All executable hypotheses falsified: emit explicit misspecification & calibrated low confidence.
        # Deterministic fallback output = median observed output (never hallucinating high confidence).
        obs_outs = sorted(o.output for o in view.observed_history)
        med = obs_outs[len(obs_outs) // 2] if obs_outs else 0
        for h_spec in view.held_out_interventions:
            predictions[h_spec.intervention_id] = int(med)
            outcome_probs[h_spec.intervention_id] = {int(med): 0.25}
            confidences[h_spec.intervention_id] = 0.25
        return predictions, outcome_probs, confidences, True

    total_w = sum(surviving_weights)
    norm_w = [w / total_w for w in surviving_weights]
    for h_spec in view.held_out_interventions:
        dist: dict[int, float] = {}
        valid_mass = 0.0
        for code, w in zip(surviving_codes, norm_w, strict=True):
            res = sandbox.evaluate(code, view.public_state, h_spec.args)
            if res.ok and res.output is not None:
                dist[int(res.output)] = dist.get(int(res.output), 0.0) + w
                valid_mass += w
        if valid_mass <= 0.0:
            obs_outs = sorted(o.output for o in view.observed_history)
            med = obs_outs[len(obs_outs) // 2] if obs_outs else 0
            predictions[h_spec.intervention_id] = int(med)
            outcome_probs[h_spec.intervention_id] = {int(med): 0.25}
            confidences[h_spec.intervention_id] = 0.25
        else:
            norm_dist = {int(k): float(v / valid_mass) for k, v in dist.items()}
            top_out = sorted(norm_dist.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            predictions[h_spec.intervention_id] = int(top_out)
            outcome_probs[h_spec.intervention_id] = norm_dist
            confidences[h_spec.intervention_id] = float(norm_dist[top_out])
    return predictions, outcome_probs, confidences, bool(fallback_shift_flag)


class DirectLLMActor:
    """Same-model ablation choosing interventions and held-out predictions directly in JSON."""

    condition_id: str = "llm_direct_no_exec_hyp"
    privileged: bool = False

    def __init__(
        self,
        generator: TextGenerator,
        *,
        max_new_tokens: int = 1024,
        base_seed: int = 42,
    ) -> None:
        self.generator = generator
        self.max_new_tokens = int(max_new_tokens)
        self.base_seed = int(base_seed)
        self._auditor: Callable[[str], None] | None = None
        self._episode_seed: int = 0

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None:
        del view, privileged_episode
        self._auditor = payload_auditor
        self._episode_seed = int(episode_seed)

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction:
        valid_ids = {c.intervention_id for c in view.candidate_interventions}
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a scientific experiment designer. Choose ONE candidate intervention "
                    "that maximizes information gain per unit cost to distinguish the hidden system law. "
                    "Reply ONLY with valid JSON: "
                    '{"intervention_id": "<id>", "out_of_family": false, "rationale": "<brief>"}.'
                ),
            },
            {
                "role": "user",
                "content": _format_view_context(view)
                + "\nSelect the next intervention_id from the candidate list and reply in JSON only.",
            },
        ]
        _audit_messages(messages, self._auditor)
        out = self.generator.generate(
            messages,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=self.max_new_tokens,
            seed=self.base_seed + self._episode_seed * 17 + step_index,
        )
        parsed = extract_json_object(out.text)
        chosen_id: str | None = None
        out_of_family = False
        parse_valid = False
        if parsed is not None:
            raw_id = parsed.get("intervention_id")
            if isinstance(raw_id, str) and raw_id in valid_ids:
                chosen_id = raw_id
                parse_valid = True
            out_of_family = bool(parsed.get("out_of_family", False))
        if chosen_id is None:
            chosen_id = _fallback_candidate_id(view)
        return StepAction(
            intervention_id=chosen_id,
            stated_out_of_family=out_of_family,
            raw_text=out.text,
            parse_valid=parse_valid,
            truncated=out.truncated,
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
        )

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        held_lines = [
            f"  - id={h.intervention_id}, args={json.dumps(h.args, sort_keys=True)}"
            for h in view.held_out_interventions
        ]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a scientific model predictor. Predict the integer output and calibrated "
                    "probability confidence in [0.0, 1.0] for every held-out intervention. "
                    "If the observations contradict all nominal candidate mechanisms, set out_of_family=true "
                    "and report lower calibrated confidence when uncertain. Reply ONLY with valid JSON: "
                    '{"out_of_family": false, "predictions": [{"intervention_id": "<id>", "output": 0, "confidence": 0.9}]}.'
                ),
            },
            {
                "role": "user",
                "content": _format_view_context(view)
                + "\nHeld-out test interventions to predict:\n"
                + "\n".join(held_lines)
                + "\nReply in JSON only.",
            },
        ]
        _audit_messages(messages, self._auditor)
        out = self.generator.generate(
            messages,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=self.max_new_tokens,
            seed=self.base_seed + self._episode_seed * 17 + 99,
        )
        parsed = extract_json_object(out.text)
        obs_outs = sorted(o.output for o in view.observed_history)
        fallback_val = obs_outs[len(obs_outs) // 2] if obs_outs else 0

        predictions: dict[str, int] = {}
        outcome_probs: dict[str, dict[int, float]] = {}
        confidences: dict[str, float] = {}
        shift_detected = False
        parse_valid = False

        if parsed is not None and isinstance(parsed.get("predictions"), list):
            shift_detected = bool(parsed.get("out_of_family", False))
            by_id: dict[str, dict[str, Any]] = {}
            for item in parsed["predictions"]:
                if isinstance(item, dict) and isinstance(item.get("intervention_id"), str):
                    by_id[item["intervention_id"]] = item
            matched_all = True
            for h_spec in view.held_out_interventions:
                item = by_id.get(h_spec.intervention_id)
                if item is None or not isinstance(item.get("output"), (int, float)):
                    matched_all = False
                    predictions[h_spec.intervention_id] = int(fallback_val)
                    outcome_probs[h_spec.intervention_id] = {int(fallback_val): 0.25}
                    confidences[h_spec.intervention_id] = 0.25
                else:
                    val = int(round(float(item["output"])))
                    raw_conf = item.get("confidence", 0.5)
                    conf = (
                        float(min(1.0, max(0.0, float(raw_conf))))
                        if isinstance(raw_conf, (int, float))
                        else 0.5
                    )
                    predictions[h_spec.intervention_id] = val
                    outcome_probs[h_spec.intervention_id] = {val: conf}
                    confidences[h_spec.intervention_id] = conf
            parse_valid = matched_all
        else:
            for h_spec in view.held_out_interventions:
                predictions[h_spec.intervention_id] = int(fallback_val)
                outcome_probs[h_spec.intervention_id] = {int(fallback_val): 0.25}
                confidences[h_spec.intervention_id] = 0.25

        return HeldOutPredictionResult(
            predictions=predictions,
            outcome_probs=outcome_probs,
            confidences=confidences,
            shift_detected=shift_detected,
            parse_valid=parse_valid,
            truncated=out.truncated,
            prompt_tokens=out.prompt_tokens,
            completion_tokens=out.completion_tokens,
            raw_text=out.text,
        )


_SANDBOX_PROMPT_RULES = (
    "Sandbox rules for every Python hypothesis string:\n"
    "1. Define exactly `def transition(state, intervention):` returning an `int`.\n"
    "2. Use ONLY bracket indexing `state['key']` and `intervention['key']` — NO `.get()`, NO method calls, NO attribute access.\n"
    "3. NO `import`, NO `while`, NO `try`, NO `lambda`, NO double-underscore names.\n"
    "4. Allowed built-ins ONLY: `abs`, `min`, `max`, `int`, `bool`, `sum`, `len`, `range`.\n"
    "5. Every proposed hypothesis MUST match 100% of the observed history outcomes."
)


class ExecutableHypothesisLLMActor:
    """Primary diagnostic actor: synthesizes executable Python hypotheses, filters in AST sandbox, picks by EIG/cost."""

    condition_id: str = "llm_exec_hyp"
    privileged: bool = False

    def __init__(
        self,
        generator: TextGenerator,
        sandbox: SafeHypothesisSandbox | None = None,
        *,
        max_new_tokens: int = 1024,
        base_seed: int = 42,
    ) -> None:
        self.generator = generator
        self.sandbox = sandbox or SafeHypothesisSandbox()
        self.max_new_tokens = int(max_new_tokens)
        self.base_seed = int(base_seed)
        self._auditor: Callable[[str], None] | None = None
        self._episode_seed: int = 0
        self._pool_codes: list[str] = []
        self._stated_shift: bool = False

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None:
        del view, privileged_episode
        self._auditor = payload_auditor
        self._episode_seed = int(episode_seed)
        self._pool_codes = []
        self._stated_shift = False

    def _propose_hypotheses(
        self,
        view: ActorObservationView,
        prompt_seed: int,
        *,
        min_count: int = 3,
        revision_note: str = "",
    ) -> tuple[list[HypothesisRecord], str | None, bool, GenerationOutput, bool]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a scientific world-model synthesis agent. Propose competing executable Python "
                    "hypotheses consistent with all observed simulator outcomes. "
                    + _SANDBOX_PROMPT_RULES
                    + "\nReply ONLY with valid JSON: "
                    '{"out_of_family": false, "fallback_intervention_id": "<id>", '
                    '"hypotheses": ["def transition(state, intervention):\\n    return ..."]}.'
                ),
            },
            {
                "role": "user",
                "content": _format_view_context(view)
                + f"\nPropose at least {min_count} functionally distinct executable Python hypotheses "
                + "consistent with EVERY observed outcome above."
                + (f"\n{revision_note}" if revision_note else "")
                + "\nReply in JSON only.",
            },
        ]
        _audit_messages(messages, self._auditor)
        out = self.generator.generate(
            messages,
            temperature=0.0,
            top_p=1.0,
            max_new_tokens=self.max_new_tokens,
            seed=prompt_seed,
        )
        parsed = extract_json_object(out.text)
        records: list[HypothesisRecord] = []
        fallback_id: str | None = None
        out_of_family = False
        parse_valid = False
        if parsed is not None and isinstance(parsed.get("hypotheses"), list):
            parse_valid = True
            out_of_family = bool(parsed.get("out_of_family", False))
            raw_fb = parsed.get("fallback_intervention_id")
            if isinstance(raw_fb, str):
                fallback_id = raw_fb
            for item in parsed["hypotheses"]:
                code_str = item.get("code") if isinstance(item, dict) else item
                if isinstance(code_str, str) and code_str.strip():
                    records.append(_validate_and_score_code(code_str, view, self.sandbox))
        return records, fallback_id, out_of_family, out, parse_valid

    def _deduplicate_consistent_pool(
        self, codes: list[str], view: ActorObservationView
    ) -> list[HypothesisRecord]:
        """Re-check pool consistency against current view and deduplicate by behavioral signature."""
        seen_sigs: set[tuple[int, ...]] = set()
        kept: list[HypothesisRecord] = []
        for code in codes:
            rec = _validate_and_score_code(code, view, self.sandbox)
            if rec.consistent and rec.signature is not None and rec.signature not in seen_sigs:
                seen_sigs.add(rec.signature)
                kept.append(rec)
        return kept

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction:
        # 1. Re-filter existing hypothesis pool on updated history
        surviving = self._deduplicate_consistent_pool(self._pool_codes, view)
        all_records: list[HypothesisRecord] = list(surviving)
        prompt_tokens = 0
        completion_tokens = 0
        truncated = False
        parse_valid = True
        raw_text = ""
        fallback_id: str | None = None

        # 2. Synthesize initial hypotheses at step 0, or revise if <2 consistent programs remain
        if step_index == 0 or len(surviving) < 2:
            note = (
                "Previous hypotheses were falsified by the latest outcome; revise or synthesize "
                "new rules (including out-of-family rules if all nominal rules fail)."
                if step_index > 0 and len(surviving) == 0
                else ""
            )
            new_recs, fallback_id, oob, out, p_valid = self._propose_hypotheses(
                view,
                self.base_seed + self._episode_seed * 31 + step_index,
                min_count=3 if step_index == 0 else 2,
                revision_note=note,
            )
            prompt_tokens += out.prompt_tokens
            completion_tokens += out.completion_tokens
            truncated = truncated or out.truncated
            parse_valid = p_valid
            raw_text = out.text
            self._stated_shift = self._stated_shift or oob
            all_records = new_recs if step_index == 0 else [*surviving, *new_recs]
            merged_codes = [r.code for r in surviving] + [r.code for r in new_recs if r.consistent]
            surviving = self._deduplicate_consistent_pool(merged_codes, view)

        self._pool_codes = [r.code for r in surviving]

        # 3. Choose intervention maximizing empirical predictive entropy / cost across surviving programs
        chosen_spec, _ = _select_intervention_by_sandbox_eig(
            self._pool_codes,
            [1.0] * len(self._pool_codes),
            view,
            self.sandbox,
        )
        valid_ids = {c.intervention_id for c in view.candidate_interventions}
        seen_ids = {o.intervention_id for o in view.observed_history}
        if chosen_spec is not None and chosen_spec.intervention_id not in seen_ids:
            chosen_id = chosen_spec.intervention_id
        elif fallback_id in valid_ids and fallback_id not in seen_ids:
            chosen_id = str(fallback_id)
        else:
            chosen_id = _fallback_candidate_id(view)

        return StepAction(
            intervention_id=chosen_id,
            stated_out_of_family=bool(self._stated_shift or len(self._pool_codes) == 0),
            hypotheses=tuple(all_records),
            raw_text=raw_text,
            parse_valid=parse_valid,
            truncated=truncated,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        surviving = self._deduplicate_consistent_pool(self._pool_codes, view)
        prompt_tokens = 0
        completion_tokens = 0
        truncated = False
        parse_valid = True
        raw_text = ""

        # Allow one final synthesis/revision call if the last experiment falsified all pooled rules
        if not surviving:
            new_recs, _, oob, out, p_valid = self._propose_hypotheses(
                view,
                self.base_seed + self._episode_seed * 31 + 99,
                min_count=2,
                revision_note=(
                    "Final revision before held-out prediction: synthesize a Python transition rule "
                    "matching 100% of ALL observed outcomes (even if out-of-family)."
                ),
            )
            prompt_tokens += out.prompt_tokens
            completion_tokens += out.completion_tokens
            truncated = out.truncated
            parse_valid = p_valid
            raw_text = out.text
            self._stated_shift = self._stated_shift or oob
            surviving = self._deduplicate_consistent_pool(
                [r.code for r in new_recs if r.consistent], view
            )

        codes = [r.code for r in surviving]
        weights = [1.0 / len(codes)] * len(codes) if codes else []
        preds, probs, confs, shift_flag = execute_hypotheses_for_held_out(
            codes,
            weights,
            view,
            self.sandbox,
            fallback_shift_flag=self._stated_shift,
        )
        return HeldOutPredictionResult(
            predictions=preds,
            outcome_probs=probs,
            confidences=confs,
            shift_detected=shift_flag,
            surviving_hypotheses=tuple(codes),
            surviving_weights=tuple(weights),
            parse_valid=parse_valid,
            truncated=truncated,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_text=raw_text,
        )


class SMCHypothesisLLMActor:
    """Particle-based SMC over executable Python hypotheses (K=4, ESS resampling, EIG/cost)."""

    condition_id: str = "llm_exec_hyp_smc"
    privileged: bool = False

    def __init__(
        self,
        generator: TextGenerator,
        sandbox: SafeHypothesisSandbox | None = None,
        *,
        num_particles: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.95,
        ess_threshold_fraction: float = 0.5,
        max_new_tokens: int = 1024,
        base_seed: int = 42,
    ) -> None:
        self.generator = generator
        self.sandbox = sandbox or SafeHypothesisSandbox()
        self.num_particles = int(num_particles)
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.ess_threshold_fraction = float(ess_threshold_fraction)
        self.max_new_tokens = int(max_new_tokens)
        self.base_seed = int(base_seed)
        self._auditor: Callable[[str], None] | None = None
        self._episode_seed: int = 0
        self._particles: list[tuple[str, float]] = []
        self._stated_shift: bool = False

    def reset(
        self,
        view: ActorObservationView,
        episode_seed: int,
        *,
        payload_auditor: Callable[[str], None] | None = None,
        privileged_episode: DiagnosticEpisode | None = None,
    ) -> None:
        del view, privileged_episode
        self._auditor = payload_auditor
        self._episode_seed = int(episode_seed)
        self._particles = []
        self._stated_shift = False

    @staticmethod
    def _kish_ess(weights: list[float]) -> float:
        s = sum(weights)
        if s <= 0.0:
            return 0.0
        sq = sum(w * w for w in weights)
        return (s * s) / sq if sq > 0.0 else 0.0

    def _sample_particle(
        self,
        view: ActorObservationView,
        particle_idx: int,
        step_index: int,
    ) -> tuple[list[HypothesisRecord], bool, GenerationOutput, bool]:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a particle hypothesis sampler in a Sequential Monte Carlo world-model filter. "
                    "Sample ONE or TWO plausible executable Python `def transition(state, intervention):` "
                    "hypotheses consistent with all observed outcomes. "
                    + _SANDBOX_PROMPT_RULES
                    + "\nReply ONLY with valid JSON: "
                    '{"out_of_family": false, "hypotheses": ["def transition(state, intervention):\\n    return ..."]}.'
                ),
            },
            {
                "role": "user",
                "content": _format_view_context(view)
                + f"\nParticle draw #{particle_idx + 1}: propose a diverse executable hypothesis matching ALL observations above. Reply in JSON only.",
            },
        ]
        _audit_messages(messages, self._auditor)
        seed = self.base_seed + self._episode_seed * 1009 + step_index * 37 + particle_idx
        out = self.generator.generate(
            messages,
            temperature=self.temperature,
            top_p=self.top_p,
            max_new_tokens=self.max_new_tokens,
            seed=seed,
        )
        parsed = extract_json_object(out.text)
        recs: list[HypothesisRecord] = []
        oob = False
        parse_valid = False
        if parsed is not None and isinstance(parsed.get("hypotheses"), list):
            parse_valid = True
            oob = bool(parsed.get("out_of_family", False))
            for item in parsed["hypotheses"]:
                code_str = item.get("code") if isinstance(item, dict) else item
                if isinstance(code_str, str) and code_str.strip():
                    recs.append(_validate_and_score_code(code_str, view, self.sandbox))
        return recs, oob, out, parse_valid

    def _reweight_particles(self, view: ActorObservationView) -> tuple[list[tuple[str, float]], float]:
        alive: list[tuple[str, float]] = []
        for code, w in self._particles:
            rec = _validate_and_score_code(code, view, self.sandbox, weight=w)
            if rec.consistent and w > 0.0:
                alive.append((code, w))
        total = sum(w for _, w in alive)
        if total <= 0.0:
            return [], 0.0
        normed = [(c, w / total) for c, w in alive]
        return normed, self._kish_ess([w for _, w in normed])

    def select_next_intervention(
        self, view: ActorObservationView, step_index: int
    ) -> StepAction:
        prompt_tokens = 0
        completion_tokens = 0
        truncated = False
        parse_valid = True
        all_records: list[HypothesisRecord] = []
        raw_texts: list[str] = []

        alive, ess = self._reweight_particles(view)
        threshold = self.ess_threshold_fraction * float(self.num_particles)

        if step_index == 0 or ess < threshold:
            # Rejuvenate/sample needed particles up to K
            needed = self.num_particles if step_index == 0 else max(1, self.num_particles - len(alive))
            new_alive: list[tuple[str, float]] = list(alive)
            for p_idx in range(needed):
                recs, oob, out, p_ok = self._sample_particle(view, p_idx, step_index)
                prompt_tokens += out.prompt_tokens
                completion_tokens += out.completion_tokens
                truncated = truncated or out.truncated
                parse_valid = parse_valid and p_ok
                self._stated_shift = self._stated_shift or oob
                all_records.extend(recs)
                raw_texts.append(out.text)
                for r in recs:
                    if r.consistent:
                        new_alive.append((r.code, 1.0))
                        break
            # Normalize weights across surviving particles (keeping multiplicity as SMC posterior mass)
            if new_alive:
                w = 1.0 / len(new_alive)
                alive = [(c, w) for c, _ in new_alive]
                ess = self._kish_ess([wt for _, wt in alive])
            else:
                alive = []
                ess = 0.0

        self._particles = alive
        codes = [c for c, _ in alive]
        weights = [w for _, w in alive]
        chosen_spec, _ = _select_intervention_by_sandbox_eig(codes, weights, view, self.sandbox)
        chosen_id = (
            chosen_spec.intervention_id if chosen_spec is not None else _fallback_candidate_id(view)
        )
        return StepAction(
            intervention_id=chosen_id,
            stated_out_of_family=bool(self._stated_shift or len(alive) == 0),
            hypotheses=tuple(all_records),
            raw_text="\n---\n".join(raw_texts),
            parse_valid=parse_valid,
            truncated=truncated,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ess=round(ess, 6),
        )

    def predict_held_out(self, view: ActorObservationView) -> HeldOutPredictionResult:
        alive, _ = self._reweight_particles(view)
        prompt_tokens = 0
        completion_tokens = 0
        truncated = False
        parse_valid = True
        raw_texts: list[str] = []

        if not alive:
            for p_idx in range(2):
                recs, oob, out, p_ok = self._sample_particle(view, p_idx, 99)
                prompt_tokens += out.prompt_tokens
                completion_tokens += out.completion_tokens
                truncated = truncated or out.truncated
                parse_valid = parse_valid and p_ok
                self._stated_shift = self._stated_shift or oob
                raw_texts.append(out.text)
                for r in recs:
                    if r.consistent:
                        alive.append((r.code, 1.0))
                        break
            if alive:
                w = 1.0 / len(alive)
                alive = [(c, w) for c, _ in alive]

        self._particles = alive
        codes = [c for c, _ in alive]
        weights = [w for _, w in alive]
        preds, probs, confs, shift_flag = execute_hypotheses_for_held_out(
            codes,
            weights,
            view,
            self.sandbox,
            fallback_shift_flag=self._stated_shift,
        )
        return HeldOutPredictionResult(
            predictions=preds,
            outcome_probs=probs,
            confidences=confs,
            shift_detected=shift_flag,
            surviving_hypotheses=tuple(codes),
            surviving_weights=tuple(weights),
            parse_valid=parse_valid,
            truncated=truncated,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            raw_text="\n---\n".join(raw_texts),
        )


__all__ = [
    "DirectLLMActor",
    "ExecutableHypothesisLLMActor",
    "GenerationOutput",
    "HuggingFaceChatGenerator",
    "SMCHypothesisLLMActor",
    "TextGenerator",
    "execute_hypotheses_for_held_out",
    "extract_json_object",
]
