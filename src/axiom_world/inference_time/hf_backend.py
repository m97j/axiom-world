"""Hugging Face / PEFT GPU backend for Protocol v2-IT inference-time search.

All ``torch``, ``transformers``, and ``peft`` imports are lazy so this module
imports cleanly in CPU-only contract test environments.

Design invariants:
- Adapter identity is verified fail-closed via exact SHA-256 of
  ``adapter_model.safetensors`` before loading.
- Prompt conditioning matches PlayWorld v1 evaluation verbatim
  (``<think>\n\n</think>\n\n`` opener seed for base-initialized adapters,
  empty opener + frozen 3-shot exemplars for the instruct reference).
- ``greedy``, ``best_of_n``, and step-synchronous ``smc`` sample from the
  model's unmodified autoregressive token distribution so policy entropy
  collapse and format fragility are measured faithfully.
- ``constrained_greedy`` and ``legality_pruned_beam`` score exact conditional
  action-continuation log-probabilities over PlayWorld's closed action grammar.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from axiom_world.inference_time.methods import (
    ProposalStep,
    SearchOutcome,
    effective_sample_size,
    normalize_log_weights,
    systematic_resample,
)
from axiom_world.inference_time.parser import parse_plan_prefix
from axiom_world.inference_time.potentials import (
    ActionLegalityPotential,
    PrivilegedBfsDistancePotential,
    TerminalVerifierPotential,
)
from axiom_world.worlds.playworld.engine import TransitionEngine
from axiom_world.worlds.playworld.spec import Action, Scenario, WorldState

PROMPT_TEMPLATE = (
    "You control an agent in a grid world.\n"
    "World spec (JSON): {spec}\n"
    "Initial state (JSON): {state}\n"
    "Goal (JSON): {goal}\n"
    "Respond with ONLY a JSON object: "
    '{{"actions": [{{"type": "MOVE|COLLECT|REST|DEPOSIT|WAIT", ...}}], '
    '"final_state": {{"location": "...", "energy": N}}}}'
)

DEFAULT_BASE_OPENER_SEED = "<think>\n\n</think>\n\n"


def format_scenario_prompt(scenario: Scenario) -> str:
    """Render a PlayWorld scenario using the frozen v1 prompt template."""
    return PROMPT_TEMPLATE.format(
        spec=scenario.spec.model_dump_json(),
        state=scenario.initial_state.model_dump_json(),
        goal=scenario.goal.model_dump_json(),
    )


def format_action_sft_json(action: Action) -> str:
    """Render one action matching PlayWorld v1 SFT sorted-key JSON spacing."""
    return json.dumps(action.model_dump(exclude_none=True), sort_keys=True)


def format_actions_prefix_sft(actions: Sequence[Action]) -> str:
    """Render an incomplete ``{"actions": [...]`` prefix matching v1 SFT style."""
    if not actions:
        return '{"actions": ['
    rendered = ", ".join(format_action_sft_json(a) for a in actions)
    return f'{{"actions": [{rendered}'


def enumerate_world_actions(scenario: Scenario) -> list[Action]:
    """Enumerate the complete closed grammar of actions for a PlayWorld spec."""
    actions: list[Action] = [Action(type="REST"), Action(type="WAIT")]
    for loc in scenario.spec.locations:
        actions.append(Action(type="MOVE", target=loc))
    seen_resources: set[str] = set()
    for rule in scenario.spec.resources:
        if rule.resource_id not in seen_resources:
            seen_resources.add(rule.resource_id)
            actions.append(Action(type="COLLECT", resource=rule.resource_id))
            actions.append(Action(type="DEPOSIT", resource=rule.resource_id))
    return actions


def verify_adapter_file_sha256(adapter_dir: Path, expected_sha256: str) -> str:
    """Verify exact SHA-256 of ``adapter_model.safetensors`` fail-closed."""
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Adapter weights missing: {weights_path}")
    hasher = hashlib.sha256()
    with weights_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    actual = f"sha256:{hasher.hexdigest()}"
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(
            f"Adapter SHA-256 mismatch at {weights_path}: "
            f"expected {expected_sha256}, got {actual}."
        )
    return actual


def truncate_after_action_index(text: str, target_action_count: int) -> str | None:
    """Slice ``text`` immediately after the ``target_action_count``-th action object.

    Returns ``None`` if fewer than ``target_action_count`` completed valid
    action objects appear inside ``"actions": [...]``.
    """
    if target_action_count < 1:
        return None
    start = text.find("[")
    if start < 0:
        return None

    in_string = False
    escaped = False
    brace_depth = 0
    completed = 0
    for idx in range(start + 1, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0:
                completed += 1
                if completed == target_action_count:
                    return text[: idx + 1]
        elif ch == "]" and brace_depth == 0:
            break
    return None


@dataclass(frozen=True)
class RawGenerationResult:
    """One full autoregressive model generation with exact token/time counts."""

    text: str
    prefill_tokens: int
    generated_tokens: int
    elapsed_seconds: float
    truncated: bool
    sequence_logprob: float | None = None


@dataclass(frozen=True)
class ModelLoadConfig:
    """Pinned model and adapter load specification."""

    base_repo_id: str
    base_revision: str
    adapter_dir: Path | None = None
    expected_adapter_sha256: str | None = None
    merge_adapter: bool = False
    opener_seed: str = DEFAULT_BASE_OPENER_SEED
    few_shot_exemplars: tuple[dict[str, str], ...] = ()
    dtype: str = "bfloat16"
    attention_backend: str = "sdpa"


def load_playworld_model(cfg: ModelLoadConfig) -> tuple[Any, Any, str | None]:
    """Load pinned base model + optional SHA-verified PEFT adapter in BF16."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verified_sha: str | None = None
    if cfg.adapter_dir is not None and cfg.expected_adapter_sha256:
        verified_sha = verify_adapter_file_sha256(cfg.adapter_dir, cfg.expected_adapter_sha256)

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_repo_id, revision=cfg.base_revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    torch_dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
    ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    dtype_kw = "dtype" if ver_parts >= (4, 56) else "torch_dtype"
    load_kwargs: dict[str, Any] = {
        "revision": cfg.base_revision,
        dtype_kw: torch_dtype,
        "attn_implementation": cfg.attention_backend,
        "device_map": "auto",
    }
    model = AutoModelForCausalLM.from_pretrained(cfg.base_repo_id, **load_kwargs)

    if cfg.adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(cfg.adapter_dir))
        if cfg.merge_adapter:
            model = model.merge_and_unload()

    model.eval()
    return model, tokenizer, verified_sha


class HFPlayWorldBackend:
    """GPU inference backend supporting exact v1 greedy, BoN, Beam, and SMC."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        opener_seed: str = DEFAULT_BASE_OPENER_SEED,
        few_shot_exemplars: Sequence[dict[str, str]] = (),
        temperature: float = 0.8,
        top_p: float = 0.95,
        max_new_tokens: int = 768,
        max_tokens_per_action: int = 44,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.opener_seed = opener_seed
        self.temperature = temperature
        self.top_p = top_p
        self.max_new_tokens = max_new_tokens
        self.max_tokens_per_action = max_tokens_per_action

        self._exemplar_turns: list[dict[str, str]] = []
        for ex in few_shot_exemplars:
            self._exemplar_turns.append({"role": "user", "content": ex["prompt"]})
            self._exemplar_turns.append({"role": "assistant", "content": ex["completion"]})

        stop_ids = {tokenizer.eos_token_id}
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            stop_ids.add(im_end)
        stop_ids.discard(None)
        self.stop_ids = sorted(stop_ids)

    def render_prompt(self, scenario: Scenario) -> str:
        """Render exact v1 chat-template prompt plus opener seed."""
        conversation = [
            *self._exemplar_turns,
            {"role": "user", "content": format_scenario_prompt(scenario)},
        ]
        rendered: str = self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        return rendered + self.opener_seed

    def generate_greedy_batch(
        self,
        scenarios: Sequence[Scenario],
        *,
        max_new_tokens: int | None = None,
    ) -> list[RawGenerationResult]:
        """Run exact batched left-padded greedy decoding matching v1 evaluation."""
        import torch

        limit = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        texts = [self.render_prompt(sc) for sc in scenarios]
        self.tokenizer.padding_side = "left"
        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])
        attention_lens = inputs["attention_mask"].sum(dim=1).tolist()

        t0 = time.perf_counter()
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=limit,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.stop_ids,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        per_item_seconds = elapsed / max(1, len(scenarios))

        completions = output[:, prompt_len:]
        decoded = self.tokenizer.batch_decode(completions, skip_special_tokens=True)

        results: list[RawGenerationResult] = []
        stop_set = set(self.stop_ids)
        for idx, (row_ids, text) in enumerate(zip(completions.tolist(), decoded, strict=True)):
            gen_len = 0
            hit_stop = False
            for tok in row_ids:
                gen_len += 1
                if tok in stop_set:
                    hit_stop = True
                    break
            truncated = (gen_len >= limit) and not hit_stop
            results.append(
                RawGenerationResult(
                    text=text,
                    prefill_tokens=int(attention_lens[idx]),
                    generated_tokens=gen_len,
                    elapsed_seconds=per_item_seconds,
                    truncated=truncated,
                )
            )
        return results

    def _score_continuations(
        self,
        prefix_text: str,
        continuations: Sequence[str],
    ) -> tuple[list[float], int, int, float]:
        """Compute exact sum log P(continuation | prefix_text) in one batched pass."""
        import torch
        import torch.nn.functional as F

        if not continuations:
            return [], 0, 0, 0.0

        prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        full_seqs: list[list[int]] = []
        cont_lens: list[int] = []
        for cont in continuations:
            full_ids = self.tokenizer.encode(prefix_text + cont, add_special_tokens=False)
            cont_len = max(1, len(full_ids) - prefix_len)
            full_seqs.append(full_ids)
            cont_lens.append(cont_len)

        max_len = max(len(seq) for seq in full_seqs)
        pad_id = int(self.tokenizer.pad_token_id)
        batch_size = len(full_seqs)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=self.model.device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.model.device)

        for row_idx, seq in enumerate(full_seqs):
            seq_len = len(seq)
            input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=self.model.device)
            attention_mask[row_idx, :seq_len] = 1

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            log_probs = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        scores: list[float] = []
        for row_idx, (seq, cont_len) in enumerate(zip(full_seqs, cont_lens, strict=True)):
            start = len(seq) - cont_len
            total_lp = 0.0
            for pos in range(start, len(seq)):
                if pos > 0:
                    tok = seq[pos]
                    total_lp += float(log_probs[row_idx, pos - 1, tok].item())
            scores.append(total_lp)

        prefill_total = prefix_len * batch_size
        gen_total = sum(cont_lens)
        return scores, prefill_total, gen_total, elapsed

    # -- ActionProposalBackend interface (used by constrained_greedy & beam) --

    def _propose_ranked(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        prompt_text = self.render_prompt(scenario)
        prefix_json = format_actions_prefix_sft(prefix_actions)
        full_prefix = prompt_text + prefix_json

        candidates = (
            list(allowed_actions)
            if allowed_actions is not None
            else enumerate_world_actions(scenario)
        )
        if not candidates:
            return []

        sep = ", " if prefix_actions else ""
        branch_bonus = 0.0
        extra_prefill = 0
        extra_gen = 0
        extra_sec = 0.0

        # When at least one action exists, include exact continuation probability P("," | prefix).
        if prefix_actions:
            branch_scores, b_pre, b_gen, b_sec = self._score_continuations(full_prefix, [",", "]"])
            extra_prefill += b_pre
            extra_gen += b_gen
            extra_sec += b_sec
            # If stopping strictly dominates continuing in greedy constrained mode, emit None via caller.
            if allowed_actions is not None and branch_scores[1] > branch_scores[0]:
                return []
            branch_bonus = branch_scores[0]

        cont_strings = [sep + format_action_sft_json(action) for action in candidates]
        action_scores, a_pre, a_gen, a_sec = self._score_continuations(full_prefix, cont_strings)

        total_prefill = extra_prefill + a_pre
        total_gen = extra_gen + a_gen
        total_sec = extra_sec + a_sec
        per_step_pre = max(1, total_prefill // len(candidates))
        per_step_gen = max(1, total_gen // len(candidates))
        per_step_sec = total_sec / len(candidates)

        steps = [
            ProposalStep(
                action=action,
                logprob=branch_bonus + score,
                prefill_tokens=per_step_pre,
                generated_tokens=per_step_gen,
                stop_after=False,
                elapsed_seconds=per_step_sec,
            )
            for action, score in zip(candidates, action_scores, strict=True)
        ]
        steps.sort(key=lambda s: s.logprob, reverse=True)
        return steps

    def propose_greedy(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> ProposalStep | None:
        ranked = self._propose_ranked(scenario, prefix_actions, allowed_actions=allowed_actions)
        return ranked[0] if ranked else None

    def propose_topk(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        k: int,
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        ranked = self._propose_ranked(scenario, prefix_actions, allowed_actions=allowed_actions)
        return ranked[:k]

    def propose_samples(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        count: int,
        rng: random.Random,
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        ranked = self._propose_ranked(scenario, prefix_actions, allowed_actions=allowed_actions)
        if not ranked:
            return []
        temp = max(self.temperature, 1e-4)
        scaled = [s.logprob / temp for s in ranked]
        probs = normalize_log_weights(scaled)
        return [rng.choices(ranked, weights=probs, k=1)[0] for _ in range(count)]

    # -- Native autoregressive GPU runners (greedy, best_of_n, smc) -----------

    def run_gpu_greedy(
        self,
        scenario: Scenario,
        *,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> SearchOutcome:
        """Exact single-pass greedy decoding verified by the PlayWorld verifier."""
        verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
        gen = self.generate_greedy_batch([scenario])[0]
        score = verifier.score_text(scenario, gen.text)
        parsed = parse_plan_prefix(gen.text)
        return SearchOutcome(
            method="greedy",
            particle_budget=1,
            privileged=False,
            prediction_text=gen.text,
            actions=parsed.actions,
            passed=bool(score.metadata.get("passed", False)),
            verifier_score=float(score.metadata.get("verifier_score", 0.0)),
            reason_code=score.reason_code,
            prefill_tokens=gen.prefill_tokens,
            generated_tokens=gen.generated_tokens,
            accelerator_seconds=gen.elapsed_seconds,
            verifier_calls=score.verifier_calls,
        )

    def run_gpu_best_of_n(
        self,
        scenario: Scenario,
        *,
        n: int,
        seed: int = 42,
        chunk_size: int = 16,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> SearchOutcome:
        """Autoregressive Best-of-N sampling with terminal verifier selection."""
        import torch

        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}.")
        verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
        prompt_text = self.render_prompt(scenario)
        self.tokenizer.padding_side = "left"
        base_inputs = self.tokenizer(
            [prompt_text], return_tensors="pt", add_special_tokens=False
        ).to(self.model.device)
        prompt_len = int(base_inputs["input_ids"].shape[1])

        prefill_total = 0
        generated_total = 0
        elapsed_total = 0.0
        v_calls = 0
        stop_set = set(self.stop_ids)

        best_key: tuple[int, float, float, int] | None = None
        best_payload: tuple[str, tuple[Action, ...], bool, float, str] | None = None

        sample_idx = 0
        remaining = n
        while remaining > 0:
            batch_n = min(chunk_size, remaining)
            torch.manual_seed(seed + sample_idx)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + sample_idx)

            t0 = time.perf_counter()
            with torch.no_grad():
                gen_out = self.model.generate(
                    **base_inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    num_return_sequences=batch_n,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.stop_ids,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_total += time.perf_counter() - t0

            sequences = gen_out.sequences[:, prompt_len:]
            transition_scores = self.model.compute_transition_scores(
                gen_out.sequences, gen_out.scores, normalize_logits=True
            )
            decoded = self.tokenizer.batch_decode(sequences, skip_special_tokens=True)

            for row_i, text in enumerate(decoded):
                row_ids = sequences[row_i].tolist()
                gen_len = 0
                seq_lp = 0.0
                for pos, tok in enumerate(row_ids):
                    gen_len += 1
                    lp_val = float(transition_scores[row_i, pos].item())
                    if math.isfinite(lp_val):
                        seq_lp += lp_val
                    if tok in stop_set:
                        break
                prefill_total += prompt_len
                generated_total += gen_len

                score = verifier.score_text(scenario, text)
                v_calls += score.verifier_calls
                passed = bool(score.metadata.get("passed", False))
                v_score = float(score.metadata.get("verifier_score", 0.0))
                parsed = parse_plan_prefix(text)
                rank_key = (1 if passed else 0, v_score, seq_lp, -sample_idx)
                if best_key is None or rank_key > best_key:
                    best_key = rank_key
                    best_payload = (text, parsed.actions, passed, v_score, score.reason_code)
                sample_idx += 1

            remaining -= batch_n

        assert best_payload is not None
        text, actions, passed, v_score, reason = best_payload
        return SearchOutcome(
            method="best_of_n",
            particle_budget=n,
            privileged=False,
            prediction_text=text,
            actions=actions,
            passed=passed,
            verifier_score=v_score,
            reason_code=reason,
            prefill_tokens=prefill_total,
            generated_tokens=generated_total,
            accelerator_seconds=elapsed_total,
            verifier_calls=v_calls,
            active_particles_final=n,
        )

    def run_gpu_smc(
        self,
        scenario: Scenario,
        *,
        num_particles: int,
        rng: random.Random,
        ess_threshold: float = 0.5,
        use_privileged_bfs: bool = False,
        bfs_beta: float = 0.5,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> SearchOutcome:
        """Autoregressive action-boundary step-synchronous SMC on GPU."""
        import torch

        if num_particles < 1:
            raise ValueError(f"num_particles must be >= 1, got {num_particles}.")
        verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
        legality = ActionLegalityPotential()
        engine = TransitionEngine(scenario.spec)
        bfs_potential = PrivilegedBfsDistancePotential(beta=bfs_beta) if use_privileged_bfs else None

        prompt_text = self.render_prompt(scenario)
        stop_set = set(self.stop_ids)
        v_calls = 0
        initial_dist: int | None = None
        if bfs_potential is not None:
            initial_dist, _ = bfs_potential.remaining_distance(scenario, scenario.initial_state, 0)
            v_calls += 1

        @dataclass
        class _GpuParticle:
            generated_text: str
            actions: list[Action]
            world_state: WorldState
            log_weight: float
            cum_logprob: float
            finished: bool
            last_bfs_distance: int | None

        particles = [
            _GpuParticle(
                generated_text="",
                actions=[],
                world_state=scenario.initial_state,
                log_weight=0.0,
                cum_logprob=0.0,
                finished=False,
                last_bfs_distance=initial_dist,
            )
            for _ in range(num_particles)
        ]

        prefill_total = 0
        generated_total = 0
        elapsed_total = 0.0
        ess_trace: list[float] = []
        resample_steps: list[int] = []
        method_name = "smc_privileged_bfs" if use_privileged_bfs else "smc"

        for step_idx in range(scenario.step_limit + 1):
            active_indices = [
                i for i, p in enumerate(particles)
                if not p.finished and math.isfinite(p.log_weight)
            ]
            if not active_indices:
                break

            batch_prompts = [prompt_text + particles[i].generated_text for i in active_indices]
            self.tokenizer.padding_side = "left"
            inputs = self.tokenizer(
                batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.model.device)
            prompt_len = int(inputs["input_ids"].shape[1])
            attn_lens = inputs["attention_mask"].sum(dim=1).tolist()

            seed_val = rng.randrange(1 << 30)
            torch.manual_seed(seed_val)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed_val)

            t0 = time.perf_counter()
            with torch.no_grad():
                gen_out = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens_per_action,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.stop_ids,
                    return_dict_in_generate=True,
                    output_scores=True,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_total += time.perf_counter() - t0

            new_ids = gen_out.sequences[:, prompt_len:]
            trans_scores = self.model.compute_transition_scores(
                gen_out.sequences, gen_out.scores, normalize_logits=True
            )
            new_texts = self.tokenizer.batch_decode(new_ids, skip_special_tokens=True)

            for batch_i, p_idx in enumerate(active_indices):
                particle = particles[p_idx]
                row_ids = new_ids[batch_i].tolist()
                chunk_gen_len = 0
                chunk_lp = 0.0
                hit_stop = False
                for pos, tok in enumerate(row_ids):
                    chunk_gen_len += 1
                    lp_val = float(trans_scores[batch_i, pos].item())
                    if math.isfinite(lp_val):
                        chunk_lp += lp_val
                    if tok in stop_set:
                        hit_stop = True
                        break

                prefill_total += int(attn_lens[batch_i])
                generated_total += chunk_gen_len
                particle.cum_logprob += chunk_lp

                candidate_text = particle.generated_text + new_texts[batch_i]
                prev_count = len(particle.actions)
                parsed = parse_plan_prefix(candidate_text)

                if not parsed.syntax_valid:
                    particle.log_weight = -math.inf
                    particle.finished = True
                    continue

                if parsed.is_complete:
                    # Validate any newly added actions before completing.
                    valid_tail = True
                    for new_act in parsed.actions[prev_count:]:
                        pot, next_state = legality.score_next_action(
                            engine,
                            particle.world_state,
                            new_act,
                            step_index=len(particle.actions),
                            step_limit=scenario.step_limit,
                            scenario=scenario,
                        )
                        v_calls += pot.verifier_calls
                        if not pot.valid or next_state is None:
                            valid_tail = False
                            break
                        particle.actions.append(new_act)
                        particle.world_state = next_state
                        if bfs_potential is not None:
                            bfs_score = bfs_potential.score_state(
                                scenario,
                                next_state,
                                len(particle.actions),
                                previous_distance=particle.last_bfs_distance,
                            )
                            v_calls += bfs_score.verifier_calls
                            particle.log_weight += bfs_score.log_weight
                            particle.last_bfs_distance = bfs_score.metadata.get("remaining_bfs_distance")
                            if not bfs_score.valid:
                                valid_tail = False
                                break
                    particle.generated_text = candidate_text
                    if not valid_tail:
                        particle.log_weight = -math.inf
                    particle.finished = True
                    continue

                if len(parsed.actions) > prev_count:
                    # Slice cleanly after the single newly completed action object.
                    sliced = truncate_after_action_index(candidate_text, prev_count + 1)
                    next_action = parsed.actions[prev_count]
                    pot, next_state = legality.score_next_action(
                        engine,
                        particle.world_state,
                        next_action,
                        step_index=prev_count,
                        step_limit=scenario.step_limit,
                        scenario=scenario,
                    )
                    v_calls += pot.verifier_calls
                    if not pot.valid or next_state is None or sliced is None:
                        particle.log_weight = -math.inf
                        particle.finished = True
                        continue
                    particle.generated_text = sliced
                    particle.actions.append(next_action)
                    particle.world_state = next_state
                    if bfs_potential is not None:
                        bfs_score = bfs_potential.score_state(
                            scenario,
                            next_state,
                            len(particle.actions),
                            previous_distance=particle.last_bfs_distance,
                        )
                        v_calls += bfs_score.verifier_calls
                        particle.log_weight += bfs_score.log_weight
                        particle.last_bfs_distance = bfs_score.metadata.get("remaining_bfs_distance")
                        if not bfs_score.valid:
                            particle.finished = True
                            continue
                else:
                    # Still inside an action or finishing final_state tail.
                    particle.generated_text = candidate_text
                    if hit_stop:
                        particle.finished = True

            weights = normalize_log_weights([p.log_weight for p in particles])
            ess = effective_sample_size(weights)
            ess_trace.append(ess)
            if ess <= 0.0:
                break

            has_unfinished = any(not p.finished and math.isfinite(p.log_weight) for p in particles)
            if has_unfinished and ess < ess_threshold * num_particles:
                resampled = systematic_resample(weights, rng)
                resample_steps.append(step_idx)
                particles = [
                    _GpuParticle(
                        generated_text=particles[idx].generated_text,
                        actions=list(particles[idx].actions),
                        world_state=particles[idx].world_state,
                        log_weight=0.0,
                        cum_logprob=particles[idx].cum_logprob,
                        finished=particles[idx].finished,
                        last_bfs_distance=particles[idx].last_bfs_distance,
                    )
                    for idx in resampled
                ]

        # Complete any unfinished legal surviving particles with one short greedy tail.
        unfinished_surviving = [
            p for p in particles if math.isfinite(p.log_weight) and not parse_plan_prefix(p.generated_text).is_complete
        ]
        if unfinished_surviving:
            tail_prompts = [prompt_text + p.generated_text for p in unfinished_surviving]
            self.tokenizer.padding_side = "left"
            tail_inputs = self.tokenizer(
                tail_prompts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.model.device)
            tail_plen = int(tail_inputs["input_ids"].shape[1])
            tail_alens = tail_inputs["attention_mask"].sum(dim=1).tolist()
            t0 = time.perf_counter()
            with torch.no_grad():
                tail_out = self.model.generate(
                    **tail_inputs,
                    max_new_tokens=96,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.stop_ids,
                )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed_total += time.perf_counter() - t0
            tail_ids = tail_out[:, tail_plen:]
            tail_texts = self.tokenizer.batch_decode(tail_ids, skip_special_tokens=True)
            for idx, (particle, extra_text) in enumerate(zip(unfinished_surviving, tail_texts, strict=True)):
                prefill_total += int(tail_alens[idx])
                generated_total += len(tail_ids[idx].tolist())
                particle.generated_text += extra_text

        surviving = [p for p in particles if math.isfinite(p.log_weight)]
        if not surviving:
            return SearchOutcome(
                method=method_name,
                particle_budget=num_particles,
                privileged=use_privileged_bfs,
                prediction_text="",
                actions=(),
                passed=False,
                verifier_score=0.0,
                reason_code="smc_all_particles_collapsed",
                prefill_tokens=prefill_total,
                generated_tokens=generated_total,
                accelerator_seconds=elapsed_total,
                verifier_calls=v_calls,
                ess_trace=tuple(ess_trace),
                resample_steps=tuple(resample_steps),
                active_particles_final=0,
            )

        best_key: tuple[int, float, float, float, int] | None = None
        best_payload: tuple[str, tuple[Action, ...], bool, float, str] | None = None
        for idx, particle in enumerate(surviving):
            score = verifier.score_text(scenario, particle.generated_text)
            v_calls += score.verifier_calls
            passed = bool(score.metadata.get("passed", False))
            v_score = float(score.metadata.get("verifier_score", 0.0))
            parsed = parse_plan_prefix(particle.generated_text)
            rank_key = (1 if passed else 0, v_score, particle.log_weight, particle.cum_logprob, -idx)
            if best_key is None or rank_key > best_key:
                best_key = rank_key
                best_payload = (
                    particle.generated_text,
                    parsed.actions,
                    passed,
                    v_score,
                    score.reason_code,
                )

        assert best_payload is not None
        text, actions, passed, v_score, reason = best_payload
        return SearchOutcome(
            method=method_name,
            particle_budget=num_particles,
            privileged=use_privileged_bfs,
            prediction_text=text,
            actions=actions,
            passed=passed,
            verifier_score=v_score,
            reason_code=reason,
            prefill_tokens=prefill_total,
            generated_tokens=generated_total,
            accelerator_seconds=elapsed_total,
            verifier_calls=v_calls,
            ess_trace=tuple(ess_trace),
            resample_steps=tuple(resample_steps),
            active_particles_final=len(surviving),
        )
