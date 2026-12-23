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

import copy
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
from axiom_world.inference_time.parser import format_plan_json, parse_plan_prefix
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


def truncate_after_action_delimiter(text: str, target_action_count: int) -> tuple[str, bool] | None:
    """Slice ``text`` after the delimiter following the ``target_action_count``-th action.

    Preserves BPE token boundaries by including the trailing comma (``},``)
    rather than splitting mid-token at a bare ``}``. Returns
    ``(sliced_text, actions_closed)`` where ``actions_closed`` is ``True`` if
    the model emitted ``]`` after that action, or ``None`` if neither the
    closing action object nor its following delimiter has been emitted yet.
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
    close_idx = -1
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
                    close_idx = idx
                    break
        elif ch == "]" and brace_depth == 0:
            break

    if close_idx < 0:
        return None

    # Inspect the first non-whitespace delimiter following '}'.
    result: tuple[str, bool] | None = None
    for pos in range(close_idx + 1, len(text)):
        ch = text[pos]
        if ch.isspace():
            continue
        if ch == ",":
            result = (text[: pos + 1], False)
        elif ch == "]":
            result = (text, True)
        break
    return result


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
        max_tokens_per_action: int = 56,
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
        self._prompt_cache: dict[str, str] = {}

        # Precompute token-ID sets once for exact action-boundary early stopping in SMC.
        self._tok_open_bracket: set[int] = set()
        self._tok_close_brace: set[int] = set()
        self._tok_delim: set[int] = set()
        self._tok_close_brace_and_delim: set[int] = set()
        vocab_getter = getattr(tokenizer, "get_vocab", None)
        if callable(vocab_getter):
            for tok_str, tok_id in vocab_getter().items():
                if not isinstance(tok_id, int):
                    continue
                if "[" in tok_str:
                    self._tok_open_bracket.add(tok_id)
                has_brace = "}" in tok_str
                has_delim = ("," in tok_str) or ("]" in tok_str)
                if has_brace:
                    b_pos = tok_str.find("}")
                    tail = tok_str[b_pos + 1 :]
                    if ("," in tail) or ("]" in tail):
                        self._tok_close_brace_and_delim.add(tok_id)
                    else:
                        self._tok_close_brace.add(tok_id)
                if has_delim:
                    self._tok_delim.add(tok_id)

    def render_prompt(self, scenario: Scenario) -> str:
        """Render exact v1 chat-template prompt plus opener seed."""
        cached = self._prompt_cache.get(scenario.scenario_id)
        if cached is not None:
            return cached
        conversation = [
            *self._exemplar_turns,
            {"role": "user", "content": format_scenario_prompt(scenario)},
        ]
        rendered: str = self.tokenizer.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=True
        )
        full = rendered + self.opener_seed
        if len(self._prompt_cache) > 512:
            self._prompt_cache.clear()
        self._prompt_cache[scenario.scenario_id] = full
        return full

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

    @staticmethod
    def _common_prefix_len(seqs: Sequence[Sequence[int]]) -> int:
        if not seqs:
            return 0
        limit = min(len(s) for s in seqs) - 1
        if limit <= 0:
            return 0
        first = seqs[0]
        for idx in range(limit):
            tok = first[idx]
            if any(s[idx] != tok for s in seqs[1:]):
                return idx
        return limit

    def _score_suffixes_with_kv(
        self,
        base_log_probs: Any,
        base_kv: Any,
        common_len: int,
        full_seqs: Sequence[list[int]],
        starts: Sequence[int],
    ) -> tuple[list[float], float]:
        """Score exact suffix log-probs reusing a single prefix KV cache."""
        import torch
        import torch.nn.functional as F

        batch_size = len(full_seqs)
        suffixes = [seq[common_len:] for seq in full_seqs]
        max_suf_len = max(len(s) for s in suffixes)

        t0 = time.perf_counter()
        device = self.model.device
        first_toks = torch.tensor([s[0] for s in suffixes], dtype=torch.long, device=device)
        include_first = torch.tensor(
            [1.0 if st == common_len else 0.0 for st in starts],
            dtype=torch.float32,
            device=device,
        )
        totals = base_log_probs[first_toks] * include_first

        if max_suf_len > 1:
            pad_id = int(self.tokenizer.pad_token_id)
            feed_len = max_suf_len - 1
            feed_ids = torch.full((batch_size, feed_len), pad_id, dtype=torch.long, device=device)
            target_ids = torch.zeros((batch_size, feed_len), dtype=torch.long, device=device)
            score_mask = torch.zeros((batch_size, feed_len), dtype=torch.float32, device=device)
            attn_mask = torch.zeros(
                (batch_size, common_len + feed_len), dtype=torch.long, device=device
            )
            attn_mask[:, :common_len] = 1

            for row_idx, (suf, st) in enumerate(zip(suffixes, starts, strict=True)):
                slen = len(suf)
                if slen <= 1:
                    continue
                valid_steps = slen - 1
                feed_ids[row_idx, :valid_steps] = torch.tensor(
                    suf[:-1], dtype=torch.long, device=device
                )
                target_ids[row_idx, :valid_steps] = torch.tensor(
                    suf[1:], dtype=torch.long, device=device
                )
                attn_mask[row_idx, common_len : common_len + valid_steps] = 1
                # Position j in target_ids corresponds to token index (common_len + 1 + j).
                first_j = max(0, st - (common_len + 1))
                if first_j < valid_steps:
                    score_mask[row_idx, first_j:valid_steps] = 1.0

            if batch_size > 1:
                base_kv.batch_repeat_interleave(batch_size)
            cache_position = torch.arange(
                common_len, common_len + feed_len, dtype=torch.long, device=device
            )
            position_ids = cache_position.unsqueeze(0).expand(batch_size, -1)
            with torch.no_grad():
                out = self.model(
                    input_ids=feed_ids,
                    attention_mask=attn_mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    past_key_values=base_kv,
                    use_cache=False,
                )
                suf_lp = F.log_softmax(out.logits.float(), dim=-1)
                gathered = suf_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                totals = totals + (gathered * score_mask).sum(dim=-1)
            del out, suf_lp, gathered

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return [float(x) for x in totals.cpu().tolist()], elapsed

    def _score_continuations(
        self,
        prefix_text: str,
        continuations: Sequence[str],
    ) -> tuple[list[float], int, int, float]:
        """Compute exact sum log P(continuation | prefix_text) using prefix KV caching."""
        import torch
        import torch.nn.functional as F

        if not continuations:
            return [], 0, 0, 0.0

        prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        full_seqs: list[list[int]] = []
        cont_lens: list[int] = []
        starts: list[int] = []
        for cont in continuations:
            full_ids = self.tokenizer.encode(prefix_text + cont, add_special_tokens=False)
            cont_len = max(1, len(full_ids) - prefix_len)
            full_seqs.append(full_ids)
            cont_lens.append(cont_len)
            starts.append(len(full_ids) - cont_len)

        common_len = min(self._common_prefix_len(full_seqs), *starts)
        if common_len >= 16:
            prefix_tensor = torch.tensor(
                [full_seqs[0][:common_len]], dtype=torch.long, device=self.model.device
            )
            t0 = time.perf_counter()
            with torch.no_grad():
                p_out = self.model(input_ids=prefix_tensor, use_cache=True)
                base_lp = F.log_softmax(p_out.logits[0, -1, :].float(), dim=-1)
                base_kv = p_out.past_key_values
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            pre_sec = time.perf_counter() - t0

            scores, suf_sec = self._score_suffixes_with_kv(
                base_lp, base_kv, common_len, full_seqs, starts
            )
            del p_out, base_lp, base_kv
            prefill_total = common_len
            gen_total = sum(cont_lens)
            return scores, prefill_total, gen_total, pre_sec + suf_sec

        # Fallback for very short prefixes (< 16 tokens).
        max_len = max(len(seq) for seq in full_seqs)
        pad_id = int(self.tokenizer.pad_token_id)
        batch_size = len(full_seqs)
        input_ids = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=self.model.device)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long, device=self.model.device)
        for row_idx, seq in enumerate(full_seqs):
            seq_len = len(seq)
            input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long, device=self.model.device)
            attention_mask[row_idx, :seq_len] = 1
        min_start = max(1, min(starts))
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
            tail_logits = logits[:, min_start - 1 : -1, :]
            log_probs = F.log_softmax(tail_logits.float(), dim=-1)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        scores = []
        for row_idx, (seq, st) in enumerate(zip(full_seqs, starts, strict=True)):
            total_lp = 0.0
            for pos in range(st, len(seq)):
                if pos >= min_start:
                    total_lp += float(log_probs[row_idx, pos - min_start, seq[pos]].item())
            scores.append(total_lp)
        del logits, tail_logits, log_probs
        return scores, prefix_len * batch_size, sum(cont_lens), elapsed

    # -- ActionProposalBackend interface (used by constrained_greedy & beam) --

    def _propose_ranked(
        self,
        scenario: Scenario,
        prefix_actions: Sequence[Action],
        *,
        allowed_actions: Sequence[Action] | None = None,
    ) -> list[ProposalStep]:
        import torch
        import torch.nn.functional as F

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
        cont_strings = [sep + format_action_sft_json(action) for action in candidates]
        prefix_ids = self.tokenizer.encode(full_prefix, add_special_tokens=False)
        prefix_len = len(prefix_ids)

        if prefix_actions:
            all_conts = [",", "]", *cont_strings]
        else:
            all_conts = cont_strings

        all_seqs: list[list[int]] = []
        all_cont_lens: list[int] = []
        all_starts: list[int] = []
        for cont in all_conts:
            seq = self.tokenizer.encode(full_prefix + cont, add_special_tokens=False)
            cl = max(1, len(seq) - prefix_len)
            all_seqs.append(seq)
            all_cont_lens.append(cl)
            all_starts.append(len(seq) - cl)

        common_len = min(self._common_prefix_len(all_seqs), *all_starts)
        if common_len >= 16:
            prefix_tensor = torch.tensor(
                [all_seqs[0][:common_len]], dtype=torch.long, device=self.model.device
            )
            t0 = time.perf_counter()
            with torch.no_grad():
                p_out = self.model(input_ids=prefix_tensor, use_cache=True)
                base_lp = F.log_softmax(p_out.logits[0, -1, :].float(), dim=-1)
                base_kv = p_out.past_key_values
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            pre_sec = time.perf_counter() - t0

            branch_bonus = 0.0
            extra_sec = 0.0
            extra_gen = 0
            if prefix_actions:
                comma_suf = all_seqs[0][common_len:]
                close_suf = all_seqs[1][common_len:]
                if len(comma_suf) == 1 and len(close_suf) == 1:
                    comma_score = float(base_lp[comma_suf[0]].item())
                    close_score = float(base_lp[close_suf[0]].item())
                    extra_gen = all_cont_lens[0] + all_cont_lens[1]
                else:
                    b_scores, _, extra_gen, extra_sec = self._score_continuations(
                        full_prefix, [",", "]"]
                    )
                    comma_score, close_score = b_scores[0], b_scores[1]

                if close_score > comma_score:
                    del p_out, base_lp, base_kv
                    return []
                branch_bonus = comma_score
                cand_seqs = all_seqs[2:]
                cand_starts = all_starts[2:]
                cand_cont_lens = all_cont_lens[2:]
            else:
                cand_seqs = all_seqs
                cand_starts = all_starts
                cand_cont_lens = all_cont_lens

            action_scores, suf_sec = self._score_suffixes_with_kv(
                base_lp, base_kv, common_len, cand_seqs, cand_starts
            )
            del p_out, base_lp, base_kv
            total_prefill = common_len
            total_gen = extra_gen + sum(cand_cont_lens)
            total_sec = pre_sec + extra_sec + suf_sec
        else:
            branch_bonus = 0.0
            extra_prefill = 0
            extra_gen = 0
            extra_sec = 0.0
            if prefix_actions:
                branch_scores, b_pre, b_gen, b_sec = self._score_continuations(full_prefix, [",", "]"])
                extra_prefill += b_pre
                extra_gen += b_gen
                extra_sec += b_sec
                if branch_scores[1] > branch_scores[0]:
                    return []
                branch_bonus = branch_scores[0]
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

    # -- Batched GPU constrained greedy & legality-pruned beam search ---------

    def run_gpu_beam_batch(
        self,
        scenarios: Sequence[Scenario],
        *,
        beam_width: int,
        method_name: str = "legality_pruned_beam",
        target_batch_beams: int = 32,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> list[SearchOutcome]:
        """Batched multi-episode constrained greedy (N=1) or legality-pruned beam (N>=1).

        Evaluates all active beams' prefixes in one batched KV-cache pass, performs
        exact P(']') > P(',') stop checks from the prefix logits, and scores all
        legal candidate action suffixes in one batched KV-cache continuation pass
        using ``DynamicCache.batch_select_indices``.
        """
        import torch
        import torch.nn.functional as F

        if beam_width < 1:
            raise ValueError(f"beam_width must be >= 1, got {beam_width}.")
        if not scenarios:
            return []

        verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
        device = self.model.device
        pad_id = int(self.tokenizer.pad_token_id)

        @dataclass
        class _BNode:
            actions: list[Action]
            world_state: WorldState
            cum_logprob: float
            finished: bool

        @dataclass
        class _EpBeamState:
            scenario: Scenario
            prompt_text: str
            engine: TransitionEngine
            beams: list[_BNode]
            prefill_total: int = 0
            generated_total: int = 0
            elapsed_total: float = 0.0
            v_calls: int = 0

        eps_per_group = max(1, target_batch_beams // beam_width)
        outcomes: list[SearchOutcome] = []

        for g_start in range(0, len(scenarios), eps_per_group):
            group = scenarios[g_start : g_start + eps_per_group]
            states: list[_EpBeamState] = [
                _EpBeamState(
                    scenario=sc,
                    prompt_text=self.render_prompt(sc),
                    engine=TransitionEngine(sc.spec),
                    beams=[
                        _BNode(
                            actions=[],
                            world_state=sc.initial_state,
                            cum_logprob=0.0,
                            finished=sc.goal.satisfied(sc.initial_state),
                        )
                    ],
                )
                for sc in group
            ]

            # Precompute shared per-episode prompt KV cache ONCE per group (reused across all beams & steps).
            raw_prompt_ids: list[list[int]] = self.tokenizer(
                [st.prompt_text for st in states], add_special_tokens=False
            )["input_ids"]
            p_cache_ids = [ids[:-1] for ids in raw_prompt_ids]
            p_cache_lens = [len(ids) for ids in p_cache_ids]
            max_p_len = max(p_cache_lens)
            g_count = len(states)
            p_input_ids = torch.full((g_count, max_p_len), pad_id, dtype=torch.long, device=device)
            p_attn_mask = torch.zeros((g_count, max_p_len), dtype=torch.long, device=device)
            p_pos_ids = torch.zeros((g_count, max_p_len), dtype=torch.long, device=device)
            for ep_i, pids in enumerate(p_cache_ids):
                plen = len(pids)
                off = max_p_len - plen
                p_input_ids[ep_i, off:] = torch.tensor(pids, dtype=torch.long, device=device)
                p_attn_mask[ep_i, off:] = 1
                p_pos_ids[ep_i, off:] = torch.arange(plen, dtype=torch.long, device=device)

            t_p0 = time.perf_counter()
            with torch.no_grad():
                gp_out = self.model(
                    input_ids=p_input_ids,
                    attention_mask=p_attn_mask,
                    position_ids=p_pos_ids,
                    use_cache=True,
                )
                group_prompt_kv = gp_out.past_key_values
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            per_ep_prompt_sec = (time.perf_counter() - t_p0) / g_count
            for ep_i, st in enumerate(states):
                st.prefill_total += p_cache_lens[ep_i]
                st.elapsed_total += per_ep_prompt_sec
            del gp_out

            max_steps = max(st.scenario.step_limit for st in states)
            for step_idx in range(max_steps):
                # Collect active beams and their prompt-legal action lists.
                active_meta: list[tuple[int, int, str, list[Action]]] = []
                for ep_i, st in enumerate(states):
                    if step_idx >= st.scenario.step_limit:
                        continue
                    for b_i, beam in enumerate(st.beams):
                        if beam.finished:
                            continue
                        if st.scenario.goal.satisfied(beam.world_state):
                            beam.finished = True
                            continue
                        legal = st.engine.legal_actions(beam.world_state)
                        st.v_calls += 1
                        if not legal:
                            beam.finished = True
                            continue
                        full_prefix = st.prompt_text + format_actions_prefix_sft(beam.actions)
                        active_meta.append((ep_i, b_i, full_prefix, legal))

                if not active_meta:
                    break

                # Process active beams in chunks of target_batch_beams.
                # Map ep_i -> list of next-step candidate _BNodes.
                ep_next_cands: dict[int, list[_BNode]] = {}
                for ep_i, st in enumerate(states):
                    if step_idx < st.scenario.step_limit:
                        ep_next_cands[ep_i] = [b for b in st.beams if b.finished]

                for c_start in range(0, len(active_meta), target_batch_beams):
                    chunk = active_meta[c_start : c_start + target_batch_beams]
                    b_count = len(chunk)

                    # Fast Rust batch tokenization of all beam prefixes and continuations.
                    prefix_strs = [m[2] for m in chunk]
                    prefix_id_lists: list[list[int]] = self.tokenizer(
                        prefix_strs, add_special_tokens=False
                    )["input_ids"]

                    # Collect all continuation strings across this chunk in one batch tokenize call.
                    all_cont_strs: list[str] = []
                    beam_slices: list[tuple[int, int, bool]] = []
                    for (ep_i, b_i, full_prefix, legal) in chunk:
                        has_prev = len(states[ep_i].beams[b_i].actions) > 0
                        sep = ", " if has_prev else ""
                        start_idx = len(all_cont_strs)
                        if has_prev:
                            all_cont_strs.append(full_prefix + ",")
                            all_cont_strs.append(full_prefix + "]")
                        for act in legal:
                            all_cont_strs.append(full_prefix + sep + format_action_sft_json(act))
                        beam_slices.append((start_idx, len(all_cont_strs), has_prev))

                    all_cont_ids: list[list[int]] = self.tokenizer(
                        all_cont_strs, add_special_tokens=False
                    )["input_ids"]

                    # Determine per-beam common prefix length (guaranteed <= min(starts)).
                    beam_base_ids: list[list[int]] = []
                    beam_common_lens: list[int] = []
                    beam_cont_seqs: list[list[list[int]]] = []
                    beam_cont_starts: list[list[int]] = []
                    beam_cont_lens: list[list[int]] = []

                    for loc_i, (s_i, e_i, _) in enumerate(beam_slices):
                        p_len = len(prefix_id_lists[loc_i])
                        seqs = all_cont_ids[s_i:e_i]
                        c_lens = [max(1, len(s) - p_len) for s in seqs]
                        c_starts = [len(s) - cl for s, cl in zip(seqs, c_lens, strict=True)]
                        c_len = min(self._common_prefix_len(seqs), *c_starts)
                        beam_base_ids.append(seqs[0][:c_len])
                        beam_common_lens.append(c_len)
                        beam_cont_seqs.append(seqs)
                        beam_cont_starts.append(c_starts)
                        beam_cont_lens.append(c_lens)

                    # 1. Batched action-prefix forward reusing cached group_prompt_kv!
                    can_reuse_prompt_kv = all(
                        beam_common_lens[loc_i] > p_cache_lens[chunk[loc_i][0]]
                        and beam_base_ids[loc_i][: p_cache_lens[chunk[loc_i][0]]]
                        == p_cache_ids[chunk[loc_i][0]]
                        for loc_i in range(b_count)
                    )

                    if can_reuse_prompt_kv:
                        beam_ep_indices = torch.tensor(
                            [m[0] for m in chunk], dtype=torch.long, device=device
                        )
                        act_prefixes = [
                            beam_base_ids[loc_i][p_cache_lens[chunk[loc_i][0]] :]
                            for loc_i in range(b_count)
                        ]
                        max_act_len = max(len(a) for a in act_prefixes)
                        act_input_ids = torch.full(
                            (b_count, max_act_len), pad_id, dtype=torch.long, device=device
                        )
                        base_attn_mask = torch.zeros(
                            (b_count, max_p_len + max_act_len), dtype=torch.long, device=device
                        )
                        base_attn_mask[:, :max_p_len] = p_attn_mask[beam_ep_indices]
                        act_pos_ids = torch.zeros(
                            (b_count, max_act_len), dtype=torch.long, device=device
                        )
                        last_pos_indices: list[int] = []
                        for loc_i, a_ids in enumerate(act_prefixes):
                            alen = len(a_ids)
                            plen = p_cache_lens[chunk[loc_i][0]]
                            act_input_ids[loc_i, :alen] = torch.tensor(
                                a_ids, dtype=torch.long, device=device
                            )
                            base_attn_mask[loc_i, max_p_len : max_p_len + alen] = 1
                            act_pos_ids[loc_i] = torch.arange(
                                plen, plen + max_act_len, dtype=torch.long, device=device
                            )
                            last_pos_indices.append(alen - 1)
                        act_cache_pos = torch.arange(
                            max_p_len, max_p_len + max_act_len, dtype=torch.long, device=device
                        )
                        max_base_len = max_p_len + max_act_len

                        t0 = time.perf_counter()
                        step_kv = copy.deepcopy(group_prompt_kv)
                        step_kv.batch_select_indices(beam_ep_indices)
                        with torch.no_grad():
                            p_out = self.model(
                                input_ids=act_input_ids,
                                attention_mask=base_attn_mask,
                                position_ids=act_pos_ids,
                                cache_position=act_cache_pos,
                                past_key_values=step_kv,
                                use_cache=True,
                            )
                            row_idx_t = torch.arange(b_count, dtype=torch.long, device=device)
                            last_idx_t = torch.tensor(
                                last_pos_indices, dtype=torch.long, device=device
                            )
                            base_lp = F.log_softmax(
                                p_out.logits[row_idx_t, last_idx_t, :].float(), dim=-1
                            )
                            base_kv = p_out.past_key_values
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        pre_sec = time.perf_counter() - t0
                        per_beam_pre_sec = pre_sec / b_count
                        for loc_i, (ep_i, _, _, _) in enumerate(chunk):
                            states[ep_i].prefill_total += len(act_prefixes[loc_i])
                    else:
                        max_base_len = max(beam_common_lens)
                        base_input_ids = torch.full(
                            (b_count, max_base_len), pad_id, dtype=torch.long, device=device
                        )
                        base_attn_mask = torch.zeros(
                            (b_count, max_base_len), dtype=torch.long, device=device
                        )
                        base_pos_ids = torch.zeros(
                            (b_count, max_base_len), dtype=torch.long, device=device
                        )
                        for loc_i, b_ids in enumerate(beam_base_ids):
                            blen = len(b_ids)
                            offset = max_base_len - blen
                            base_input_ids[loc_i, offset:] = torch.tensor(
                                b_ids, dtype=torch.long, device=device
                            )
                            base_attn_mask[loc_i, offset:] = 1
                            base_pos_ids[loc_i, offset:] = torch.arange(
                                blen, dtype=torch.long, device=device
                            )

                        t0 = time.perf_counter()
                        with torch.no_grad():
                            p_out = self.model(
                                input_ids=base_input_ids,
                                attention_mask=base_attn_mask,
                                position_ids=base_pos_ids,
                                use_cache=True,
                            )
                            base_lp = F.log_softmax(p_out.logits[:, -1, :].float(), dim=-1)
                            base_kv = p_out.past_key_values
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                        pre_sec = time.perf_counter() - t0
                        per_beam_pre_sec = pre_sec / b_count
                        for loc_i, (ep_i, _, _, _) in enumerate(chunk):
                            states[ep_i].prefill_total += beam_common_lens[loc_i]

                    # 2. Pack branch checks (',', ']') AND all legal actions into ONE batched suffix pass!
                    # tuple: (loc_i, ep_i, b_i, kind, action_or_none, suffix_ids, rel_start)
                    packed_cands: list[
                        tuple[int, int, int, str, Action | None, list[int], int]
                    ] = []
                    has_prev_locs: dict[int, tuple[int, int]] = {}
                    for loc_i, (ep_i, b_i, _full_prefix, legal) in enumerate(chunk):
                        st = states[ep_i]
                        st.elapsed_total += per_beam_pre_sec
                        _, _, has_prev = beam_slices[loc_i]
                        seqs = beam_cont_seqs[loc_i]
                        c_starts = beam_cont_starts[loc_i]
                        c_lens = beam_cont_lens[loc_i]
                        c_len = beam_common_lens[loc_i]

                        cand_offset = 0
                        if has_prev:
                            has_prev_locs[loc_i] = (ep_i, b_i)
                            st.generated_total += c_lens[0] + c_lens[1]
                            packed_cands.append(
                                (loc_i, ep_i, b_i, "comma", None, seqs[0][c_len:], c_starts[0] - c_len)
                            )
                            packed_cands.append(
                                (loc_i, ep_i, b_i, "close", None, seqs[1][c_len:], c_starts[1] - c_len)
                            )
                            cand_offset = 2

                        for act_idx, act in enumerate(legal):
                            seq = seqs[cand_offset + act_idx]
                            st_pos = c_starts[cand_offset + act_idx]
                            st.generated_total += c_lens[cand_offset + act_idx]
                            packed_cands.append(
                                (loc_i, ep_i, b_i, "action", act, seq[c_len:], st_pos - c_len)
                            )

                    # 3. Single batched KV-cache continuation pass for ALL branch checks + legal actions!
                    if packed_cands:
                        cand_count = len(packed_cands)
                        max_suf_len = max(len(c[5]) for c in packed_cands)
                        parent_idx_list = [c[0] for c in packed_cands]
                        first_toks = torch.tensor(
                            [c[5][0] for c in packed_cands], dtype=torch.long, device=device
                        )
                        parent_tensor = torch.tensor(
                            parent_idx_list, dtype=torch.long, device=device
                        )
                        inc_first = torch.tensor(
                            [1.0 if c[6] == 0 else 0.0 for c in packed_cands],
                            dtype=torch.float32,
                            device=device,
                        )
                        totals = base_lp[parent_tensor, first_toks] * inc_first

                        suf_sec = 0.0
                        if max_suf_len > 1:
                            feed_len = max_suf_len - 1
                            feed_ids = torch.full(
                                (cand_count, feed_len), pad_id, dtype=torch.long, device=device
                            )
                            target_ids = torch.zeros(
                                (cand_count, feed_len), dtype=torch.long, device=device
                            )
                            score_mask = torch.zeros(
                                (cand_count, feed_len), dtype=torch.float32, device=device
                            )
                            suf_attn = torch.zeros(
                                (cand_count, max_base_len + feed_len),
                                dtype=torch.long,
                                device=device,
                            )
                            suf_attn[:, :max_base_len] = base_attn_mask[parent_tensor]
                            suf_pos = torch.zeros(
                                (cand_count, feed_len), dtype=torch.long, device=device
                            )
                            for row_i, (loc_i, _, _, _, _, suf, rel_st) in enumerate(
                                packed_cands
                            ):
                                vs = len(suf) - 1
                                blen = beam_common_lens[loc_i]
                                suf_pos[row_i] = torch.arange(
                                    blen, blen + feed_len, dtype=torch.long, device=device
                                )
                                if vs <= 0:
                                    continue
                                feed_ids[row_i, :vs] = torch.tensor(
                                    suf[:-1], dtype=torch.long, device=device
                                )
                                target_ids[row_i, :vs] = torch.tensor(
                                    suf[1:], dtype=torch.long, device=device
                                )
                                suf_attn[row_i, max_base_len : max_base_len + vs] = 1
                                fj = max(0, rel_st - 1)
                                if fj < vs:
                                    score_mask[row_i, fj:vs] = 1.0

                            cache_pos = torch.arange(
                                max_base_len,
                                max_base_len + feed_len,
                                dtype=torch.long,
                                device=device,
                            )
                            t1 = time.perf_counter()
                            base_kv.batch_select_indices(parent_tensor)
                            with torch.no_grad():
                                s_out = self.model(
                                    input_ids=feed_ids,
                                    attention_mask=suf_attn,
                                    position_ids=suf_pos,
                                    cache_position=cache_pos,
                                    past_key_values=base_kv,
                                    use_cache=False,
                                )
                                suf_lp = F.log_softmax(s_out.logits.float(), dim=-1)
                                gathered = suf_lp.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                                totals = totals + (gathered * score_mask).sum(dim=-1)
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                            suf_sec = time.perf_counter() - t1
                            del s_out, suf_lp, gathered

                        cand_scores = [float(x) for x in totals.cpu().tolist()]
                        per_cand_sec = suf_sec / cand_count

                        beam_comma: dict[int, float] = {}
                        beam_close: dict[int, float] = {}
                        for (loc_i, ep_i, _, kind, _, _, _), sc_lp in zip(
                            packed_cands, cand_scores, strict=True
                        ):
                            states[ep_i].elapsed_total += per_cand_sec
                            if kind == "comma":
                                beam_comma[loc_i] = sc_lp
                            elif kind == "close":
                                beam_close[loc_i] = sc_lp

                        stopped_locs: set[int] = set()
                        for loc_i, (ep_i, b_i) in has_prev_locs.items():
                            if beam_close[loc_i] > beam_comma[loc_i]:
                                stopped_locs.add(loc_i)
                                beam_obj = states[ep_i].beams[b_i]
                                beam_obj.finished = True
                                ep_next_cands[ep_i].append(beam_obj)

                        for (loc_i, ep_i, b_i, kind, act, _, _), sc_lp in zip(
                            packed_cands, cand_scores, strict=True
                        ):
                            if kind != "action" or loc_i in stopped_locs or act is None:
                                continue
                            st = states[ep_i]
                            parent_beam = st.beams[b_i]
                            tr = st.engine.step(parent_beam.world_state, act)
                            st.v_calls += 1
                            if not tr.legal or tr.next_state is None:
                                continue
                            branch_bonus = beam_comma.get(loc_i, 0.0)
                            done = st.scenario.goal.satisfied(tr.next_state)
                            ep_next_cands[ep_i].append(
                                _BNode(
                                    actions=[*parent_beam.actions, act],
                                    world_state=tr.next_state,
                                    cum_logprob=parent_beam.cum_logprob + branch_bonus + sc_lp,
                                    finished=done,
                                )
                            )

                    del p_out, base_lp, base_kv

                # Prune each episode's candidates to top beam_width.
                for ep_i, cands_list in ep_next_cands.items():
                    if not cands_list:
                        for b in states[ep_i].beams:
                            b.finished = True
                        continue
                    cands_list.sort(key=lambda b: b.cum_logprob, reverse=True)
                    states[ep_i].beams = cands_list[:beam_width]

            del group_prompt_kv
            # Final verification and winner selection per episode.
            for st in states:
                best_key: tuple[int, float, float, int] | None = None
                best_payload: tuple[str, tuple[Action, ...], bool, float, str] | None = None
                for idx, beam in enumerate(st.beams):
                    text = format_plan_json(beam.actions, final_state=beam.world_state)
                    score = verifier.score_text(st.scenario, text)
                    st.v_calls += score.verifier_calls
                    passed = bool(score.metadata.get("passed", False))
                    v_score = float(score.metadata.get("verifier_score", 0.0))
                    rank_key = (1 if passed else 0, v_score, beam.cum_logprob, -idx)
                    if best_key is None or rank_key > best_key:
                        best_key = rank_key
                        best_payload = (
                            text,
                            tuple(beam.actions),
                            passed,
                            v_score,
                            score.reason_code,
                        )
                assert best_payload is not None
                text, best_actions, passed, v_score, reason = best_payload
                outcomes.append(
                    SearchOutcome(
                        method=method_name,
                        particle_budget=beam_width,
                        privileged=False,
                        prediction_text=text,
                        actions=best_actions,
                        passed=passed,
                        verifier_score=v_score,
                        reason_code=reason,
                        prefill_tokens=st.prefill_total,
                        generated_tokens=st.generated_total,
                        accelerator_seconds=st.elapsed_total,
                        verifier_calls=st.v_calls,
                        active_particles_final=len(st.beams),
                    )
                )

        return outcomes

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

    def _build_action_boundary_stopping_criteria(
        self,
        existing_generated_texts: Sequence[str],
    ) -> Any:
        """Build a lightweight StoppingCriteria stopping once every row emits an action delimiter."""
        from transformers import StoppingCriteria, StoppingCriteriaList

        stop_set = set(self.stop_ids)
        open_bracket_set = self._tok_open_bracket
        close_brace_set = self._tok_close_brace
        delim_set = self._tok_delim
        close_brace_and_delim_set = self._tok_close_brace_and_delim

        class _ActionBoundaryCriteria(StoppingCriteria):
            def __init__(self, initial_texts: Sequence[str]) -> None:
                n = len(initial_texts)
                self.seen_open_bracket = ["[" in t for t in initial_texts]
                self.seen_brace = [False] * n
                self.done = [False] * n
                self.remaining = n

            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
                if self.remaining <= 0:
                    return True
                last_toks = input_ids[:, -1].tolist()
                for idx, tok in enumerate(last_toks):
                    if self.done[idx]:
                        continue
                    if tok in stop_set:
                        self.done[idx] = True
                        self.remaining -= 1
                        continue
                    if not self.seen_open_bracket[idx] and tok in open_bracket_set:
                        self.seen_open_bracket[idx] = True
                    if not self.seen_open_bracket[idx]:
                        continue
                    if tok in close_brace_and_delim_set or (
                        self.seen_brace[idx] and tok in delim_set
                    ):
                        self.done[idx] = True
                        self.remaining -= 1
                    elif tok in close_brace_set:
                        self.seen_brace[idx] = True
                return self.remaining <= 0

        return StoppingCriteriaList([_ActionBoundaryCriteria(existing_generated_texts)])

    def run_gpu_best_of_n_batch(
        self,
        scenarios: Sequence[Scenario],
        *,
        n: int,
        seeds: Sequence[int] | None = None,
        target_batch_size: int = 64,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> list[SearchOutcome]:
        """Batched multi-episode Best-of-N sampling without output_scores bloat."""
        import torch

        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}.")
        if not scenarios:
            return []
        if seeds is None:
            seed_list = [42 + i * 1000 for i in range(len(scenarios))]
        else:
            seed_list = list(seeds)
            if len(seed_list) != len(scenarios):
                raise ValueError("seeds length must match scenarios length.")

        verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
        stop_set = set(self.stop_ids)
        eps_per_group = max(1, target_batch_size // n)
        chunk_n = min(n, max(1, target_batch_size // eps_per_group))
        outcomes: list[SearchOutcome] = []

        for g_start in range(0, len(scenarios), eps_per_group):
            group = scenarios[g_start : g_start + eps_per_group]
            g_size = len(group)
            prompts = [self.render_prompt(sc) for sc in group]
            self.tokenizer.padding_side = "left"
            base_inputs = self.tokenizer(
                prompts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to(self.model.device)
            prompt_len = int(base_inputs["input_ids"].shape[1])
            attn_lens = [int(x) for x in base_inputs["attention_mask"].sum(dim=1).tolist()]

            ep_prefill = [0] * g_size
            ep_generated = [0] * g_size
            ep_elapsed = [0.0] * g_size
            ep_v_calls = [0] * g_size
            # Per episode list of (sample_idx, text, actions, passed, v_score, reason)
            ep_cands: list[list[tuple[int, str, tuple[Action, ...], bool, float, str]]] = [
                [] for _ in range(g_size)
            ]

            sample_offset = 0
            remaining = n
            while remaining > 0:
                batch_n = min(chunk_n, remaining)
                seed_val = seed_list[g_start] + sample_offset
                torch.manual_seed(seed_val)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed_val)

                t0 = time.perf_counter()
                with torch.no_grad():
                    sequences_full = self.model.generate(
                        **base_inputs,
                        max_new_tokens=self.max_new_tokens,
                        do_sample=True,
                        temperature=self.temperature,
                        top_p=self.top_p,
                        num_return_sequences=batch_n,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.stop_ids,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                batch_sec = time.perf_counter() - t0
                per_ep_sec = batch_sec / g_size

                sequences = sequences_full[:, prompt_len:]
                decoded = self.tokenizer.batch_decode(sequences, skip_special_tokens=True)
                seq_rows = sequences.tolist()
                del sequences_full, sequences

                for ep_i in range(g_size):
                    ep_elapsed[ep_i] += per_ep_sec
                    sc = group[ep_i]
                    for k in range(batch_n):
                        row_idx = ep_i * batch_n + k
                        text = decoded[row_idx]
                        gen_len = 0
                        for tok in seq_rows[row_idx]:
                            gen_len += 1
                            if tok in stop_set:
                                break
                        ep_prefill[ep_i] += attn_lens[ep_i]
                        ep_generated[ep_i] += gen_len

                        score = verifier.score_text(sc, text)
                        ep_v_calls[ep_i] += score.verifier_calls
                        passed = bool(score.metadata.get("passed", False))
                        v_score = float(score.metadata.get("verifier_score", 0.0))
                        parsed = parse_plan_prefix(text)
                        ep_cands[ep_i].append(
                            (sample_offset + k, text, parsed.actions, passed, v_score, score.reason_code)
                        )

                sample_offset += batch_n
                remaining -= batch_n

            del base_inputs
            for ep_i in range(g_size):
                cands = ep_cands[ep_i]
                top_pair = max((1 if c[3] else 0, c[4]) for c in cands)
                tied = [c for c in cands if (1 if c[3] else 0, c[4]) == top_pair]
                if len(tied) == 1:
                    winner = tied[0]
                else:
                    lps, _, _, tie_sec = self._score_continuations(
                        prompts[ep_i], [c[1] for c in tied]
                    )
                    ep_elapsed[ep_i] += tie_sec
                    best_idx = max(
                        range(len(tied)), key=lambda j: (lps[j], -tied[j][0])
                    )
                    winner = tied[best_idx]
                _, text, actions, passed, v_score, reason = winner
                outcomes.append(
                    SearchOutcome(
                        method="best_of_n",
                        particle_budget=n,
                        privileged=False,
                        prediction_text=text,
                        actions=actions,
                        passed=passed,
                        verifier_score=v_score,
                        reason_code=reason,
                        prefill_tokens=ep_prefill[ep_i],
                        generated_tokens=ep_generated[ep_i],
                        accelerator_seconds=ep_elapsed[ep_i],
                        verifier_calls=ep_v_calls[ep_i],
                        active_particles_final=n,
                    )
                )
        return outcomes

    def run_gpu_best_of_n(
        self,
        scenario: Scenario,
        *,
        n: int,
        seed: int = 42,
        chunk_size: int = 64,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> SearchOutcome:
        """Autoregressive Best-of-N sampling with terminal verifier selection."""
        return self.run_gpu_best_of_n_batch(
            [scenario],
            n=n,
            seeds=[seed],
            target_batch_size=chunk_size,
            terminal_potential=terminal_potential,
        )[0]

    def run_gpu_smc_batch(
        self,
        scenarios: Sequence[Scenario],
        *,
        num_particles: int,
        rngs: Sequence[random.Random],
        ess_threshold: float = 0.5,
        use_privileged_bfs: bool = False,
        bfs_beta: float = 0.5,
        target_batch_size: int = 64,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> list[SearchOutcome]:
        """Batched multi-episode step-synchronous SMC with action-boundary early stopping."""
        import torch

        if num_particles < 1:
            raise ValueError(f"num_particles must be >= 1, got {num_particles}.")
        if not scenarios:
            return []
        if len(rngs) != len(scenarios):
            raise ValueError("rngs length must match scenarios length.")

        verifier = terminal_potential if terminal_potential is not None else TerminalVerifierPotential()
        legality = ActionLegalityPotential()
        bfs_potential = PrivilegedBfsDistancePotential(beta=bfs_beta) if use_privileged_bfs else None
        stop_set = set(self.stop_ids)
        method_name = "smc_privileged_bfs" if use_privileged_bfs else "smc"

        @dataclass
        class _GpuParticle:
            generated_text: str
            actions: list[Action]
            world_state: WorldState
            log_weight: float
            finished: bool
            last_bfs_distance: int | None

        @dataclass
        class _EpSmcState:
            scenario: Scenario
            prompt_text: str
            engine: TransitionEngine
            rng: random.Random
            particles: list[_GpuParticle]
            prefill_total: int = 0
            generated_total: int = 0
            elapsed_total: float = 0.0
            v_calls: int = 0
            ess_trace: list[float] | None = None
            resample_steps: list[int] | None = None
            collapsed: bool = False

        eps_per_group = max(1, target_batch_size // num_particles)
        outcomes: list[SearchOutcome] = []

        for g_start in range(0, len(scenarios), eps_per_group):
            group = scenarios[g_start : g_start + eps_per_group]
            g_rngs = rngs[g_start : g_start + eps_per_group]
            states: list[_EpSmcState] = []

            for sc, ep_rng in zip(group, g_rngs, strict=True):
                initial_dist: int | None = None
                init_v_calls = 0
                if bfs_potential is not None:
                    initial_dist, _ = bfs_potential.remaining_distance(sc, sc.initial_state, 0)
                    init_v_calls += 1
                ep_state = _EpSmcState(
                    scenario=sc,
                    prompt_text=self.render_prompt(sc),
                    engine=TransitionEngine(sc.spec),
                    rng=ep_rng,
                    particles=[
                        _GpuParticle(
                            generated_text="",
                            actions=[],
                            world_state=sc.initial_state,
                            log_weight=0.0,
                            finished=False,
                            last_bfs_distance=initial_dist,
                        )
                        for _ in range(num_particles)
                    ],
                    v_calls=init_v_calls,
                    ess_trace=[],
                    resample_steps=[],
                )
                states.append(ep_state)

            max_steps = max(st.scenario.step_limit for st in states)
            for step_idx in range(max_steps + 1):
                active_pairs: list[tuple[int, int]] = []
                for ep_i, st in enumerate(states):
                    if st.collapsed or step_idx > st.scenario.step_limit:
                        continue
                    for p_i, p in enumerate(st.particles):
                        if not p.finished and math.isfinite(p.log_weight):
                            active_pairs.append((ep_i, p_i))
                if not active_pairs:
                    break

                for c_start in range(0, len(active_pairs), target_batch_size):
                    chunk = active_pairs[c_start : c_start + target_batch_size]
                    existing_gen = [states[ei].particles[pi].generated_text for ei, pi in chunk]
                    batch_prompts = [
                        states[ei].prompt_text + gen_txt
                        for (ei, _), gen_txt in zip(chunk, existing_gen, strict=True)
                    ]
                    self.tokenizer.padding_side = "left"
                    inputs = self.tokenizer(
                        batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False
                    ).to(self.model.device)
                    prompt_len = int(inputs["input_ids"].shape[1])
                    attn_lens = [int(x) for x in inputs["attention_mask"].sum(dim=1).tolist()]

                    seed_val = states[chunk[0][0]].rng.randrange(1 << 30)
                    torch.manual_seed(seed_val)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed_val)

                    criteria = self._build_action_boundary_stopping_criteria(existing_gen)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        gen_seqs = self.model.generate(
                            **inputs,
                            max_new_tokens=self.max_tokens_per_action,
                            do_sample=True,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            pad_token_id=self.tokenizer.pad_token_id,
                            eos_token_id=self.stop_ids,
                            stopping_criteria=criteria,
                        )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_sec = time.perf_counter() - t0
                    per_item_sec = batch_sec / len(chunk)

                    new_ids = gen_seqs[:, prompt_len:]
                    new_texts = self.tokenizer.batch_decode(new_ids, skip_special_tokens=True)
                    new_rows = new_ids.tolist()
                    del gen_seqs, new_ids, inputs

                    for b_i, (ei, pi) in enumerate(chunk):
                        st = states[ei]
                        particle = st.particles[pi]
                        chunk_gen_len = 0
                        hit_stop = False
                        for tok in new_rows[b_i]:
                            chunk_gen_len += 1
                            if tok in stop_set:
                                hit_stop = True
                                break

                        st.prefill_total += attn_lens[b_i]
                        st.generated_total += chunk_gen_len
                        st.elapsed_total += per_item_sec

                        candidate_text = particle.generated_text + new_texts[b_i]
                        prev_count = len(particle.actions)
                        parsed = parse_plan_prefix(candidate_text)

                        if not parsed.syntax_valid:
                            particle.log_weight = -math.inf
                            particle.finished = True
                            continue

                        if parsed.is_complete:
                            valid_tail = True
                            for new_act in parsed.actions[prev_count:]:
                                pot, next_state = legality.score_next_action(
                                    st.engine,
                                    particle.world_state,
                                    new_act,
                                    step_index=len(particle.actions),
                                    step_limit=st.scenario.step_limit,
                                    scenario=st.scenario,
                                )
                                st.v_calls += pot.verifier_calls
                                if not pot.valid or next_state is None:
                                    valid_tail = False
                                    break
                                particle.actions.append(new_act)
                                particle.world_state = next_state
                                if bfs_potential is not None:
                                    bfs_score = bfs_potential.score_state(
                                        st.scenario,
                                        next_state,
                                        len(particle.actions),
                                        previous_distance=particle.last_bfs_distance,
                                    )
                                    st.v_calls += bfs_score.verifier_calls
                                    particle.log_weight += bfs_score.log_weight
                                    particle.last_bfs_distance = bfs_score.metadata.get(
                                        "remaining_bfs_distance"
                                    )
                                    if not bfs_score.valid:
                                        valid_tail = False
                                        break
                            particle.generated_text = candidate_text
                            if not valid_tail:
                                particle.log_weight = -math.inf
                            particle.finished = True
                            continue

                        if len(parsed.actions) > prev_count:
                            delim = truncate_after_action_delimiter(candidate_text, prev_count + 1)
                            if delim is None:
                                particle.generated_text = candidate_text
                                if hit_stop:
                                    particle.finished = True
                                continue
                            sliced, actions_closed = delim
                            next_action = parsed.actions[prev_count]
                            pot, next_state = legality.score_next_action(
                                st.engine,
                                particle.world_state,
                                next_action,
                                step_index=prev_count,
                                step_limit=st.scenario.step_limit,
                                scenario=st.scenario,
                            )
                            st.v_calls += pot.verifier_calls
                            if not pot.valid or next_state is None:
                                particle.log_weight = -math.inf
                                particle.finished = True
                                continue
                            particle.generated_text = sliced
                            particle.actions.append(next_action)
                            particle.world_state = next_state
                            if bfs_potential is not None:
                                bfs_score = bfs_potential.score_state(
                                    st.scenario,
                                    next_state,
                                    len(particle.actions),
                                    previous_distance=particle.last_bfs_distance,
                                )
                                st.v_calls += bfs_score.verifier_calls
                                particle.log_weight += bfs_score.log_weight
                                particle.last_bfs_distance = bfs_score.metadata.get(
                                    "remaining_bfs_distance"
                                )
                                if not bfs_score.valid:
                                    particle.finished = True
                                    continue
                            if actions_closed:
                                particle.finished = True
                        else:
                            particle.generated_text = candidate_text
                            if hit_stop:
                                particle.finished = True

                # Per-episode ESS check and systematic resampling.
                touched_eps = {ei for ei, _ in active_pairs}
                for ei in touched_eps:
                    st = states[ei]
                    weights = normalize_log_weights([p.log_weight for p in st.particles])
                    ess = effective_sample_size(weights)
                    assert st.ess_trace is not None and st.resample_steps is not None
                    st.ess_trace.append(ess)
                    if ess <= 0.0:
                        st.collapsed = True
                        continue
                    has_unfinished = any(
                        not p.finished and math.isfinite(p.log_weight) for p in st.particles
                    )
                    if has_unfinished and ess < ess_threshold * num_particles:
                        resampled = systematic_resample(weights, st.rng)
                        st.resample_steps.append(step_idx)
                        st.particles = [
                            _GpuParticle(
                                generated_text=st.particles[idx].generated_text,
                                actions=list(st.particles[idx].actions),
                                world_state=st.particles[idx].world_state,
                                log_weight=0.0,
                                finished=st.particles[idx].finished,
                                last_bfs_distance=st.particles[idx].last_bfs_distance,
                            )
                            for idx in resampled
                        ]

            # Batched greedy tail completion across all unfinished surviving particles in the group.
            tail_items: list[tuple[int, int]] = []
            for ep_i, st in enumerate(states):
                for p_i, p in enumerate(st.particles):
                    if math.isfinite(p.log_weight) and not parse_plan_prefix(p.generated_text).is_complete:
                        tail_items.append((ep_i, p_i))

            for c_start in range(0, len(tail_items), target_batch_size):
                chunk = tail_items[c_start : c_start + target_batch_size]
                tail_prompts = [
                    states[ei].prompt_text + states[ei].particles[pi].generated_text
                    for ei, pi in chunk
                ]
                self.tokenizer.padding_side = "left"
                tail_inputs = self.tokenizer(
                    tail_prompts, return_tensors="pt", padding=True, add_special_tokens=False
                ).to(self.model.device)
                tail_plen = int(tail_inputs["input_ids"].shape[1])
                tail_alens = [int(x) for x in tail_inputs["attention_mask"].sum(dim=1).tolist()]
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
                tail_sec = time.perf_counter() - t0
                per_tail_sec = tail_sec / len(chunk)
                tail_ids = tail_out[:, tail_plen:]
                tail_texts = self.tokenizer.batch_decode(tail_ids, skip_special_tokens=True)
                tail_rows = tail_ids.tolist()
                del tail_out, tail_ids, tail_inputs
                for b_i, (ei, pi) in enumerate(chunk):
                    st = states[ei]
                    gen_len = 0
                    for tok in tail_rows[b_i]:
                        gen_len += 1
                        if tok in stop_set:
                            break
                    st.prefill_total += tail_alens[b_i]
                    st.generated_total += gen_len
                    st.elapsed_total += per_tail_sec
                    st.particles[pi].generated_text += tail_texts[b_i]

            # Final selection per episode (with lazy exact tie-break log-prob only when needed).
            for st in states:
                assert st.ess_trace is not None and st.resample_steps is not None
                surviving = [p for p in st.particles if math.isfinite(p.log_weight)]
                if not surviving:
                    outcomes.append(
                        SearchOutcome(
                            method=method_name,
                            particle_budget=num_particles,
                            privileged=use_privileged_bfs,
                            prediction_text="",
                            actions=(),
                            passed=False,
                            verifier_score=0.0,
                            reason_code="smc_all_particles_collapsed",
                            prefill_tokens=st.prefill_total,
                            generated_tokens=st.generated_total,
                            accelerator_seconds=st.elapsed_total,
                            verifier_calls=st.v_calls,
                            ess_trace=tuple(st.ess_trace),
                            resample_steps=tuple(st.resample_steps),
                            active_particles_final=0,
                        )
                    )
                    continue

                scored_surv: list[tuple[int, str, tuple[Action, ...], bool, float, str, float]] = []
                for idx, particle in enumerate(surviving):
                    score = verifier.score_text(st.scenario, particle.generated_text)
                    st.v_calls += score.verifier_calls
                    passed = bool(score.metadata.get("passed", False))
                    v_score = float(score.metadata.get("verifier_score", 0.0))
                    parsed = parse_plan_prefix(particle.generated_text)
                    scored_surv.append(
                        (
                            idx,
                            particle.generated_text,
                            parsed.actions,
                            passed,
                            v_score,
                            score.reason_code,
                            particle.log_weight,
                        )
                    )

                top_triple = max((1 if r[3] else 0, r[4], r[6]) for r in scored_surv)
                tied = [r for r in scored_surv if (1 if r[3] else 0, r[4], r[6]) == top_triple]
                if len(tied) == 1:
                    winner = tied[0]
                else:
                    # Deduplicate identical generated texts before scoring tie-break log-probs.
                    unique_texts: list[str] = []
                    text_to_lp_idx: dict[str, int] = {}
                    for r in tied:
                        if r[1] not in text_to_lp_idx:
                            text_to_lp_idx[r[1]] = len(unique_texts)
                            unique_texts.append(r[1])
                    if len(unique_texts) == 1:
                        winner = tied[0]
                    else:
                        lps, _, _, tie_sec = self._score_continuations(st.prompt_text, unique_texts)
                        st.elapsed_total += tie_sec
                        best_i = max(
                            range(len(tied)),
                            key=lambda j: (lps[text_to_lp_idx[tied[j][1]]], -tied[j][0]),
                        )
                        winner = tied[best_i]

                _, text, actions, passed, v_score, reason, _ = winner
                outcomes.append(
                    SearchOutcome(
                        method=method_name,
                        particle_budget=num_particles,
                        privileged=use_privileged_bfs,
                        prediction_text=text,
                        actions=actions,
                        passed=passed,
                        verifier_score=v_score,
                        reason_code=reason,
                        prefill_tokens=st.prefill_total,
                        generated_tokens=st.generated_total,
                        accelerator_seconds=st.elapsed_total,
                        verifier_calls=st.v_calls,
                        ess_trace=tuple(st.ess_trace),
                        resample_steps=tuple(st.resample_steps),
                        active_particles_final=len(surviving),
                    )
                )

        return outcomes

    def run_gpu_smc(
        self,
        scenario: Scenario,
        *,
        num_particles: int,
        rng: random.Random,
        ess_threshold: float = 0.5,
        use_privileged_bfs: bool = False,
        bfs_beta: float = 0.5,
        chunk_size: int = 64,
        terminal_potential: TerminalVerifierPotential | None = None,
    ) -> SearchOutcome:
        """Autoregressive action-boundary step-synchronous SMC on GPU."""
        return self.run_gpu_smc_batch(
            [scenario],
            num_particles=num_particles,
            rngs=[rng],
            ess_threshold=ess_threshold,
            use_privileged_bfs=use_privileged_bfs,
            bfs_beta=bfs_beta,
            target_batch_size=chunk_size,
            terminal_potential=terminal_potential,
        )[0]
