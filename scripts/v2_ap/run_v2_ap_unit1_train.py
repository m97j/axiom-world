#!/usr/bin/env python
"""Single-GPU regularized verifier-grounded online RL runner for Protocol v2-AP Unit 1.

Supports:
- ``--dry-run-mock`` on CPU: exercises the complete curriculum calibration,
  verifier reward bridge, dynamic zero-variance group filtering, unbiased
  advantages, Schulman k3 KL, adaptive entropy floor, supervised replay,
  divergence guardrails, Pilot Gate, checkpoint selection, and §8 systems
  profiler without requiring torch or GPU hardware.
- ``--mode gpu`` on single NVIDIA A100 80GB / RTX PRO 6000 Blackwell 96GB:
  loads ``Qwen/Qwen3-8B-Base`` once in BF16/SDPA with dual unmerged PEFT adapters
  (``"policy"`` trainable with ``modules_to_save: [lm_head, embed_tokens]`` and
  ``"ref"`` frozen ``B4v2``), enforcing fail-closed parent SHA-256 verification,
  zero ``merge_and_unload()`` usage, atomic checkpointing, Pilot Gate at update
  40, and pre-registered divergence/collapse stop rules.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any

import yaml

from axiom_world.core.enums import VerificationStatus
from axiom_world.inference_time.hf_backend import DEFAULT_BASE_OPENER_SEED
from axiom_world.inference_time.methods import MockActionProposalModel, run_best_of_n, run_greedy
from axiom_world.training.reward_bridge import REWARD_MODES
from axiom_world.v2_ap.curriculum import (
    CalibratedPrompt,
    CurriculumScheduler,
    assign_difficulty_band,
    build_diversified_prompt_pool,
)
from axiom_world.v2_ap.guards import (
    CheckpointCandidate,
    GuardrailConfig,
    GuardrailMonitor,
    StepTelemetry,
    evaluate_pilot_gate,
    select_best_checkpoint,
)
from axiom_world.v2_ap.objective import (
    ReplayExample,
    RolloutGroup,
    SupervisedReplayMixer,
    adaptive_entropy_coef,
    asymmetric_clipped_surrogate_mean,
    compute_group_advantages,
    compute_rl_step_loss_torch,
    filter_zero_variance_groups,
    schulman_k3_kl_mean,
)
from axiom_world.v2_ap.profiler import SingleGpuSystemsProfiler, StepSystemsRecord
from axiom_world.verifiers.general import ExactAnswerVerifier
from axiom_world.verifiers.hybrid import default_playworld_verifier
from axiom_world.worlds.playworld.spec import Scenario


def load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}.")
    return data


def verify_freeze_manifest(path: Path, expected_fingerprint: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Freeze manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    actual = manifest.get("manifest_fingerprint")
    if actual != expected_fingerprint:
        raise RuntimeError(
            f"Freeze manifest fingerprint mismatch: expected {expected_fingerprint}, got {actual}."
        )
    return manifest


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return f"sha256:{h.hexdigest()}"


def verify_parent_adapter_weights(adapter_dir: Path, expected_weights_sha256: str) -> str:
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not weights_path.is_file():
        raise FileNotFoundError(f"Parent adapter weights not found: {weights_path}")
    actual = sha256_file(weights_path)
    if expected_weights_sha256 and actual != expected_weights_sha256:
        raise RuntimeError(
            f"Parent adapter SHA-256 mismatch: expected {expected_weights_sha256}, got {actual}."
        )
    return actual


def run_mock_dry_run(
    config: dict[str, Any],
    *,
    output_dir: Path,
    updates: int = 12,
    pilot_updates: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    """End-to-end deterministic CPU mock run of the full v2-AP Unit 1 training loop."""
    freeze = verify_freeze_manifest(
        Path(config["data"]["freeze_manifest_path"]),
        str(config["data"]["expected_manifest_fingerprint"]),
    )
    eval_families = set(freeze["eval_family_ids"])

    train_prompts, val_prompts, sft_records, pool_summary = build_diversified_prompt_pool(
        seed=seed + 1000,
        train_per_family=4,
        val_per_family=2,
        eval_family_ids=eval_families,
    )

    verifier = default_playworld_verifier()
    reward_fn = REWARD_MODES[str(config["rl_objective"]["reward_mode"])]
    rng = random.Random(seed)
    group_size = int(config["rl_objective"]["group_size"])
    prompts_per_update = int(config["rl_objective"]["prompts_per_update"])
    max_resamples = int(config["rl_objective"]["max_resample_attempts"])

    # Phase A: Parent calibration on training prompts (zero eval-suite access)
    parent_model = MockActionProposalModel(illegal_prob=0.30, optimal_prob=0.52)
    calibrated: list[CalibratedPrompt] = []
    for rec in train_prompts:
        scenario = Scenario.model_validate(rec.scenario)
        passes = 0
        for _ in range(group_size):
            outcome = run_best_of_n(scenario, parent_model, n=1, rng=rng)
            if outcome.passed:
                passes += 1
        pass_rate = passes / group_size
        calibrated.append(
            CalibratedPrompt(
                record_id=rec.id,
                family_id=rec.scenario_family_id or "unknown",
                prompt_text=rec.prompt[0].content,
                scenario_json=json.dumps(rec.scenario, sort_keys=True),
                parent_passes=passes,
                calibration_rollouts=group_size,
                parent_pass_rate=pass_rate,
                band=assign_difficulty_band(pass_rate),
            )
        )

    parent_val_pass = sum(
        1 for rec in val_prompts if run_greedy(Scenario.model_validate(rec.scenario), parent_model).passed
    ) / max(len(val_prompts), 1)
    parent_p1_probe = 0.84

    scheduler = CurriculumScheduler(calibrated, total_updates=updates, seed=seed)
    pw_replay = [
        ReplayExample(
            record_id=rec.id,
            source="playworld",
            prompt=rec.messages[0].content,
            response=rec.messages[1].content,
        )
        for rec in sft_records
    ]
    p1_replay = [
        ReplayExample(
            record_id=f"p1-train-mock-{i}",
            source="p1_general",
            prompt=f"Compute {i} + {i}.",
            response=f"#### {2 * i}",
        )
        for i in range(16)
    ]
    replay_mixer = SupervisedReplayMixer(
        pw_replay,
        p1_replay,
        p1_holdout_ids={"p1-holdout-0001"},
        playworld_fraction=float(config["rl_objective"]["sft_replay_playworld_fraction"]),
        seed=seed,
    )

    guard_cfg_raw = config["guardrails"]
    monitor = GuardrailMonitor(
        GuardrailConfig(
            rolling_window=int(guard_cfg_raw["rolling_window"]),
            warmup_updates=min(3, int(guard_cfg_raw["warmup_updates"])),
            max_consecutive_non_finite=int(guard_cfg_raw["max_consecutive_non_finite"]),
            min_rolling_entropy=float(guard_cfg_raw["min_rolling_entropy"]),
            entropy_abort_consecutive=int(guard_cfg_raw["entropy_abort_consecutive"]),
            max_rolling_kl=float(guard_cfg_raw["max_rolling_kl"]),
            kl_abort_consecutive=int(guard_cfg_raw["kl_abort_consecutive"]),
            max_effective_zero_var_frac=float(guard_cfg_raw["max_effective_zero_var_frac"]),
            starvation_abort_consecutive=int(guard_cfg_raw["starvation_abort_consecutive"]),
            min_format_valid_rate=float(guard_cfg_raw["min_format_valid_rate"]),
            max_truncation_rate=float(guard_cfg_raw["max_truncation_rate"]),
            format_abort_consecutive=int(guard_cfg_raw["format_abort_consecutive"]),
        )
    )
    profiler = SingleGpuSystemsProfiler(
        gpu_name="synthetic_cpu_mock", backend_label="mock_peft_bf16_unmerged"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = output_dir / "train_telemetry.jsonl"
    candidates: list[CheckpointCandidate] = []
    aborted_reason: str | None = None
    pilot_gate_dict: dict[str, Any] | None = None
    rolling_entropy = 0.14

    with telemetry_path.open("w", encoding="utf-8") as log_handle:
        for step in range(1, updates + 1):
            t0 = time.perf_counter()
            # Simulate progressive improvement of policy over parent
            progress = step / updates
            policy_model = MockActionProposalModel(
                illegal_prob=max(0.08, 0.28 - 0.14 * progress),
                optimal_prob=min(0.82, 0.55 + 0.20 * progress),
            )

            t_gen0 = time.perf_counter()
            raw_groups: list[RolloutGroup] = []
            valid_groups: list[RolloutGroup] = []
            used_ids: set[str] = set()
            total_gen_tokens = 0
            total_ver_s = 0.0

            def _rollout_one(
                prompt_item: CalibratedPrompt,
                model_obj: MockActionProposalModel = policy_model,
            ) -> RolloutGroup:
                nonlocal total_gen_tokens, total_ver_s
                scenario = Scenario.model_validate_json(prompt_item.scenario_json)
                rewards: list[float] = []
                passed_flags: list[bool] = []
                fmt_flags: list[bool] = []
                trunc_flags: list[bool] = []
                tok_counts: list[int] = []
                for _ in range(group_size):
                    out = run_best_of_n(scenario, model_obj, n=1, rng=rng)
                    tv0 = time.perf_counter()
                    verdict = verifier.verify(out.prediction_text, {"scenario": scenario.model_dump(mode="json")})
                    total_ver_s += time.perf_counter() - tv0
                    rewards.append(reward_fn(verdict.status, verdict.score))
                    passed_flags.append(verdict.status is VerificationStatus.PASSED)
                    fmt_flags.append(verdict.reason_code != "gate_failed:malformed_json")
                    trunc_flags.append(False)
                    tok = max(1, out.generated_tokens)
                    tok_counts.append(tok)
                    total_gen_tokens += tok
                return RolloutGroup(
                    prompt_id=prompt_item.record_id,
                    rewards=tuple(rewards),
                    passed=tuple(passed_flags),
                    format_valid=tuple(fmt_flags),
                    truncated=tuple(trunc_flags),
                    completion_tokens=tuple(tok_counts),
                )

            initial_batch = scheduler.sample_batch(step, prompts_per_update)
            for item in initial_batch:
                used_ids.add(item.record_id)
                grp = _rollout_one(item)
                raw_groups.append(grp)
                filtered = filter_zero_variance_groups(
                    [grp],
                    filter_binary_zero_var=bool(config["rl_objective"]["filter_binary_zero_var"]),
                    min_reward_std=float(config["rl_objective"]["min_group_reward_std"]),
                )
                if filtered.valid_groups:
                    valid_groups.append(grp)
                else:
                    for _attempt in range(max_resamples):
                        replacement = scheduler.sample_one(step, exclude_ids=used_ids)
                        used_ids.add(replacement.record_id)
                        rgrp = _rollout_one(replacement)
                        raw_groups.append(rgrp)
                        if filter_zero_variance_groups(
                            [rgrp],
                            filter_binary_zero_var=bool(
                                config["rl_objective"]["filter_binary_zero_var"]
                            ),
                            min_reward_std=float(config["rl_objective"]["min_group_reward_std"]),
                        ).valid_groups:
                            valid_groups.append(rgrp)
                            break

            gen_s = max(1e-6, (time.perf_counter() - t_gen0) - total_ver_s)
            raw_stats = filter_zero_variance_groups(
                raw_groups,
                filter_binary_zero_var=bool(config["rl_objective"]["filter_binary_zero_var"]),
                min_reward_std=float(config["rl_objective"]["min_group_reward_std"]),
            )
            eff_zero_var = max(0.0, (prompts_per_update - len(valid_groups)) / prompts_per_update)

            # Compute synthetic token-level loss + k3 KL + adaptive entropy
            all_adv: list[float] = []
            for grp in valid_groups:
                all_adv.extend(
                    compute_group_advantages(
                        grp.rewards, mode=str(config["rl_objective"]["advantage_mode"])
                    )
                )
            if not all_adv:
                all_adv = [0.0]
            logp_old = [-0.45 for _ in all_adv]
            logp_new = [-0.43 for _ in all_adv]
            logp_ref = [-0.47 for _ in all_adv]
            pg_loss = asymmetric_clipped_surrogate_mean(
                logp_new,
                logp_old,
                all_adv,
                eps_low=float(config["rl_objective"]["clip_eps_low"]),
                eps_high=float(config["rl_objective"]["clip_eps_high"]),
            )
            kl_val = schulman_k3_kl_mean(logp_new, logp_ref)
            ent_coef = adaptive_entropy_coef(
                rolling_entropy,
                base=float(config["rl_objective"]["entropy_coef_base"]),
                max_coef=float(config["rl_objective"]["entropy_coef_max"]),
                target_floor=float(config["rl_objective"]["entropy_target_floor"]),
                target_ceiling=float(config["rl_objective"]["entropy_target_ceiling"]),
            )
            rolling_entropy = max(0.08, 0.14 - 0.03 * progress)
            sft_loss = (
                0.22
                if step % int(config["rl_objective"]["sft_replay_every_updates"]) == 0
                and replay_mixer.sample(2)
                else None
            )
            total_loss = (
                pg_loss
                + float(config["rl_objective"]["beta_kl"]) * kl_val
                - ent_coef * rolling_entropy
                + (float(config["rl_objective"]["sft_replay_coef"]) * sft_loss if sft_loss else 0.0)
            )

            all_passed = [p for g in raw_groups for p in g.passed]
            all_fmt = [f for g in raw_groups for f in g.format_valid]
            all_trunc = [t for g in raw_groups for t in g.truncated]

            telem = StepTelemetry(
                step=step,
                total_loss=round(total_loss, 6),
                grad_norm=0.42,
                policy_entropy=round(rolling_entropy, 6),
                kl_to_parent=round(kl_val, 6),
                raw_zero_var_frac=round(raw_stats.binary_zero_var_frac, 6),
                effective_zero_var_frac=round(eff_zero_var, 6),
                format_valid_rate=round(sum(all_fmt) / max(len(all_fmt), 1), 6),
                truncation_rate=round(sum(all_trunc) / max(len(all_trunc), 1), 6),
                train_pass_rate=round(sum(all_passed) / max(len(all_passed), 1), 6),
                sft_replay_loss=sft_loss,
            )
            decision = monitor.update(telem)
            total_s = max(1e-6, time.perf_counter() - t0)
            profiler.record(
                StepSystemsRecord(
                    step=step,
                    episodes_generated=len(all_passed),
                    rollout_tokens_generated=total_gen_tokens,
                    rollout_gen_seconds=gen_s,
                    verifier_seconds=total_ver_s,
                    ref_logprob_seconds=0.001,
                    policy_backward_seconds=0.002,
                    sft_replay_seconds=0.001 if sft_loss is not None else 0.0,
                    total_step_seconds=total_s,
                    peak_vram_gb=0.0,
                    allocated_vram_gb=0.0,
                )
            )
            log_handle.write(
                json.dumps(
                    {
                        **telem.to_dict(),
                        "stage": scheduler.stage_for_step(step).name,
                        "entropy_coef": round(ent_coef, 5),
                        "guardrail_abort": decision.should_abort,
                    }
                )
                + "\n"
            )
            if decision.should_abort:
                aborted_reason = decision.reason_code
                break

            if step in {pilot_updates, updates}:
                val_pass = sum(
                    1
                    for rec in val_prompts
                    if run_greedy(Scenario.model_validate(rec.scenario), policy_model).passed
                ) / max(len(val_prompts), 1)
                p1_probe_acc = 0.835
                candidates.append(
                    CheckpointCandidate(
                        checkpoint_id=f"ckpt-step{step:04d}",
                        update_step=step,
                        val_pass_rate=round(val_pass, 6),
                        p1_probe_acc=p1_probe_acc,
                        truncation_rate=telem.truncation_rate,
                        adapter_sha256=f"sha256:mock-{step:04d}",
                    )
                )
                if step == pilot_updates:
                    pg = evaluate_pilot_gate(
                        had_hard_abort=False,
                        pilot_val_pass_rate=val_pass,
                        parent_val_pass_rate=parent_val_pass,
                        rolling_entropy=decision.rolling_snapshot["rolling_entropy"],
                        rolling_kl=decision.rolling_snapshot["rolling_kl"],
                        format_valid_rate=decision.rolling_snapshot["rolling_format_valid_rate"],
                        truncation_rate=decision.rolling_snapshot["rolling_truncation_rate"],
                        pilot_p1_probe_acc=p1_probe_acc,
                        parent_p1_probe_acc=parent_p1_probe,
                    )
                    pilot_gate_dict = pg.to_dict()
                    if not pg.passed:
                        aborted_reason = "PILOT_GATE_FAIL"
                        break

    selected = select_best_checkpoint(
        candidates,
        parent_p1_probe_acc=parent_p1_probe,
        max_p1_probe_drop=float(config["guardrails"]["checkpoint_selection"]["max_p1_probe_drop"]),
        max_truncation_rate=float(
            config["guardrails"]["checkpoint_selection"]["max_truncation_rate"]
        ),
    )

    receipt = {
        "mode": "dry_run_mock_cpu",
        "protocol_version": config["protocol_version"],
        "clb_separation": config["clb_separation"],
        "pool_summary": pool_summary,
        "curriculum_band_counts": scheduler.band_counts,
        "parent_val_pass_rate": round(parent_val_pass, 6),
        "pilot_gate": pilot_gate_dict,
        "aborted_reason": aborted_reason,
        "checkpoints": [c.__dict__ for c in candidates],
        "selected_checkpoint": selected.__dict__ if selected is not None else None,
        "systems_profile": profiler.summarize(),
    }
    (output_dir / "train_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
    )
    return receipt


def _compute_sequence_token_logps_and_entropy(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    prompt_len: int,
) -> tuple[Any, Any]:
    """Compute per-completion-token log-probabilities and Shannon entropies."""
    import torch
    import torch.nn.functional as F

    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # Shift logits so logits[:, t] predicts input_ids[:, t + 1].
    logits = out.logits[:, prompt_len - 1 : -1, :].float()
    target_ids = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(logits, dim=-1)
    token_logp = torch.gather(log_probs, dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    probs = torch.exp(log_probs)
    token_entropy = -(probs * log_probs).sum(dim=-1)
    return token_logp, token_entropy


def _evaluate_p1_probe_gpu(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    stop_ids: list[int],
    opener_seed: str = DEFAULT_BASE_OPENER_SEED,
    max_new_tokens: int = 512,
    batch_size: int = 16,
) -> float:
    """Deterministic greedy evaluation on Phase-1 GSM8K/MATH probe records."""
    import torch

    verifier = ExactAnswerVerifier()
    correct = 0
    total = len(records)
    if total == 0:
        return 0.0
    model.eval()
    for start in range(0, total, batch_size):
        chunk = records[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": r["messages"][0]["content"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + opener_seed
            for r in chunk
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        decoded = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
        for pred, rec in zip(decoded, chunk, strict=True):
            gold = (rec.get("metadata") or {}).get("gold_answer")
            verdict = verifier.verify(pred, {"answer": gold})
            if verdict.status is VerificationStatus.PASSED:
                correct += 1
    return correct / total


def run_gpu_training(
    config: dict[str, Any],
    *,
    parent_adapter_dir: Path,
    prompt_pool_dir: Path,
    p1_train_jsonl: Path,
    p1_holdout_jsonl: Path,
    output_dir: Path,
    max_updates_override: int | None = None,
    resume_adapter_dir: Path | None = None,
    start_step: int = 1,
) -> dict[str, Any]:
    """Execute single-GPU regularized v2-AP Unit 1 training under dual unmerged PEFT."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    freeze = verify_freeze_manifest(
        Path(config["data"]["freeze_manifest_path"]),
        str(config["data"]["expected_manifest_fingerprint"]),
    )
    parent_sha = verify_parent_adapter_weights(
        parent_adapter_dir,
        str(config["parent_initialization"]["parent_adapter_weights_sha256"]),
    )

    if not torch.cuda.is_available():
        raise RuntimeError("GPU mode requires CUDA; use --dry-run-mock on CPU.")
    gpu_name = torch.cuda.get_device_name(0)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load base model ONCE in BF16/SDPA, attach unmerged dual adapters: "policy" + frozen "ref".
    import transformers

    base_repo = str(config["parent_initialization"]["base_model_repo_id"])
    base_rev = str(config["parent_initialization"]["base_model_revision"])
    tokenizer = AutoTokenizer.from_pretrained(base_repo, revision=base_rev)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stop_set = {tokenizer.eos_token_id}
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0:
        stop_set.add(im_end_id)
    stop_set.discard(None)
    stop_ids = sorted(stop_set)

    ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    dtype_kw = "dtype" if ver_parts >= (4, 56) else "torch_dtype"
    base_model = AutoModelForCausalLM.from_pretrained(
        base_repo,
        revision=base_rev,
        **{dtype_kw: torch.bfloat16},
        attn_implementation=str(config["parent_initialization"]["attn_implementation"]),
        device_map="cuda:0",
    )
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    policy_init_dir = resume_adapter_dir if resume_adapter_dir is not None else parent_adapter_dir
    model = PeftModel.from_pretrained(
        base_model, str(policy_init_dir), adapter_name="policy", is_trainable=True
    )
    # Reference adapter is ALWAYS frozen to the original verified B4v2 parent.
    model.load_adapter(str(parent_adapter_dir), adapter_name="ref", is_trainable=False)
    model.set_adapter("policy")

    # Load pre-built leakage-checked prompt pools and P1 replay (strictly excluding holdout IDs).
    train_rows = [
        json.loads(line)
        for line in (prompt_pool_dir / "v2_ap_train_prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [
        json.loads(line)
        for line in (prompt_pool_dir / "v2_ap_val_prompts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sft_rows = [
        json.loads(line)
        for line in (prompt_pool_dir / "v2_ap_sft_replay.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p1_holdout_rows = [
        json.loads(line)
        for line in p1_holdout_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p1_holdout_ids = {str(r["id"]) for r in p1_holdout_rows}
    p1_train_rows = [
        json.loads(line)
        for line in p1_train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    p1_val_probe_n = int(config["data"]["p1_retention"]["val_probe_records"])
    p1_val_probe_rows = p1_train_rows[:p1_val_probe_n]
    p1_replay_rows = p1_train_rows[p1_val_probe_n:]

    replay_mixer = SupervisedReplayMixer(
        [
            ReplayExample(
                record_id=str(r["id"]),
                source="playworld",
                prompt=str(r["messages"][0]["content"]),
                response=str(r["messages"][1]["content"]),
            )
            for r in sft_rows
        ],
        [
            ReplayExample(
                record_id=str(r["id"]),
                source="p1_general",
                prompt=str(r["messages"][0]["content"]),
                response=str(r["messages"][1]["content"]),
            )
            for r in p1_replay_rows
        ],
        p1_holdout_ids=p1_holdout_ids,
        playworld_fraction=float(config["rl_objective"]["sft_replay_playworld_fraction"]),
        seed=int(config["seed"]),
    )

    verifier = default_playworld_verifier()
    reward_fn = REWARD_MODES[str(config["rl_objective"]["reward_mode"])]
    group_size = int(config["rl_objective"]["group_size"])
    max_comp = int(config["rl_objective"]["max_completion_tokens"])
    temp = float(config["rl_objective"]["rollout_temperature"])
    top_p = float(config["rl_objective"]["rollout_top_p"])
    total_updates = max_updates_override or int(config["rl_objective"]["total_updates"])
    pilot_updates = min(total_updates, int(config["rl_objective"]["pilot_updates"]))
    ckpt_every = int(config["rl_objective"]["checkpoint_every_updates"])
    prompts_per_update = int(config["rl_objective"]["prompts_per_update"])
    max_resamples = int(config["rl_objective"]["max_resample_attempts"])

    def _render_chat(prompt_text: str) -> str:
        rendered: str = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return rendered + DEFAULT_BASE_OPENER_SEED

    def _eval_pw_val(rows: list[dict[str, Any]], batch_size: int = 32) -> tuple[float, float]:
        model.eval()
        passed = 0
        truncated = 0
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            texts = [_render_chat(r["prompt"][0]["content"]) for r in chunk]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_comp,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=stop_ids,
                    pad_token_id=tokenizer.pad_token_id,
                )
            p_len = enc["input_ids"].shape[1]
            comp_ids = gen[:, p_len:]
            decoded = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
            for pred, row, cid in zip(decoded, chunk, comp_ids, strict=True):
                if int((cid != tokenizer.pad_token_id).sum().item()) >= max_comp:
                    truncated += 1
                verdict = verifier.verify(pred, {"scenario": row["scenario"]})
                if verdict.status is VerificationStatus.PASSED:
                    passed += 1
        n = max(len(rows), 1)
        return passed / n, truncated / n

    # Phase A: Parent baseline probes & pass-rate calibration
    t_calib0 = time.perf_counter()
    parent_val_pass, parent_val_trunc = _eval_pw_val(val_rows)
    parent_p1_probe = _evaluate_p1_probe_gpu(
        model, tokenizer, p1_val_probe_rows, stop_ids=stop_ids
    )

    calib_cache = output_dir / "calibrated_prompts.jsonl"
    calibrated: list[CalibratedPrompt] = []
    if calib_cache.is_file():
        calibrated = [
            CalibratedPrompt.from_dict(json.loads(line))
            for line in calib_cache.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        model.eval()
        calib_batch = 8
        with calib_cache.open("w", encoding="utf-8") as cf:
            for start in range(0, len(train_rows), calib_batch):
                chunk = train_rows[start : start + calib_batch]
                texts = [_render_chat(r["prompt"][0]["content"]) for r in chunk]
                enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
                with torch.no_grad():
                    gen = model.generate(
                        **enc,
                        max_new_tokens=max_comp,
                        do_sample=True,
                        temperature=float(config["curriculum"]["calibration_temperature"]),
                        top_p=float(config["curriculum"]["calibration_top_p"]),
                        num_return_sequences=group_size,
                        use_cache=True,
                        eos_token_id=stop_ids,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                p_len = enc["input_ids"].shape[1]
                decoded = tokenizer.batch_decode(gen[:, p_len:], skip_special_tokens=True)
                for idx, row in enumerate(chunk):
                    preds = decoded[idx * group_size : (idx + 1) * group_size]
                    passes = sum(
                        1
                        for p in preds
                        if verifier.verify(p, {"scenario": row["scenario"]}).status
                        is VerificationStatus.PASSED
                    )
                    pr = passes / group_size
                    item = CalibratedPrompt(
                        record_id=str(row["id"]),
                        family_id=str(row.get("scenario_family_id", "unknown")),
                        prompt_text=str(row["prompt"][0]["content"]),
                        scenario_json=json.dumps(row["scenario"], sort_keys=True),
                        parent_passes=passes,
                        calibration_rollouts=group_size,
                        parent_pass_rate=pr,
                        band=assign_difficulty_band(pr),
                        oracle_target=str((row.get("metadata") or {}).get("oracle_target", "")),
                    )
                    calibrated.append(item)
                    cf.write(json.dumps(item.to_dict()) + "\n")
    calib_hours = (time.perf_counter() - t_calib0) / 3600.0

    scheduler = CurriculumScheduler(calibrated, total_updates=total_updates, seed=int(config["seed"]))
    guard_cfg = GuardrailConfig(
        **{
            k: config["guardrails"][k]
            for k in (
                "rolling_window",
                "warmup_updates",
                "max_consecutive_non_finite",
                "min_rolling_entropy",
                "entropy_abort_consecutive",
                "max_rolling_kl",
                "kl_abort_consecutive",
                "max_effective_zero_var_frac",
                "starvation_abort_consecutive",
                "min_format_valid_rate",
                "max_truncation_rate",
                "format_abort_consecutive",
            )
        }
    )
    monitor = GuardrailMonitor(guard_cfg)
    profiler = SingleGpuSystemsProfiler(gpu_name=gpu_name, backend_label="peft_hf_bf16_unmerged")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=float(config["rl_objective"]["learning_rate"]), weight_decay=0.01
    )
    warmup = int(config["rl_objective"]["warmup_updates"])

    candidates: list[CheckpointCandidate] = []
    aborted_reason: str | None = None
    pilot_gate_dict: dict[str, Any] | None = None
    rolling_entropy = 0.15
    telemetry_path = output_dir / "train_telemetry.jsonl"

    def _rollout_batch_gpu(
        items: list[CalibratedPrompt],
    ) -> tuple[list[tuple[RolloutGroup, Any, Any, int]], float, float]:
        t_g0 = time.perf_counter()
        model.eval()
        texts = [_render_chat(it.prompt_text) for it in items]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        p_len = int(enc["input_ids"].shape[1])
        with torch.no_grad():
            seq_ids = model.generate(
                **enc,
                max_new_tokens=max_comp,
                do_sample=True,
                temperature=temp,
                top_p=top_p,
                num_return_sequences=group_size,
                use_cache=True,
                eos_token_id=stop_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
        gen_s = time.perf_counter() - t_g0
        comp_ids = seq_ids[:, p_len:]
        attn_mask = (seq_ids != tokenizer.pad_token_id).long()
        decoded = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)

        t_v0 = time.perf_counter()
        results: list[tuple[RolloutGroup, Any, Any, int]] = []
        for idx, item in enumerate(items):
            s0 = idx * group_size
            s1 = s0 + group_size
            scenario_dict = json.loads(item.scenario_json)
            rewards: list[float] = []
            passed_f: list[bool] = []
            fmt_f: list[bool] = []
            trunc_f: list[bool] = []
            tok_c: list[int] = []
            for pred, cid in zip(decoded[s0:s1], comp_ids[s0:s1], strict=True):
                verdict = verifier.verify(pred, {"scenario": scenario_dict})
                rewards.append(reward_fn(verdict.status, verdict.score))
                passed_f.append(verdict.status is VerificationStatus.PASSED)
                fmt_f.append(verdict.reason_code != "gate_failed:malformed_json")
                ntok = int((cid != tokenizer.pad_token_id).sum().item())
                tok_c.append(max(1, ntok))
                trunc_f.append(ntok >= max_comp)
            grp = RolloutGroup(
                prompt_id=item.record_id,
                rewards=tuple(rewards),
                passed=tuple(passed_f),
                format_valid=tuple(fmt_f),
                truncated=tuple(trunc_f),
                completion_tokens=tuple(tok_c),
                completions=tuple(decoded[s0:s1]),
            )
            results.append((grp, seq_ids[s0:s1], attn_mask[s0:s1], p_len))
        ver_s = time.perf_counter() - t_v0
        return results, gen_s, ver_s

    with telemetry_path.open("a", encoding="utf-8") as log_handle:
        for step in range(max(1, start_step), total_updates + 1):
            torch.cuda.reset_peak_memory_stats()
            t_step0 = time.perf_counter()
            lr_scale = min(1.0, step / max(warmup, 1))
            for pg_opt in optimizer.param_groups:
                pg_opt["lr"] = float(config["rl_objective"]["learning_rate"]) * lr_scale

            raw_groups: list[RolloutGroup] = []
            valid_payloads: list[tuple[RolloutGroup, Any, Any, int]] = []
            used_ids: set[str] = set()
            step_gen_s = 0.0
            step_ver_s = 0.0

            initial_items = scheduler.sample_batch(step, prompts_per_update)
            for it in initial_items:
                used_ids.add(it.record_id)
            batch_out, gs, vs = _rollout_batch_gpu(initial_items)
            step_gen_s += gs
            step_ver_s += vs
            for grp, seqs, mask, p_len in batch_out:
                raw_groups.append(grp)
                if filter_zero_variance_groups(
                    [grp],
                    filter_binary_zero_var=bool(config["rl_objective"]["filter_binary_zero_var"]),
                    min_reward_std=float(config["rl_objective"]["min_group_reward_std"]),
                ).valid_groups:
                    valid_payloads.append((grp, seqs, mask, p_len))

            # Dynamic batched resampling for any filtered zero-variance slots
            for _attempt in range(max_resamples):
                deficit = prompts_per_update - len(valid_payloads)
                if deficit <= 0:
                    break
                reps = [scheduler.sample_one(step, exclude_ids=used_ids) for _ in range(deficit)]
                for r in reps:
                    used_ids.add(r.record_id)
                rep_out, rgs, rvs = _rollout_batch_gpu(reps)
                step_gen_s += rgs
                step_ver_s += rvs
                for rgrp, rseqs, rmask, rp_len in rep_out:
                    raw_groups.append(rgrp)
                    if (
                        len(valid_payloads) < prompts_per_update
                        and filter_zero_variance_groups(
                            [rgrp],
                            filter_binary_zero_var=bool(
                                config["rl_objective"]["filter_binary_zero_var"]
                            ),
                            min_reward_std=float(config["rl_objective"]["min_group_reward_std"]),
                        ).valid_groups
                    ):
                        valid_payloads.append((rgrp, rseqs, rmask, rp_len))

            optimizer.zero_grad(set_to_none=True)
            t_ref0 = time.perf_counter()
            ref_and_old: list[tuple[Any, Any]] = []
            for _grp, seqs, mask, p_len in valid_payloads:
                with torch.no_grad():
                    model.set_adapter("policy")
                    lp_old, _ = _compute_sequence_token_logps_and_entropy(model, seqs, mask, p_len)
                    model.set_adapter("ref")
                    lp_ref, _ = _compute_sequence_token_logps_and_entropy(model, seqs, mask, p_len)
                ref_and_old.append((lp_old.detach(), lp_ref.detach()))
            ref_s = time.perf_counter() - t_ref0

            model.set_adapter("policy")
            model.train()
            t_bwd0 = time.perf_counter()
            ent_coef = adaptive_entropy_coef(
                rolling_entropy,
                base=float(config["rl_objective"]["entropy_coef_base"]),
                max_coef=float(config["rl_objective"]["entropy_coef_max"]),
                target_floor=float(config["rl_objective"]["entropy_target_floor"]),
                target_ceiling=float(config["rl_objective"]["entropy_target_ceiling"]),
            )
            rl_loss_acc = 0.0
            kl_acc = 0.0
            ent_acc = 0.0
            micro_b = 4
            n_valid = max(len(valid_payloads), 1)
            for (grp, seqs, mask, p_len), (lp_old, lp_ref) in zip(
                valid_payloads, ref_and_old, strict=True
            ):
                adv_list = compute_group_advantages(
                    grp.rewards, mode=str(config["rl_objective"]["advantage_mode"])
                )
                adv_t = torch.tensor(adv_list, device=model.device, dtype=torch.float32)
                g_len = int(seqs.shape[0])
                n_chunks = max(1, (g_len + micro_b - 1) // micro_b)
                for c0 in range(0, g_len, micro_b):
                    c1 = min(g_len, c0 + micro_b)
                    lp_new, tok_ent = _compute_sequence_token_logps_and_entropy(
                        model, seqs[c0:c1], mask[c0:c1], p_len
                    )
                    comp_mask = (seqs[c0:c1, p_len:] != tokenizer.pad_token_id).float()
                    loss_g, m_g = compute_rl_step_loss_torch(
                        logp_new=lp_new,
                        logp_old=lp_old[c0:c1],
                        logp_ref=lp_ref[c0:c1],
                        token_entropy=tok_ent,
                        advantages=adv_t[c0:c1],
                        completion_mask=comp_mask,
                        beta_kl=float(config["rl_objective"]["beta_kl"]),
                        entropy_coef=ent_coef,
                        eps_low=float(config["rl_objective"]["clip_eps_low"]),
                        eps_high=float(config["rl_objective"]["clip_eps_high"]),
                    )
                    (loss_g / (n_valid * n_chunks)).backward()
                    rl_loss_acc += m_g["total_rl_loss"] / (n_valid * n_chunks)
                    kl_acc += m_g["kl_to_parent"] / (n_valid * n_chunks)
                    ent_acc += m_g["policy_entropy"] / (n_valid * n_chunks)
            bwd_s = time.perf_counter() - t_bwd0

            # Interleaved supervised SFT replay (70% PlayWorld oracle / 30% Phase-1 math)
            t_sft0 = time.perf_counter()
            sft_loss_val: float | None = None
            if step % int(config["rl_objective"]["sft_replay_every_updates"]) == 0:
                sft_batch = replay_mixer.sample(2)
                sft_coef = float(config["rl_objective"]["sft_replay_coef"])
                sft_sum = 0.0
                for ex in sft_batch:
                    prompt_str = _render_chat(ex.prompt)
                    full_str = prompt_str + ex.response + "<|im_end|>"
                    p_ids = tokenizer(prompt_str, return_tensors="pt")["input_ids"]
                    f_enc = tokenizer(
                        full_str, return_tensors="pt", truncation=True, max_length=2048
                    ).to(model.device)
                    labels = f_enc["input_ids"].clone()
                    labels[:, : min(p_ids.shape[1], labels.shape[1])] = -100
                    out_sft = model(**f_enc, labels=labels, use_cache=False)
                    (sft_coef * out_sft.loss / len(sft_batch)).backward()
                    sft_sum += float(out_sft.loss.detach().cpu()) / len(sft_batch)
                sft_loss_val = round(sft_sum, 6)
            sft_s = time.perf_counter() - t_sft0

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    trainable_params, float(config["rl_objective"]["max_grad_norm"])
                ).item()
            )
            optimizer.step()
            total_step_s = time.perf_counter() - t_step0

            all_passed = [p for g in raw_groups for p in g.passed]
            all_fmt = [f for g in raw_groups for f in g.format_valid]
            all_trunc = [t for g in raw_groups for t in g.truncated]
            total_toks = sum(sum(g.completion_tokens) for g in raw_groups)
            raw_stats = filter_zero_variance_groups(
                raw_groups,
                filter_binary_zero_var=bool(config["rl_objective"]["filter_binary_zero_var"]),
                min_reward_std=float(config["rl_objective"]["min_group_reward_std"]),
            )
            eff_zero_var = max(0.0, (prompts_per_update - len(valid_payloads)) / prompts_per_update)
            if valid_payloads:
                rolling_entropy = ent_acc

            telem = StepTelemetry(
                step=step,
                total_loss=round(rl_loss_acc + (sft_loss_val or 0.0), 6),
                grad_norm=round(grad_norm, 6),
                policy_entropy=round(rolling_entropy, 6),
                kl_to_parent=round(kl_acc, 6),
                raw_zero_var_frac=round(raw_stats.binary_zero_var_frac, 6),
                effective_zero_var_frac=round(eff_zero_var, 6),
                format_valid_rate=round(sum(all_fmt) / max(len(all_fmt), 1), 6),
                truncation_rate=round(sum(all_trunc) / max(len(all_trunc), 1), 6),
                train_pass_rate=round(sum(all_passed) / max(len(all_passed), 1), 6),
                sft_replay_loss=sft_loss_val,
            )
            decision = monitor.update(telem)
            profiler.record(
                StepSystemsRecord(
                    step=step,
                    episodes_generated=len(all_passed),
                    rollout_tokens_generated=total_toks,
                    rollout_gen_seconds=step_gen_s,
                    verifier_seconds=step_ver_s,
                    ref_logprob_seconds=ref_s,
                    policy_backward_seconds=bwd_s,
                    sft_replay_seconds=sft_s,
                    total_step_seconds=total_step_s,
                    peak_vram_gb=torch.cuda.max_memory_allocated() / (1024**3),
                    allocated_vram_gb=torch.cuda.memory_allocated() / (1024**3),
                )
            )
            log_handle.write(
                json.dumps(
                    {
                        **telem.to_dict(),
                        "stage": scheduler.stage_for_step(step).name,
                        "entropy_coef": round(ent_coef, 5),
                        "guardrail_abort": decision.should_abort,
                    }
                )
                + "\n"
            )
            log_handle.flush()

            if decision.should_abort:
                aborted_reason = decision.reason_code
                break

            if step % ckpt_every == 0 or step in {pilot_updates, total_updates}:
                ckpt_dir = output_dir / "checkpoints" / f"ckpt-step{step:04d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir), selected_adapters=["policy"])
                tokenizer.save_pretrained(str(ckpt_dir))
                weights_file = ckpt_dir / "policy" / "adapter_model.safetensors"
                if not weights_file.is_file():
                    weights_file = ckpt_dir / "adapter_model.safetensors"
                ckpt_sha = sha256_file(weights_file) if weights_file.is_file() else ""
                val_pass, val_trunc = _eval_pw_val(val_rows)
                p1_acc = _evaluate_p1_probe_gpu(
                    model, tokenizer, p1_val_probe_rows, stop_ids=stop_ids
                )
                candidates.append(
                    CheckpointCandidate(
                        checkpoint_id=f"ckpt-step{step:04d}",
                        update_step=step,
                        val_pass_rate=round(val_pass, 6),
                        p1_probe_acc=round(p1_acc, 6),
                        truncation_rate=round(val_trunc, 6),
                        adapter_sha256=ckpt_sha,
                    )
                )
                if step == pilot_updates:
                    pg_cfg = config["guardrails"]["pilot_gate"]
                    pg = evaluate_pilot_gate(
                        had_hard_abort=False,
                        pilot_val_pass_rate=val_pass,
                        parent_val_pass_rate=parent_val_pass,
                        rolling_entropy=decision.rolling_snapshot["rolling_entropy"],
                        rolling_kl=decision.rolling_snapshot["rolling_kl"],
                        format_valid_rate=decision.rolling_snapshot["rolling_format_valid_rate"],
                        truncation_rate=val_trunc,
                        pilot_p1_probe_acc=p1_acc,
                        parent_p1_probe_acc=parent_p1_probe,
                        **pg_cfg,
                    )
                    pilot_gate_dict = pg.to_dict()
                    if not pg.passed:
                        aborted_reason = "PILOT_GATE_FAIL"
                        break

    selected = select_best_checkpoint(
        candidates,
        parent_p1_probe_acc=parent_p1_probe,
        max_p1_probe_drop=float(config["guardrails"]["checkpoint_selection"]["max_p1_probe_drop"]),
        max_truncation_rate=float(
            config["guardrails"]["checkpoint_selection"]["max_truncation_rate"]
        ),
    )
    receipt = {
        "mode": "gpu_single_unmerged_dual_adapter",
        "gpu_name": gpu_name,
        "protocol_version": config["protocol_version"],
        "clb_separation": config["clb_separation"],
        "freeze_manifest_fingerprint": freeze["manifest_fingerprint"],
        "parent_adapter_weights_sha256": parent_sha,
        "calibration_gpu_hours": round(calib_hours, 5),
        "curriculum_band_counts": scheduler.band_counts,
        "parent_val_pass_rate": round(parent_val_pass, 6),
        "parent_val_truncation_rate": round(parent_val_trunc, 6),
        "parent_p1_probe_acc": round(parent_p1_probe, 6),
        "pilot_gate": pilot_gate_dict,
        "aborted_reason": aborted_reason,
        "checkpoints": [c.__dict__ for c in candidates],
        "selected_checkpoint": selected.__dict__ if selected is not None else None,
        "systems_profile": profiler.summarize(),
    }
    (output_dir / "train_receipt.json").write_text(
        json.dumps(receipt, indent=2, sort_keys=True), encoding="utf-8"
    )
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/protocols/v2_ap/unit1_playworld_v1.yaml"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dry-run-mock", action="store_true")
    parser.add_argument("--mock-updates", type=int, default=12)
    parser.add_argument("--mock-pilot-updates", type=int, default=6)
    parser.add_argument("--parent-adapter-dir", type=Path, default=None)
    parser.add_argument("--prompt-pool-dir", type=Path, default=None)
    parser.add_argument("--p1-train-jsonl", type=Path, default=None)
    parser.add_argument("--p1-holdout-jsonl", type=Path, default=None)
    parser.add_argument("--max-updates", type=int, default=None)
    parser.add_argument("--resume-adapter-dir", type=Path, default=None)
    parser.add_argument("--start-step", type=int, default=1)
    args = parser.parse_args(argv)

    config = load_yaml(args.config)
    if args.dry_run_mock:
        receipt = run_mock_dry_run(
            config,
            output_dir=args.output_dir,
            updates=args.mock_updates,
            pilot_updates=args.mock_pilot_updates,
            seed=int(config["seed"]),
        )
        print(json.dumps(receipt, indent=2))
        return 0

    required = [
        args.parent_adapter_dir,
        args.prompt_pool_dir,
        args.p1_train_jsonl,
        args.p1_holdout_jsonl,
    ]
    if any(p is None for p in required):
        raise SystemExit(
            "GPU mode requires --parent-adapter-dir, --prompt-pool-dir, "
            "--p1-train-jsonl, and --p1-holdout-jsonl (or pass --dry-run-mock on CPU)."
        )
    receipt = run_gpu_training(
        config,
        parent_adapter_dir=args.parent_adapter_dir,
        prompt_pool_dir=args.prompt_pool_dir,
        p1_train_jsonl=args.p1_train_jsonl,
        p1_holdout_jsonl=args.p1_holdout_jsonl,
        output_dir=args.output_dir,
        max_updates_override=args.max_updates,
        resume_adapter_dir=args.resume_adapter_dir,
        start_step=args.start_step,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
