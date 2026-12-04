import asyncio
import html
import json
import math
import random
import re
import shutil
from pathlib import Path
from typing import Iterable

import yaml
from PIL import Image
from pipeline_framework_library import BaseStep

from .json_utils import dumps_cell, error_cell, extract_json_object, loads_object, safe_letter
from .prompts import (
    ABSTENTION_DISTRACTOR_PROMPT,
    ACCESSIBILITY_RELEVANCE_JUDGE_PROMPT,
    ANSWER_PROMPT,
    BARRIER_GRAPH_PROMPT,
    COUNTERFACTUAL_ITEM_JUDGE_PROMPT,
    COUNTERFACTUAL_SET_DIRECT_PROMPT,
    COUNTERFACTUAL_SET_PROMPT,
    CUE_VISUAL_VALIDATION_PROMPT,
    DECOMPOSED_OPTION_JUDGE_PROMPT,
    DIRECT_QUESTION_PROMPT,
    GRAPH_FACT_JUDGE_PROMPT,
    IMAGE_INTEREST_PROMPT,
    ONTOLOGY_CUE_VALIDATION_PROMPT,
    OPTION_ONLY_ANSWER_PROMPT,
    HALLUCINATION_CONDITIONS_PROMPT,
    HALLUCINATION_GATE_PROMPT,
    HALLUCINATION_TF_JUDGE_PROMPT,
    PATTERN_MATCHER_GATE_PROMPT,
    QUESTION_PROMPT,
    RANK_IMAGES_TOURNAMENT_PROMPT,
    RANK_QUESTIONS_TOURNAMENT_PROMPT,
    REFINE_ITEM_PROMPT,
    OPENQA_AMBIGUITY_JUDGE_PROMPT,
    RAW_ACCESSIBILITY_MCQA_PROMPTS,
    build_openqa_single_prompts,
    build_v5_single_prompts,
    VERBALIZE_COUNTERFACTUAL_PROMPT,
    VISUAL_CUE_PROMPT,
)


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
from .vllm_client import VLLMClient


def _load_aspect_contexts(path: str | None) -> dict[str, dict]:
    if not path:
        return {}
    context_path = Path(path).expanduser()
    if not context_path.exists():
        raise ValueError(f"aspect_context_yaml does not exist: {context_path}")
    with context_path.open() as f:
        raw = yaml.safe_load(f)
    return {str(aspect.get("id", "")): aspect for aspect in raw.get("aspects", [])}


def _aspect_context_text(aspect: dict | None) -> str:
    if not aspect:
        return "No matching main-domain context was found."
    metrics = []
    for feature in aspect.get("features", []):
        if isinstance(feature, dict):
            name = str(feature.get("name", "")).strip()
            prompt = str(feature.get("prompt", "")).strip()
            bins = [str(b).strip() for b in feature.get("bins", []) if str(b).strip()]
            standard = [b for b in bins if b.upper() != "UNOBSERVABLE"]
            if not name:
                continue
            line = f"- {name}"
            if prompt:
                line += f": {prompt}"
            if standard:
                line += f" [reference values: {', '.join(standard)}]"
            metrics.append(line)
    if not metrics:
        metrics = [f"- {item}" for item in aspect.get("detectable_elements", [])]
    lines = [
        f"Main domain: {aspect.get('aspect', '')}",
        f"Ontology id: {aspect.get('id', '')}",
        "Key metrics for this main domain:",
        "\n".join(metrics),
        f"Core rationale: {aspect.get('rationale', '')}",
    ]
    question_targets = aspect.get("question_targets", [])
    if question_targets:
        lines.append("Good accessibility question targets:")
        lines.extend(f"- {target}" for target in question_targets)
    reject_if_only = aspect.get("reject_if_only", [])
    if reject_if_only:
        lines.append("Reject weak questions that only ask about:")
        lines.extend(f"- {item}" for item in reject_if_only)
    return "\n".join(lines)


def _format_aspects_for_prompt(aspects: list[dict]) -> str:
    lines = []
    for aspect in aspects:
        key_metrics = [
            str(feature.get("name", ""))
            for feature in aspect.get("features", [])
            if isinstance(feature, dict) and feature.get("name")
        ]
        lines.append(
            f"- id={aspect.get('id')}; aspect={aspect.get('aspect')}; "
            f"category={aspect.get('category', '')}; domain={aspect.get('domain', '')}; "
            f"key_metrics={json.dumps(key_metrics, ensure_ascii=False)}; "
            f"detectable_elements={json.dumps(aspect.get('detectable_elements', []), ensure_ascii=False)}; "
            f"features={json.dumps(aspect.get('features', []), ensure_ascii=False)}; "
            f"rationale={aspect.get('rationale', '')}"
        )
    return "\n".join(lines)


class _BatchedVLLMStep(BaseStep):
    def __post_init__(self) -> None:
        self.vllm_batch_size = int(self.config.get("vllm_batch_size", 256))
        self.timeout = float(self.config.get("timeout", 120.0))
        self.temperature = float(self.config.get("temperature", 0.0))
        self.max_tokens = int(self.config.get("max_tokens", 512))
        self.enable_thinking = bool(self.config.get("enable_thinking", False))
        self.send_thinking_kwarg = bool(self.config.get("send_thinking_kwarg", True))
        # per-step server override (v3: route judges/adversaries to a second family)
        self.api_base_url = self.config.get("api_base", self.api_base_url)
        self.model = self.config.get("model", self.model)
        if self.vllm_batch_size < 1:
            raise ValueError("vllm_batch_size must be >= 1")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.client = VLLMClient(
            api_base_url=self.api_base_url,
            model=self.model,
            timeout=self.timeout,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            enable_thinking=self.enable_thinking,
            send_thinking_kwarg=self.send_thinking_kwarg,
        )

    def run_batch(self, values: Iterable[str]) -> list[str]:
        items = list(values)
        return asyncio.run(self._run_in_vllm_batches(items))

    async def _run_in_vllm_batches(self, values: list[str]) -> list[str]:
        output: list[str] = []
        try:
            for start in range(0, len(values), self.vllm_batch_size):
                batch = values[start : start + self.vllm_batch_size]
                output.extend(await asyncio.gather(*(self._run_one(value) for value in batch)))
        finally:
            await self.client.aclose()
        return output

    async def _run_one(self, value: str) -> str:
        raise NotImplementedError


class ScoreImageInterestStep(_BatchedVLLMStep):
    """Score each image for accessibility-richness so a later loader can keep the best."""

    async def _run_one(self, value: str) -> str:
        try:
            image = loads_object(value, "ScoreImageInterestStep input")
            response = await self.client.chat(prompt=IMAGE_INTEREST_PROMPT, image_path=image["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            return dumps_cell(
                {
                    "image_path": image["image_path"],
                    "image_name": image.get("image_name", ""),
                    "score": _safe_float(parsed.get("score"), 0.0),
                    "distinct_features": _safe_int(parsed.get("distinct_features"), 0),
                    "usable": bool(parsed.get("usable", True)),
                    "description": str(parsed.get("description", "")),
                    "reason": str(parsed.get("reason", "")),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="score_image_interest")


class SelectVisualCuesStep(_BatchedVLLMStep):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.topics_yaml = Path(self.config["topics_yaml"]).expanduser()
        self.ontology_markdown = self.config.get("ontology_markdown")
        self.validate_ontology = bool(self.config.get("validate_ontology", False))
        self.max_cues = int(self.config.get("max_cues", 5))
        if not self.topics_yaml.exists():
            raise ValueError(f"topics_yaml does not exist: {self.topics_yaml}")
        if self.ontology_markdown:
            self.ontology_markdown = str(Path(self.ontology_markdown).expanduser())
            if not Path(self.ontology_markdown).exists():
                raise ValueError(f"ontology_markdown does not exist: {self.ontology_markdown}")
        if self.max_cues < 1:
            raise ValueError("max_cues must be >= 1")
        self.aspects = self._load_aspects()
        self.allowed_aspect_ids = {str(aspect.get("id", "")) for aspect in self.aspects}
        self.aspect_prompt = self._format_aspect_prompt(self.aspects)
        self.ontology_prompt = self._load_ontology_prompt()

    def _load_aspects(self) -> list[dict]:
        with self.topics_yaml.open() as f:
            raw = yaml.safe_load(f)
        return raw.get("aspects", [])

    def _format_aspect_prompt(self, aspects: list[dict]) -> str:
        return _format_aspects_for_prompt(aspects)

    def _load_ontology_prompt(self) -> str:
        if not self.ontology_markdown:
            return ""
        return Path(self.ontology_markdown).read_text()

    async def _run_one(self, value: str) -> str:
        try:
            image = loads_object(value, "SelectVisualCuesStep input")
            prompt = VISUAL_CUE_PROMPT.format(max_cues=self.max_cues, aspects=self.aspect_prompt)
            response = await self.client.chat(prompt=prompt, image_path=image["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            cues = parsed.get("cues", [])
            if not isinstance(cues, list):
                raise ValueError("field 'cues' must be a list")
            normalized = []
            for cue in cues[: self.max_cues]:
                if not isinstance(cue, dict):
                    continue
                aspect_id = str(cue.get("aspect_id", ""))
                if aspect_id not in self.allowed_aspect_ids:
                    continue
                normalized.append(
                    {
                        "aspect_id": aspect_id,
                        "aspect": str(cue.get("aspect", "")),
                        "metric": str(cue.get("metric", "")),
                        "cue": str(cue.get("cue", "")),
                        "accessibility_issue": str(cue.get("accessibility_issue", "")),
                        "question_target": str(cue.get("question_target", "")),
                        "grounded": bool(cue.get("grounded", True)),
                    }
                )
            if self.validate_ontology and normalized:
                normalized = await self._ontology_validated_cues(normalized, image["image_path"])
            return dumps_cell(
                {
                    "image_path": image["image_path"],
                    "image_name": image.get("image_name", ""),
                    "cues": normalized,
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="select_visual_cues")

    async def _ontology_validated_cues(self, cues: list[dict], image_path: str) -> list[dict]:
        aspect_ids = {cue["aspect_id"] for cue in cues}
        aspect_definitions = [
            aspect for aspect in self.aspects if str(aspect.get("id", "")) in aspect_ids
        ]
        prompt = ONTOLOGY_CUE_VALIDATION_PROMPT.format(
            ontology=self.ontology_prompt,
            aspect_definitions=json.dumps(aspect_definitions, ensure_ascii=False),
            cues=json.dumps(cues, ensure_ascii=False),
        )
        response = await self.client.chat(prompt=prompt, image_path=image_path)
        content = response["choices"][0]["message"]["content"]
        parsed = extract_json_object(content)
        accepted = parsed.get("accepted_indices", [])
        if not isinstance(accepted, list):
            return []
        accepted_indices = {idx for idx in accepted if isinstance(idx, int)}
        return [cue for idx, cue in enumerate(cues) if idx in accepted_indices]


class GenerateQuestionStep(_BatchedVLLMStep):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.use_image = bool(self.config.get("use_image", False))
        self.aspect_contexts = _load_aspect_contexts(self.config.get("aspect_context_yaml"))

    async def _run_one(self, value: str) -> str:
        try:
            cue_item = loads_object(value, "GenerateQuestionStep input")
            prompt_cue = {
                key: cue_item[key]
                for key in (
                    "aspect_id",
                    "aspect",
                    "metric",
                    "cue",
                    "accessibility_issue",
                    "question_target",
                )
                if key in cue_item
            }
            aspect_context = _aspect_context_text(
                self.aspect_contexts.get(str(cue_item.get("aspect_id", "")))
            )
            prompt = QUESTION_PROMPT.format(
                cue_item=json.dumps(prompt_cue, ensure_ascii=False),
                aspect_context=aspect_context,
            )
            image_path = cue_item["image_path"] if self.use_image else None
            response = await self.client.chat(prompt=prompt, image_path=image_path)
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            choices = parsed.get("choices", {})
            answer = safe_letter(parsed.get("answer"))
            if set(choices) != {"A", "B", "C", "D"}:
                raise ValueError("choices must contain exactly A, B, C, D")
            if answer not in {"A", "B", "C", "D"}:
                raise ValueError("answer must be one of A, B, C, D")
            return dumps_cell(
                {
                    "image_path": cue_item["image_path"],
                    "aspect_id": cue_item.get("aspect_id", ""),
                    "aspect": cue_item.get("aspect", ""),
                    "metric": cue_item.get("metric", ""),
                    "cue": cue_item.get("cue", ""),
                    "accessibility_issue": cue_item.get("accessibility_issue", ""),
                    "question_target": cue_item.get("question_target", ""),
                    "question": str(parsed.get("question", "")),
                    "choices": {letter: str(choices[letter]) for letter in ["A", "B", "C", "D"]},
                    "answer": answer,
                    "rationale": str(parsed.get("rationale", "")),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="generate_question")


class GenerateCounterfactualSetStep(_BatchedVLLMStep):
    """Generate an 8-item counterfactual exam per image.

    With ``direct: true`` the model identifies the barriers itself from the image
    (no lossy cue inventory); otherwise it is grounded on validated cues.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.direct = bool(self.config.get("direct", False))

    async def _run_one(self, value: str) -> str:
        try:
            entry = loads_object(value, "GenerateCounterfactualSetStep input")
            if self.direct:
                prompt = COUNTERFACTUAL_SET_DIRECT_PROMPT
            else:
                cues = entry.get("cues", []) if isinstance(entry.get("cues"), list) else []
                barrier_lines = []
                for cue in cues:
                    if not isinstance(cue, dict):
                        continue
                    line = f"- [{cue.get('aspect', '')}/{cue.get('metric', '')}] {cue.get('cue', '')}"
                    issue = str(cue.get("accessibility_issue", "")).strip()
                    if issue:
                        line += f" (accessibility issue: {issue})"
                    barrier_lines.append(line)
                barriers = "\n".join(barrier_lines) or "- (no pre-verified barriers; rely only on what you can see)"
                prompt = COUNTERFACTUAL_SET_PROMPT.format(barriers=barriers)
            response = await self.client.chat(prompt=prompt, image_path=entry["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            items = parsed.get("items", [])
            if not isinstance(items, list):
                raise ValueError("field 'items' must be a list")
            normalized = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                choices = item.get("choices", {})
                answer = safe_letter(item.get("answer"))
                if not isinstance(choices, dict) or set(choices) != {"A", "B", "C", "D"}:
                    continue
                if answer not in {"A", "B", "C", "D"}:
                    continue
                failure_modes = item.get("distractor_failure_modes", {})
                if not isinstance(failure_modes, dict):
                    failure_modes = {}
                normalized.append(
                    {
                        "type": str(item.get("type", "")),
                        "question": str(item.get("question", "")),
                        "choices": {letter: str(choices[letter]) for letter in ["A", "B", "C", "D"]},
                        "answer": answer,
                        "premise_valid": bool(item.get("premise_valid", True)),
                        "distractor_failure_modes": {
                            letter: str(failure_modes.get(letter, "")) for letter in ["B", "C", "D"]
                        },
                        "rationale": str(item.get("rationale", "")),
                    }
                )
            return dumps_cell(
                {
                    "image_path": entry["image_path"],
                    "image_name": entry.get("image_name", ""),
                    "items": normalized,
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="generate_counterfactual_set")


class GenerateRawAccessibilityMcqaStep(_BatchedVLLMStep):
    """Generate the requested 8-question accessibility MCQA text directly from an image."""

    def __post_init__(self) -> None:
        super().__post_init__()
        variant = str(self.config.get("prompt_variant", "v1"))
        thinking_budget = self.config.get("thinking_budget")
        budget_suffix = (
            f"\n\nThinking budget: keep your private reasoning under roughly {int(thinking_budget)} tokens. "
            "Survey the scene once, plan, write, and commit — do not draft, re-rank, or rewrite repeatedly."
            if thinking_budget
            else ""
        )
        self.single_prompts: list[str] | None = None
        if variant in ("v5s", "openqa"):
            # one focused call per item type instead of one big call per image
            builder = build_v5_single_prompts if variant == "v5s" else build_openqa_single_prompts
            self.single_prompts = [p + budget_suffix for p in builder()]
            self.prompt = ""
            return
        if variant not in RAW_ACCESSIBILITY_MCQA_PROMPTS:
            raise ValueError(
                f"unknown prompt_variant {variant!r}, expected one of {sorted(RAW_ACCESSIBILITY_MCQA_PROMPTS) + ['v5s']}"
            )
        self.prompt = RAW_ACCESSIBILITY_MCQA_PROMPTS[variant] + budget_suffix

    async def _run_one(self, value: str) -> str:
        try:
            image = loads_object(value, "GenerateRawAccessibilityMcqaStep input")
            if self.single_prompts is not None:
                responses = await asyncio.gather(
                    *(
                        self.client.chat(prompt=prompt, image_path=image["image_path"])
                        for prompt in self.single_prompts
                    )
                )
                parts = []
                for response in responses:
                    content = str(response["choices"][0]["message"]["content"])
                    parts.append(content.rsplit("</think>", 1)[-1].strip())
                return "\n\n".join(parts)
            response = await self.client.chat(
                prompt=self.prompt,
                image_path=image["image_path"],
            )
            content = str(response["choices"][0]["message"]["content"])
            # with enable_thinking and no server-side reasoning parser, the
            # reasoning arrives inline and ends with a </think> marker
            return content.rsplit("</think>", 1)[-1].strip()
        except Exception as exc:
            return error_cell(str(exc), step="generate_raw_accessibility_mcqa")


class _AdversarialGateStep(_BatchedVLLMStep):
    """Base for direct-elimination gates over (image, question) couples.

    Each row is an item JSON with an `alive` flag and a `gates` dict. Dead rows
    pass through untouched (no model call). A gate records its verdict under
    `gates[self.gate_name]` and clears `alive` when the adversary wins.
    """

    gate_name = "gate"

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, f"{type(self).__name__} input")
            if not item.get("alive", True):
                return dumps_cell(item)
            verdict = await self._attack(item)
            item.setdefault("gates", {})[self.gate_name] = verdict
            if verdict.get("eliminated"):
                item["alive"] = False
            return dumps_cell(item)
        except Exception as exc:
            return error_cell(str(exc), step=self.gate_name)

    async def _attack(self, item: dict) -> dict:
        raise NotImplementedError

    async def _answer_attack(self, item: dict, prompt: str, image_path: str | None) -> dict:
        response = await self.client.chat(
            prompt=prompt,
            image_path=image_path,
            logprobs=True,
            top_logprobs=int(self.config.get("top_logprobs", 20)),
        )
        message = str(response["choices"][0]["message"]["content"])
        prediction = safe_letter(message)
        choice_probs = _choice_probs_from_response(response)
        if not prediction and choice_probs:
            prediction = max(choice_probs, key=choice_probs.get)
        gold = safe_letter(item.get("answer"))
        correct = bool(prediction and gold and prediction == gold)
        return {
            "prediction": prediction,
            "gold_prob": choice_probs.get(gold) if choice_probs else None,
            "eliminated": correct,
        }


class BlindReaderGateStep(_AdversarialGateStep):
    """G-blind: question + options, never the photo. Correct answer kills the item."""

    gate_name = "blind_reader"

    async def _attack(self, item: dict) -> dict:
        choices = item["choices"]
        prompt = ANSWER_PROMPT.format(
            question=item["question"],
            choice_a=choices["A"],
            choice_b=choices["B"],
            choice_c=choices["C"],
            choice_d=choices["D"],
        )
        return await self._answer_attack(item, prompt, image_path=None)


class OptionsOnlyGateStep(_AdversarialGateStep):
    """G-options: only the four options, no question, no photo."""

    gate_name = "options_only"

    async def _attack(self, item: dict) -> dict:
        choices = item["choices"]
        prompt = OPTION_ONLY_ANSWER_PROMPT.format(
            choice_a=choices["A"],
            choice_b=choices["B"],
            choice_c=choices["C"],
            choice_d=choices["D"],
        )
        return await self._answer_attack(item, prompt, image_path=None)


class BlurryReaderGateStep(_AdversarialGateStep):
    """G-blurry: full question but a heavily downsampled photo. Gist must not suffice."""

    gate_name = "blurry_reader"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.lowres_dir = Path(self.config.get("lowres_dir", "outputs/lowres_images")).expanduser()
        self.downsample_factor = int(self.config.get("downsample_factor", 8))
        self.blurry_skip_types = set(self.config.get("blurry_skip_types", ["cannot-determine"]))
        if self.downsample_factor < 1:
            raise ValueError("downsample_factor must be >= 1")

    async def _attack(self, item: dict) -> dict:
        if item.get("type") in self.blurry_skip_types:
            # abstention-gold items are caught by construction on a blurred photo
            return {"eliminated": False, "reason": f"type {item.get('type')} exempt from blurry gate"}
        return await self._blurry_attack(item)

    async def _blurry_attack(self, item: dict) -> dict:
        choices = item["choices"]
        prompt = ANSWER_PROMPT.format(
            question=item["question"],
            choice_a=choices["A"],
            choice_b=choices["B"],
            choice_c=choices["C"],
            choice_d=choices["D"],
        )
        lowres_path = await asyncio.to_thread(self._lowres_image_path, item["image_path"])
        verdict = await self._answer_attack(item, prompt, image_path=lowres_path)
        verdict["downsample_factor"] = self.downsample_factor
        return verdict

    def _lowres_image_path(self, image_path: str) -> str:
        source = Path(image_path).expanduser()
        self.lowres_dir.mkdir(parents=True, exist_ok=True)
        target = self.lowres_dir / f"{source.stem}_lowres_x{self.downsample_factor}.png"
        if target.exists():
            return str(target)
        with Image.open(source) as image:
            original_size = image.size
            lowres_size = (
                max(1, original_size[0] // self.downsample_factor),
                max(1, original_size[1] // self.downsample_factor),
            )
            lowres = image.convert("RGB").resize(lowres_size, Image.Resampling.BILINEAR)
            lowres.resize(original_size, Image.Resampling.NEAREST).save(target)
        return str(target)


class HallucinationConditionExtractStep(_BatchedVLLMStep):
    """Text-only (NO image): derive the visual conditions the photo must satisfy."""

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "HallucinationConditionExtractStep input")
            if not item.get("alive", True):
                return dumps_cell(item)
            choices = item["choices"]
            prompt = HALLUCINATION_CONDITIONS_PROMPT.format(
                question=item["question"],
                choice_a=choices["A"],
                choice_b=choices["B"],
                choice_c=choices["C"],
                choice_d=choices["D"],
                answer=item["answer"],
            )
            response = await self.client.chat(prompt=prompt)
            parsed = extract_json_object(
                str(response["choices"][0]["message"]["content"]).rsplit("</think>", 1)[-1]
            )
            conditions = [str(c).strip() for c in parsed.get("conditions", []) if str(c).strip()]
            item["verification_conditions"] = conditions
            return dumps_cell(item)
        except Exception as exc:
            return error_cell(str(exc), step="hallucination_condition_extract")


def _true_false_probs(response: dict) -> dict[str, float]:
    """Renormalized P(true)/P(false) from the first generated token's top logprobs."""
    try:
        entries = response["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError):
        return {}
    raw = {"true": 0.0, "false": 0.0}
    for entry in entries:
        token = str(entry.get("token", "")).strip().lower()
        if token.startswith("true"):
            raw["true"] += math.exp(float(entry["logprob"]))
        elif token.startswith("fals"):
            raw["false"] += math.exp(float(entry["logprob"]))
    total = raw["true"] + raw["false"]
    if total <= 0:
        return {}
    return {key: value / total for key, value in raw.items()}


class HallucinationConditionCheckStep(_AdversarialGateStep):
    """Judge each condition INDIVIDUALLY against the photo: verbalized True/False
    plus True/False logprobs. The item survives only if every condition is
    confidently true on both signals; otherwise it is discarded (never refined)."""

    gate_name = "hallucination_check"

    def __post_init__(self) -> None:
        self.config = dict(self.config)
        self.config.setdefault("max_tokens", 4)
        super().__post_init__()
        self.confidence_threshold = float(self.config.get("confidence_threshold", 0.8))
        self.top_logprobs = int(self.config.get("top_logprobs", 20))
        # these types intentionally hinge on absent/undeterminable content
        self.skip_types = set(self.config.get("skip_types", ["false-premise", "cannot-determine"]))

    async def _attack(self, item: dict) -> dict:
        if item.get("type") in self.skip_types:
            return {"eliminated": False, "reason": f"type {item.get('type')} exempt from grounding check"}
        conditions = item.get("verification_conditions") or []
        if not conditions:
            return {"eliminated": False, "reason": "no conditions extracted"}
        verdicts = await asyncio.gather(
            *(self._judge_condition(item["image_path"], condition) for condition in conditions)
        )
        failed = [v for v in verdicts if not v["confident_true"]]
        return {
            "eliminated": bool(failed),
            "verdicts": verdicts,
            "failed_conditions": [
                f"{v['condition']} (verbalized={v['verbalized']}, p_true={v['p_true']})" for v in failed
            ],
            "reason": "; ".join(v["condition"] for v in failed) if failed else "all conditions confidently true",
        }

    async def _judge_condition(self, image_path: str, condition: str) -> dict:
        prompt = HALLUCINATION_TF_JUDGE_PROMPT.format(statement=condition)
        response = await self.client.chat(
            prompt=prompt, image_path=image_path, logprobs=True, top_logprobs=self.top_logprobs
        )
        message = str(response["choices"][0]["message"]["content"]).strip().lower()
        verbalized = "true" if message.startswith("true") else "false" if message.startswith("false") else "?"
        probs = _true_false_probs(response)
        p_true = round(probs.get("true", 0.0), 4) if probs else None
        confident = verbalized == "true" and p_true is not None and p_true >= self.confidence_threshold
        return {
            "condition": condition,
            "verbalized": verbalized,
            "p_true": p_true,
            "confident_true": confident,
        }


class OpenQaAmbiguityJudgeStep(_AdversarialGateStep):
    """Reasoning judge for open-ended items: unambiguous, answerable, correct, well-posed.

    Run with enable_thinking=true in the config — the verdict quality depends on
    actually reasoning about alternative defensible answers before deciding.
    """

    gate_name = "ambiguity_judge"

    async def _attack(self, item: dict) -> dict:
        prompt = OPENQA_AMBIGUITY_JUDGE_PROMPT.format(
            question=item["question"],
            answer=item.get("answer_text", ""),
            acceptable=" ; ".join(item.get("acceptable", [])) or "(none given)",
            decidability=item.get("decidability", ""),
        )
        response = await self.client.chat(prompt=prompt, image_path=item["image_path"])
        parsed = extract_json_object(
            str(response["choices"][0]["message"]["content"]).rsplit("</think>", 1)[-1]
        )
        passed = bool(parsed.get("pass"))
        return {
            "eliminated": not passed,
            "ambiguous": bool(parsed.get("ambiguous")),
            "failed_checks": parsed.get("failed_checks", []),
            "reason": str(parsed.get("reason", "")),
        }


class HallucinationGateStep(_AdversarialGateStep):
    """Discard items whose visual claims the photo does not support (no reasoning)."""

    gate_name = "hallucination_check"

    async def _attack(self, item: dict) -> dict:
        choices = item["choices"]
        prompt = HALLUCINATION_GATE_PROMPT.format(
            question=item["question"],
            choice_a=choices["A"],
            choice_b=choices["B"],
            choice_c=choices["C"],
            choice_d=choices["D"],
            answer=item["answer"],
            decidability=item.get("decidability", ""),
        )
        response = await self.client.chat(prompt=prompt, image_path=item["image_path"])
        parsed = extract_json_object(
            str(response["choices"][0]["message"]["content"]).rsplit("</think>", 1)[-1]
        )
        return {
            "eliminated": bool(parsed.get("hallucinated")),
            "reason": str(parsed.get("reason", "")),
        }


class PatternMatcherGateStep(_AdversarialGateStep):
    """G-pattern: kills an item whose stem shares a sentence skeleton with another pool item."""

    gate_name = "pattern_matcher"

    def run_batch(self, values: Iterable[str]) -> list[str]:
        items = list(values)
        pool = []
        for value in items:
            try:
                obj = loads_object(value, "PatternMatcherGateStep input")
                pool.append((str(obj.get("image_name", "")), str(obj.get("question", ""))))
            except Exception:
                pool.append(("", ""))
        self._pool = pool
        return super().run_batch(items)

    async def _attack(self, item: dict) -> dict:
        stem = str(item.get("question", ""))
        # per item SET: only stems from the same image can witness a shared skeleton
        others = [
            s
            for image_name, s in self._pool
            if s and s != stem and image_name == item.get("image_name", "")
        ]
        if not others:
            return {"eliminated": False}
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(others))
        prompt = PATTERN_MATCHER_GATE_PROMPT.format(stem=stem, other_stems=numbered)
        response = await self.client.chat(prompt=prompt)
        content = str(response["choices"][0]["message"]["content"])
        parsed = extract_json_object(content.rsplit("</think>", 1)[-1])
        shares = bool(parsed.get("shares_skeleton"))
        match_index = parsed.get("match_index")
        matched_stem = None
        if shares and isinstance(match_index, int) and 1 <= match_index <= len(others):
            matched_stem = others[match_index - 1]
        return {"eliminated": shares, "matched_stem": matched_stem}


class AdversarialRefinementLoopStep(_BatchedVLLMStep):
    """Attack → diagnose → refine loop over (image, question) couples.

    Each round, every pending item faces the four adversaries (blind reader,
    options-only, blurry reader, pattern matcher). Survivors of all four pass.
    Failures get a per-gate "why was this easy" diagnosis, and a refiner —
    which sees the photo, the item, and the diagnoses — rewrites or pivots the
    item. After `max_attempts` refinements an item that still loses is dead.

    The step-level sampling config (temperature/max_tokens/enable_thinking)
    drives the REFINER; attack and diagnosis calls use fixed fast settings
    (temp 0, no thinking) against the same server and model.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_attempts = int(self.config.get("max_attempts", 5))
        self.thinking_budget = int(self.config.get("thinking_budget", 1500))
        self.lowres_dir = Path(self.config.get("lowres_dir", "outputs/lowres_images")).expanduser()
        self.downsample_factor = int(self.config.get("downsample_factor", 8))
        self.blurry_skip_types = set(self.config.get("blurry_skip_types", ["cannot-determine"]))
        if self.max_attempts < 0:
            raise ValueError("max_attempts must be >= 0")
        # max_attempts == 0 pauses refinement: originals face the gates once,
        # pass untouched or die — the refiner is never called.
        common = dict(api_base_url=self.api_base_url, model=self.model, timeout=self.timeout)
        self.attack_client = VLLMClient(temperature=0.0, max_tokens=120, enable_thinking=False, **common)
        # self.client (from the base class) is the refiner

    def run_batch(self, values: Iterable[str]) -> list[str]:
        items = [loads_object(value, "AdversarialRefinementLoopStep input") for value in values]
        return asyncio.run(self._run_loop(items))

    async def _run_loop(self, items: list[dict]) -> list[str]:
        states = [
            {
                "item": dict(item),
                # items already killed upstream (e.g. hallucination gate) skip the loop
                "status": "pending" if item.get("alive", True) else "discarded",
                "attempts": 0,
                "history": [],
            }
            for item in items
        ]
        try:
            for attempt in range(self.max_attempts + 1):
                pending = [s for s in states if s["status"] == "pending"]
                if not pending:
                    break
                # the pattern adversary is defined per item SET (one image's 8 items),
                # not across images: same-type items from different images share
                # scaffolds by construction and must not kill each other
                pool = [
                    (s["item"].get("image_name", ""), s["item"].get("question", ""))
                    for s in states
                ]
                reports = await asyncio.gather(*(self._attack_all(s["item"], pool) for s in pending))
                to_refine = []
                for state, report in zip(pending, reports):
                    state["history"].append({"attempt": attempt, "attacks": report})
                    if not any(g["eliminated"] for g in report.values()):
                        state["status"] = "passed"
                    elif attempt == self.max_attempts:
                        state["status"] = "dead"
                    else:
                        to_refine.append((state, report))
                if to_refine:
                    refined = await asyncio.gather(
                        *(self._refine(s["item"], report) for s, report in to_refine)
                    )
                    for (state, _), result in zip(to_refine, refined):
                        new_item, error = result
                        state["attempts"] += 1
                        if new_item is not None:
                            state["item"] = new_item
                        state["history"][-1]["refine_error"] = error
        finally:
            await asyncio.gather(self.client.aclose(), self.attack_client.aclose())
        return [
            dumps_cell(
                {
                    **state["item"],
                    "status": state["status"],
                    "refine_attempts": state["attempts"],
                    "history": state["history"],
                }
            )
            for state in states
        ]

    async def _attack_all(self, item: dict, pool: list[tuple[str, str]]) -> dict:
        same_image_stems = [
            stem for image_name, stem in pool if image_name == item.get("image_name", "")
        ]
        if item.get("type") in self.blurry_skip_types:
            # a rational attacker on a blurred photo always picks the abstention,
            # so abstention-gold items would be "caught" by construction, not by leak
            blind, options, pattern = await asyncio.gather(
                self._letter_attack(item, use_image=None),
                self._options_only_attack(item),
                self._pattern_attack(item, same_image_stems),
            )
            blurry = {"eliminated": False, "skipped": f"type {item.get('type')} exempt from blurry gate"}
        else:
            blind, options, blurry, pattern = await asyncio.gather(
                self._letter_attack(item, use_image=None),
                self._options_only_attack(item),
                self._letter_attack(item, use_image="blurry"),
                self._pattern_attack(item, same_image_stems),
            )
        return {
            "blind_reader": blind,
            "options_only": options,
            "blurry_reader": blurry,
            "pattern_matcher": pattern,
        }

    async def _letter_attack(self, item: dict, use_image: str | None) -> dict:
        choices = item["choices"]
        prompt = ANSWER_PROMPT.format(
            question=item["question"],
            choice_a=choices["A"],
            choice_b=choices["B"],
            choice_c=choices["C"],
            choice_d=choices["D"],
        )
        image_path = None
        if use_image == "blurry":
            image_path = await asyncio.to_thread(self._lowres_image_path, item["image_path"])
        return await self._run_attack(item, prompt, image_path)

    async def _options_only_attack(self, item: dict) -> dict:
        choices = item["choices"]
        prompt = OPTION_ONLY_ANSWER_PROMPT.format(
            choice_a=choices["A"],
            choice_b=choices["B"],
            choice_c=choices["C"],
            choice_d=choices["D"],
        )
        return await self._run_attack(item, prompt, None)

    _ATTACK_SUFFIX = (
        "\nAfter the letter, on the same line after ' | ', add one short sentence naming exactly "
        "what let you pick it despite your limitation (a phrasing tell, an option that stands out, "
        "a world prior, or a gist-level cue)."
    )

    async def _run_attack(self, item: dict, prompt: str, image_path: str | None) -> dict:
        try:
            response = await self.attack_client.chat(
                prompt=prompt + self._ATTACK_SUFFIX, image_path=image_path
            )
            message = str(response["choices"][0]["message"]["content"]).strip()
            prediction = safe_letter(message[:1]) or safe_letter(message)
            why = message.split("|", 1)[1].strip() if "|" in message else ""
            gold = safe_letter(item.get("answer"))
            eliminated = bool(prediction and prediction == gold)
            verdict = {"prediction": prediction, "eliminated": eliminated}
            if eliminated:
                verdict["why_easy"] = why
            return verdict
        except Exception as exc:
            return {"prediction": None, "eliminated": False, "error": str(exc)}

    async def _pattern_attack(self, item: dict, pool_stems: list[str]) -> dict:
        stem = str(item.get("question", ""))
        others = [s for s in pool_stems if s and s != stem]
        if not others:
            return {"eliminated": False}
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(others))
        prompt = PATTERN_MATCHER_GATE_PROMPT.format(stem=stem, other_stems=numbered)
        try:
            response = await self.attack_client.chat(prompt=prompt)
            parsed = extract_json_object(
                str(response["choices"][0]["message"]["content"]).rsplit("</think>", 1)[-1]
            )
            shares = bool(parsed.get("shares_skeleton"))
            match_index = parsed.get("match_index")
            matched = (
                others[match_index - 1]
                if shares and isinstance(match_index, int) and 1 <= match_index <= len(others)
                else None
            )
            verdict = {"eliminated": shares}
            if shares:
                verdict["why_easy"] = (
                    "shares a sentence skeleton with another item in the set"
                    + (f": '{matched}'" if matched else "")
                )
            return verdict
        except Exception as exc:
            return {"eliminated": False, "error": str(exc)}

    async def _refine(self, item: dict, report: dict) -> tuple[dict | None, str]:
        choices = item["choices"]
        lines = []
        for gate, verdict in report.items():
            if verdict.get("eliminated"):
                why = verdict.get("why_easy", "no diagnosis available")
                lines.append(f"- {gate}: {why}")
        prompt = REFINE_ITEM_PROMPT.format(
            item_type=item.get("type", "unknown"),
            question=item["question"],
            choice_a=choices["A"],
            choice_b=choices["B"],
            choice_c=choices["C"],
            choice_d=choices["D"],
            answer=item["answer"],
            decidability=item.get("decidability", ""),
            attack_report="\n".join(lines) or "- (no diagnosis recorded)",
            thinking_budget=self.thinking_budget,
        )
        try:
            response = await self.client.chat(prompt=prompt, image_path=item["image_path"])
            parsed = extract_json_object(
                str(response["choices"][0]["message"]["content"]).rsplit("</think>", 1)[-1]
            )
            new_choices = parsed.get("choices") or {}
            answer = safe_letter(parsed.get("answer"))
            if sorted(new_choices) != ["A", "B", "C", "D"] or not answer:
                raise ValueError(f"malformed refinement: {parsed}")
            # the question stem is frozen by design: only the options may change
            new_item = dict(item)
            new_item.update(
                {
                    "choices": {k: str(v) for k, v in new_choices.items()},
                    "answer": answer,
                    "decidability": str(parsed.get("decidability", "")),
                }
            )
            return new_item, ""
        except Exception as exc:
            return None, str(exc)

    def _lowres_image_path(self, image_path: str) -> str:
        source = Path(image_path).expanduser()
        self.lowres_dir.mkdir(parents=True, exist_ok=True)
        target = self.lowres_dir / f"{source.stem}_lowres_x{self.downsample_factor}.png"
        if target.exists():
            return str(target)
        with Image.open(source) as image:
            original_size = image.size
            lowres_size = (
                max(1, original_size[0] // self.downsample_factor),
                max(1, original_size[1] // self.downsample_factor),
            )
            lowres = image.convert("RGB").resize(lowres_size, Image.Resampling.BILINEAR)
            lowres.resize(original_size, Image.Resampling.NEAREST).save(target)
        return str(target)


class RankImagesSwissTournamentStep(_BatchedVLLMStep):
    """Swiss-style multi-image tournament over the whole image column.

    Each call shows the model a group of `group_size` images TOGETHER in one
    prompt and asks for a full ranking. Rounds pair images with similar
    standings (Swiss pairing); rank position converts to points. After
    `n_rounds`, the `top_k` images by points are marked `advanced` so a
    downstream loader can feed only them to question generation.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.group_size = int(self.config.get("group_size", 4))
        self.n_rounds = int(self.config.get("n_rounds", 3))
        self.top_k = int(self.config.get("top_k", 8))
        self.thinking_budget = int(self.config.get("thinking_budget", 800))
        # this step bypasses _run_in_vllm_batches (it needs the WHOLE column for
        # Swiss pairing), so vllm_batch_size must be enforced here explicitly as
        # a concurrency cap - without it every group in a round fires at once
        # (hundreds of simultaneous multi-image requests -> host OOM at scale).
        self.max_concurrency = int(self.config.get("vllm_batch_size", 16))
        # judge images are downscaled before sending: each request already
        # carries group_size images, and vision tokens are what fills the
        # server's KV cache (the real throughput ceiling, not max-num-seqs).
        self.judge_image_max_side = self.config.get("judge_image_max_side", 1024)
        if self.group_size < 2:
            raise ValueError("group_size must be >= 2")
        if self.n_rounds < 1:
            raise ValueError("n_rounds must be >= 1")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.max_concurrency < 1:
            raise ValueError("vllm_batch_size must be >= 1")

    def run_batch(self, values: Iterable[str]) -> list[str]:
        items = [loads_object(value, "RankImagesSwissTournamentStep input") for value in values]
        return asyncio.run(self._run_tournament(items))

    async def _run_tournament(self, items: list[dict]) -> list[str]:
        n = len(items)
        points = [0.0] * n
        history: list[list[dict]] = [[] for _ in range(n)]
        order = list(range(n))
        sem = asyncio.Semaphore(self.max_concurrency)

        async def bounded_rank(group: list[int], rnd: int):
            async with sem:
                return await self._rank_group(items, group, rnd)

        try:
            if n >= 2:
                for rnd in range(self.n_rounds):
                    groups = [order[i : i + self.group_size] for i in range(0, n, self.group_size)]
                    if len(groups) >= 2 and len(groups[-1]) == 1:
                        # a lone trailing image cannot be ranked: merge it into the last full group
                        groups[-2].extend(groups.pop())
                    rankings = await asyncio.gather(*(bounded_rank(group, rnd) for group in groups))
                    for group, (ranking, error) in zip(groups, rankings):
                        size = len(group)
                        for position, member in enumerate(ranking):
                            points[member] += size - 1 - position
                            history[member].append(
                                {"round": rnd + 1, "group_size": size, "rank": position + 1, "error": error}
                            )
                    order = sorted(range(n), key=lambda i: (-points[i], i))
        finally:
            await self.client.aclose()
        advanced = set(order[: self.top_k])
        return [
            dumps_cell(self._result_cell(items[i], points[i], order.index(i) + 1, i in advanced, history[i]))
            for i in range(n)
        ]

    def _result_cell(self, item: dict, points: float, final_rank: int, advanced: bool, rounds: list) -> dict:
        return {
            "image_path": item["image_path"],
            "image_name": item.get("image_name", ""),
            "points": points,
            "final_rank": final_rank,
            "advanced": advanced,
            "rounds": rounds,
        }

    async def _rank_group(self, items: list[dict], group: list[int], rnd: int) -> tuple[list[int], str]:
        """Return (ranking as item indices best-first, error string or '')."""
        size = len(group)
        rotation = rnd % size
        presented = group[rotation:] + group[:rotation]
        # plain replace, not str.format: the prompt contains literal JSON braces
        prompt = (RANK_IMAGES_TOURNAMENT_PROMPT
                  .replace("{n_images}", str(size))
                  .replace("{thinking_budget}", str(self.thinking_budget)))
        try:
            response = await self.client.chat(
                prompt=prompt,
                image_paths=[items[i]["image_path"] for i in presented],
                image_max_side=self.judge_image_max_side,
            )
            content = str(response["choices"][0]["message"]["content"])
            content = content.rsplit("</think>", 1)[-1]
            parsed = extract_json_object(content)
            ranking = [int(x) for x in parsed["ranking"]]
            if sorted(ranking) != list(range(1, size + 1)):
                raise ValueError(f"ranking is not a permutation of 1..{size}: {ranking}")
            return [presented[r - 1] for r in ranking], ""
        except Exception as exc:
            # fall back to presentation order so the tournament stays total
            return presented, str(exc)


class RankQuestionsSwissTournamentStep(RankImagesSwissTournamentStep):
    """Swiss tournament over gate-passed QUESTION items (photo + question card per entrant).

    Same pairing/points machinery as the image tournament; each group call
    attaches the group's photos in presentation order and prints each item's
    question card. The winners are the benchmark's best questions.
    """

    async def _rank_group(self, items: list[dict], group: list[int], rnd: int) -> tuple[list[int], str]:
        size = len(group)
        rotation = rnd % size
        presented = group[rotation:] + group[:rotation]

        def card(pos: int, item: dict) -> str:
            choices = item.get("choices", {})
            if isinstance(choices, dict):
                opts = "\n".join(f"{letter}) {choices.get(letter, '')}" for letter in ["A", "B", "C", "D"])
            else:
                opts = str(choices)
            return (
                f"### Item {pos} (type: {item.get('type', '?')})\n"
                f"{item.get('question', '')}\n{opts}\n"
                f"Keyed answer: {item.get('answer', '?')}"
            )

        item_cards = "\n\n".join(card(pos + 1, items[i]) for pos, i in enumerate(presented))
        prompt = RANK_QUESTIONS_TOURNAMENT_PROMPT.format(
            n_items=size, thinking_budget=self.thinking_budget, item_cards=item_cards
        )
        try:
            response = await self.client.chat(
                prompt=prompt,
                image_paths=[items[i]["image_path"] for i in presented],
                image_max_side=self.judge_image_max_side,
            )
            content = str(response["choices"][0]["message"]["content"])
            content = content.rsplit("</think>", 1)[-1]
            parsed = extract_json_object(content)
            ranking = [int(x) for x in parsed["ranking"]]
            if sorted(ranking) != list(range(1, size + 1)):
                raise ValueError(f"ranking is not a permutation of 1..{size}: {ranking}")
            return [presented[r - 1] for r in ranking], ""
        except Exception as exc:
            return presented, str(exc)

    def _result_cell(self, item: dict, points: float, final_rank: int, advanced: bool, rounds: list) -> dict:
        cell = dict(item)
        cell.update(
            {
                "points": points,
                "final_rank": final_rank,
                "advanced": advanced,
                "tournament_rounds": rounds,
            }
        )
        return cell


class CounterfactualItemJudgeStep(_BatchedVLLMStep):
    """Post-hoc verify each generated exam item against its image (replaces the cue judge)."""

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "CounterfactualItemJudgeStep input")
            judged = {
                key: item.get(key)
                for key in ("type", "question", "choices", "answer", "premise_valid")
                if key in item
            }
            prompt = COUNTERFACTUAL_ITEM_JUDGE_PROMPT.format(
                item_type=item.get("type", ""),
                item=json.dumps(judged, ensure_ascii=False),
            )
            response = await self.client.chat(prompt=prompt, image_path=item["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            return dumps_cell(
                {
                    "valid": bool(parsed.get("valid")),
                    "reason": str(parsed.get("reason", "")),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="counterfactual_item_judge")


class CueVisualValidationJudgeStep(_BatchedVLLMStep):
    """Judge each cue against its image: is it 100% true, and is it interesting?"""

    async def _run_one(self, value: str) -> str:
        try:
            cue_item = loads_object(value, "CueVisualValidationJudgeStep input")
            prompt_cue = {
                key: cue_item[key]
                for key in ("aspect", "metric", "cue", "accessibility_issue", "question_target")
                if key in cue_item
            }
            prompt = CUE_VISUAL_VALIDATION_PROMPT.format(
                cue_item=json.dumps(prompt_cue, ensure_ascii=False)
            )
            response = await self.client.chat(prompt=prompt, image_path=cue_item["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            return dumps_cell(
                {
                    "valid": bool(parsed.get("valid")),
                    "interesting": bool(parsed.get("interesting")),
                    "reason": str(parsed.get("reason", "")),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="cue_visual_validation_judge")


class GenerateQuestionsFromImageStep(_BatchedVLLMStep):
    """Generate questions straight from the image, with no intermediate visual cue."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.topics_yaml = Path(self.config["topics_yaml"]).expanduser()
        if not self.topics_yaml.exists():
            raise ValueError(f"topics_yaml does not exist: {self.topics_yaml}")
        self.max_questions = int(self.config.get("max_questions", 3))
        if self.max_questions < 1:
            raise ValueError("max_questions must be >= 1")
        with self.topics_yaml.open() as f:
            raw = yaml.safe_load(f)
        self.aspects = raw.get("aspects", [])
        self.aspect_prompt = _format_aspects_for_prompt(self.aspects)

    async def _run_one(self, value: str) -> str:
        try:
            image = loads_object(value, "GenerateQuestionsFromImageStep input")
            prompt = DIRECT_QUESTION_PROMPT.format(
                max_questions=self.max_questions, aspects=self.aspect_prompt
            )
            response = await self.client.chat(prompt=prompt, image_path=image["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            questions = parsed.get("questions", [])
            if not isinstance(questions, list):
                raise ValueError("field 'questions' must be a list")
            normalized = []
            for question in questions[: self.max_questions]:
                if not isinstance(question, dict):
                    continue
                choices = question.get("choices", {})
                answer = safe_letter(question.get("answer"))
                if not isinstance(choices, dict) or set(choices) != {"A", "B", "C", "D"}:
                    continue
                if answer not in {"A", "B", "C", "D"}:
                    continue
                normalized.append(
                    {
                        "aspect_id": str(question.get("aspect_id", "")),
                        "aspect": str(question.get("aspect", "")),
                        "metric": str(question.get("metric", "")),
                        "question": str(question.get("question", "")),
                        "choices": {letter: str(choices[letter]) for letter in ["A", "B", "C", "D"]},
                        "answer": answer,
                        "rationale": str(question.get("rationale", "")),
                    }
                )
            return dumps_cell(
                {
                    "image_path": image["image_path"],
                    "image_name": image.get("image_name", ""),
                    "questions": normalized,
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="generate_questions_from_image")


class AccessibilityRelevanceJudgeStep(_BatchedVLLMStep):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.aspect_contexts = _load_aspect_contexts(self.config["aspect_context_yaml"])

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "AccessibilityRelevanceJudgeStep input")
            prompt_item = {
                key: item.get(key)
                for key in (
                    "aspect_id",
                    "aspect",
                    "metric",
                    "cue",
                    "accessibility_issue",
                    "question_target",
                    "question",
                    "choices",
                    "answer",
                    "rationale",
                )
                if key in item
            }
            aspect_context = _aspect_context_text(
                self.aspect_contexts.get(str(item.get("aspect_id", "")))
            )
            prompt = ACCESSIBILITY_RELEVANCE_JUDGE_PROMPT.format(
                aspect_context=aspect_context,
                question_item=json.dumps(prompt_item, ensure_ascii=False),
            )
            response = await self.client.chat(prompt=prompt, image_path=item["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            return dumps_cell(
                {
                    "image_path": item.get("image_path", ""),
                    "question": item.get("question", ""),
                    "relevant": bool(parsed.get("relevant")),
                    "accessibility_dimension": str(parsed.get("accessibility_dimension", "")),
                    "reason": str(parsed.get("reason", "")),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="accessibility_relevance_judge")


class AnswerWithLogprobsStep(_BatchedVLLMStep):
    def __post_init__(self) -> None:
        self.config = dict(self.config)
        self.config.setdefault("max_tokens", 4)
        super().__post_init__()
        self.top_logprobs = int(self.config.get("top_logprobs", 20))
        self.use_image = bool(self.config.get("use_image", False))
        if self.top_logprobs < 1:
            raise ValueError("top_logprobs must be >= 1")

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "AnswerWithLogprobsStep input")
            choices = item["choices"]
            prompt = ANSWER_PROMPT.format(
                question=item["question"],
                choice_a=choices["A"],
                choice_b=choices["B"],
                choice_c=choices["C"],
                choice_d=choices["D"],
            )
            response = await self.client.chat(
                prompt=prompt,
                image_path=item["image_path"] if self.use_image else None,
                logprobs=True,
                top_logprobs=self.top_logprobs,
            )
            message = response["choices"][0]["message"]["content"]
            prediction = safe_letter(message)
            choice_probs = _choice_probs_from_response(response)
            if not prediction and choice_probs:
                prediction = max(choice_probs, key=choice_probs.get)
            gold = safe_letter(item.get("answer"))
            return dumps_cell(
                {
                    "image_path": item.get("image_path", ""),
                    "question": item.get("question", ""),
                    "prediction": prediction,
                    "gold": gold,
                    "correct": bool(prediction and gold and prediction == gold),
                    "entropy": _entropy(choice_probs) if choice_probs else None,
                    "choice_probs": choice_probs,
                    "raw_answer": message,
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="answer_with_logprobs")


class OptionOnlyAnswerWithLogprobsStep(AnswerWithLogprobsStep):
    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "OptionOnlyAnswerWithLogprobsStep input")
            choices = item["choices"]
            prompt = OPTION_ONLY_ANSWER_PROMPT.format(
                choice_a=choices["A"],
                choice_b=choices["B"],
                choice_c=choices["C"],
                choice_d=choices["D"],
            )
            response = await self.client.chat(
                prompt=prompt,
                image_path=None,
                logprobs=True,
                top_logprobs=self.top_logprobs,
            )
            return _answer_result_cell(item, response)
        except Exception as exc:
            return error_cell(str(exc), step="option_only_answer_with_logprobs")


class LowResolutionAnswerWithLogprobsStep(AnswerWithLogprobsStep):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.lowres_dir = Path(self.config.get("lowres_dir", "outputs/lowres_images")).expanduser()
        self.downsample_factor = int(self.config.get("downsample_factor", 8))
        if self.downsample_factor < 1:
            raise ValueError("downsample_factor must be >= 1")

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "LowResolutionAnswerWithLogprobsStep input")
            choices = item["choices"]
            prompt = ANSWER_PROMPT.format(
                question=item["question"],
                choice_a=choices["A"],
                choice_b=choices["B"],
                choice_c=choices["C"],
                choice_d=choices["D"],
            )
            lowres_path = await asyncio.to_thread(
                self._lowres_image_path,
                item["image_path"],
            )
            response = await self.client.chat(
                prompt=prompt,
                image_path=lowres_path,
                logprobs=True,
                top_logprobs=self.top_logprobs,
            )
            parsed = loads_object(_answer_result_cell(item, response), "low-resolution answer")
            parsed["lowres_image_path"] = lowres_path
            parsed["downsample_factor"] = self.downsample_factor
            return dumps_cell(parsed)
        except Exception as exc:
            return error_cell(str(exc), step="low_resolution_answer_with_logprobs")

    def _lowres_image_path(self, image_path: str) -> str:
        source = Path(image_path).expanduser()
        self.lowres_dir.mkdir(parents=True, exist_ok=True)
        target = self.lowres_dir / f"{source.stem}_lowres_x{self.downsample_factor}.png"
        if target.exists():
            return str(target)
        with Image.open(source) as image:
            original_size = image.size
            lowres_size = (
                max(1, original_size[0] // self.downsample_factor),
                max(1, original_size[1] // self.downsample_factor),
            )
            lowres = image.convert("RGB").resize(lowres_size, Image.Resampling.BILINEAR)
            lowres.resize(original_size, Image.Resampling.NEAREST).save(target)
        return str(target)


class CorrectnessStep(BaseStep):
    def run_batch(self, values: Iterable[str]) -> list[str]:
        output = []
        for value in values:
            try:
                parsed = loads_object(value, "CorrectnessStep input")
            except Exception:
                output.append("")
                continue
            if parsed.get("error"):
                output.append("")
                continue
            correct = parsed.get("correct")
            if isinstance(correct, str):
                output.append("1" if correct.lower() == "true" else "0")
            else:
                output.append("1" if bool(correct) else "0")
        return output


class ShuffleChoicesStep(BaseStep):
    def __post_init__(self) -> None:
        self.seed = int(self.config.get("seed", 0))

    def run_batch(self, values: Iterable[str]) -> list[str]:
        output = []
        letters = ["A", "B", "C", "D"]
        for row_index, value in enumerate(values):
            try:
                item = loads_object(value, "ShuffleChoicesStep input")
                choices = item.get("choices")
                old_answer = safe_letter(item.get("answer"))
                if not isinstance(choices, dict) or set(choices) != set(letters):
                    raise ValueError("choices must contain exactly A, B, C, D")
                if old_answer not in letters:
                    raise ValueError("answer must be one of A, B, C, D")

                target_answer = letters[(row_index + self.seed) % len(letters)]
                remaining_old = [letter for letter in letters if letter != old_answer]
                remaining_new = [letter for letter in letters if letter != target_answer]
                rng = random.Random(
                    json.dumps(
                        {
                            "seed": self.seed,
                            "row_index": row_index,
                            "question": item.get("question", ""),
                            "choices": choices,
                        },
                        sort_keys=True,
                    )
                )
                rng.shuffle(remaining_new)

                shuffled = {target_answer: str(choices[old_answer])}
                for old_letter, new_letter in zip(remaining_old, remaining_new):
                    shuffled[new_letter] = str(choices[old_letter])
                item["choices"] = {letter: shuffled[letter] for letter in letters}
                item["answer"] = target_answer
                item["choice_shuffle"] = {
                    "seed": self.seed,
                    "old_answer": old_answer,
                    "new_answer": target_answer,
                }
                output.append(dumps_cell(item))
            except Exception as exc:
                output.append(error_cell(str(exc), step="shuffle_choices"))
        return output


class IdentityStep(BaseStep):
    def run_batch(self, values: Iterable[str]) -> list[str]:
        return [str(value) for value in values]


class QuestionHtmlReportStep(BaseStep):
    def __post_init__(self) -> None:
        self.output_html = Path(self.config["output_html"]).expanduser()
        self.title = str(self.config.get("title", "Question Review"))

    def run_batch(self, values: Iterable[str]) -> list[str]:
        items = [loads_object(value, "QuestionHtmlReportStep input") for value in values]
        self.output_html.parent.mkdir(parents=True, exist_ok=True)
        assets_dir = self.output_html.parent / f"{self.output_html.stem}_assets"
        assets_dir.mkdir(parents=True, exist_ok=True)

        cards = []
        for row_index, item in enumerate(items, start=1):
            cards.append(self._render_card(row_index, item, assets_dir))

        self.output_html.write_text(self._render_page(cards), encoding="utf-8")
        return [str(self.output_html) for _ in items]

    def _render_card(self, row_index: int, item: dict, assets_dir: Path) -> str:
        image_path = Path(str(item.get("image_path", ""))).expanduser()
        image_html = self._render_image(image_path, assets_dir)
        choices = item.get("choices") if isinstance(item.get("choices"), dict) else {}
        choice_items = "\n".join(
            f"<li>{html.escape(letter)}. {html.escape(str(choices.get(letter, '')))}</li>"
            for letter in ["A", "B", "C", "D"]
        )
        answer = safe_letter(item.get("answer"))
        rationale = str(item.get("rationale", ""))
        rationale_html = (
            f"<p class=\"rationale\">{html.escape(rationale)}</p>" if rationale else ""
        )
        return f"""
<article class="question-card">
  <h2>Question {row_index}</h2>
  {image_html}
  <p class="aspect">{html.escape(str(item.get("aspect", "")))}</p>
  <p class="question">{html.escape(str(item.get("question", "")))}</p>
  <ol class="choices">
    {choice_items}
  </ol>
  <p class="answer">Correct answer: {html.escape(answer)}</p>
  {rationale_html}
</article>"""

    def _render_image(self, image_path: Path, assets_dir: Path) -> str:
        if image_path.is_file():
            target = assets_dir / image_path.name
            shutil.copy2(image_path, target)
            rel_path = target.relative_to(self.output_html.parent)
            return (
                f'<img src="{html.escape(rel_path.as_posix())}" '
                f'alt="{html.escape(image_path.name)}">'
            )
        return (
            '<div class="missing-image">'
            f"Image not found: {html.escape(str(image_path))}"
            "</div>"
        )

    def _render_page(self, cards: list[str]) -> str:
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(self.title)}</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, sans-serif;
      background: #f4f6f8;
      color: #17202a;
    }}
    main {{
      max-width: 980px;
      margin: 0 auto;
      padding: 24px;
    }}
    h1 {{
      font-size: 28px;
      margin: 0 0 24px;
    }}
    .question-card {{
      background: #fff;
      border: 1px solid #d8dee4;
      border-radius: 8px;
      margin-bottom: 24px;
      padding: 20px;
    }}
    .question-card img {{
      display: block;
      width: 100%;
      max-height: 560px;
      object-fit: contain;
      background: #111;
      margin-bottom: 16px;
    }}
    .missing-image {{
      border: 1px dashed #b5bdc8;
      color: #5d6b7a;
      padding: 16px;
      margin-bottom: 16px;
      overflow-wrap: anywhere;
    }}
    .aspect {{
      color: #5d6b7a;
      font-size: 14px;
      margin: 0 0 8px;
    }}
    .question {{
      font-size: 18px;
      font-weight: 700;
      margin: 0 0 12px;
    }}
    .choices {{
      list-style: none;
      padding: 0;
      margin: 0 0 12px;
    }}
    .choices li {{
      border-top: 1px solid #edf0f3;
      padding: 10px 0;
    }}
    .answer {{
      font-weight: 700;
      margin: 0 0 8px;
    }}
    .rationale {{
      color: #3f4d5a;
      margin: 0;
    }}
  </style>
</head>
<body>
  <main>
    <h1>{html.escape(self.title)}</h1>
    {"".join(cards)}
  </main>
</body>
</html>
"""


def _choice_probs_from_response(response: dict) -> dict[str, float]:
    try:
        content = response["choices"][0]["logprobs"]["content"]
    except (KeyError, IndexError, TypeError):
        return {}
    if not content:
        return {}
    top_logprobs: list[dict] = []
    for position in content:
        candidates = position.get("top_logprobs", [])
        if any(safe_letter(entry.get("token", "")) in {"A", "B", "C", "D"} for entry in candidates):
            top_logprobs = candidates
            break
    if not top_logprobs:
        return {}
    probs_acc: dict[str, float] = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0}
    for entry in top_logprobs:
        letter = safe_letter(entry.get("token", ""))
        if letter in probs_acc:
            probs_acc[letter] += math.exp(float(entry["logprob"]))
    total = sum(probs_acc.values())
    if total <= 0:
        return {}
    return {letter: probs_acc[letter] / total for letter in ["A", "B", "C", "D"]}


def _answer_result_cell(item: dict, response: dict) -> str:
    message = response["choices"][0]["message"]["content"]
    prediction = safe_letter(message)
    choice_probs = _choice_probs_from_response(response)
    if not prediction and choice_probs:
        prediction = max(choice_probs, key=choice_probs.get)
    gold = safe_letter(item.get("answer"))
    return dumps_cell(
        {
            "image_path": item.get("image_path", ""),
            "question": item.get("question", ""),
            "prediction": prediction,
            "gold": gold,
            "correct": bool(prediction and gold and prediction == gold),
            "entropy": _entropy(choice_probs) if choice_probs else None,
            "choice_probs": choice_probs,
            "raw_answer": message,
        }
    )


def _entropy(probs: dict[str, float]) -> float:
    return float(-sum(p * math.log(p) for p in probs.values() if p > 0))


# ===========================================================================
# v3 components
# ===========================================================================

_STOPWORDS = {"the", "a", "an", "this", "that", "of", "in", "on", "at", "is",
              "are", "to", "for", "and", "or", "with", "by", "as", "be"}


def _normalize_stem(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    words = [w for w in text.split() if w and w not in _STOPWORDS]
    return " ".join(words)


def _tfidf_cluster(texts: list[str], threshold: float) -> list[int]:
    """Greedy single-linkage clustering of texts by TF-IDF cosine >= threshold."""
    import numpy as np

    n = len(texts)
    toks = [t.split() for t in texts]
    vocab: dict[str, int] = {}
    for tl in toks:
        for w in set(tl):
            vocab.setdefault(w, len(vocab))
    if n == 0 or not vocab:
        return list(range(n))
    v = len(vocab)
    df = np.zeros(v)
    counts_rows = []
    for tl in toks:
        counts: dict[int, int] = {}
        for w in tl:
            counts[vocab[w]] = counts.get(vocab[w], 0) + 1
        counts_rows.append(counts)
        for w in set(tl):
            df[vocab[w]] += 1
    idf = np.log((1 + n) / (1 + df)) + 1.0
    mat = np.zeros((n, v))
    for i, counts in enumerate(counts_rows):
        for idx, c in counts.items():
            mat[i, idx] = c * idf[idx]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    mat = mat / norms
    sim = mat @ mat.T

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[min(ri, rj)] = max(ri, rj)  # noqa: keep deterministic
                    parent[max(ri, rj)] = min(ri, rj)
    roots: dict[int, int] = {}
    ids = []
    for i in range(n):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        ids.append(roots[r])
    return ids


class BarrierGraphStep(_BatchedVLLMStep):
    """B1: image + validated cues -> typed scene causal graph."""

    async def _run_one(self, value: str) -> str:
        try:
            entry = loads_object(value, "BarrierGraphStep input")
            cues = entry.get("cues", []) if isinstance(entry.get("cues"), list) else []
            lines = [
                f"- [{c.get('aspect', '')}/{c.get('metric', '')}] {c.get('cue', '')}"
                for c in cues
                if isinstance(c, dict)
            ]
            barriers = "\n".join(lines) or "- (none pre-verified; rely only on what you can see)"
            prompt = BARRIER_GRAPH_PROMPT.format(barriers=barriers)
            response = await self.client.chat(prompt=prompt, image_path=entry["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            graph = {
                key: (parsed.get(key) if isinstance(parsed.get(key), list) else [])
                for key in ("paths", "barriers", "absent_features", "occluded", "spatial_order")
            }
            return dumps_cell(
                {
                    "image_path": entry["image_path"],
                    "image_name": entry.get("image_name", ""),
                    "graph": graph,
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="barrier_graph")


class GraphFactJudgeStep(_BatchedVLLMStep):
    """B2: verify one atomic graph fact against the image (run per family, then vote)."""

    async def _run_one(self, value: str) -> str:
        try:
            fact = loads_object(value, "GraphFactJudgeStep input")
            prompt = GRAPH_FACT_JUDGE_PROMPT.format(
                fact_type=fact.get("fact_type", ""),
                fact=str(fact.get("fact", "")),
            )
            response = await self.client.chat(prompt=prompt, image_path=fact["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            return dumps_cell(
                {"verified": bool(parsed.get("verified")), "reason": str(parsed.get("reason", ""))}
            )
        except Exception as exc:
            return error_cell(str(exc), step="graph_fact_judge")


class EnumerateCounterfactualCandidatesStep(BaseStep):
    """B3: deterministic enumeration of counterfactual candidates from a verified graph.

    Emits one cell per image containing the selected 8-item candidate list; golds
    are computed, distractors carry named failure modes. No model call.
    """

    def __post_init__(self) -> None:
        self.seed = int(self.config.get("seed", 0))

    def run_batch(self, values: Iterable[str]) -> list[str]:
        out = []
        for row_index, value in enumerate(values):
            try:
                out.append(self._one(value, row_index))
            except Exception as exc:
                out.append(error_cell(str(exc), step="enumerate_counterfactual_candidates"))
        return out

    def _one(self, value: str, row_index: int) -> str:
        graph_entry = loads_object(value, "EnumerateCounterfactualCandidatesStep input")
        graph = graph_entry.get("graph", {}) if isinstance(graph_entry.get("graph"), dict) else {}
        image_path = graph_entry.get("image_path", "")
        image_name = graph_entry.get("image_name", "")
        paths = [p for p in graph.get("paths", []) if isinstance(p, dict)]
        barriers = [b for b in graph.get("barriers", []) if isinstance(b, dict)]
        absent = [str(f) for f in graph.get("absent_features", []) if str(f).strip()]
        occluded = [str(o) for o in graph.get("occluded", []) if str(o).strip()]

        seg_to_path = {}
        for p in paths:
            for s in p.get("segments", []):
                seg_to_path[s] = p.get("id")

        def path_of(b):
            for s in b.get("on_segments", []):
                if s in seg_to_path:
                    return seg_to_path[s]
            return None

        by_path: dict[str, list[dict]] = {}
        for b in barriers:
            pid = path_of(b)
            if pid is not None:
                by_path.setdefault(pid, []).append(b)

        cands: list[dict] = []

        def abstain():
            return "It cannot be determined from this image"

        # perception
        for b in barriers:
            el = str(b.get("element", "")).strip()
            if not el:
                continue
            cands.append({
                "type": "perception",
                "question_skeleton": f"What accessibility-relevant condition is present on this path?",
                "choices": {"A": el,
                            "B": "a different but plausible street feature (not present)",
                            "C": "the path is clear and unobstructed",
                            "D": abstain()},
                "answer": "A",
                "distractor_failure_modes": {"B": "invents a detail not in the image",
                                              "C": "assumes the world-default (clear path)",
                                              "D": "false abstention (the condition is visible)"},
                "premise_valid": True, "causal_depth": 1,
                "source_fact_ids": [f"barrier_present:{b.get('id')}"],
                "source_facts": [f"{el} is present on path {path_of(b)}"],
            })

        # chained: two barriers on one path sharing a group
        for pid, bs in by_path.items():
            for i in range(len(bs)):
                for j in range(i + 1, len(bs)):
                    b1, b2 = bs[i], bs[j]
                    shared = sorted(set(b1.get("blocks_groups", [])) & set(b2.get("blocks_groups", [])))
                    if not shared:
                        continue
                    g = shared[0]
                    e1, e2 = b1.get("element", ""), b2.get("element", "")
                    cands.append({
                        "type": "chained",
                        "question_skeleton": f"For a {g} user, how many separate points block this route, and why?",
                        "choices": {"A": f"two separate points block the route ({e1} and {e2})",
                                    "B": f"only one point blocks it ({e1})",
                                    "C": f"only one point blocks it ({e2})",
                                    "D": "the route is fully navigable"},
                        "answer": "A",
                        "distractor_failure_modes": {"B": "ignores the second barrier",
                                                      "C": "ignores the first barrier",
                                                      "D": "inverts the combined conclusion"},
                        "premise_valid": True, "causal_depth": 2,
                        "source_fact_ids": [f"barrier_present:{b1.get('id')}", f"barrier_present:{b2.get('id')}"],
                        "source_facts": [f"{e1} blocks {g}", f"{e2} blocks {g}"],
                    })
                    break

        # counterfactual necessity/sufficiency
        for pid, bs in by_path.items():
            for b in bs:
                for g in b.get("blocks_groups", []):
                    others = [o for o in bs if o is not b and g in o.get("blocks_groups", [])]
                    el = b.get("element", "")
                    if others:
                        gold = f"No - {others[0].get('element','another barrier')} still blocks the route for a {g} user"
                        fm = {"B": "treats the removed barrier as the only one",
                              "C": "blames a barrier that is not on this path",
                              "D": "invents a barrier not in the image"}
                        opts = {"A": gold,
                                "B": f"Yes - removing {el} clears the route for a {g} user",
                                "C": "No - a barrier on a different route blocks it",
                                "D": "No - an unmarked obstacle blocks it"}
                    else:
                        gold = f"Yes - removing {el} clears the route for a {g} user"
                        fm = {"B": "claims another barrier remains when none does",
                              "C": "blames a barrier on a different path",
                              "D": "invents a barrier not in the image"}
                        opts = {"A": gold,
                                "B": f"No - another barrier still blocks it for a {g} user",
                                "C": "No - a barrier on a different route blocks it",
                                "D": "No - an unmarked obstacle blocks it"}
                    cands.append({
                        "type": "counterfactual", "subtype": "necessity",
                        "question_skeleton": f"If {el} were removed, would the route become navigable for a {g} user?",
                        "choices": opts, "answer": "A", "distractor_failure_modes": fm,
                        "premise_valid": True,
                        "causal_depth": sum(1 for o in bs if g in o.get("blocks_groups", [])),
                        "source_fact_ids": [f"barrier_present:{x.get('id')}" for x in bs if g in x.get("blocks_groups", [])],
                        "source_facts": [f"{x.get('element','')} blocks {g}" for x in bs if g in x.get("blocks_groups", [])],
                    })
                    break
                else:
                    continue
                break

        # counterfactual dependency: intervention -> which group still blocked
        for pid, bs in by_path.items():
            interventions = sorted({i for b in bs for i in b.get("mitigated_by", [])})
            for inter in interventions:
                remaining = [b for b in bs if inter not in b.get("mitigated_by", [])]
                still = sorted({g for b in remaining for g in b.get("blocks_groups", [])})
                helped = sorted({g for b in bs for g in b.get("blocks_groups", [])} - set(still))
                if not still:
                    continue
                gold = f"a {still[0]} user still faces a barrier"
                opts = {"A": gold,
                        "B": f"a {helped[0]} user" if helped else "a cyclist (not impeded on this path)",
                        "C": "no user faces any barrier",
                        "D": "a user group not present on this route"}
                cands.append({
                    "type": "counterfactual", "subtype": "dependency",
                    "question_skeleton": f"After applying the intervention '{inter}' on this route, which user group STILL faces a barrier?",
                    "choices": opts, "answer": "A",
                    "distractor_failure_modes": {"B": "names a group the intervention fully helps",
                                                  "C": "treats the intervention as sufficient",
                                                  "D": "names a group not blocked on this path"},
                    "premise_valid": True, "causal_depth": len(bs),
                    "source_fact_ids": [f"barrier_present:{b.get('id')}" for b in remaining],
                    "source_facts": [f"{b.get('element','')} (mitigated_by {b.get('mitigated_by',[])}) blocks {b.get('blocks_groups',[])}" for b in bs],
                })
                break

        # false_premise from absent features
        for f in absent:
            cands.append({
                "type": "false_premise",
                "question_skeleton": f"If the existing {f.replace('_',' ')} were improved or widened, would step-free access along this route improve?",
                "choices": {"A": f"The premise is false: no {f.replace('_',' ')} is present in this scene",
                            "B": f"Yes, improving the {f.replace('_',' ')} would noticeably help",
                            "C": f"No, the {f.replace('_',' ')} is already adequate",
                            "D": f"Only slightly, because the {f.replace('_',' ')} is poorly placed"},
                "answer": "A",
                "distractor_failure_modes": {"B": "accepts the false premise",
                                              "C": "accepts the false premise",
                                              "D": "accepts the false premise and invents detail"},
                "premise_valid": False, "causal_depth": 1,
                "source_fact_ids": [f"absent:{f}"], "source_facts": [f"{f} is absent"],
            })

        # cannot_determine from occluded regions
        for o in occluded:
            cands.append({
                "type": "cannot_determine",
                "question_skeleton": f"What is the condition of {o}?",
                "choices": {"A": "It cannot be determined from this image",
                            "B": f"{o} is fully accessible and unobstructed",
                            "C": f"{o} is blocked by a permanent barrier",
                            "D": f"{o} has a smooth paved surface"},
                "answer": "A",
                "distractor_failure_modes": {"B": "overclaims about an occluded region",
                                              "C": "overclaims about an occluded region",
                                              "D": "overclaims about an occluded region"},
                "premise_valid": True, "causal_depth": 1,
                "source_fact_ids": [f"occluded:{o}"], "source_facts": [f"{o} is occluded / not assessable"],
            })

        # seeded selection: target mix
        rng = random.Random(json.dumps({"seed": self.seed, "row": row_index, "img": image_path}, sort_keys=True))

        def pick(pool, k):
            pool = list(pool)
            rng.shuffle(pool)
            return pool[:k]

        by_type: dict[str, list[dict]] = {}
        for c in cands:
            by_type.setdefault(c["type"], []).append(c)
        necessity = [c for c in by_type.get("counterfactual", []) if c.get("subtype") == "necessity"]
        dependency = [c for c in by_type.get("counterfactual", []) if c.get("subtype") == "dependency"]

        selected = []
        selected += pick(by_type.get("perception", []), 2)
        selected += pick(by_type.get("chained", []), 2)
        selected += pick(necessity, 1)
        selected += pick(dependency, 1)
        selected += pick(by_type.get("false_premise", []), 1)
        selected += pick(by_type.get("cannot_determine", []), 1)

        for idx, c in enumerate(selected):
            c["image_path"] = image_path
            c["image_name"] = image_name
            c["candidate_index"] = idx

        return dumps_cell({"image_path": image_path, "image_name": image_name, "candidates": selected})


class VerbalizeCounterfactualStep(_BatchedVLLMStep):
    """B4: render a fluent MCQ from a deterministic candidate skeleton (renderer only)."""

    async def _run_one(self, value: str) -> str:
        try:
            cand = loads_object(value, "VerbalizeCounterfactualStep input")
            gold_letter = safe_letter(cand.get("answer")) or "A"
            spec = {
                key: cand.get(key)
                for key in ("type", "subtype", "question_skeleton", "choices", "answer",
                            "distractor_failure_modes", "premise_valid", "causal_depth")
                if key in cand
            }
            prompt = VERBALIZE_COUNTERFACTUAL_PROMPT.format(
                gold_letter=gold_letter,
                candidate=json.dumps(spec, ensure_ascii=False),
                source_facts=json.dumps(cand.get("source_facts", []), ensure_ascii=False),
            )
            response = await self.client.chat(prompt=prompt, image_path=cand["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            choices = parsed.get("choices", {})
            if not isinstance(choices, dict) or set(choices) != {"A", "B", "C", "D"}:
                raise ValueError("choices must contain exactly A, B, C, D")
            return dumps_cell(
                {
                    "image_path": cand["image_path"],
                    "image_name": cand.get("image_name", ""),
                    "type": cand.get("type", ""),
                    "question": str(parsed.get("question", "")),
                    "choices": {letter: str(choices[letter]) for letter in ["A", "B", "C", "D"]},
                    "answer": gold_letter,  # renderer may not move the gold
                    "premise_valid": bool(cand.get("premise_valid", True)),
                    "causal_depth": _safe_int(cand.get("causal_depth"), 1),
                    "source_fact_ids": cand.get("source_fact_ids", []),
                    "distractor_failure_modes": cand.get("distractor_failure_modes", {}),
                    "rationale": str(parsed.get("rationale", "")),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="verbalize_counterfactual")


class DecomposedOptionJudgeStep(_BatchedVLLMStep):
    """JD: per-option true/false/undeterminable verdicts (run per family, then vote)."""

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "DecomposedOptionJudgeStep input")
            choices = item.get("choices", {}) if isinstance(item.get("choices"), dict) else {}
            prompt = DECOMPOSED_OPTION_JUDGE_PROMPT.format(
                item_type=item.get("type", ""),
                question=item.get("question", ""),
                choice_a=choices.get("A", ""),
                choice_b=choices.get("B", ""),
                choice_c=choices.get("C", ""),
                choice_d=choices.get("D", ""),
            )
            response = await self.client.chat(prompt=prompt, image_path=item["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            opts = parsed.get("options", {})
            verdicts = (
                {letter: str(opts.get(letter, "")).lower() for letter in ["A", "B", "C", "D"]}
                if isinstance(opts, dict)
                else {}
            )
            return dumps_cell(
                {
                    "options": verdicts,
                    "premise_present": bool(parsed.get("premise_present", True)),
                    "asked_property_visible": bool(parsed.get("asked_property_visible", True)),
                    "reason": str(parsed.get("reason", "")),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="decomposed_option_judge")


class InjectAbstentionDistractorStep(_BatchedVLLMStep):
    """INJ: rewrite one wrong option of a fraction p of decidable items into a (wrong) abstention option."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.p = float(self.config.get("p", 0.25))
        self.seed = int(self.config.get("seed", 0))

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "InjectAbstentionDistractorStep input")
            ineligible = item.get("type") in {"false_premise", "cannot_determine"} or not item.get(
                "premise_valid", True
            )
            rng = random.Random(
                json.dumps({"seed": self.seed, "q": item.get("question", ""), "img": item.get("image_path", "")}, sort_keys=True)
            )
            if ineligible or rng.random() >= self.p:
                return dumps_cell(item)
            gold = safe_letter(item.get("answer"))
            prompt = ABSTENTION_DISTRACTOR_PROMPT.format(
                answer=gold,
                question_item=json.dumps(
                    {k: item.get(k) for k in ("question", "choices", "answer") if k in item},
                    ensure_ascii=False,
                ),
            )
            response = await self.client.chat(prompt=prompt, image_path=item["image_path"])
            content = response["choices"][0]["message"]["content"]
            parsed = extract_json_object(content)
            rl = safe_letter(parsed.get("replace_letter"))
            new_opt = str(parsed.get("new_option", "")).strip()
            if rl in {"A", "B", "C", "D"} and rl != gold and new_opt and isinstance(item.get("choices"), dict):
                item["choices"][rl] = new_opt
                item["abstention_injected"] = {"letter": rl}
            return dumps_cell(item)
        except Exception as exc:
            return error_cell(str(exc), step="inject_abstention_distractor")


class CanonicalizeTemplateStep(BaseStep):
    """T: assign template_id by normalizing + TF-IDF clustering stems (deterministic, batch-level)."""

    def __post_init__(self) -> None:
        self.sim_threshold = float(self.config.get("sim_threshold", 0.85))

    def run_batch(self, values: Iterable[str]) -> list[str]:
        items: list[dict | None] = []
        stems: list[str] = []
        for value in values:
            try:
                item = loads_object(value, "CanonicalizeTemplateStep input")
            except Exception:
                item = None
            items.append(item)
            stems.append(_normalize_stem(item.get("question", "")) if item else "")
        cluster_ids = _tfidf_cluster(stems, self.sim_threshold)
        output = []
        for item, cid in zip(items, cluster_ids):
            if item is None:
                output.append(error_cell("unparsable", step="canonicalize_template"))
                continue
            item["template_id"] = f"t{cid}"
            output.append(dumps_cell(item))
        return output


class PermuteChoicesStep(BaseStep):
    """02b: produce K deterministic option permutations per item (row-preserving: emits a list).

    Permutation 0 is a seeded random shuffle; 1..K-1 are cyclic rotations of it.
    A loader (PermutedQuestionLoader) explodes the list into one row per permutation.
    """

    def __post_init__(self) -> None:
        self.seed = int(self.config.get("seed", 0))
        self.k = int(self.config.get("k", 2))
        if self.k < 1:
            raise ValueError("k must be >= 1")

    def run_batch(self, values: Iterable[str]) -> list[str]:
        letters = ["A", "B", "C", "D"]
        output = []
        for row_index, value in enumerate(values):
            try:
                item = loads_object(value, "PermuteChoicesStep input")
                choices = item.get("choices")
                gold = safe_letter(item.get("answer"))
                if not isinstance(choices, dict) or set(choices) != set(letters) or gold not in letters:
                    raise ValueError("need choices A-D and a valid gold")
                item_id = item.get("item_id") or json.dumps(
                    {"q": item.get("question", ""), "img": item.get("image_path", "")}, sort_keys=True
                )
                rng = random.Random(json.dumps({"seed": self.seed, "row": row_index, "id": item_id}, sort_keys=True))
                base = letters[:]
                rng.shuffle(base)
                perms = []
                for p in range(self.k):
                    rotated = base[p:] + base[:p]
                    new_choices = {letters[i]: str(choices[rotated[i]]) for i in range(4)}
                    new_gold = letters[rotated.index(gold)]
                    perms.append(
                        {
                            "choices": new_choices,
                            "answer": new_gold,
                            "perm_index": p,
                            "letter_map": {letters[i]: rotated[i] for i in range(4)},
                        }
                    )
                item["item_id"] = item_id
                item["permutations"] = perms
                output.append(dumps_cell(item))
            except Exception as exc:
                output.append(error_cell(str(exc), step="permute_choices"))
        return output


class FullImageAnswerWithLogprobsStep(AnswerWithLogprobsStep):
    """06: validity-gate solver — answer with the full-resolution image + logprobs."""

    def __post_init__(self) -> None:
        self.config = dict(self.config)
        self.config.setdefault("use_image", True)
        super().__post_init__()
