from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

from .text_features import clean_generation


@dataclass
class GenerationConfig:
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9


class QwenTextRunner:
    def __init__(self, model_path: str, torch_dtype: str = "bfloat16") -> None:
        dtype = torch.bfloat16 if torch_dtype == "bfloat16" else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            local_files_only=True,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        config: GenerationConfig | None = None,
    ) -> str:
        config = config or GenerationConfig()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.temperature > 0,
                temperature=config.temperature,
                top_p=config.top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs.input_ids.shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def chat_batch(
        self,
        system_prompts: list[str],
        user_prompts: list[str],
        config: GenerationConfig | None = None,
    ) -> list[str]:
        if len(system_prompts) != len(user_prompts):
            raise ValueError("system_prompts and user_prompts must have same length")
        if not system_prompts:
            return []
        config = config or GenerationConfig()
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        prompts = []
        for system_prompt, user_prompt in zip(system_prompts, user_prompts):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            prompts.append(
                self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=8192,
        ).to(self.model.device)
        input_length = inputs.input_ids.shape[1]
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=config.max_new_tokens,
                do_sample=config.temperature > 0,
                temperature=config.temperature,
                top_p=config.top_p,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return [
            self.tokenizer.decode(row[input_length:], skip_special_tokens=True).strip()
            for row in output
        ]

    def judge_machine_index(self, prompt: str, text_a: str, text_b: str) -> int | None:
        system_prompt = (
            "You are a careful evaluator for AI-generated text detection. "
            "Given two answers to the same prompt, decide which answer is more "
            "likely written by an AI system. Return only A or B."
        )
        user_prompt = (
            f"Prompt:\n{prompt}\n\n"
            f"Answer A:\n{text_a}\n\n"
            f"Answer B:\n{text_b}\n\n"
            "Which answer is more likely AI-generated? Return only A or B."
        )
        raw = self.chat(
            system_prompt,
            user_prompt,
            GenerationConfig(max_new_tokens=8, temperature=0.0, top_p=1.0),
        )
        match = re.search(r"\b([AB])\b", raw.upper())
        if not match:
            return None
        return 0 if match.group(1) == "A" else 1

    def rewrite(self, prompt: str, text: str, variant: int = 0) -> str:
        style = self._rewrite_style(variant)
        system_prompt, user_prompt = self._rewrite_prompts(prompt, text, style)
        raw = self.chat(
            system_prompt,
            user_prompt,
            GenerationConfig(max_new_tokens=768, temperature=0.72, top_p=0.9),
        )
        return clean_generation(raw)

    def rewrite_batch(
        self,
        prompts: list[str],
        texts: list[str],
        variant: int = 0,
        max_new_tokens: int = 768,
    ) -> list[str]:
        style = self._rewrite_style(variant)
        system_prompts = []
        user_prompts = []
        for prompt, text in zip(prompts, texts):
            system_prompt, user_prompt = self._rewrite_prompts(prompt, text, style)
            system_prompts.append(system_prompt)
            user_prompts.append(user_prompt)
        raw_outputs = self.chat_batch(
            system_prompts,
            user_prompts,
            GenerationConfig(
                max_new_tokens=max_new_tokens,
                temperature=0.72,
                top_p=0.9,
            ),
        )
        return [clean_generation(raw) for raw in raw_outputs]

    def _rewrite_style(self, variant: int) -> str:
        styles = [
            (
                "Rewrite the answer so it sounds naturally human-written. "
                "Keep the meaning, facts, language, and approximate length. "
                "Avoid boilerplate, obvious AI phrasing, and markdown."
            ),
            (
                "Paraphrase the answer with a more casual human rhythm. "
                "Change sentence order where natural, but preserve all key facts. "
                "Do not add explanations or comments."
            ),
            (
                "Make the answer less polished and less template-like while keeping "
                "it correct and readable. Preserve the original language."
            ),
            (
                "Rewrite with varied sentence structure and natural transitions. "
                "Keep named entities, numbers, and technical terms unchanged."
            ),
        ]
        return styles[variant % len(styles)]

    def _rewrite_prompts(self, prompt: str, text: str, style: str) -> tuple[str, str]:
        system_prompt = (
            "You are a multilingual rewriting assistant. You only output the "
            "rewritten text, with no quotes, no labels, and no extra explanation."
        )
        user_prompt = (
            f"Task prompt:\n{prompt}\n\n"
            f"Original answer:\n{text}\n\n"
            f"Instruction:\n{style}\n\n"
            "Output only the rewritten answer."
        )
        return system_prompt, user_prompt
