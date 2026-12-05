import json

from urban_pipeline.steps import GenerateRawAccessibilityMcqaStep


class _CaptureClient:
    def __init__(self):
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": "Q1: raw model output\nA) one"}}]}

    async def aclose(self):
        pass


def test_generate_raw_accessibility_mcqa_returns_model_text_unchanged():
    step = GenerateRawAccessibilityMcqaStep(
        api_base_url="fake://vllm",
        model="nvidia/Qwen3.5-122B-A10B-NVFP4",
        n_retries=1,
        config={},
    )
    capture = _CaptureClient()
    step.client = capture

    result = step.run_batch(
        [
            json.dumps(
                {
                    "image_path": "/tmp/street.jpg",
                    "image_name": "street.jpg",
                }
            )
        ]
    )

    assert result == ["Q1: raw model output\nA) one"]
    assert capture.calls[0]["image_path"] == "/tmp/street.jpg"
    prompt = capture.calls[0]["prompt"]
    assert "You are an expert in benchmarking vision-language models" in prompt
    assert "2 perception items" in prompt
    assert "1 false‑premise counterfactual" in prompt
    assert "Now generate these 8 questions for the attached image." in prompt


def test_v5s_fans_out_one_call_per_slot():
    from urban_pipeline.prompts import V5_SINGLE_SLOTS, build_v5_single_prompts

    prompts = build_v5_single_prompts()
    assert len(prompts) == 12
    assert "**route**" in prompts[0] and "DERIVE" in prompts[0]
    assert "second route item" in prompts[1] and "GIVEN" in prompts[1]
    assert "cannot-determine" in prompts[11]
    # each slot prompt embeds only its own type section
    assert "**1 false-premise item" in prompts[10]
    assert "**2 chained items" not in prompts[10]

    class _SlotClient:
        def __init__(self):
            self.calls = []

        async def chat(self, prompt="", image_path=None, **kwargs):
            self.calls.append(prompt)
            n = prompt.split("Q", 1)[0]  # not used; emit slot-numbered item
            import re
            m = re.search(r"item number (\d+), of type \*\*([a-z-]+)\*\*, in \*\*(DERIVE|GIVEN)\*\*", prompt)
            return {
                "choices": [
                    {
                        "message": {
                            "content": f"Q{m.group(1)} [{m.group(2)}, {m.group(3)}]: stem?\nA) a\nB) b\nC) c\nD) d\nCorrect: A\nGrounding: x\nCertainty: 95\nDecidability: d.\nDistractor failure modes: [B: f, C: f, D: f]"
                        }
                    }
                ]
            }

        async def aclose(self):
            pass

    step = GenerateRawAccessibilityMcqaStep(
        api_base_url="fake://vllm",
        model="m",
        n_retries=1,
        config={"prompt_variant": "v5s", "thinking_budget": 500},
    )
    client = _SlotClient()
    step.client = client
    out = step.run_batch([json.dumps({"image_path": "/tmp/img.jpg", "image_name": "img.jpg"})])[0]
    assert len(client.calls) == 12
    assert all("roughly 500 tokens" in p for p in client.calls)
    # reassembled text parses as 7 items with slot numbering preserved
    import re
    items = re.findall(r"Q(\d+)\s*\[([a-z-]+),\s*(DERIVE|GIVEN)\]", out)
    assert [int(n) for n, _, _ in items] == list(range(1, 13))
    assert [t for _, t, _ in items] == [s[0] for s in V5_SINGLE_SLOTS]
