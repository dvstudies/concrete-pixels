import json

from urban_pipeline.steps import RankImagesSwissTournamentStep


class _ReverseRankClient:
    """Always ranks the presented images in reverse presentation order."""

    def __init__(self):
        self.calls = []

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        n = len(kwargs["image_paths"])
        ranking = list(range(n, 0, -1))
        return {"choices": [{"message": {"content": json.dumps({"ranking": ranking, "reason": "test"})}}]}

    async def aclose(self):
        pass


def _make_step(**overrides):
    config = {
        "group_size": 4,
        "n_rounds": 2,
        "top_k": 3,
        "thinking_budget": 100,
    }
    config.update(overrides)
    step = RankImagesSwissTournamentStep(
        api_base_url="fake://vllm",
        model="nvidia/Qwen3.5-122B-A10B-NVFP4",
        n_retries=1,
        config=config,
    )
    step.client = _ReverseRankClient()
    return step


def _image_rows(n):
    return [json.dumps({"image_path": f"/tmp/img_{i}.jpg", "image_name": f"img_{i}.jpg"}) for i in range(n)]


def test_tournament_preserves_rows_and_marks_top_k():
    step = _make_step()
    rows = step.run_batch(_image_rows(8))
    assert len(rows) == 8
    parsed = [json.loads(r) for r in rows]
    assert sum(p["advanced"] for p in parsed) == 3
    ranks = sorted(p["final_rank"] for p in parsed)
    assert ranks == list(range(1, 9))
    advanced_ranks = {p["final_rank"] for p in parsed if p["advanced"]}
    assert advanced_ranks == {1, 2, 3}


def test_each_call_sees_full_group_of_images_together():
    step = _make_step()
    step.run_batch(_image_rows(8))
    # 2 groups x 2 rounds, every call carries 4 images in one prompt
    assert len(step.client.calls) == 4
    assert all(len(c["image_paths"]) == 4 for c in step.client.calls)
    prompt = step.client.calls[0]["prompt"]
    assert "Photo 1" in prompt and "4" in prompt
    assert "100" in prompt  # thinking budget surfaced in the prompt


def test_lone_trailing_image_merges_into_previous_group():
    step = _make_step(n_rounds=1)
    rows = step.run_batch(_image_rows(5))
    assert len(rows) == 5
    # one group of 4 + lone trailing image merged -> a single group of 5
    assert len(step.client.calls) == 1
    assert len(step.client.calls[0]["image_paths"]) == 5


def test_invalid_ranking_falls_back_to_presentation_order():
    class _BadClient(_ReverseRankClient):
        async def chat(self, **kwargs):
            await super().chat(**kwargs)
            return {"choices": [{"message": {"content": '{"ranking": [1, 1, 2, 9]}'}}]}

    step = _make_step(n_rounds=1)
    step.client = _BadClient()
    rows = step.run_batch(_image_rows(4))
    parsed = [json.loads(r) for r in rows]
    # fallback keeps presentation order: first presented image wins the group
    assert parsed[0]["final_rank"] == 1
    assert all(r["rounds"][0]["error"] for r in parsed)
