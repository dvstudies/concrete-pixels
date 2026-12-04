import json

from urban_pipeline.steps import QuestionHtmlReportStep


def test_question_html_report_writes_image_question_and_choices(tmp_path):
    image_path = tmp_path / "street.jpg"
    image_path.write_bytes(b"fake image bytes")
    report_path = tmp_path / "review" / "questions.html"

    item = {
        "image_path": str(image_path),
        "aspect": "Street pavement",
        "question": "What material is visible on the road?",
        "choices": {
            "A": "Loose gravel",
            "B": "Smooth asphalt",
            "C": "Concrete slabs",
            "D": "Cobblestones",
        },
        "answer": "B",
        "rationale": "The road surface is dark and smooth.",
    }
    step = QuestionHtmlReportStep(
        api_base_url="fake://vllm",
        model="identity",
        n_retries=1,
        config={"output_html": str(report_path), "title": "Question Review"},
    )

    output = step.run_batch([json.dumps(item)])

    assert output == [str(report_path)]
    html = report_path.read_text()
    assert "Question Review" in html
    assert "What material is visible on the road?" in html
    assert "A. Loose gravel" in html
    assert "B. Smooth asphalt" in html
    assert "C. Concrete slabs" in html
    assert "D. Cobblestones" in html
    assert "Correct answer: B" in html
    assert "questions_assets/street.jpg" in html
    assert (tmp_path / "review" / "questions_assets" / "street.jpg").read_bytes() == b"fake image bytes"
