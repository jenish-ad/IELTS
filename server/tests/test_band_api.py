from unittest import mock

URL = "/api/band/predict"
PREDICT = "app.services.band.band.analyze"

RESULT = {
    "band": 6.5, "band_raw": 6.41, "baseline": 6.45,
    "criteria": {"fluency": -0.1, "pronunciation": 0.05, "vocabulary": 0.01, "grammar": 0.0},
    "features": {"mean_length_of_run": 7.0, "pron_total": None},
    "contributions": {"mean_length_of_run": -0.1, "pron_total": 0.05},
    "reliable": True, "warnings": [],
}


def answer():
    return {
        "seconds": 35.2,
        "text": "I live in Kathmandu.",
        "pronunciation": {"score": 70, "scores": {"total": 70, "accuracy": 72, "fluency": 68, "prosodic": 66},
                          "words": [{"word": "I", "unclear": False, "confidence": 0.1}], "mode": "free"},
        "fluency": {"score": 0.5, "features": {"mean_length_of_run": 7.0, "part2_coverage": None}},
        "language": {"vocabulary": {"score": 6, "feedback": "..."}, "grammar": {"score": 5}, "model": "x"},
    }


def test_predict_passes_the_answers_on(client):
    with mock.patch(PREDICT, return_value=RESULT) as analyze:
        response = client.post(URL, json={"answers": [answer(), answer()]})
    assert response.status_code == 200, response.text
    assert response.json()["band"] == 6.5
    answers = analyze.call_args.args[0]
    assert len(answers) == 2
    assert answers[0]["pronunciation"]["scores"]["total"] == 70
    assert answers[0]["pronunciation"]["words"] == [{"unclear": False}]  # extra fields dropped
    assert answers[0]["language"]["vocabulary"] == {"score": 6.0}


def test_missing_results_are_allowed(client):
    with mock.patch(PREDICT, return_value=RESULT) as analyze:
        response = client.post(URL, json={"answers": [{"seconds": 20, "text": "hello"}]})
    assert response.status_code == 200, response.text
    assert analyze.call_args.args[0][0]["pronunciation"] is None


def test_no_answers_is_a_422(client):
    assert client.post(URL, json={"answers": []}).status_code == 422


def test_untrained_model_is_a_503(client):
    with mock.patch(PREDICT, side_effect=FileNotFoundError("no model")):
        response = client.post(URL, json={"answers": [answer()]})
    assert response.status_code == 503


def test_failure_is_a_500(client):
    with mock.patch(PREDICT, side_effect=RuntimeError("boom")):
        response = client.post(URL, json={"answers": [answer()]})
    assert response.status_code == 500
