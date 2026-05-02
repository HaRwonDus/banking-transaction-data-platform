from app.services.local_inference_service import extract_json_array, extract_json_object


def test_extract_json_object_parses_embedded_json():
    payload = extract_json_object('prefix {"status":"matched","risk":"low"} suffix')

    assert payload is not None
    assert payload["status"] == "matched"


def test_extract_json_array_parses_embedded_json():
    payload = extract_json_array('noise [{"scenario":"exact"},{"scenario":"duplicate"}] tail')

    assert payload is not None
    assert len(payload) == 2
