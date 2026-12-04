import yaml


def test_expert_ontology_yaml_replaces_old_streetscape_ids():
    with open("data/expert_ontology_aspects.yaml") as f:
        raw = yaml.safe_load(f)

    aspects = raw["aspects"]
    ids = {aspect["id"] for aspect in aspects}

    assert "pathway_infrastructure" in ids
    assert "vehicular_infrastructure" in ids
    assert "building_interface" in ids
    assert "transportation_infrastructure" in ids
    assert len(aspects) >= 20

    with open("data/streetscape_aspects.yaml") as f:
        old_raw = yaml.safe_load(f)
    old_ids = {aspect["id"] for aspect in old_raw["aspects"]}
    assert ids.isdisjoint(old_ids)
