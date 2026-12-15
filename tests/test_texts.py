"""The translated texts cover the same things as the nodes, in every language."""

import json
import os

import pytest

if not os.environ.get("COMFYUI_PATH"):
    pytest.skip("COMFYUI_PATH is not set", allow_module_level=True)

from test_comfy import ROOT, nodes

LANGUAGES = ("en", "ja", "zh", "zh-TW")


def read(*parts):
    with open(os.path.join(ROOT, *parts), encoding="utf-8") as file:
        return json.load(file)


def test_every_slider_has_a_description_in_every_language():
    data = read("web", "js", "layer_help.json")
    assert set(data) == set(LANGUAGES)
    for language in LANGUAGES:
        assert list(data[language]["layers"]) == nodes.GROUPS, language
        assert data[language]["note"] and all(data[language]["layers"].values())


def shown_by_comfyui(node):
    """The tooltips and description of a node's English definition."""
    specs = node.INPUT_TYPES()["required"]
    inputs = {name: {"tooltip": spec[1]["tooltip"]} for name, spec in specs.items() if name not in nodes.GROUPS}
    shown = {"description": node.DESCRIPTION, "inputs": inputs}
    if node.RETURN_TYPES:
        shown["outputs"] = {str(i): {"tooltip": text} for i, text in enumerate(node.OUTPUT_TOOLTIPS)}
    return shown


@pytest.mark.parametrize("language", LANGUAGES)
def test_node_translations(language):
    translated = read("locales", language, "nodeDefs.json")
    assert set(translated) == set(nodes.NODE_CLASS_MAPPINGS)
    for name, node in nodes.NODE_CLASS_MAPPINGS.items():
        english = shown_by_comfyui(node)
        if language == "en":
            assert translated[name] == english
        assert set(translated[name]) == set(english)
        assert set(translated[name]["inputs"]) == set(english["inputs"])
    # the sliders are explained by the panel only: a second, built-in tooltip would cover it
    assert not any(
        "tooltip" in spec[1]
        for name, spec in nodes.ModelMergeAnima.INPUT_TYPES()["required"].items()
        if name in nodes.GROUPS
    )
