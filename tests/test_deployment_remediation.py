from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def compose() -> dict:
    return yaml.safe_load((ROOT / "compose.vps.yaml").read_text(encoding="utf-8"))


def test_ui_does_not_load_whole_private_env_file() -> None:
    services = compose()["services"]

    assert services["api"]["env_file"] == [".env.vps"]
    assert "env_file" not in services["ui"]
    assert set(services["ui"]["environment"]) == {
        "DOCSQA_API_BASE",
        "DOCSQA_UI_HOST",
        "DOCSQA_UI_USERNAME",
        "DOCSQA_UI_ADMIN_TOKEN",
        "DOCSQA_ADMIN_TOKEN",
    }


def test_both_services_require_explicit_image_selection() -> None:
    services = compose()["services"]

    for name in ("api", "ui"):
        assert ":?" in services[name]["image"], name


def test_render_template_does_not_carry_a_default_deployment_approval() -> None:
    document = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    env = {
        item["key"]: item for item in document["services"][0]["envVars"]
    }

    approval = env["RUNTIME_DEPLOYMENT_APPROVED"]
    assert approval.get("sync") is False
    assert "value" not in approval
