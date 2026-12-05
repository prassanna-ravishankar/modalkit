"""Settings-source contracts, including pydantic-settings 2.15 root matching."""

import os
from copy import deepcopy

import pytest
import yaml
from pydantic import ValidationError

from modalkit.settings import Settings


@pytest.fixture
def source_files(monkeypatch, tmp_path):
    # Isolate source resolution from the developer's environment and working directory.
    for key in tuple(os.environ):
        if key.upper().startswith("MODALKIT_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    monkeypatch.setitem(Settings.model_config, "secrets_dir", secrets)
    data = {
        "app_settings": {
            "app_prefix": "earlier",
            "build_config": {"image": "test", "tag": "test"},
            "deployment_config": {},
            "batch_config": {"max_batch_size": 1, "wait_ms": 0},
        },
        "model_settings": {
            "local_model_repository_folder": str(tmp_path),
            "model_entries": {},
            "common": {},
        },
    }
    earlier, later = tmp_path / "earlier.yaml", tmp_path / "later.yaml"
    earlier.write_text(yaml.safe_dump(data))
    later.write_text("{}")
    monkeypatch.setenv("MODALKIT_CONFIG", f"{earlier},{later}")
    return data, earlier, later


@pytest.mark.parametrize("root", ["app_settings", "ApP_SeTtInGs"])
def test_source_precedence_with_root_matching(source_files, monkeypatch, root):
    data, _, later = source_files
    assert Settings().app_settings.app_prefix == "earlier"
    later.write_text(yaml.safe_dump({root: {"app_prefix": "later"}}))
    assert Settings().app_settings.app_prefix == "later"
    monkeypatch.setenv("MODALKIT_APP_SETTINGS__APP_PREFIX", "environment")
    assert Settings().app_settings.app_prefix == "environment"
    initial = deepcopy(data["app_settings"])
    initial["app_prefix"] = "initial"
    assert Settings(**{root: initial}).app_settings.app_prefix == "initial"


@pytest.mark.parametrize("source", ["init", "yaml"])
@pytest.mark.parametrize("keys", [("app_settings", "APP_SETTINGS"), ("APP_SETTINGS", "app_settings")])
def test_case_colliding_roots_use_first_provided_value(source_files, source, keys):
    data, earlier, _ = source_files
    first, second = deepcopy(data["app_settings"]), deepcopy(data["app_settings"])
    first["app_prefix"], second["app_prefix"] = "first", "second"
    roots = {keys[0]: first, keys[1]: second}
    if source == "yaml":
        earlier.write_text(yaml.safe_dump({**roots, "model_settings": data["model_settings"]}, sort_keys=False))
        settings = Settings()
    else:
        settings = Settings(**roots)
    # Upstream 2.15 intentionally consumes other case matches instead of treating them as extras.
    assert settings.app_settings.app_prefix == "first"


@pytest.mark.parametrize("source", ["init", "yaml"])
def test_nested_field_names_remain_case_sensitive(source_files, source):
    data, earlier, _ = source_files
    nested = data["app_settings"]
    nested["APP_PREFIX"] = nested.pop("app_prefix")
    if source == "yaml":
        earlier.write_text(yaml.safe_dump(data))
        kwargs = {}
    else:
        kwargs = {"app_settings": nested}
    with pytest.raises(ValidationError) as caught:
        Settings(**kwargs)
    errors = {(error["loc"], error["type"]) for error in caught.value.errors()}
    assert (("app_settings", "APP_PREFIX"), "extra_forbidden") in errors
