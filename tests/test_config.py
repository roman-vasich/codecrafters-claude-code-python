from core.config import LogSettings, Settings


def test_settings_loads_generic_values_from_environment(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/api")
    monkeypatch.setenv("BASE_MODEL", "example-model")

    settings = Settings(_env_file=None, log_settings=LogSettings())

    assert settings.api_key.get_secret_value() == "test-key"
    assert settings.base_url == "https://example.com/api"
    assert settings.base_model == "example-model"


def test_settings_loads_openrouter_values_from_environment(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("BASE_URL", raising=False)
    monkeypatch.delenv("BASE_MODEL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://example.com/api")
    monkeypatch.setenv("OPENROUTER_BASE_MODEL", "example-model")

    settings = Settings(_env_file=None, log_settings=LogSettings())

    assert settings.api_key.get_secret_value() == "test-key"
    assert settings.base_url == "https://example.com/api"
    assert settings.base_model == "example-model"


def test_settings_loads_log_settings_from_environment(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setenv("BASE_URL", "https://example.com/api")
    monkeypatch.setenv("BASE_MODEL", "example-model")
    monkeypatch.delenv("LOG_SETTINGS", raising=False)
    # The LOG_ prefix is applied to the full field names.
    monkeypatch.setenv("LOG_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("LOG_LOG_FORMAT", "json")

    settings = Settings(_env_file=None)

    assert isinstance(settings.log_settings, LogSettings)
    assert settings.log_settings.log_level == "DEBUG"
    assert settings.log_settings.log_format == "json"
