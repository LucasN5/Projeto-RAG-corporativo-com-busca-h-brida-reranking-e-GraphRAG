import pytest
from opentelemetry.sdk.resources import SERVICE_NAME

from src.config import Settings
from src.tracing import make_tracer_provider, parse_headers


def test_parse_headers_keeps_equals_signs_in_values() -> None:
    raw = "Authorization=Basic cGs6c2s=, x-tenant = a"
    assert parse_headers(raw) == {"Authorization": "Basic cGs6c2s=", "x-tenant": "a"}


@pytest.mark.parametrize("raw", ["no-separator", "=value", "a=1,,b=2"])
def test_parse_headers_rejects_malformed_items(raw: str) -> None:
    with pytest.raises(ValueError, match="invalid OTLP header"):
        parse_headers(raw)


def test_provider_names_the_service() -> None:
    provider = make_tracer_provider(Settings(otel_service_name="rag-test"))
    assert provider.resource.attributes[SERVICE_NAME] == "rag-test"


def test_endpoint_settings_come_from_standard_otel_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "http://langfuse:3000/otel")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_HEADERS", "Authorization=Basic x")
    settings = Settings()
    assert settings.otel_exporter_otlp_traces_endpoint == "http://langfuse:3000/otel"
    headers = settings.otel_exporter_otlp_traces_headers
    assert headers is not None and headers.get_secret_value() == "Authorization=Basic x"
