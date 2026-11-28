import logging

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
)

logger = logging.getLogger(__name__)


def build_tracer(
    service_name: str,
    otlp_endpoint: str = "",
    extra_exporter: SpanExporter | None = None,
) -> tuple[trace.Tracer, TracerProvider]:
    """Configure TracerProvider for Arize Phoenix OTLP or in-memory test export."""
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if otlp_endpoint.strip():
        try:
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint.strip())
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except (OSError, ValueError, RuntimeError) as exc:
            logger.warning("Failed to configure OTLP exporter (%s); tracing local only.", exc)

    if extra_exporter is not None:
        provider.add_span_processor(SimpleSpanProcessor(extra_exporter))

    return provider.get_tracer(service_name), provider


def otel_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    inject(headers)
    return headers