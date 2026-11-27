import logging
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import inject
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter

logger = logging.getLogger(__name__)

def build_tracer(
    service_name: str,
    otlp_endpoint: str = "",
    extra_exporter: SpanExporter | None = None,
) -> tuple[trace.Tracer, TracerProvider]:
    """
    Configure an isolated TracerProvider exporting to Arize Phoenix / OTLP HTTP
    when otlp_endpoint is set, or to an optional in-memory exporter in tests.
    """
    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if otlp_endpoint.strip():
        try:
            exporter = OTLPSpanExporter(endpoint=otlp_endpoint.strip())
            provider.add_span_processor(BatchSpanProcessor(exporter))
        except Exception as exc:
            logger.warning("Failed to configure OTLP exporter (%s); tracing local only.", exc)

    if extra_exporter is not None:
        provider.add_span_processor(BatchSpanProcessor(extra_exporter))

    return provider.get_tracer(service_name), provider


def otel_headers() -> dict[str, str]:
    """Inject W3C traceparent header for cross-service correlation."""
    headers: dict[str, str] = {}
    inject(headers)
    return headers