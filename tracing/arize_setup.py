import os
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.trace import Status, StatusCode

# If installed, this automatically traces Gemini calls
try:
    from openinference.instrumentation.gemini import GeminiInstrumentor
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

try:
    from openinference.instrumentation.vertexai import VertexAIInstrumentor
    HAS_VERTEX = True
except ImportError:
    HAS_VERTEX = False

try:
    from openinference.instrumentation.litellm import LiteLLMInstrumentor
    HAS_LITELLM = True
except ImportError:
    HAS_LITELLM = False

try:
    from openinference.instrumentation.google_genai import GoogleGenAIInstrumentor
    HAS_GOOGLE_GENAI = True
except ImportError:
    HAS_GOOGLE_GENAI = False


class ArizeProjectInjector(SpanProcessor):
    """Automatically injects Arize project attributes into every span."""
    def on_start(self, span, parent_context=None):
        if span.is_recording():
            span.set_attribute("arize.project.name", "multiline-intake-agent")
            span.set_attribute("model_id", "multiline-intake-agent")
            span.set_attribute("queue", "annotation_review")


class FilteringSpanProcessor(SpanProcessor):
    """Filters out low-level framework spans to keep traces clean."""
    def __init__(self, parent_processor: SpanProcessor):
        self.parent_processor = parent_processor

    def on_start(self, span, parent_context=None):
        self.parent_processor.on_start(span, parent_context)

    def on_end(self, span):
        name = span.name or ""
        # Drop ONLY the internal A2A server plumbing noise.
        # We keep: invocation, invoke_agent, call_llm, generate_content,
        #          execute_tool, parser.*, validator.*, router.*, AsyncGenerateContent
        _NOISE = (
            "request_handlers",   # a2a.server.request_handlers.*
            "EventQueue",         # a2a.server.events.event_queue.*
            "QueueManager",       # a2a.server.events.in_memory_queue_manager.*
            "event_consumer",     # a2a.server.events.event_consumer.*
            "EventConsumer",
            "JSONRPCHandler",
        )
        if any(n in name for n in _NOISE):
            return
        self.parent_processor.on_end(span)

    def shutdown(self):
        self.parent_processor.shutdown()

    def force_flush(self, timeout_millis: int = 30000):
        return self.parent_processor.force_flush(timeout_millis)


def setup_arize():
    """Set up OpenTelemetry tracing and export to Arize AI."""
    space_key = os.environ.get("ARIZE_SPACE_ID")
    api_key = os.environ.get("ARIZE_API_KEY")
    
    if not space_key or not api_key:
        print("Warning: Arize credentials missing in .env. Tracing will run locally only.")
        return

    # ADK already initializes a TracerProvider! We cannot override it.
    # Instead, we just get the existing one.
    tracer_provider = trace.get_tracer_provider()
    
    # If we are running a raw script and no provider has been set yet,
    # trace.get_tracer_provider() returns a ProxyTracerProvider which lacks add_span_processor.
    if not hasattr(tracer_provider, "add_span_processor"):
        tracer_provider = TracerProvider()
        trace.set_tracer_provider(tracer_provider)
    
    endpoint = "https://otlp.arize.com/v1"
    headers = {
        "space_id": space_key,
        "Authorization": f"Bearer {api_key}"
    }
    exporter = OTLPSpanExporter(endpoint=f"{endpoint}/traces", headers=headers)
    
    # Add our attribute injector FIRST, then the Arize exporter wrapped in FilteringSpanProcessor
    tracer_provider.add_span_processor(ArizeProjectInjector())
    
    batch_processor = BatchSpanProcessor(exporter)
    filtering_processor = FilteringSpanProcessor(batch_processor)
    tracer_provider.add_span_processor(filtering_processor)
    
    # We are disabling these redundant instrumentors to drastically reduce span count!
    # The Google ADK natively instruments its own Agents and Tools. By adding these 
    # openinference instrumentors on top, we were "double-tracing" every single LLM
    # call and creating massive amounts of noise in the Arize dashboard.
    
    if HAS_GEMINI:
        GeminiInstrumentor().instrument()
        print("Gemini instrumentation attached.")
    
    if HAS_VERTEX:
        VertexAIInstrumentor().instrument()
        print("Vertex AI instrumentation attached.")
        
    if HAS_LITELLM:
        LiteLLMInstrumentor().instrument()
        print("LiteLLM instrumentation attached.")
        
    if HAS_GOOGLE_GENAI:
        GoogleGenAIInstrumentor().instrument()
        print("Google GenAI instrumentation attached.")
    
    print("Arize OTel tracing and instrumentation attached successfully.")


def get_tracer(name="multiline-intake-agent"):
    """Get the tracer for custom spans."""
    return trace.get_tracer(name)

# Automatically initialize tracing when this module is imported
setup_arize()
