import json
import os
import asyncio
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from prompts.prompt_manager import PromptManager
from agents.llm_client import llm_client as model
from tracing.pipeline_context import attach_intake_semantics

load_dotenv()
pm = PromptManager()
tracer = trace.get_tracer("router")

# ---------------------------------------------------------------------------
# Deterministic routing rules (no LLM — prevents hallucination)
# ---------------------------------------------------------------------------
_LOB_QUEUE_MAP = {
    "commercial_auto": "Auto Queue",
    "commercial_property": "Property Queue",
    "general_liability": "GL Queue",
    "multi_line": "Mixed Queue",
}

def _deterministic_routing(line_of_business: str, validation_result: dict) -> dict:
    """Apply routing rules in strict priority order — no LLM involvement."""
    score = float(validation_result.get("completeness_score", 0.0))
    missing = validation_result.get("missing_fields", [])
    lob = (line_of_business or "").strip().lower()

    # Special rule: multi_line always goes to Mixed Queue.
    # These are complex submissions reviewed by underwriters who will chase missing info.
    if lob == "multi_line":
        action = "request_missing_info" if score < 0.7 else "none"
        missing_note = (
            f" Missing: {', '.join(missing)}." if missing and score < 0.7 else ""
        )
        return {
            "queue": "Mixed Queue",
            "routing_reason": (
                f"Multi-line submission ({score:.0%} complete). "
                f"Requires multi-line underwriting review.{missing_note}"
            ),
            "priority": "routine",
            "action_needed": action,
        }

    # Rule 1: incomplete single-line submission → Hold Queue
    if score < 0.7:
        return {
            "queue": "Hold Queue",
            "routing_reason": (
                f"Completeness score {score:.0%} is below the 70% threshold. "
                f"Missing fields: {', '.join(missing) if missing else 'see validation notes'}."
            ),
            "priority": "routine",
            "action_needed": "request_missing_info",
        }

    queue = _LOB_QUEUE_MAP.get(lob)

    # Rule 2-5: route complete single-line submission by LOB
    if queue:
        return {
            "queue": queue,
            "routing_reason": (
                f"Submission is complete ({score:.0%}) and classified as "
                f"{line_of_business.replace('_', ' ').title()}."
            ),
            "priority": "routine",
            "action_needed": "none",
        }

    # Fallback: unknown LOB → manual review
    return {
        "queue": "Manual Review Queue",
        "routing_reason": (
            f"Line of business '{line_of_business}' could not be determined. Manual review required."
        ),
        "priority": "high",
        "action_needed": "manual_review",
    }
MODEL_NAME = os.getenv("ROUTER_MODEL", os.getenv("LLM_MODEL", "gemini-2.0-flash-exp"))

async def determine_routing(line_of_business: str, validation_result: dict) -> dict:
    """Deterministic routing — no LLM call. Rules are applied in strict priority order."""
    with tracer.start_as_current_span("router.determine_routing") as span:
        attach_intake_semantics(span, "router")
        span.set_attribute("openinference.span.kind", "CHAIN")
        span.set_attribute("routing.method", "deterministic")
        span.set_attribute("input.line_of_business", line_of_business or "")
        span.set_attribute(
            "input.completeness_score",
            str(validation_result.get("completeness_score", 0.0)),
        )
        result = _deterministic_routing(line_of_business, validation_result)
        span.set_attribute("output.queue", result.get("queue", ""))
        span.set_status(Status(StatusCode.OK))
        return result

async def generate_summary(parsed_data: list, routing_result: dict, user_profile: dict, submission_id: str = "Unknown", validation_result: dict = None) -> str:
    user_role = user_profile.get("role", "clerk")

    # Derive a human-readable classification label so the summary prompt
    # always has a concrete value to fill in the Classification field.
    vr = validation_result or {}
    classification = vr.get("classification") or {}
    if isinstance(classification, dict):
        primary_line = classification.get("primary_line", "")
    else:
        primary_line = str(classification)
    if not primary_line:
        primary_line = vr.get("line_of_business", "")
    classification_label = primary_line.replace("_", " ").title() if primary_line else "Unknown"

    prompt = pm.get_prompt("intake_summary", "v1", {
        "submission_id": submission_id,
        "parsed_data_json": json.dumps(parsed_data, indent=2),
        "validation_result_json": json.dumps(validation_result or {}, indent=2),
        "routing_json": json.dumps(routing_result, indent=2),
        "user_role": user_role,
        "classification_label": classification_label,
    })
    
    with tracer.start_as_current_span("router.generate_summary") as span:
        attach_intake_semantics(span, "router")
        span.set_attribute("openinference.span.kind", "LLM")
        span.set_attribute("llm.model_name", MODEL_NAME)
        span.set_attribute("llm.prompt_template", "intake_summary_v1")
        span.set_attribute("input.value", prompt[:2000])
        span.set_attribute("llm.input_messages.0.message.role", "user")
        span.set_attribute("llm.input_messages.0.message.content", prompt[:4000])

        for attempt in range(3):
            try:
                response = await model.generate_content_async(prompt, model_name=MODEL_NAME)
                break
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(2)
                else:
                    raise e

        raw = response.text.strip()
        span.set_attribute("output.value", raw[:2000])
        span.set_attribute("llm.output_messages.0.message.role", "assistant")
        span.set_attribute("llm.output_messages.0.message.content", raw[:4000])
        
        span.set_attribute("llm.token_count.prompt",
            getattr(getattr(response, "usage_metadata", None), "prompt_token_count", 0) or 0)
        span.set_attribute("llm.token_count.completion",
            getattr(getattr(response, "usage_metadata", None), "candidates_token_count", 0) or 0)
        span.set_status(Status(StatusCode.OK))
        return raw

async def run_routing_and_summary(parsed_data: list, line_of_business: str, validation_result: dict, user_profile: dict, submission_id: str = "Unknown") -> dict:
    routing = await determine_routing(line_of_business, validation_result)
    summary = await generate_summary(parsed_data, routing, user_profile, submission_id, validation_result)
    return {"routing": routing, "summary": summary}
