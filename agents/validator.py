import json
import re
import os
import asyncio
from dotenv import load_dotenv
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from prompts.prompt_manager import PromptManager
from agents.llm_client import llm_client as model
from tracing.pipeline_context import attach_intake_semantics

load_dotenv()
tracer = trace.get_tracer("validator")
pm = PromptManager()
MODEL_NAME = os.getenv("VALIDATOR_MODEL", os.getenv("LLM_MODEL", "gemini-1.5-pro"))


REQUIRED_FIELDS = {
    "commercial_auto": ["vehicle_count", "fleet_schedule", "driver_list", "loss_history", "radius_of_operation"],
    "commercial_property": ["building_values", "construction_type", "occupancy", "square_footage", "protection_class"],
    "general_liability": ["industry_sic_code", "annual_revenue", "employee_count", "operations_description", "prior_claims"],
    "multi_line": ["vehicle_count", "fleet_schedule", "building_values", "construction_type", "occupancy"],
}

# Map requested_coverage values → canonical LOB keys
_COVERAGE_TO_LOB = {
    "commercial_auto": "commercial_auto",
    "auto": "commercial_auto",
    "commercial_property": "commercial_property",
    "property": "commercial_property",
    "general_liability": "general_liability",
    "gl": "general_liability",
    "liability": "general_liability",
    "multi_line": "multi_line",
    "multiline": "multi_line",
}

def _deterministic_lob(parsed_data: list) -> dict | None:
    """Extract LOB directly from application.requested_coverage — no LLM needed."""
    for doc in parsed_data:
        if not isinstance(doc, dict):
            continue
        doc_type = doc.get("document_type", "")
        fields = doc.get("extracted_fields", doc)
        if doc_type != "application" and "requested_coverage" not in fields:
            continue
        coverage = fields.get("requested_coverage", [])
        if isinstance(coverage, str):
            coverage = [coverage]
        if not coverage:
            continue
        # Map each requested coverage to a canonical LOB
        lobs = set()
        for c in coverage:
            mapped = _COVERAGE_TO_LOB.get(str(c).lower().strip())
            if mapped:
                lobs.add(mapped)
        if len(lobs) == 1:
            lob = lobs.pop()
            return {"primary_line": lob, "confidence": 1.0,
                    "reasoning": f"Determined from application.requested_coverage: {coverage}",
                    "secondary_lines": []}
        if len(lobs) > 1:
            return {"primary_line": "multi_line", "confidence": 1.0,
                    "reasoning": f"Multiple coverages requested: {coverage}",
                    "secondary_lines": list(lobs)}
    return None  # fall through to LLM

async def classify_line_of_business(parsed_data: list) -> dict:
    # Try deterministic classification first (reads requested_coverage from application)
    fast = _deterministic_lob(parsed_data)
    if fast:
        with tracer.start_as_current_span("validator.classify_lob") as span:
            attach_intake_semantics(span, "validator")
            span.set_attribute("openinference.span.kind", "CHAIN")
            span.set_attribute("classification.method", "deterministic")
            span.set_attribute("output.value", json.dumps(fast))
            span.set_status(Status(StatusCode.OK))
        return fast

    prompt = pm.get_prompt("lob_classification", "v1", {"parsed_data_json": json.dumps(parsed_data, indent=2)})
    
    with tracer.start_as_current_span("validator.classify_lob") as span:
        attach_intake_semantics(span, "validator")
        span.set_attribute("openinference.span.kind", "LLM")
        span.set_attribute("llm.model_name", MODEL_NAME)
        span.set_attribute("llm.prompt_template", "lob_classification_v1")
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

        match = re.search(r'```(?:json)?(.*?)```', raw, re.DOTALL | re.IGNORECASE)
        if match:
            raw = match.group(1).strip()
        else:
            first_brace = raw.find('{')
            first_bracket = raw.find('[')
            start_idx = min(first_brace, first_bracket) if first_brace != -1 and first_bracket != -1 else max(first_brace, first_bracket)
            last_brace = raw.rfind('}')
            last_bracket = raw.rfind(']')
            end_idx = max(last_brace, last_bracket)
            if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                raw = raw[start_idx:end_idx+1].strip()

        try: 
            result = json.loads(raw)
            span.set_status(Status(StatusCode.OK))
            return result
        except: 
            span.set_status(Status(StatusCode.ERROR, "JSON parse error"))
            return {"primary_line": "unknown", "confidence": 0.5, "reasoning": "Error parsing"}

async def validate_completeness(parsed_data: list, line_of_business: str) -> dict:
    required = REQUIRED_FIELDS.get(line_of_business, [])
    prompt = pm.get_prompt("completeness_validation", "v1", {
        "line_of_business": line_of_business,
        "parsed_data_json": json.dumps(parsed_data, indent=2),
        "required_fields_json": json.dumps(required, indent=2)
    })
    
    with tracer.start_as_current_span("validator.validate_completeness") as span:
        attach_intake_semantics(span, "validator")
        span.set_attribute("openinference.span.kind", "LLM")
        span.set_attribute("line_of_business", line_of_business)
        span.set_attribute("llm.model_name", MODEL_NAME)
        span.set_attribute("llm.prompt_template", "completeness_validation_v1")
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

        match = re.search(r'```(?:json)?(.*?)```', raw, re.DOTALL | re.IGNORECASE)
        if match:
            raw = match.group(1).strip()
        else:
            first_brace = raw.find('{')
            first_bracket = raw.find('[')
            start_idx = min(first_brace, first_bracket) if first_brace != -1 and first_bracket != -1 else max(first_brace, first_bracket)
            last_brace = raw.rfind('}')
            last_bracket = raw.rfind(']')
            end_idx = max(last_brace, last_bracket)
            if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
                raw = raw[start_idx:end_idx+1].strip()

        try: 
            result = json.loads(raw)
            span.set_status(Status(StatusCode.OK))
            return result
        except: 
            span.set_status(Status(StatusCode.ERROR, "JSON parse error"))
            return {"completeness_score": 0.5, "field_status": {}, "missing_fields": [], "validation_notes": "Error"}

async def run_validation_and_classification(parsed_data: list) -> dict:
    classification = await classify_line_of_business(parsed_data)
    line = classification.get("primary_line", "unknown")
    validation = await validate_completeness(parsed_data, line)
    return {"classification": classification, "line_of_business": line, "validation": validation}
