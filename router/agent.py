import json
import re
from google.adk.agents import Agent
from google.adk.tools import FunctionTool
from agents.router import run_routing_and_summary

def _clean_json(raw: str) -> str:
    s = raw.strip()
    match = re.search(r'```(?:json)?(.*?)```', s, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    
    first_brace = s.find('{')
    first_bracket = s.find('[')
    start_idx = min(first_brace, first_bracket) if first_brace != -1 and first_bracket != -1 else max(first_brace, first_bracket)
    
    last_brace = s.rfind('}')
    last_bracket = s.rfind(']')
    end_idx = max(last_brace, last_bracket)
    
    if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
        return s[start_idx:end_idx+1].strip()
    return s

async def generate_summary_and_routing(parsed_data_json: str, validation_results_json: str, submission_id: str, user_role: str) -> str:
    """Determine routing and generate summary."""
    try:
        clean_parsed = _clean_json(parsed_data_json)
        parsed_data = json.loads(clean_parsed)
        # Unwrap A2A response wrapper: {"parse_submission_response": {"result": [...]}}
        if isinstance(parsed_data, dict):
            if "parse_submission_response" in parsed_data:
                inner = parsed_data["parse_submission_response"]
                parsed_data = inner.get("result", inner) if isinstance(inner, dict) else inner
            elif "documents" in parsed_data:
                parsed_data = parsed_data["documents"]
            elif "result" in parsed_data:
                parsed_data = parsed_data["result"]
        if not isinstance(parsed_data, list):
            parsed_data = [parsed_data] if parsed_data else []
    except:
        parsed_data = []

    try:
        clean_val = _clean_json(validation_results_json)
        val_results = json.loads(clean_val)
    except:
        val_results = {}

    # The validator agent returns {"classification": {...}, "validation": {...}}
    # It does NOT emit a top-level "line_of_business" key, so we must fall back
    # to classification.primary_line to get the actual LOB.
    classification = val_results.get("classification") or {}
    line = (
        val_results.get("line_of_business")
        or (classification.get("primary_line") if isinstance(classification, dict) else None)
        or "unknown"
    )

    # Merge classification + line_of_business INTO the validation dict so that
    # generate_summary can find classification.primary_line when building the
    # classification_label. Without this merge, classification is stripped out
    # before reaching generate_summary and the field shows "Unknown".
    inner_validation = val_results.get("validation") or {}
    merged_validation = {
        **inner_validation,
        "classification": classification,
        "line_of_business": line,
    }

    res = await run_routing_and_summary(parsed_data, line, merged_validation, {"role": user_role}, submission_id)
    return res.get("summary", "")

root_agent = Agent(
    name="router",
    model="gemini-2.5-flash",
    instruction="""
    You are a routing and summary specialist.
    When given submission data:
    1. Call generate_summary_and_routing with parsed_data_json, validation_results_json, submission_id, and user_role.
    2. Return EXACTLY the verbatim markdown string returned by the tool. Do NOT wrap it in a JSON object or add code block formatting.
    """,
    tools=[FunctionTool(generate_summary_and_routing)]
)

