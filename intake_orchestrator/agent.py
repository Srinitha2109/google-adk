import os
import json
import tracing.arize_setup  # noqa: F401
from google.adk.agents import Agent
from google.adk.tools import FunctionTool, AgentTool
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.agents.remote_a2a_agent import AGENT_CARD_WELL_KNOWN_PATH

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def list_submission_documents(submission_id: str) -> list:
    """Lists all document paths in a submission folder.
    
    Args:
        submission_id: The submission ID (e.g. SUB-001)
    """
    submissions_dir = os.path.join(BASE_DIR, "data", "submissions", submission_id)
    if not os.path.exists(submissions_dir):
        return []
    
    docs = []
    for f in os.listdir(submissions_dir):
        if os.path.isfile(os.path.join(submissions_dir, f)):
            docs.append(os.path.join(submissions_dir, f))
    return docs

def save_processed_result(submission_id: str, result_content: str) -> str:
    """Save complete result to data/processed/{submission_id}.json"""
    path = os.path.join(BASE_DIR, "data", "processed", f"{submission_id}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        try:
            data = json.loads(result_content)
            json.dump(data, f, indent=2)
        except json.JSONDecodeError:
            f.write(result_content)
    return f"Saved successfully to {path}"

def load_processed_result(submission_id: str) -> str:
    """Load data/processed/{submission_id}.json"""
    path = os.path.join(BASE_DIR, "data", "processed", f"{submission_id}.json")
    if not os.path.exists(path):
        return "Submission not found."
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def list_all_submissions() -> str:
    """List all processed submissions and their queue assignments."""
    processed_dir = os.path.join(BASE_DIR, "data", "processed")
    if not os.path.exists(processed_dir):
        return "No submissions have been processed yet."
        
    results = []
    for filename in os.listdir(processed_dir):
        if filename.endswith(".json"):
            sub_id = filename.replace(".json", "")
            path = os.path.join(processed_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                content = f.read()
                queue = "Unknown Queue"
                if "Queue: Hold Queue" in content: queue = "Hold Queue"
                elif "Queue: Auto Queue" in content: queue = "Auto Queue"
                elif "Queue: Property Queue" in content: queue = "Property Queue"
                elif "Queue: GL Queue" in content: queue = "GL Queue"
                elif "Queue: Mixed Queue" in content: queue = "Mixed Queue"
                
                results.append(f"- {sub_id}: {queue}")
                
    if not results:
        return "No submissions have been processed yet."
    return "Processed Submissions:\n" + "\n".join(results)

def manage_user_profile(user_id: str, role: str) -> str:
    """Save answer to data/user_profiles/{user_id}.json"""
    path = os.path.join(BASE_DIR, "data", "user_profiles", f"{user_id}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"role": role}, f)
    return "Profile saved."

document_parser = RemoteA2aAgent(
    name="document_parser",
    description="""
    Specialist agent that extracts structured fields from 
    insurance submission documents including applications,
    fleet schedules, property schedules, and loss history.
    Send it a file_path and document_type to parse.
    """,
    agent_card=f"http://localhost:8001{AGENT_CARD_WELL_KNOWN_PATH}"
)

validator = RemoteA2aAgent(
    name="validator",
    description="""
    Specialist agent that classifies line of business 
    (commercial_auto, commercial_property, general_liability, multi_line)
    and validates completeness of parsed submission data.
    Send it the combined parsed data from all documents.
    """,
    agent_card=f"http://localhost:8002{AGENT_CARD_WELL_KNOWN_PATH}"
)

router = RemoteA2aAgent(
    name="router",
    description="""
    Specialist agent that routes submissions to the correct 
    underwriting queue and generates intake summary report.
    Send it the validation results and user role.
    """,
    agent_card=f"http://localhost:8003{AGENT_CARD_WELL_KNOWN_PATH}"
)

root_agent = Agent(
    name="intake_orchestrator",
    model="gemini-2.5-pro",
    instruction="""
    You are an insurance submission intake orchestrator.
    You have 3 specialist sub-agents:
      - document_parser: parses documents and extracts fields
      - validator: classifies line of business and validates completeness
      - router: routes to underwriting queue and generates summary

    ============================================================
    PIPELINE MODE — triggered by: 'process SUB-XXX',
    're-process SUB-XXX', 'process submission SUB-XXX', 'run SUB-XXX'
    ============================================================
    MANDATORY: Execute ALL 4 steps IN ORDER. Never skip any step.
    NEVER use load_processed_result to bypass the pipeline.

      Step 1: PARSE DOCUMENTS  [YOU MUST ALWAYS DO THIS FIRST]
      Call the document_parser sub-agent tool with this message:
        "Parse the submission ID: <submission_id>"
      Wait for the full JSON array response.

      Step 2: VALIDATE AND CLASSIFY  [only after step 1 returns data]
      Call the validator sub-agent tool with this message:
        "Classify and validate this parsed data: <full_json_from_step_1>"
      Wait for the full validation JSON response.

      Step 3: ROUTE AND SUMMARIZE  [only after step 2 returns data]
      Call the router sub-agent tool with this message:
        "Route this submission and generate summary:
         parsed_data_json=<json_from_step_1>
         validation_results_json=<json_from_step_2>
         submission_id=<id>
         user_role=<role>"
      Wait for the Markdown summary response.

      Step 4: SAVE AND RETURN
      Call save_processed_result with submission_id and the exact
      Markdown returned by router in step 3.
      Return EXACTLY that Markdown to the user. No JSON, no code blocks.

    ============================================================
    BATCH MODE — triggered by 'process batch SUB-001, SUB-002, ...'
    ============================================================
      For EACH submission ID run all 4 pipeline steps sequentially.
      Return all summaries separated by horizontal lines (---).

    ============================================================
    CHAT MODE — triggered by 'status of SUB-XXX', 'show submissions'
    ============================================================
      Use load_processed_result or list_all_submissions.
      State "Status: Processed / [Queue]" then show details per role:
        clerk   = verbose with field details and next steps
        manager = concise table with key metrics only

    ============================================================
    FIRST INTERACTION ONLY (no submission ID in the message)
    ============================================================
    Output EXACTLY this greeting and nothing else:
    "Welcome to the Insurance Submission Intake System! I can help you process and track insurance submissions.
    Are you an operations clerk processing submissions, or a manager reviewing results?

    You can also ask me to:
    * Process a submission: 'process submission SUB-001'
    * Process a batch: 'process batch SUB-001, SUB-002, SUB-003'
    * Check status: 'what is the status of SUB-003'
    * List submissions: 'show all submissions'"
    Then call manage_user_profile to save the user's role.

    ============================================================
    ABSOLUTE RULES - violating any of these is NEVER acceptable:
    ============================================================
    1. ALWAYS call document_parser as step 1 for every pipeline run.
    2. NEVER call validator before document_parser has returned data.
    3. NEVER call router before validator has returned data.
    4. NEVER invent or assume any submission data.
    5. ONLY pass actual outputs from sub-agents into the next step.
    """,
    tools=[
        AgentTool(agent=document_parser),
        AgentTool(agent=validator),
        AgentTool(agent=router),
        FunctionTool(save_processed_result),
        FunctionTool(load_processed_result),
        FunctionTool(list_all_submissions),
        FunctionTool(manage_user_profile)
    ]
)
