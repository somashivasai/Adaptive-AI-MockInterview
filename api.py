
import uuid
import logging
from typing import Dict

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from agent_framework.azure import AzureOpenAIResponsesClient
from app.orchestrator import InterviewOrchestrator
from app.state import InterviewState

# -------------------------------------------------
# Setup
# -------------------------------------------------
load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agentic-api")

app = FastAPI(
    title="Agentic Interview API",
    version="2.0.0",
)

# Initialize Azure client + orchestrator (same as CLI)
client = AzureOpenAIResponsesClient()
orchestrator = InterviewOrchestrator(client)

# -------------------------------------------------
# In-memory session store
# (Replace with Redis later if needed)
# -------------------------------------------------
SESSION_STORE: Dict[str, InterviewState] = {}

# -------------------------------------------------
# Request / Response Models
# -------------------------------------------------
class StartInterviewRequest(BaseModel):
    job_description: str
    resume_text: str
    difficulty: str = "medium"


class StartInterviewResponse(BaseModel):
    session_id: str
    question: str


class NextTurnRequest(BaseModel):
    session_id: str


class NextTurnResponse(BaseModel):
    question: str


# -------------------------------------------------
# Health check
# -------------------------------------------------
@app.get("/")
def health():
    return {"status": "ok"}


# -------------------------------------------------
# Start Interview (JD + Resume + Difficulty)
# -------------------------------------------------
@app.post("/interview/start", response_model=StartInterviewResponse)
async def start_interview(req: StartInterviewRequest):
    session_id = str(uuid.uuid4())

    state = InterviewState(
        jd_text=req.job_description,
        resume_text=req.resume_text,
        difficulty=req.difficulty,
    )

    # First interviewer question
    turn = await orchestrator.run_turn(state)

    SESSION_STORE[session_id] = state

    logger.info(f"Interview started | session_id={session_id}")

    return StartInterviewResponse(
        session_id=session_id,
        question=turn.question,
    )




# -------------------------------------------------
# Next Interview Turn (like pressing Enter)
# -------------------------------------------------
@app.post("/interview/next", response_model=NextTurnResponse)
async def next_turn(req: NextTurnRequest):
    state = SESSION_STORE.get(req.session_id)

    if not state:
        raise HTTPException(status_code=404, detail="Session not found")

    turn = await orchestrator.run_turn(state)

    return NextTurnResponse(
        question=turn.question
    )
