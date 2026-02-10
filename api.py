import uuid
import logging
from typing import Dict

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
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
    version="2.1.0",
)

client = AzureOpenAIResponsesClient()
orchestrator = InterviewOrchestrator(client)

# -------------------------------------------------
# In-memory session store (Redis later)
# -------------------------------------------------
SESSION_STORE: Dict[str, InterviewState] = {}

# -------------------------------------------------
# Health check
# -------------------------------------------------
@app.get("/")
def health():
    return {"status": "ok"}

# -------------------------------------------------
# Start Interview
# -------------------------------------------------
@app.post("/interview/start")
async def start_interview(
    job_description: str = Form(...),
    resume_file: UploadFile = File(...),
    difficulty: str = Form("medium"),
):
    resume_text = (await resume_file.read()).decode("utf-8", errors="ignore")

    state = InterviewState(
        jd_text=job_description,
        resume_text=resume_text,
        difficulty=difficulty,
    )

    # FIRST QUESTION (no evaluation yet)
    question = await orchestrator.ask_question(state)

    state.current_question = question
    session_id = str(uuid.uuid4())
    SESSION_STORE[session_id] = state

    logger.info(f"Interview started | session_id={session_id}")

    return {
        "session_id": session_id,
        "question": question,
    }

# -------------------------------------------------
# Submit Answer → Evaluate + Next Question
# -------------------------------------------------
@app.post("/interview/answer")
async def submit_answer(
    session_id: str = Form(...),
    answer: str = Form(...),
):
    state = SESSION_STORE.get(session_id)
    if not state:
        raise HTTPException(status_code=404, detail="Session not found")

    # Evaluate + feedback
    turn = await orchestrator.run_turn(
        state=state,
        question=state.current_question,
        answer=answer,
    )

    # Ask next question
    next_question = await orchestrator.ask_question(state)
    state.current_question = next_question

    return {
        "evaluation": turn.evaluation,
        "feedback": turn.feedback,
        "next_question": next_question,
        "difficulty": state.difficulty,
    }
