from typing import Dict, Any
from agent_framework.azure import AzureOpenAIResponsesClient

from app.state import InterviewState, Turn
from app.utils import extract_json
from app.agents.interviewer import build_interviewer
from app.agents.evaluator import build_evaluator
from app.agents.coach import build_coach


class InterviewOrchestrator:
    def __init__(self, client: AzureOpenAIResponsesClient):
        self.client = client
        self.interviewer = build_interviewer(client)
        self.evaluator = build_evaluator(client)
        self.coach = build_coach(client)

    async def ask_question(self, state: InterviewState) -> str:
        history_summary = self._history_summary(state)

        prompt = f"""
JOB DESCRIPTION:
{state.jd_text}

RESUME:
{state.resume_text}

CURRENT DIFFICULTY: {state.difficulty}

INTERVIEW SO FAR (summary):
{history_summary}

Ask the next question now. One question only.
""".strip()

        result = await self.interviewer.run(prompt)
        return result.text.strip()

    async def evaluate_answer(self, state: InterviewState, question: str, answer: str) -> Dict[str, Any]:
        prompt = f"""
JOB DESCRIPTION:
{state.jd_text}

QUESTION:
{question}

CANDIDATE ANSWER:
{answer}

Return the JSON evaluation.
""".strip()

        result = await self.evaluator.run(prompt)
        evaluation = extract_json(result.text)
        state.last_scores = evaluation
        return evaluation

    async def generate_feedback(
        self,
        state: InterviewState,
        question: str,
        answer: str,
        evaluation: Dict[str, Any],
    ) -> str:
        prompt = f"""
RESUME (for truth constraint):
{state.resume_text}

QUESTION:
{question}

ANSWER:
{answer}

EVALUATION JSON:
{evaluation}
""".strip()

        result = await self.coach.run(prompt)
        return result.text.strip()

    # UPDATED: accept the question you already asked in main.py
    async def run_turn(self, state: InterviewState, question: str, answer: str) -> Turn:
        evaluation = await self.evaluate_answer(state, question, answer)
        feedback = await self.generate_feedback(state, question, answer, evaluation)

        # update difficulty based on evaluation
        prev_difficulty = state.difficulty
        state.update_difficulty()

        turn = Turn(
            question=question,
            answer=answer,
            evaluation=evaluation,
            feedback=feedback,
            difficulty=prev_difficulty,
        )
        state.history.append(turn)
        return turn

    def _history_summary(self, state: InterviewState) -> str:
        if not state.history:
            return "No prior turns."

        # Keep it short to avoid token bloat
        lines = []
        # enumerate from the correct turn index (purely for display)
        start_idx = max(1, len(state.history) - 2)
        for i, t in enumerate(state.history[-3:], start=start_idx):
            overall = t.evaluation.get("overall", "NA")
            lines.append(f"Turn {i}: ({t.difficulty}) Q: {t.question[:80]}... | overall={overall}")
        return "\n".join(lines)
