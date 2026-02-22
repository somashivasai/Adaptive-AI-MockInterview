import json
import asyncio
from statistics import mean
from typing import Dict, Any

from agent_framework.azure import AzureOpenAIResponsesClient
from agent_framework import ChatAgent

from app.orchestrator import InterviewOrchestrator
from app.state import InterviewState


# ---------------------------------
# Load dataset
# ---------------------------------
with open("evaluation_dataset.json", "r") as f:
    DATASET = json.load(f)

CASES = DATASET["cases"]


# ---------------------------------
# Clients
# ---------------------------------
client = AzureOpenAIResponsesClient()
orchestrator = InterviewOrchestrator(client)

judge_agent = ChatAgent(
    chat_client=client,
    name="JudgeAgent",
    instructions="""
You are an expert human evaluator.
Return ONLY valid JSON.
All scores must be integers from 1 to 10.
"""
)


async def llm_judge(prompt: str, retries: int = 3) -> Dict[str, Any]:
    last_error = None

    for attempt in range(retries):
        try:
            result = await judge_agent.run(prompt)
            text = (result.text or "").strip()

            if not text:
                raise ValueError("Empty response from LLM")

            # Try direct JSON parse
            return json.loads(text)

        except Exception as e:
            last_error = e
            await asyncio.sleep(1)  # brief backoff

    raise RuntimeError(
        f"LLM judge failed after {retries} retries. Last error: {last_error}"
    )


# ---------------------------------
# Interviewer Evaluation
# ---------------------------------
async def evaluate_interviewer(case: Dict) -> Dict[str, float]:
    state = InterviewState(
        jd_text=case["job_description"]["full_text"],
        resume_text=case["resume"]["full_text"],
        difficulty=case["difficulty"]
    )

    question = await orchestrator.ask_question(state)

    prompt = f"""
Evaluate the interview question quality.

JOB DESCRIPTION:
{case["job_description"]["full_text"]}

RESUME:
{case["resume"]["full_text"]}

DIFFICULTY:
{case["difficulty"]}

QUESTION:
{question}

Score from 1–10:
- jd_relevance
- resume_alignment
- difficulty_alignment

Return JSON:
jd_relevance, resume_alignment, difficulty_alignment
"""

    scores = await llm_judge(prompt)

    return {
        "jd_relevance": scores["jd_relevance"],
        "resume_alignment": scores["resume_alignment"],
        "difficulty_alignment": scores["difficulty_alignment"]
    }


# ---------------------------------
# Evaluator Evaluation
# ---------------------------------
async def evaluate_evaluator(case: Dict) -> Dict[str, float]:
    prompt = f"""
Evaluate the evaluator's judgment quality.

QUESTION:
{case["interviewer"]["question"]}

ANSWER:
{case["candidate"]["answer"]}

HUMAN SCORES:
{case["evaluator"]["human_scores"]}

HUMAN WEAKNESSES:
{case["evaluator"]["human_rationale"]["weaknesses"]}

Score from 1–10:
- score_reasonableness
- weakness_identification
- jd_alignment_consideration

Return JSON:
score_reasonableness, weakness_identification, jd_alignment_consideration
"""

    scores = await llm_judge(prompt)

    return {
        "score_reasonableness": scores["score_reasonableness"],
        "weakness_identification": scores["weakness_identification"],
        "jd_alignment_consideration": scores["jd_alignment_consideration"]
    }


# ---------------------------------
# Coach Evaluation
# ---------------------------------
async def evaluate_coach(case: Dict) -> Dict[str, float]:
    prompt = f"""
Evaluate the coaching feedback quality.

JOB DESCRIPTION:
{case["job_description"]["full_text"]}

RESUME:
{case["resume"]["full_text"]}

EVALUATOR WEAKNESSES:
{case["evaluator"]["human_rationale"]["weaknesses"]}

COACH FEEDBACK:
{case["coach"]["human_feedback"]}

Score from 1–10:
- weakness_coverage
- actionability
- grounding

Return JSON:
weakness_coverage, actionability, grounding
"""

    scores = await llm_judge(prompt)

    return {
        "weakness_coverage": scores["weakness_coverage"],
        "actionability": scores["actionability"],
        "grounding": scores["grounding"]
    }


# ---------------------------------
# Run & Aggregate
# ---------------------------------
async def run_all():
    interviewer_metrics = {
        "jd_relevance": [],
        "resume_alignment": [],
        "difficulty_alignment": []
    }

    evaluator_metrics = {
        "score_reasonableness": [],
        "weakness_identification": [],
        "jd_alignment_consideration": []
    }

    coach_metrics = {
        "weakness_coverage": [],
        "actionability": [],
        "grounding": []
    }
    for case in CASES:
    # -------- Interviewer --------
        interviewer_scores = await evaluate_interviewer(case)

        if not isinstance(interviewer_scores, dict):
            raise TypeError(
                f"evaluate_interviewer must return dict, got {type(interviewer_scores)}"
            )

        for k in interviewer_metrics:
            interviewer_metrics[k].append(interviewer_scores[k])

    # -------- Evaluator --------
        evaluator_scores = await evaluate_evaluator(case)

        if not isinstance(evaluator_scores, dict):
            raise TypeError(
                f"evaluate_evaluator must return dict, got {type(evaluator_scores)}"
            )

        for k in evaluator_metrics:
            evaluator_metrics[k].append(evaluator_scores[k])

    # -------- Coach --------
        coach_scores = await evaluate_coach(case)

        if not isinstance(coach_scores, dict):
            raise TypeError(
                f"evaluate_coach must return dict, got {type(coach_scores)}"
            )

        for k in coach_metrics:
            coach_metrics[k].append(coach_scores[k])

    # -------- Compute averages --------
    def avg(values):
        return mean(values) if values else 0.0

    interviewer_avgs = {k: avg(v) for k, v in interviewer_metrics.items()}
    evaluator_avgs = {k: avg(v) for k, v in evaluator_metrics.items()}
    coach_avgs = {k: avg(v) for k, v in coach_metrics.items()}

    interviewer_overall = avg(interviewer_avgs.values())
    evaluator_overall = avg(evaluator_avgs.values())
    coach_overall = avg(coach_avgs.values())

    # -------- Print results --------
    print("\n===== FINAL AVERAGE SCORES (1–10) =====\n")

    print("INTERVIEWER")
    for k, v in interviewer_avgs.items():
        print(f"  {k:30s}: {v:.2f}")
    print(f"  {'overall_interviewer_score':30s}: {interviewer_overall:.2f}\n")

    print("EVALUATOR")
    for k, v in evaluator_avgs.items():
        print(f"  {k:30s}: {v:.2f}")
    print(f"  {'overall_evaluator_score':30s}: {evaluator_overall:.2f}\n")

    print("COACH")
    for k, v in coach_avgs.items():
        print(f"  {k:30s}: {v:.2f}")
    print(f"  {'overall_coach_score':30s}: {coach_overall:.2f}\n")

    print(f"Total Cases Evaluated: {len(CASES)}")


if __name__ == "__main__":
    asyncio.run(run_all())