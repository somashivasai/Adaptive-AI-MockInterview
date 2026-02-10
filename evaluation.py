import json
import asyncio
from typing import Dict, Any

from agent_framework.azure import AzureOpenAIResponsesClient
from app.orchestrator import InterviewOrchestrator
from app.state import InterviewState


# ---------------------------------
# Load evaluation dataset
# ---------------------------------
with open("evaluation_dataset.json", "r") as f:
    EVAL_DATASET = json.load(f)


client = AzureOpenAIResponsesClient()
orchestrator = InterviewOrchestrator(client)

from agent_framework import ChatAgent

judge_agent = ChatAgent(
    chat_client=client,
    name="JudgeAgent",
    instructions="""
You are an evaluation judge.
Return ONLY JSON.
"""
)

# ---------------------------------
# Generic LLM Judge
# ---------------------------------
async def llm_judge(prompt: str):
    result = await judge_agent.run(prompt)
    return result.text



# ---------------------------------
# 1️ Interviewer Evaluation
# ---------------------------------
async def evaluate_interviewer(item):
    state = InterviewState(
        jd_text=item["job_description"],
        resume_text=item["resume"],
        difficulty=item["difficulty"]
    )

    question = await orchestrator.ask_question(state)

    judge_prompt = f"""
You are evaluating an interview question.

QUESTION:
{question}

EXPECTED TASK:
{item['expected']['task']}

EXPECTED TOPICS:
{item['expected']['topic_keywords']}

EXPECTED DIFFICULTY:
{item['expected']['difficulty_level']}

Rate from 1–5:
- Task adherence
- Topic relevance
- Difficulty alignment

Return JSON with keys:
task_adherence, topic_relevance, difficulty_alignment, comments
"""

    evaluation = await llm_judge(judge_prompt)

    return {
        "id": item["id"],
        "question": question,
        "evaluation": evaluation
    }


# ---------------------------------
# 2️ Evaluator Agent Evaluation
# ---------------------------------
async def evaluate_evaluator(item):
    judge_prompt = f"""
You are validating an evaluation of a candidate answer.

QUESTION:
{item['question']}

ANSWER:
{item['answer']}

EXPECTED SCORE RANGE:
{item['expected']['overall_score_range']}

EXPECTED WEAKNESSES:
{item['expected']['must_identify_weaknesses']}

Check:
- Is the score reasonable?
- Are weaknesses correctly identified?
- Is JD alignment mentioned?

Return JSON:
valid (true/false), justification
"""

    evaluation = await llm_judge(judge_prompt)

    return {
        "id": item["id"],
        "evaluation": evaluation
    }


# ---------------------------------
# 3️ Coach Feedback Evaluation
# ---------------------------------
async def evaluate_coach(item):
    judge_prompt = f"""
You are evaluating coaching feedback quality.

EVALUATION SUMMARY:
{item['evaluation_summary']}

EXPECTED:
- Actionable feedback
- Weakness coverage
- Sample answer
- Grounded in resume

Return JSON:
actionable (true/false),
grounded (true/false),
clarity_score (1-5),
comments
"""

    evaluation = await llm_judge(judge_prompt)

    return {
        "id": item["id"],
        "evaluation": evaluation
    }


# ---------------------------------
# Run All Evaluations
# ---------------------------------
async def run_all():
    results = []

    for item in EVAL_DATASET:
        if item["stage"] == "interviewer":
            results.append(await evaluate_interviewer(item))
        elif item["stage"] == "evaluator":
            results.append(await evaluate_evaluator(item))
        elif item["stage"] == "coach":
            results.append(await evaluate_coach(item))

    print("\n===== EVALUATION RESULTS =====\n")
    for r in results:
        print(r)
        print("-" * 80)


if __name__ == "__main__":
    asyncio.run(run_all())
