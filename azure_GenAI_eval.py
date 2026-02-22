"""
Azure AI Evaluation runner for agentic interview system.

Runs Azure built-in evaluators separately for:
1. Interviewer
2. Evaluator
3. Coach

NOTE:
- This does NOT replace deterministic or cosine metrics
- This is for observability / sanity checks / dashboards
"""

from azure.ai.evaluation import evaluate
from azure.ai.evaluation import (
    evaluate,
    RelevanceEvaluator,
    GroundednessEvaluator,
)

import os
from dotenv import load_dotenv

load_dotenv()


model_config = {
    "azure_endpoint": os.environ.get("AZURE_OPENAI_ENDPOINT"),
    "api_key": os.environ.get("AZURE_OPENAI_API_KEY"),
    "azure_deployment": os.environ.get("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
}

# ---------------------------------
# Azure evaluators
# ---------------------------------
print("Model config OK:", model_config)

relevance_evaluator = RelevanceEvaluator(model_config=model_config)
groundedness_evaluator = GroundednessEvaluator(model_config=model_config)

# OPTIONAL: Azure AI Foundry project (can be None)
azure_ai_project = "https://aravi-ml2kwq85-eastus2.services.ai.azure.com/api/projects/aravi-ml2kwq85-eastus2_project" # or your AzureAIProject instance

DATASET_PATH = "eva_dataset.jsonl"

# ======================================================
# 1️ INTERVIEWER EVALUATION
# ======================================================
# Question should be relevant to JD + Resume + Difficulty
# ======================================================

def run_interviewer_eval():
    print("Running Interviewer Azure Evaluation...")

    return evaluate(
        data=DATASET_PATH,
        evaluators={
            "relevance": relevance_evaluator,
        },
        evaluator_config={
            "relevance": {
                "column_mapping": {
                    "query": "${data.job_description.full_text}",
                    "response": "${data.interviewer.question}"
                }
            }
        },
        azure_ai_project=azure_ai_project,
        output_path="./azure_interviewer_eval.json"
    )


# ======================================================
# 2️ EVALUATOR EVALUATION
# ======================================================
# Answer should be relevant to Question + JD + Resume
# ======================================================

def run_evaluator_eval():
    print("Running Evaluator Azure Evaluation...")

    return evaluate(
        data=DATASET_PATH,
        evaluators={
            "relevance": relevance_evaluator,
        },
        evaluator_config={
            "relevance": {
                "column_mapping": {
                    "query": "${data.job_description.full_text}",
                    "response": "${data.candidate.answer}"
                }
            }
        },
        azure_ai_project=azure_ai_project,
        output_path="./azure_evaluator_eval.json"
    )


# ======================================================
# 3️ COACH EVALUATION
# ======================================================
# Feedback should be grounded in Answer + JD + Resume
# ======================================================

def run_coach_eval():
    print("Running Coach Azure Evaluation...")

    return evaluate(
        data=DATASET_PATH,
        evaluators={
            "relevance": relevance_evaluator,
            "groundedness": groundedness_evaluator,
        },
        evaluator_config={
            "relevance": {
                "column_mapping": {
                    "query": "${data.candidate.answer}",
                    "response": "${data.coach.human_feedback}"
                }
            },
            "groundedness": {
                "column_mapping": {
                    "context": "${data.job_description.full_text}",
                    "response": "${data.coach.human_feedback}"
                }
            }
        },
        azure_ai_project=azure_ai_project,
        output_path="./azure_coach_eval.json"
    )


# ======================================================
# MAIN
# ======================================================

if __name__ == "__main__":
    print("\n===== AZURE AGENTIC EVALUATION START =====\n")

    interviewer_result = run_interviewer_eval()
    evaluator_result = run_evaluator_eval()
    coach_result = run_coach_eval()

    print("\n===== AZURE AGENTIC EVALUATION COMPLETE =====")
    print("\nOutputs:")
    print(" - azure_interviewer_eval.json")
    print(" - azure_evaluator_eval.json")
    print(" - azure_coach_eval.json")