import os
from dotenv import load_dotenv
load_dotenv()

model_config = {
    "azure_endpoint": os.environ.get("AZURE_OPENAI_ENDPOINT"),
    "api_key": os.environ.get("AZURE_OPENAI_API_KEY"),
    "azure_deployment": os.environ.get("AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"),
}


from azure.ai.evaluation import (
    RelevanceEvaluator,
    IntentResolutionEvaluator,
    TaskAdherenceEvaluator,
    ResponseCompletenessEvaluator,
    GroundednessEvaluator
)

relevance_eval = RelevanceEvaluator(model_config=model_config, threshold=3)
intent_eval = IntentResolutionEvaluator(model_config=model_config, threshold=3)
task_eval = TaskAdherenceEvaluator(model_config=model_config)
completeness_eval = ResponseCompletenessEvaluator(model_config=model_config)
groundedness_eval = GroundednessEvaluator(model_config=model_config)


#------------------------
# Interviewer Evaluation
#------------------------
def evaluate_interviewer(question, jd, resume):

    relevance_result = relevance_eval(
        query=f"{jd}\n\nResume:\n{resume}",
        response=question
    )

    intent_result = intent_eval(
        query=f"Generate interview question based on JD and Resume",
        response=question
    )

    return {
        "relevance": relevance_result,
        "intent_resolution": intent_result
    }



#------------------------
# Evaluator Evaluation
#------------------------
def evaluate_evaluator(question, answer, evaluation_json):

    intent_result = intent_eval(
        query=question,
        response=answer
    )

    completeness_result = completeness_eval(
        response=str(evaluation_json),
        ground_truth="Evaluation should reflect answer strengths, weaknesses, JD alignment"
    )

    return {
        "intent_resolution": intent_result,
        "evaluation_completeness": completeness_result
    }


#------------------------
# Coach Evaluation
#------------------------
def evaluate_coach(feedback, jd, resume, evaluation_json):

    groundedness_result = groundedness_eval(
        response=feedback,
        context=f"{jd}\n\nResume:\n{resume}\n\nEvaluation:\n{evaluation_json}"
    )

    completeness_result = completeness_eval(
        response=feedback,
        ground_truth="Feedback must include strengths, weaknesses, and actionable improvements"
    )

    return {
        "groundedness": groundedness_result,
        "completeness": completeness_result
    }


#---------------------------
# Run ALl Evaluations
#---------------------------

import json

def run_evaluations():

    with open("evaluation_dataset.json") as f:
        dataset = json.load(f)

    results = []

    for item in dataset:

        if item["stage"] == "interviewer":
            res = evaluate_interviewer(
                question=item.get("generated_question", ""),
                jd=item["job_description"],
                resume=item["resume"]
            )

        elif item["stage"] == "evaluator":
            res = evaluate_evaluator(
                question=item["question"],
                answer=item["answer"],
                evaluation_json=item.get("evaluation_output", {})
            )

        elif item["stage"] == "coach":
            res = evaluate_coach(
                feedback=item.get("coach_feedback", ""),
                jd=item.get("job_description", ""),
                resume=item.get("resume", ""),
                evaluation_json=item.get("evaluation_summary", {})
            )

        results.append({
            "id": item["id"],
            "result": res
        })

    print(json.dumps(results, indent=2))
