import asyncio

from agent_framework.azure import AzureOpenAIResponsesClient
from dotenv import load_dotenv
from app.state import InterviewState
from app.orchestrator import InterviewOrchestrator
from app.utils import prompt_text_or_file, prompt_difficulty

async def main():
    load_dotenv()

    print("\n=== Adaptive Mock Interview (Microsoft Agent Framework) ===")

    jd_text = prompt_text_or_file("Job Description")
    resume_text = prompt_text_or_file("Resume")

    difficulty = prompt_difficulty(default="medium")

    client = AzureOpenAIResponsesClient()  # reads AZURE_* env vars
    orchestrator = InterviewOrchestrator(client)

    state = InterviewState(
        jd_text=jd_text,
        resume_text=resume_text,
        target_role="Candidate",
        difficulty=difficulty,
    )

    print("\n=== Interview Started ===\n")

    for _ in range(5):
        q = await orchestrator.ask_question(state)
        print(f"\n[Interviewer | difficulty={state.difficulty}]")
        print(q)

        ans = input("\nYour answer: ").strip()
        evaluation = await orchestrator.evaluate_answer(state, q, ans)
        feedback = await orchestrator.generate_feedback(state, q, ans, evaluation)

        # update difficulty
        state.last_scores = evaluation
        prev = state.difficulty
        state.update_difficulty()

        print("\n[Evaluator]")
        print(evaluation)

        print("\n[Coach Feedback]")
        print(feedback)

        print(f"\n[Difficulty Update] {prev} -> {state.difficulty}\n")

    print("\n=== Interview Finished ===\n")

if __name__ == "__main__":
    asyncio.run(main())
