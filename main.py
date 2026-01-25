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

    rounds = 5
    for _ in range(rounds):
        input("\nPress Enter when you're ready for the next question...")

        q = await orchestrator.ask_question(state)
        print(f"\n[Interviewer | difficulty={state.difficulty}]")
        print(q)

        # Ensure user doesn't accidentally submit an empty answer
        ans = input("\nYour answer (type SKIP to skip): ").strip()
        while not ans:
            print("Answer cannot be empty. Please type an answer (or type SKIP to skip).")
            ans = input("Your answer: ").strip()

        if ans.upper() == "SKIP":
            ans = "(SKIPPED)"

        # IMPORTANT: This assumes you updated orchestrator.run_turn to accept (question, answer)
        # as discussed:
        #   async def run_turn(self, state, question, answer) -> Turn
        turn = await orchestrator.run_turn(state, q, ans)

        print("\n[Evaluator]")
        print(turn.evaluation)

        print("\n[Coach Feedback]")
        print(turn.feedback)

        print(f"\n[Difficulty Update] used={turn.difficulty} -> now={state.difficulty}\n")

    print("\n=== Interview Finished ===\n")


if __name__ == "__main__":
    asyncio.run(main())
