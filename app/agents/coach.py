from agent_framework import ChatAgent
from agent_framework.azure import AzureOpenAIResponsesClient
from app.prompts import COACH_SYSTEM

def build_coach(client: AzureOpenAIResponsesClient) -> ChatAgent:
    return ChatAgent(
        chat_client=client,
        name="FeedbackCoachAgent",
        instructions=COACH_SYSTEM.strip(),
    )
