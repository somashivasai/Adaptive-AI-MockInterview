from agent_framework import ChatAgent
from agent_framework.azure import AzureOpenAIResponsesClient
from app.prompts import INTERVIEWER_SYSTEM

def build_interviewer(client: AzureOpenAIResponsesClient) -> ChatAgent:
    return ChatAgent(
        chat_client=client,
        name="InterviewerAgent",
        instructions=INTERVIEWER_SYSTEM.strip(),
    )
