from agent_framework import ChatAgent
from agent_framework.azure import AzureOpenAIResponsesClient
from app.prompts import EVALUATOR_SYSTEM

def build_evaluator(client: AzureOpenAIResponsesClient) -> ChatAgent:
    return ChatAgent(
        chat_client=client,
        name="EvaluatorAgent",
        instructions=EVALUATOR_SYSTEM.strip(),
    )
