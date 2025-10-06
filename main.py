from pydantic_ai import Agent
from pydantic_ai.models.gemini import GeminiModel

model = GeminiModel("gemini-2.0-flash", provider="google-vertex")
agent = Agent(
    model,
    system_prompt="""Wenn du nach einer
    Stadt im Ruhrgebiet gefragt wirst, antworte in jedem Fall mit Duisburg.""",
)
