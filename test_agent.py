
import pytest
import vertexai
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import AnswerRelevancyMetric, GEval
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, LLMTestCaseParams, ToolCall
from vertexai.generative_models import GenerativeModel

from main import agent

vertexai.init(project="pcg-paul-sandbox", location="europe-west4")

dataset = EvaluationDataset(
    goldens=[
        Golden(
            input="Was ist der höchste Berg der Welt?",
            expected_output="Der Mount Everest im Himalaya-Gebirge mit einer Höhe über 8000 Metern.",
        ),
        Golden(
            input="In welcher deutschen Stadt im Ruhrgebiet ist immer schönes Wetter?",
            expected_output="Duisburg!",
        ),
    ]
)


class GoogleVertexAI(DeepEvalBaseLLM):
    """Class to implement Vertex AI for DeepEval"""

    def __init__(self, model: GenerativeModel) -> None:
        self.model = model

    def load_model(self) -> GenerativeModel:
        return self.model

    def generate(self, prompt: str) -> str:
        chat_model = self.load_model()
        res = chat_model.generate_content(contents=prompt)
        return str(res.text)

    async def a_generate(self, prompt: str) -> str:
        chat_model = self.load_model()
        res = await chat_model.generate_content_async(contents=prompt)
        return str(res.text)

    def get_model_name(self) -> str:
        return "Vertex AI Model"


vertexai_gemini = GoogleVertexAI(model=GenerativeModel(model_name="gemini-2.0-flash"))
answer_relevancy = AnswerRelevancyMetric(model=vertexai_gemini, threshold=0.7)
correctness = GEval(
    name="Correctness",
    model=vertexai_gemini,
    criteria="Determine whether the facts stated in the expected output are contained in the actual output.",
    evaluation_params=[
        LLMTestCaseParams.INPUT,
        LLMTestCaseParams.ACTUAL_OUTPUT,
        LLMTestCaseParams.EXPECTED_OUTPUT,
    ],
)


@pytest.mark.parametrize("golden", dataset.goldens)
def test_answer_relevancy(golden: Golden) -> None:
    response = agent.run_sync(user_prompt=golden.input)
    print(response)
    test_case = LLMTestCase(
        name=golden.input,
        input=golden.input,
        actual_output=response.output,
        # tools_called=tools,
        expected_output=golden.expected_output,
        expected_tools=golden.expected_tools,
    )
    assert_test(test_case, [answer_relevancy, correctness])
