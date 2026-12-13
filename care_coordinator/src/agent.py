"""MLflow ResponsesAgent entry point (models-from-code) for the care coordinator.

Logged with ``mlflow.pyfunc.log_model(python_model="src/agent.py", code_paths=["src/carecoord"], model_config=...)``.
The signed-in patient comes from ``custom_inputs.patient_id``. In a deployed app this value is set
by the application from the authenticated identity, never typed by the user.
"""

import uuid
from datetime import date

import mlflow
from mlflow.models import ModelConfig
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse

DEFAULT_CONFIG = {
    "catalog": "labuser19096840_1797111395",
    "schema": "care_coord_dev",
    "llm_endpoint": "databricks-claude-sonnet-4-6",
    "vs_endpoint": "ls-docintel-vs",
    "vs_index": "labuser19096840_1797111395.care_coord_dev.care_docs_index",
    "retrieval_mode": "vector_search",  # or "embeddings" (Delta table document_embeddings)
    "embedding_endpoint": "databricks-gte-large-en",
    "warehouse_id": "",
    "max_hops": 4,
}


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


class CareCoordinatorAgent(ResponsesAgent):
    def __init__(self, config: dict):
        self.config = config
        self._coordinator = None

    def _build(self):
        from databricks_langchain import ChatDatabricks

        from carecoord.backends import SparkBackend, StatementExecutionBackend
        from carecoord.graph import CareCoordinator
        from carecoord.retrieval import EmbeddingRetriever, VectorSearchRetriever

        c = self.config
        if c.get("warehouse_id"):
            backend = StatementExecutionBackend(c["warehouse_id"], c["catalog"], c["schema"])
        else:
            from pyspark.sql import SparkSession

            backend = SparkBackend(SparkSession.getActiveSession(), c["catalog"], c["schema"])
        if c.get("retrieval_mode") == "embeddings":
            from databricks_langchain import DatabricksEmbeddings

            emb = DatabricksEmbeddings(endpoint=c["embedding_endpoint"])
            retriever = EmbeddingRetriever(backend.select_all("document_embeddings"), emb.embed_query)
        else:
            retriever = VectorSearchRetriever(c["vs_endpoint"], c["vs_index"])
        llm = ChatDatabricks(endpoint=c["llm_endpoint"], temperature=0)
        return CareCoordinator(llm, backend, retriever, max_hops=int(c.get("max_hops", 4)), today=date.today())

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        if self._coordinator is None:
            self._coordinator = self._build()
        msgs = [m.model_dump() if hasattr(m, "model_dump") else dict(m) for m in request.input]
        turns = [{"role": m.get("role", "user"), "content": _content_text(m.get("content"))} for m in msgs if m.get("content")]
        patient_id = (request.custom_inputs or {}).get("patient_id")
        if not patient_id or not turns:
            text = "Missing signed-in patient (custom_inputs.patient_id) or message."
            return ResponsesAgentResponse(output=[self.create_text_output_item(text=text, id=str(uuid.uuid4()))])
        result = self._coordinator.invoke(turns[-1]["content"], patient_id, history=turns[:-1])
        try:
            mlflow.update_current_trace(tags={"route": ",".join(result["route_history"])})
        except Exception:
            pass
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=result["response"], id=str(uuid.uuid4()))],
            custom_outputs={"route_history": result["route_history"], "escalated": result["escalated"],
                            "tools_called": [t["tool"] for t in result["tool_log"]]},
        )


mlflow.langchain.autolog()
AGENT = CareCoordinatorAgent(ModelConfig(development_config=DEFAULT_CONFIG).to_dict())
mlflow.models.set_model(AGENT)
