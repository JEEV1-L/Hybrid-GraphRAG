from types import SimpleNamespace

from fastapi.testclient import TestClient

import src.retrieval.graph_rag as graph_rag_module
from src.api.main import app
from src.retrieval.schemas import RAGResponse


class _MockCompletions:
    """Offline mock for OpenAI chat.completions.create."""

    def create(self, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=(
                            "The ESP32-S3 supports I2C and SPI at 3.3V "
                            "[esp32_s3_datasheet, Page 1], and compatible sensors such as "
                            "the BME280 support I2C and SPI interfaces "
                            "[bme280_sensor_datasheet, Page 1]."
                        )
                    )
                )
            ]
        )


class _MockLLMClient:
    """Minimal OpenAI-compatible mock client for offline synthesis testing."""

    def __init__(self) -> None:
        self.chat = SimpleNamespace(completions=_MockCompletions())


def test_fastapi_e2e_hybrid_graph_and_stats(monkeypatch) -> None:
    """Verify /health, /graph/stats, and /query end-to-end with mocked LLM synthesis."""
    monkeypatch.setattr(
        graph_rag_module,
        "_build_sync_llm_client",
        lambda provider=None: (_MockLLMClient(), "mock-model"),
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["graph_nodes"] > 0
        assert health_data["graph_edges"] > 0

        stats_resp = client.get("/graph/stats")
        assert stats_resp.status_code == 200
        stats_data = stats_resp.json()
        assert stats_data["node_count"] == health_data["graph_nodes"]
        assert stats_data["edge_count"] == health_data["graph_edges"]
        assert len(stats_data["top_hub_entities"]) == 10

        query_resp = client.post(
            "/query",
            json={
                "question": "Which sensors connect to ESP32-S3 via I2C or SPI at 3.3V?",
                "top_k": 6,
                "mode": "hybrid_graph",
            },
        )
        assert query_resp.status_code == 200
        rag_result = RAGResponse.model_validate(query_resp.json())

        assert rag_result.route_used == "multi_hop_graph"
        assert len(rag_result.subgraph_triples) > 0
        assert len(rag_result.contexts) > 0
        distinct_docs = {ctx.doc_id for ctx in rag_result.contexts}
        assert len(distinct_docs) >= 2
        assert rag_result.answer
