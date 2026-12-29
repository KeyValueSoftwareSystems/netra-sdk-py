"""Datasets: item name and tags on create and fetch, and what the public methods return on success and failure."""

import logging
from typing import Any, Callable, Dict, List, cast
from unittest.mock import MagicMock

import httpx
import pytest

from netra.config import Config
from netra.evaluation.api import Evaluation
from netra.evaluation.client import EvaluationHttpClient
from netra.evaluation.models import DatasetItem, DatasetRecord, GetDatasetItemsResponse
from netra.evaluation.utils import build_item_payload
from netra.netra_logger import NOTICE_LOGGER_NAME

CLIENT_LOGGER_NAME = "netra.evaluation.client"
CREATED_DATASET = {
    "id": "dataset-1",
    "name": "Refunds",
    "tags": ["billing"],
    "turnType": "multi",
    "datasetType": "image",
    "projectId": "project-1",
    "organizationId": "org-1",
    "createdBy": "user-1",
    "updatedBy": "user-1",
    "createdAt": "2026-12-01T00:00:00.000Z",
    "updatedAt": "2026-12-01T00:00:00.000Z",
    "deletedAt": None,
}
CREATED_ITEM = {
    "id": "item-1",
    "datasetId": "dataset-1",
    "projectId": "project-1",
    "organizationId": "org-1",
    "source": "sdk",
    "sourceId": None,
    "input": "hi",
    "expectedOutput": "hello",
    "metadata": {"cost": 1},
    "tags": ["billing"],
    "isActive": True,
    "createdBy": "user-1",
    "updatedBy": "user-1",
    "createdAt": "2026-12-01T00:00:00.000Z",
    "updatedAt": "2026-12-01T00:00:00.000Z",
    "deletedAt": None,
}


def _client_with_mock_http() -> tuple[EvaluationHttpClient, MagicMock]:
    client = EvaluationHttpClient.__new__(EvaluationHttpClient)
    http = MagicMock()
    response = MagicMock()
    response.json.return_value = {"data": {"id": "item-1"}}
    http.post.return_value = response
    client._client = http
    return client, http


def _posted_payload(http: MagicMock) -> Dict[str, Any]:
    return cast(Dict[str, Any], http.post.call_args.kwargs["json"])


class TestAddDatasetItemName:
    def test_name_is_sent_as_scenario_name(self) -> None:
        client, http = _client_with_mock_http()

        client.add_dataset_item("dataset-1", DatasetItem(input="hi", name="Refund flow", tags=["billing"]))

        payload = _posted_payload(http)
        assert payload["metadata"] == {"scenarioName": "Refund flow"}
        assert payload["tags"] == ["billing"]
        assert "name" not in payload

    def test_name_is_merged_with_existing_metadata(self) -> None:
        client, http = _client_with_mock_http()

        client.add_dataset_item("dataset-1", DatasetItem(input="hi", name="Refund flow", metadata={"cost": 1}))

        assert _posted_payload(http)["metadata"] == {"cost": 1, "scenarioName": "Refund flow"}

    def test_explicit_scenario_name_wins(self) -> None:
        client, http = _client_with_mock_http()
        item = DatasetItem(input="hi", name="From name", metadata={"scenarioName": "From metadata"})

        client.add_dataset_item("dataset-1", item)

        assert _posted_payload(http)["metadata"] == {"scenarioName": "From metadata"}

    def test_caller_metadata_is_not_mutated(self) -> None:
        client, _http = _client_with_mock_http()
        metadata: Dict[str, Any] = {"cost": 1}

        client.add_dataset_item("dataset-1", DatasetItem(input="hi", name="Refund flow", metadata=metadata))

        assert metadata == {"cost": 1}

    def test_without_name_payload_is_unchanged(self) -> None:
        client, http = _client_with_mock_http()

        client.add_dataset_item("dataset-1", DatasetItem(input="hi"))

        assert _posted_payload(http) == {"input": "hi", "expectedOutput": None, "tags": None, "metadata": None}


class TestGetDatasetNameAndTags:
    def _get_dataset(self, items: List[Dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> List[DatasetRecord]:
        monkeypatch.setattr(EvaluationHttpClient, "get_dataset", lambda _self, _dataset_id: items)
        result = cast(GetDatasetItemsResponse, Evaluation(Config(app_name="dataset-test")).get_dataset("dataset-1"))
        return result.items

    def test_name_and_tags_are_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        items = [{"id": "item-1", "datasetId": "dataset-1", "input": "hi", "name": "Refund flow", "tags": ["a"]}]

        [record] = self._get_dataset(items, monkeypatch)

        assert record.name == "Refund flow"
        assert record.tags == ["a"]

    def test_missing_name_and_tags_default_to_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        items = [{"id": "item-1", "datasetId": "dataset-1", "input": "hi"}]

        [record] = self._get_dataset(items, monkeypatch)

        assert record.name is None
        assert record.tags == []

    def test_malformed_name_and_tags_are_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        items = [{"id": "item-1", "datasetId": "dataset-1", "input": "hi", "name": 5, "tags": ["a", 3, None]}]

        [record] = self._get_dataset(items, monkeypatch)

        assert record.name is None
        assert record.tags == ["a"]

    def test_non_list_tags_are_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        items = [{"id": "item-1", "datasetId": "dataset-1", "input": "hi", "tags": "a"}]

        [record] = self._get_dataset(items, monkeypatch)

        assert record.tags == []


class TestLocalRunItemName:
    """`run_test_suite` with local items (no dataset item id) sends the name with the run item."""

    def _context(self, item: Any) -> Any:
        return Evaluation(Config(app_name="dataset-test"))._create_item_context(0, item)

    def test_name_is_sent_as_scenario_name(self) -> None:
        ctx = self._context(DatasetItem(input="hi", name="Refund flow"))

        payload = build_item_payload(ctx, "pending")

        assert payload["metadata"] == {"scenarioName": "Refund flow"}
        assert "datasetItemId" not in payload

    def test_name_is_merged_with_existing_metadata(self) -> None:
        ctx = self._context(DatasetItem(input="hi", name="Refund flow", metadata={"cost": 1}))

        assert ctx.metadata == {"cost": 1, "scenarioName": "Refund flow"}

    def test_explicit_scenario_name_wins(self) -> None:
        ctx = self._context(DatasetItem(input="hi", name="From name", metadata={"scenarioName": "From metadata"}))

        assert ctx.metadata == {"scenarioName": "From metadata"}

    def test_caller_metadata_is_not_mutated(self) -> None:
        metadata: Dict[str, Any] = {"cost": 1}

        self._context(DatasetItem(input="hi", name="Refund flow", metadata=metadata))

        assert metadata == {"cost": 1}

    def test_without_name_metadata_is_unchanged(self) -> None:
        metadata: Dict[str, Any] = {"cost": 1}

        assert self._context(DatasetItem(input="hi", metadata=metadata)).metadata == {"cost": 1}
        assert self._context(DatasetItem(input="hi")).metadata is None

    def test_dataset_record_is_sent_by_id(self) -> None:
        record = DatasetRecord(id="item-1", input="hi", dataset_id="dataset-1", name="Refund flow")

        payload = build_item_payload(self._context(record), "pending")

        assert payload["datasetItemId"] == "item-1"
        assert "metadata" not in payload


def _evaluation_with_backend(handler: Callable[[httpx.Request], httpx.Response]) -> Evaluation:
    evaluation = Evaluation(Config(app_name="dataset-test"))
    evaluation._client._client = httpx.Client(base_url="http://netra.test", transport=httpx.MockTransport(handler))
    return evaluation


def _uninitialised_evaluation(monkeypatch: pytest.MonkeyPatch) -> Evaluation:
    for name in ("NETRA_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(name, raising=False)
    return Evaluation(Config(app_name="dataset-test"))


def _error_notices(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [r.getMessage() for r in caplog.records if r.name == NOTICE_LOGGER_NAME and r.levelno == logging.ERROR]


def _client_info_logs(caplog: pytest.LogCaptureFixture) -> List[str]:
    return [r.getMessage() for r in caplog.records if r.name == CLIENT_LOGGER_NAME and r.levelno == logging.INFO]


def _server_error(_request: httpx.Request) -> httpx.Response:
    return httpx.Response(500, json={"error": {"message": "database unavailable"}})


def _refuse_connection(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("connection refused", request=request)


def _time_out(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("read timed out", request=request)


FAILED_REQUESTS = [
    pytest.param(_server_error, "database unavailable", id="http_error"),
    pytest.param(_refuse_connection, "connection refused", id="network_error"),
    pytest.param(_time_out, "read timed out", id="timeout"),
]
BODIES_WITHOUT_DATA = [
    pytest.param({"success": True}, id="missing_data"),
    pytest.param({"data": None}, id="null_data"),
    pytest.param({"data": {}}, id="empty_data"),
    pytest.param({"data": []}, id="empty_list_data"),
    pytest.param({"data": "created"}, id="non_object_data"),
    pytest.param([], id="non_object_body"),
]
BODIES_WITHOUT_ITEM_LIST = [
    pytest.param({"success": True}, id="missing_data"),
    pytest.param({"data": None}, id="null_data"),
    pytest.param({"data": {}}, id="empty_object_data"),
    pytest.param({"data": {"input": "secret prompt text"}}, id="object_data"),
    pytest.param({"data": "secret prompt text"}, id="string_data"),
    pytest.param({"data": 5}, id="number_data"),
    pytest.param([], id="non_object_body"),
]


class TestCreateDatasetResult:
    def test_success_returns_the_response_object(self) -> None:
        evaluation = _evaluation_with_backend(lambda _request: httpx.Response(201, json={"data": CREATED_DATASET}))

        result = evaluation.create_dataset("Refunds")

        assert result.model_dump() == {
            "id": "dataset-1",
            "name": "Refunds",
            "tags": ["billing"],
            "turn_type": "multi",
            "dataset_type": "image",
            "project_id": "project-1",
            "organization_id": "org-1",
            "created_by": "user-1",
            "updated_by": "user-1",
            "created_at": "2026-12-01T00:00:00.000Z",
            "updated_at": "2026-12-01T00:00:00.000Z",
            "deleted_at": None,
        }

    @pytest.mark.parametrize(("handler", "reason"), FAILED_REQUESTS)
    def test_failed_request_returns_none(
        self, handler: Callable[[httpx.Request], httpx.Response], reason: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert _evaluation_with_backend(handler).create_dataset("Refunds") is None
        assert _error_notices(caplog) == [f"netra.evaluation: Failed to create dataset: {reason}"]

    @pytest.mark.parametrize("body", BODIES_WITHOUT_DATA)
    def test_response_without_data_returns_none_and_is_logged(
        self, body: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        evaluation = _evaluation_with_backend(lambda _request: httpx.Response(201, json=body))

        with caplog.at_level(logging.INFO, logger=CLIENT_LOGGER_NAME):
            result = evaluation.create_dataset("Refunds")

        assert result is None
        assert _error_notices(caplog) == ["netra.evaluation: Failed to create dataset: response has no dataset data"]
        assert _client_info_logs(caplog) == []  # The client logs success at INFO.


class TestAddDatasetItemResult:
    def test_success_returns_the_created_item(self, caplog: pytest.LogCaptureFixture) -> None:
        evaluation = _evaluation_with_backend(lambda _request: httpx.Response(201, json={"data": CREATED_ITEM}))

        result = evaluation.add_dataset_item("dataset-1", DatasetItem(input="hi"))

        assert result.model_dump() == {
            "id": "item-1",
            "dataset_id": "dataset-1",
            "project_id": "project-1",
            "organization_id": "org-1",
            "source": "sdk",
            "source_id": None,
            "input": "hi",
            "expected_output": "hello",
            "metadata": {"cost": 1},
            "tags": ["billing"],
            "is_active": True,
            "created_by": "user-1",
            "updated_by": "user-1",
            "created_at": "2026-12-01T00:00:00.000Z",
            "updated_at": "2026-12-01T00:00:00.000Z",
            "deleted_at": None,
        }
        assert _error_notices(caplog) == []

    @pytest.mark.parametrize(("handler", "reason"), FAILED_REQUESTS)
    def test_failed_request_returns_none_and_is_logged(
        self, handler: Callable[[httpx.Request], httpx.Response], reason: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        result = _evaluation_with_backend(handler).add_dataset_item("dataset-1", DatasetItem(input="hi"))

        assert result is None
        assert _error_notices(caplog) == [f"netra.evaluation: Failed to add item to dataset 'dataset-1': {reason}"]

    @pytest.mark.parametrize("body", BODIES_WITHOUT_DATA)
    def test_response_without_data_returns_none_and_is_logged(
        self, body: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        evaluation = _evaluation_with_backend(lambda _request: httpx.Response(201, json=body))

        with caplog.at_level(logging.INFO, logger=CLIENT_LOGGER_NAME):
            result = evaluation.add_dataset_item("dataset-1", DatasetItem(input="hi"))

        assert result is None
        assert _error_notices(caplog) == [
            "netra.evaluation: Failed to add item to dataset 'dataset-1': response has no item data"
        ]
        assert _client_info_logs(caplog) == []

    def test_uninitialised_client_returns_none_and_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        result = _uninitialised_evaluation(monkeypatch).add_dataset_item("dataset-1", DatasetItem(input="hi"))

        assert result is None
        assert _error_notices(caplog) == [
            "netra.evaluation: Evaluation client is not initialized; cannot add item to dataset"
        ]


class TestGetDatasetResult:
    def test_uninitialised_client_returns_none_and_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert _uninitialised_evaluation(monkeypatch).get_dataset("dataset-1") is None
        assert _error_notices(caplog) == [
            "netra.evaluation: Evaluation client is not initialized; cannot fetch dataset"
        ]

    @pytest.mark.parametrize("body", BODIES_WITHOUT_ITEM_LIST)
    def test_response_without_item_list_returns_none_and_is_logged(
        self, body: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        evaluation = _evaluation_with_backend(lambda _request: httpx.Response(200, json=body))

        with caplog.at_level(logging.INFO, logger=CLIENT_LOGGER_NAME):
            result = evaluation.get_dataset("dataset-1")

        assert result is None
        assert _error_notices(caplog) == [
            "netra.evaluation: Failed to fetch dataset 'dataset-1': response has no item list"
        ]
        assert _client_info_logs(caplog) == []

    def test_empty_dataset_returns_none_without_logging_a_failure(self, caplog: pytest.LogCaptureFixture) -> None:
        evaluation = _evaluation_with_backend(lambda _request: httpx.Response(200, json={"data": []}))

        assert evaluation.get_dataset("dataset-1") is None
        assert [r for r in caplog.records if r.name == NOTICE_LOGGER_NAME] == []

    def test_items_that_are_not_objects_are_skipped_and_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        items = [None, CREATED_ITEM, "secret prompt text", {**CREATED_ITEM, "id": "item-2"}]
        evaluation = _evaluation_with_backend(lambda _request: httpx.Response(200, json={"data": items}))

        result = evaluation.get_dataset("dataset-1")

        assert [record.id for record in result.items] == ["item-1", "item-2"]
        assert [r.getMessage() for r in caplog.records if r.name == NOTICE_LOGGER_NAME] == [
            "netra.evaluation: Skipping dataset item (no id): not an object",
            "netra.evaluation: Skipping dataset item (no id): not an object",
        ]
