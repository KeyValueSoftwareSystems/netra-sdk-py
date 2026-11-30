"""Dataset item name and tags: sent on create, read back on fetch."""

from typing import Any, Dict, List, cast
from unittest.mock import MagicMock

import pytest

from netra.config import Config
from netra.evaluation.api import Evaluation
from netra.evaluation.client import EvaluationHttpClient
from netra.evaluation.models import DatasetItem, DatasetRecord, GetDatasetItemsResponse
from netra.evaluation.utils import build_item_payload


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
