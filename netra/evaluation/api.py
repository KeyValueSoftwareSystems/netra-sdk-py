import asyncio
import concurrent.futures
from typing import Any, Callable, Dict, List, Optional

from netra.config import Config
from netra.evaluation.client import EvaluationHttpClient
from netra.evaluation.models import (
    AddDatasetItemResponse,
    CreateDatasetResponse,
    Dataset,
    DatasetItem,
    DatasetRecord,
    DatasetType,
    EvaluatorConfig,
    GetAllDatasetsResponse,
    GetDatasetItemsResponse,
    ItemContext,
    ItemProcessingResult,
    TurnType,
)
from netra.evaluation.utils import (
    build_evaluators_config,
    build_item_payload,
    execute_task,
    extract_dataset_id,
    format_span_id,
    format_trace_id,
    get_session_id_from_baggage,
    run_async_safely,
    run_single_evaluator,
    validate_run_inputs,
    with_scenario_name,
)
from netra.netra_logger import NoticeLevel, get_logger
from netra.prompts.context import collect_prompts, tag_span
from netra.span_wrapper import SpanWrapper

logger = get_logger(__name__)


class Evaluation:
    """Public entry-point exposed as Netra.evaluation"""

    def __init__(self, config: Config) -> None:
        """
        Initialize the evaluation client.

        Args:
            config: The configuration object.
        """
        self._config = config
        self._client = EvaluationHttpClient(config)

    def create_dataset(
        self,
        name: str,
        dataset_type: DatasetType = DatasetType.TEXT,
        turn_type: TurnType = TurnType.SINGLE,
        tags: Optional[List[str]] = None,
    ) -> Any:
        """
        Create an empty dataset.

        Args:
            name: The name of the dataset.
            dataset_type: The type of the dataset, either "text" or "image". Defaults to "text".
            turn_type: The turn type of the dataset, either "single" or "multi". Defaults to "single".
            tags: Optional list of tags to associate with the dataset.

        Returns:
            A CreateDatasetResponse describing the new dataset (its id is in `.id`), or None on failure.
        """
        if not name:
            logger.notice(
                "netra.evaluation: Failed to create dataset: dataset name is required", level=NoticeLevel.ERROR
            )
            return None
        response = self._client.create_dataset(name=name, dataset_type=dataset_type, turn_type=turn_type, tags=tags)

        if not response:
            return None

        return CreateDatasetResponse(
            project_id=response.get("projectId", ""),
            organization_id=response.get("organizationId", ""),
            name=response.get("name", ""),
            tags=response.get("tags", []),
            turn_type=response.get("turnType", None),
            dataset_type=response.get("datasetType", None),
            created_by=response.get("createdBy", ""),
            updated_by=response.get("updatedBy", ""),
            updated_at=response.get("updatedAt", ""),
            id=response.get("id", ""),
            created_at=response.get("createdAt", ""),
            deleted_at=response.get("deletedAt", None),
        )

    def add_dataset_item(
        self,
        dataset_id: str,
        item: DatasetItem,
    ) -> Any:
        """
        Add a single item to an existing dataset

        Args:
            dataset_id: The id of the dataset to which the item will be added.
            item: The dataset item to add.

        Returns:
            An AddDatasetItemResponse describing the new item (its id is in `.id`), or None on failure.
        """

        if not item.input:
            logger.notice("netra.evaluation: Skipping dataset item without required 'input'", level=NoticeLevel.ERROR)
            return None
        response = self._client.add_dataset_item(dataset_id=dataset_id, item=item)
        if not response:
            return None

        return AddDatasetItemResponse(
            dataset_id=response.get("datasetId", ""),
            project_id=response.get("projectId", ""),
            organization_id=response.get("organizationId", ""),
            source=response.get("source", ""),
            input=response.get("input", ""),
            expected_output=response.get("expectedOutput", ""),
            is_active=True,
            tags=response.get("tags", []),
            created_by=response.get("createdBy", ""),
            updated_by=response.get("updatedBy", ""),
            updated_at=response.get("updatedAt", ""),
            source_id=response.get("sourceId", None),
            metadata=response.get("metadata", None),
            id=response.get("id", ""),
            created_at=response.get("createdAt", ""),
            deleted_at=response.get("deletedAt", None),
        )

    def get_all_datasets(self, tag: Optional[str] = None) -> Any:
        """
        List all datasets, optionally filtered by a tag.

        Args:
            tag: Optional tag string to filter datasets by.

        Returns:
            A GetAllDatasetsResponse containing the list of datasets, or None on failure.
        """
        response = self._client.get_all_datasets(tag=tag)
        if not response:
            return None

        datasets = []
        for item in response:
            try:
                datasets.append(
                    CreateDatasetResponse(
                        project_id=item.get("projectId", ""),
                        organization_id=item.get("organizationId", ""),
                        name=item.get("name", ""),
                        tags=item.get("tags", []),
                        turn_type=item.get("turnType", None),
                        dataset_type=item.get("datasetType", None),
                        created_by=item.get("createdBy", ""),
                        updated_by=item.get("updatedBy", ""),
                        updated_at=item.get("updatedAt", ""),
                        id=item.get("id", ""),
                        created_at=item.get("createdAt", ""),
                        deleted_at=item.get("deletedAt", None),
                    )
                )
            except Exception as exc:
                logger.error("netra.evaluation: Failed to parse dataset: %s", exc)
        return GetAllDatasetsResponse(datasets=datasets)

    def get_dataset(self, dataset_id: str) -> Any:
        """
        Get a dataset by ID.

        Args:
            dataset_id: The id of the dataset to retrieve.

        Returns:
            A GetDatasetItemsResponse containing the dataset's items, or None on failure or if
            the dataset has no items.
        """
        if not dataset_id:
            logger.notice("netra.evaluation: Failed to get dataset: dataset id is required", level=NoticeLevel.ERROR)
            return None
        response = self._client.get_dataset(dataset_id)
        if not response:
            return None
        dataset_items: List[DatasetItem] = []
        for item in response:
            if not isinstance(item, dict):
                logger.notice("netra.evaluation: Skipping dataset item (no id): not an object")
                continue
            item_id = item.get("id")
            item_input = item.get("input")
            item_dataset_id = item.get("datasetId")
            item_expected_output = item.get("expectedOutput", "")
            item_name = item.get("name")
            raw_tags = item.get("tags")
            # Older backends omit name and tags; tolerate missing or malformed values.
            item_tags = [tag for tag in raw_tags if isinstance(tag, str)] if isinstance(raw_tags, list) else []
            # Notices name the item, never its payload: input often holds prompts or user data.
            item_label = item_id if item_id is not None else "(no id)"
            missing_fields = [
                field_name
                for field_name, value in (("id", item_id), ("datasetId", item_dataset_id), ("input", item_input))
                if value is None
            ]
            if missing_fields:
                logger.notice(
                    "netra.evaluation: Skipping dataset item %s: missing required field(s): %s",
                    item_label,
                    ", ".join(missing_fields),
                )
                continue
            try:
                dataset_items.append(
                    DatasetRecord(
                        id=item_id,
                        input=item_input,
                        dataset_id=item_dataset_id,
                        expected_output=item_expected_output,
                        name=item_name if isinstance(item_name, str) else None,
                        tags=item_tags,
                    )
                )
            except Exception as exc:
                logger.notice(
                    "netra.evaluation: Skipping dataset item %s: failed to parse: %s",
                    item_label,
                    exc,
                    level=NoticeLevel.ERROR,
                )
        return GetDatasetItemsResponse(items=dataset_items)

    def create_run(
        self,
        name: str,
        dataset_id: Optional[str] = None,
        evaluators_config: Optional[List[EvaluatorConfig]] = None,
    ) -> Any:
        """
        Create a new run for the given dataset and evaluators

        Args:
            name: The name of the run.
            dataset_id: The id of the dataset to which the run will be associated.
            evaluators_config: Optional list of evaluators to be used for the run.

        Returns:
            run_id: The id of the created run.
        """

        if not name:
            logger.notice("netra.evaluation: Failed to create run: run name is required", level=NoticeLevel.ERROR)
            return None

        evaluators_config_dicts: Optional[List[Dict[str, Any]]] = None
        if evaluators_config:
            evaluators_config_dicts = [e.model_dump(by_alias=True) for e in evaluators_config]
        response = self._client.create_run(name=name, dataset_id=dataset_id, evaluators_config=evaluators_config_dicts)
        run_id = response.get("id", None)
        return run_id

    def get_run_results(self, run_id: str) -> Any:
        """
        Fetch test run results based on run ID.

        Args:
            run_id: The id of the run to fetch.

        Returns:
            The JSON response containing run results.
        """
        if not run_id:
            logger.notice("netra.evaluation: Failed to get run: run_id is required", level=NoticeLevel.ERROR)
            return None
        response = self._client.get_run_results(run_id)
        return response

    def run_test_suite(
        self,
        name: str,
        data: Dataset,
        task: Callable[[Any], Any],
        evaluators: Optional[List[Any]] = None,
        max_concurrency: int = 50,
    ) -> Optional[Dict[str, Any]]:
        """
        Netra evaluation function to initiate a test suite.

        Args:
            name: The name of the run.
            data: The dataset to be used for the test suite.
            task: The task to be executed for each item in the dataset.
            evaluators: Optional list of evaluators to be used for the test suite.
            max_concurrency: The maximum number of concurrent tasks to be executed.

        Returns:
            A dictionary containing the run id and the results of the test suite.
        """
        validate_run_inputs(name, data, task)

        items = list(data.items)
        dataset_id = extract_dataset_id(items)
        evaluators_config = build_evaluators_config(evaluators)

        run_id = self.create_run(
            name=name,
            dataset_id=dataset_id,
            evaluators_config=evaluators_config,
        )
        if not run_id:
            logger.notice("netra.evaluation: Failed to create run", level=NoticeLevel.ERROR)
            return None
        logger.info("netra.evaluation: Initiated test run")

        try:
            result = run_async_safely(
                self._run_test_suite_async(name, data, task, evaluators, max_concurrency, run_id=run_id)
            )
            return result
        except Exception:
            self._client.post_run_status(run_id, "failed")
            raise
        except BaseException:
            self._client.post_run_status(run_id, "failed")
            raise

    async def _run_test_suite_async(
        self,
        name: str,
        data: Dataset,
        task: Callable[[Any], Any],
        evaluators: Optional[List[Any]],
        max_concurrency: int,
        run_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Async implementation of run_test_suite.

        Args:
            name: The name of the run.
            data: The dataset to be used for the test suite.
            task: The task to be executed for each item in the dataset.
            evaluators: Optional list of evaluators to be used for the test suite.
            max_concurrency: The maximum number of concurrent tasks to be executed.
            run_id: Optional run ID for the test suite.

        Returns:
            Dictionary containing runId and list of item results.
        """
        items = list(data.items)
        total_items = len(items)
        max_workers = max(5, max_concurrency)

        results: List[Dict[str, Any]] = []
        bg_eval_tasks: List[asyncio.Task[None]] = []
        completed_count = 0
        lock = asyncio.Lock()
        loop = asyncio.get_running_loop()

        async def on_item_completed(result: ItemProcessingResult) -> None:
            """
            Handle completion of a single item processing.

            Args:
                result: The result of item processing.
            """
            nonlocal completed_count
            async with lock:
                results.append(result.item_entry)
                if result.should_run_evaluators and run_id:
                    eval_task = asyncio.create_task(self._run_evaluators_for_item(run_id, result.ctx, evaluators or []))
                    bg_eval_tasks.append(eval_task)

                completed_count += 1
                logger.info(
                    "netra.evaluation: %d/%d items processed (status=%s)",
                    completed_count,
                    total_items,
                    result.status,
                )

        def process_item_sync(idx: int, item: Any) -> ItemProcessingResult:
            """
            Synchronous wrapper for thread pool execution.

            Args:
                idx: The index of the item.
                item: The dataset item to process.
            """
            return run_async_safely(self._process_single_item(idx, item, run_id, name, task, evaluators))

        async def process_item(idx: int, item: Any) -> None:
            """
            Process a single item and handle its completion.

            Args:
                idx: The index of the item.
                item: The dataset item to process.
            """
            result = await loop.run_in_executor(executor, process_item_sync, idx, item)
            await on_item_completed(result)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            await asyncio.gather(*[process_item(i, item) for i, item in enumerate(items)])

        if bg_eval_tasks:
            await asyncio.gather(*bg_eval_tasks, return_exceptions=True)

        self._client.post_run_status(run_id, "completed")  # type:ignore[arg-type]
        return {"runId": run_id, "items": results}

    async def _process_single_item(
        self,
        idx: int,
        item: Any,
        run_id: Optional[str],
        run_name: str,
        task: Callable[[Any], Any],
        evaluators: Optional[List[Any]],
    ) -> ItemProcessingResult:
        """
        Process a single dataset item through the execution pipeline.

        Args:
            idx: Index of the item in the dataset.
            item: The dataset item to process.
            run_id: The run ID.
            run_name: Name of the test run.
            task: The task function to execute.
            evaluators: Optional list of evaluators.

        Returns:
            ItemProcessingResult containing the processing outcome.
        """
        ctx = self._create_item_context(idx, item)
        pipeline_result = await self._execute_item_pipeline(
            run_id=run_id,  # type:ignore[arg-type]
            run_name=run_name,
            ctx=ctx,
            task=task,
        )

        item_entry = {
            "index": ctx.index,
            "status": ctx.status,
            "traceId": ctx.trace_id,
            "spanId": ctx.span_id,
            "testRunItemId": ctx.test_run_item_id,
        }

        should_run_evaluators = bool(evaluators) and ctx.status == "completed"

        return ItemProcessingResult(
            item_entry=item_entry,
            should_run_evaluators=should_run_evaluators,
            ctx=ctx,
            status=pipeline_result.get("status", "unknown"),
        )

    def _create_item_context(self, idx: int, item: Any) -> ItemContext:
        """
        Create an ItemContext from a dataset item.

        Args:
            idx: The index of the item.
            item: The dataset item.

        Returns:
            ItemContext: The created ItemContext.
        """
        if isinstance(item, DatasetRecord):
            return ItemContext(
                index=idx,
                item_input=item.input,
                expected_output=item.expected_output,
                dataset_item_id=item.id,
            )
        return ItemContext(
            index=idx,
            item_input=item.input,
            expected_output=getattr(item, "expected_output", None),
            metadata=with_scenario_name(getattr(item, "metadata", None), getattr(item, "name", None)),
        )

    async def _execute_item_pipeline(
        self,
        run_id: str,
        run_name: str,
        ctx: ItemContext,
        task: Callable[[Any], Any],
    ) -> Dict[str, Any]:
        """
        Execute the full pipeline for a single item.

        Args:
            run_id: The run ID.
            run_name: The name of the run.
            ctx: The item context.
            task: The task function to execute.
            evaluators: Optional list of evaluators.
            results: List to append results to.
            bg_eval_tasks: List to append background evaluation tasks to.
        """
        span_name = f"TestRun.{run_name}"

        with SpanWrapper(
            span_name,
            attributes={Config.TRACE_ORIGIN_KEY: Config.TRACE_ORIGIN_EVALUATION},
            module_name="netra.evaluation",
        ) as span:
            otel_span = span.get_current_span()
            if otel_span:
                span_context = otel_span.get_span_context()
                ctx.trace_id = format_trace_id(span_context.trace_id)
                ctx.span_id = format_span_id(span_context.span_id)
            ctx.session_id = get_session_id_from_baggage()

            with collect_prompts() as prompts:
                try:
                    ctx.task_output, ctx.status = await execute_task(task, ctx.item_input)
                finally:
                    # Tag even when the task is cancelled or raises so the span keeps its prompt link.
                    if prompts and otel_span:
                        tag_span(otel_span, prompts)
            ctx.test_run_item_id = self._post_completed_status(run_id, ctx)

            return {
                "status": ctx.status,
            }

    def _post_triggered_status(self, run_id: str, ctx: ItemContext) -> str:
        """
        Post agent_triggered status and return test_run_item_id.

        Args:
            run_id: The run ID.
            ctx: The item context.

        Returns:
            str: The test_run_item_id.
        """
        payload = build_item_payload(ctx, status="agent_triggered")
        response = self._client.post_run_item(run_id, payload)

        if isinstance(response, dict):
            item_id = response.get("id") or response.get("testRunItemId")
            if item_id:
                return str(item_id)
        return f"local-{ctx.index}"

    def _post_completed_status(self, run_id: str, ctx: ItemContext) -> Any:
        """
        Post completed/failed status with task output.

        Args:
            run_id: The run ID.
            ctx: The item context.
        """
        payload = build_item_payload(ctx, status=ctx.status, include_output=True)
        run_item_id = self._client.post_run_item(run_id, payload)
        return run_item_id

    async def _run_evaluators_for_item(
        self,
        run_id: str,
        ctx: ItemContext,
        evaluators: List[Any],
    ) -> None:
        """
        Run all evaluators for a single item after span ingestion.

        Args:
            run_id: The run ID.
            ctx: The item context.
            evaluators: List of evaluators.
        """
        await self._client.wait_for_span_ingestion(ctx.span_id)

        evaluator_results: List[Dict[str, Any]] = []
        for evaluator in evaluators:
            try:
                result = await run_single_evaluator(
                    evaluator=evaluator,
                    item_input=ctx.item_input,
                    task_output=ctx.task_output,
                    expected_output=ctx.expected_output,
                    metadata=ctx.metadata,
                )
                if result:
                    evaluator_results.append(result)
            except Exception:
                continue

        if evaluator_results and ctx.test_run_item_id:
            self._client.submit_local_evaluations(run_id, ctx.test_run_item_id, evaluator_results)
