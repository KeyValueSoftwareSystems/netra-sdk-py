import asyncio
import concurrent.futures
import time
from typing import Any, Optional

from netra.config import Config
from netra.netra_logger import NoticeLevel, get_logger
from netra.prompts.context import collect_prompts, tag_span
from netra.simulation.client import SimulationHttpClient
from netra.simulation.constants import DEFAULT_MAX_TURNS, LOG_PREFIX, SPAN_NAME
from netra.simulation.hooks import (
    SimulationHooks,
    run_after,
    run_after_all,
    run_after_each,
    run_before,
    run_before_all,
    run_before_each,
)
from netra.simulation.models import ConversationStatus, FileData, SimulationItem
from netra.simulation.task import BaseTask
from netra.simulation.utils import (
    execute_task,
    format_trace_id,
    run_async_safely,
    validate_simulation_inputs,
)
from netra.span_wrapper import SpanWrapper

logger = get_logger(__name__)


class Simulation:
    """Public API for running multi-turn conversation simulations.

    Attributes:
        _config: The Netra configuration object.
        _client: The HTTP client for simulation API calls.
    """

    __slots__ = ("_config", "_client")

    def __init__(self, config: Config) -> None:
        """Initialize the Simulation instance.

        Args:
            config: The Netra configuration object.
        """
        self._config = config
        self._client = SimulationHttpClient(config)

    def close(self) -> None:
        """Release resources held by the simulation client."""
        self._client.close()

    def run_simulation(
        self,
        name: str,
        dataset_id: str,
        task: BaseTask,
        context: Optional[dict[str, Any]] = None,
        max_concurrency: int = 5,
        max_turns: int = DEFAULT_MAX_TURNS,
        hooks: Optional[SimulationHooks] = None,
    ) -> Optional[dict[str, Any]]:
        """Run a multi-turn conversation simulation.

        Args:
            name: Name of the simulation run.
            dataset_id: Identifier of the dataset to simulate.
            task: A BaseTask instance whose run() method receives
                (message, session_id, files, setup_context) and returns
                TaskResult. Can be sync or async.
            context: Optional context data for the simulation.
            max_concurrency: Maximum parallel executions (default: 5).
            max_turns: Maximum conversation turns per item before aborting
                (default: 50).
            hooks: Optional :class:`~netra.simulation.hooks.SimulationHooks`
                with ``before_all``, ``before_each``, ``before``, ``after``,
                ``after_each``, and ``after_all`` callables. Scripts live
                entirely on the SDK side; only lightweight metadata is
                forwarded to the backend for UI display.

                - ``before_all`` runs once before any scenario. If it raises,
                  the entire run is marked failed and no scenarios execute.
                - ``before_each`` runs before every scenario. If it raises,
                  that scenario is marked ``prescript_failed`` and skipped;
                  other scenarios continue.
                - ``before`` runs before each scenario. If it raises, that
                  scenario is marked ``prescript_failed`` and skipped; other
                  scenarios continue.
                - ``after`` / ``after_each`` always both attempt to run. A failure
                  marks that scenario as ``postscript_failed`` only if it otherwise
                  succeeded; an already-failed scenario keeps its original status.
                - ``after_all`` failure marks successfully completed scenarios as
                  ``postscript_failed``; already-failed scenarios keep their status.

        Returns:
            Dictionary with simulation results, or None on failure.
        """
        if not validate_simulation_inputs(dataset_id, task):
            return None

        hooks_meta = hooks.describe() if hooks else None

        start_time = time.time()

        # --- Phase 1: Initialize run (DB only, no LLM) ---
        init_result = self._client.initialize_run(
            name=name,
            dataset_id=dataset_id,
            context=context or {},
            hooks_meta=hooks_meta,
        )
        if init_result is None:
            return None

        run_id: str = init_result["run_id"]
        items: list[dict[str, str]] = init_result["items"]

        if not items:
            logger.notice("%s: No items returned from initialize_run", LOG_PREFIX, level=NoticeLevel.ERROR)
            return None

        # --- Phase 2: Run before_all hook (no LLM cost yet) ---
        shared_context: Optional[dict[str, Any]] = None
        if hooks and hooks.before_all is not None:
            try:
                shared_context = run_async_safely(run_before_all(hooks))
            except Exception as exc:
                logger.notice(
                    "%s: before_all hook failed: %s — aborting run (no LLM spent)",
                    LOG_PREFIX,
                    exc,
                    exc_info=True,
                    level=NoticeLevel.ERROR,
                )
                self._report_failures(
                    run_id,
                    [item["test_run_item_id"] for item in items],
                    f"before_all hook failed: {exc}",
                    "prescript_failed",
                    max_concurrency,
                )
                self._client.post_run_status(run_id, "completed")
                return {
                    "success": False,
                    "completed": [],
                    "failed": [
                        {
                            "run_item_id": item["test_run_item_id"],
                            "success": False,
                            "error": f"before_all hook failed: {exc}",
                        }
                        for item in items
                    ],
                    "total_items": len(items),
                }

        # --- Phase 3: Run per-item before hooks + generate first turns (parallel) ---
        simulation_items: list[SimulationItem] = []
        setup_contexts: dict[str, Optional[dict[str, Any]]] = {}
        failed_items: list[dict[str, Any]] = []

        def _setup_item_in_thread(item: dict[str, str]) -> Optional[SimulationItem]:
            """Run hooks + first-turn generation for one item in a dedicated thread.

            Each thread gets its own event loop via ``run_async_safely`` so
            sync and async hooks both work without blocking the orchestrator.
            Concurrency is bounded by the enclosing ThreadPoolExecutor.
            """
            return run_async_safely(_setup_item_async(item))

        async def _setup_item_async(item: dict[str, str]) -> Optional[SimulationItem]:
            """Async body executed inside its own event loop per thread."""
            run_item_id = item["test_run_item_id"]
            dataset_item_id = item["dataset_item_id"]

            has_before_hook = hooks and hooks.before and dataset_item_id in hooks.before
            has_before_each_hook = hooks and hooks.before_each is not None

            # Track the furthest successfully built context so teardown can
            # clean up anything before_each created even if before fails.
            setup_context: Optional[dict[str, Any]] = shared_context
            if has_before_each_hook or has_before_hook:
                try:
                    setup_context = await run_before_each(hooks, dataset_item_id, setup_context)
                    setup_context = await run_before(hooks, dataset_item_id, setup_context)
                    setup_contexts[run_item_id] = setup_context
                except Exception as exc:
                    error_msg = f"before hook failed: {exc}"
                    logger.notice(
                        "%s: %s for run_item_id=%s",
                        LOG_PREFIX,
                        error_msg,
                        run_item_id,
                        exc_info=True,
                        level=NoticeLevel.ERROR,
                    )
                    self._client.report_failure(
                        run_id=run_id,
                        run_item_id=run_item_id,
                        error=error_msg,
                        status="prescript_failed",
                    )
                    item_result = {
                        "run_item_id": run_item_id,
                        "success": False,
                        "error": error_msg,
                    }
                    failed_items.append(item_result)
                    await self._run_after_hooks(run_id, run_item_id, dataset_item_id, hooks, item_result, setup_context)
                    return None
            else:
                setup_contexts[run_item_id] = setup_context

            sim_item = self._client.generate_first_turn(
                run_id=run_id,
                run_item_id=run_item_id,
            )
            if sim_item is None:
                logger.notice(
                    "%s: Failed to generate first turn for item %s, marking failed",
                    LOG_PREFIX,
                    run_item_id,
                )
                self._client.report_failure(
                    run_id=run_id,
                    run_item_id=run_item_id,
                    error="Failed to generate first user message",
                )
                item_result = {
                    "run_item_id": run_item_id,
                    "success": False,
                    "error": "Failed to generate first user message",
                }
                failed_items.append(item_result)
                await self._run_after_hooks(
                    run_id, run_item_id, dataset_item_id, hooks, item_result, setup_contexts[run_item_id]
                )
                return None
            return sim_item

        async def _run_all_setup() -> list[Optional[SimulationItem]]:
            loop = asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as executor:
                futures = [loop.run_in_executor(executor, _setup_item_in_thread, item) for item in items]
                return list(await asyncio.gather(*futures))

        setup_results = run_async_safely(_run_all_setup())
        simulation_items = [item for item in setup_results if item is not None]

        if not simulation_items:
            logger.notice("%s: All items failed during setup/generation", LOG_PREFIX, level=NoticeLevel.ERROR)
            results: dict[str, Any] = {
                "success": False,
                "completed": [],
                "failed": failed_items,
                "total_items": len(items),
            }
            try:
                run_async_safely(run_after_all(hooks, results, shared_context))
            except Exception as exc:
                # All items already failed during setup — do not overwrite status.
                error_msg = f"after_all hook failed: {exc}"
                logger.notice("%s: %s", LOG_PREFIX, error_msg, exc_info=True, level=NoticeLevel.ERROR)
            self._client.post_run_status(run_id, "completed")
            return results

        # --- Phase 4: Run conversation loops (before hooks already executed) ---
        logger.info("%s: Starting simulation with %d items", LOG_PREFIX, len(simulation_items))
        try:
            result = run_async_safely(
                self._run_simulation_async(
                    run_id,
                    simulation_items,
                    task,
                    max_concurrency,
                    max_turns,
                    hooks,
                    shared_context=shared_context,
                    setup_contexts=setup_contexts,
                    setup_failed_items=failed_items,
                )
            )

            elapsed_time = time.time() - start_time
            logger.info("%s: Simulation completed in %.2f seconds", LOG_PREFIX, elapsed_time)
            self._client.post_run_status(run_id, "completed")
            return result
        except Exception:
            logger.notice("%s: Run simulation failed", LOG_PREFIX, exc_info=True, level=NoticeLevel.ERROR)
            self._client.post_run_status(run_id, "failed")
            return None

    async def _run_simulation_async(
        self,
        run_id: str,
        simulation_items: list[SimulationItem],
        task: BaseTask,
        max_concurrency: int,
        max_turns: int,
        hooks: Optional[SimulationHooks],
        shared_context: Optional[dict[str, Any]] = None,
        setup_contexts: Optional[dict[str, Optional[dict[str, Any]]]] = None,
        setup_failed_items: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Orchestrate concurrent simulation execution.

        Each simulation item is dispatched to a thread via ``run_in_executor``.
        Inside each thread, ``run_async_safely`` creates a **new** event loop
        so that async user tasks (``BaseTask.run``) work correctly without
        nesting into the orchestrator's loop.

        When ``setup_contexts`` is provided, per-item before hooks have already
        been executed and the conversation loop skips them.

        Args:
            run_id: The simulation run identifier.
            simulation_items: List of simulation items to process.
            task: The BaseTask instance to execute (sync or async).
            max_concurrency: Maximum concurrent executions.
            max_turns: Maximum conversation turns per item.
            hooks: Optional lifecycle hooks.
            shared_context: Pre-computed before_all context.
            setup_contexts: Pre-computed per-item setup contexts keyed by run_item_id.
            setup_failed_items: Items that failed during before-hook or first-turn generation.

        Returns:
            Dictionary with simulation results.
        """
        results: dict[str, Any] = {
            "success": True,
            "completed": [],
            "failed": [],
            "total_items": len(simulation_items),
        }

        processed_count = 0
        lock = asyncio.Lock()
        loop = asyncio.get_running_loop()

        def run_item_in_thread(run_item: SimulationItem) -> dict[str, Any]:
            """Run a single simulation item in a dedicated thread/event-loop."""
            precomputed = setup_contexts.get(run_item.run_item_id) if setup_contexts is not None else None
            return run_async_safely(
                self._execute_conversation(
                    run_id,
                    run_item,
                    task,
                    max_turns,
                    hooks,
                    shared_context,
                    setup_context=precomputed,
                )
            )

        async def process_item(run_item: SimulationItem) -> None:
            """Process a single simulation item and record its outcome.

            Args:
                run_item: The simulation item to process.
            """
            nonlocal processed_count
            result = await loop.run_in_executor(executor, run_item_in_thread, run_item)
            async with lock:
                target = results["completed"] if result["success"] else results["failed"]
                target.append(result)
                processed_count += 1
                logger.info(
                    "%s: %d/%d processed (run_item_id=%s)",
                    LOG_PREFIX,
                    processed_count,
                    len(simulation_items),
                    run_item.run_item_id,
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_concurrency) as executor:
            tasks = [asyncio.create_task(process_item(item)) for item in simulation_items]
            try:
                await asyncio.gather(*tasks)
            except (asyncio.CancelledError, KeyboardInterrupt):
                for t in tasks:
                    t.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                executor.shutdown(wait=False, cancel_futures=True)

        # Merge setup failures before calling after_all so it sees complete results
        if setup_failed_items:
            results.setdefault("failed", []).extend(setup_failed_items)

        # --- after_all ---
        try:
            await run_after_all(hooks, results, shared_context)
        except Exception as exc:
            error_msg = f"after_all hook failed: {exc}"
            logger.notice("%s: %s", LOG_PREFIX, error_msg, exc_info=True, level=NoticeLevel.ERROR)
            # Only mark successfully completed items — do not overwrite real failures.
            completed = results.get("completed", [])
            successful_ids = [item["run_item_id"] for item in completed if "run_item_id" in item]
            self._report_failures(
                run_id,
                successful_ids,
                error_msg,
                "postscript_failed",
                max_concurrency,
            )
            for item in completed:
                item["success"] = False
                item["error"] = error_msg
                item["status"] = "postscript_failed"
            results.setdefault("failed", []).extend(completed)
            results["completed"] = []

        results["success"] = len(results["failed"]) == 0

        logger.info(
            "%s: Completed=%d, Failed=%d",
            LOG_PREFIX,
            len(results["completed"]),
            len(results["failed"]),
        )
        return results

    def _report_failures(
        self,
        run_id: str,
        run_item_ids: list[str],
        error: str,
        status: str,
        max_concurrency: int = 5,
    ) -> None:
        """Report failures for many items concurrently, capped like other paths."""
        if not run_item_ids:
            return
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(run_item_ids), max_concurrency)) as executor:
            futures = [
                executor.submit(
                    self._client.report_failure,
                    run_id,
                    rid,
                    error,
                    status,
                )
                for rid in run_item_ids
            ]
            concurrent.futures.wait(futures)

    async def _run_after_hooks(
        self,
        run_id: str,
        run_item_id: str,
        dataset_item_id: str,
        hooks: Optional[SimulationHooks],
        item_result: dict[str, Any],
        setup_context: Optional[dict[str, Any]],
    ) -> None:
        """Run after/after_each hooks independently.

        Both hooks always attempt to run. ``postscript_failed`` is reported only
        when the item otherwise succeeded — an existing failure status/reason is
        never overwritten.
        """
        errors: list[str] = []

        try:
            await run_after(hooks, dataset_item_id, item_result, setup_context)
        except Exception as exc:
            error_msg = f"after hook failed: {exc}"
            logger.notice(
                "%s: %s for run_item_id=%s",
                LOG_PREFIX,
                error_msg,
                run_item_id,
                exc_info=True,
                level=NoticeLevel.ERROR,
            )
            errors.append(error_msg)

        try:
            await run_after_each(hooks, dataset_item_id, item_result, setup_context)
        except Exception as exc:
            error_msg = f"after_each hook failed: {exc}"
            logger.notice(
                "%s: %s for run_item_id=%s",
                LOG_PREFIX,
                error_msg,
                run_item_id,
                exc_info=True,
                level=NoticeLevel.ERROR,
            )
            errors.append(error_msg)

        if errors and item_result.get("success"):
            error = "; ".join(errors)
            self._client.report_failure(
                run_id=run_id,
                run_item_id=run_item_id,
                error=error,
                status="postscript_failed",
            )
            item_result["success"] = False
            item_result["error"] = error
            item_result["status"] = "postscript_failed"

    async def _execute_conversation(
        self,
        run_id: str,
        run_item: SimulationItem,
        task: BaseTask,
        max_turns: int,
        hooks: Optional[SimulationHooks],
        shared_context: Optional[dict[str, Any]],
        setup_context: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Execute a multi-turn conversation for a single simulation item.

        The per-item ``before`` hook has already been executed by the caller;
        the merged ``setup_context`` is passed directly to ``BaseTask.run``.
        The ``after`` hook runs when the conversation ends (success or failure).

        Args:
            run_id: The simulation run identifier.
            run_item: The simulation item to process.
            task: The BaseTask instance to execute (sync or async).
            max_turns: Safety limit on the number of conversation turns.
            hooks: Optional lifecycle hooks.
            shared_context: Context dict returned by the ``before_all`` hook.
            setup_context: Merged context from ``before_all`` + item ``before``.

        Returns:
            Dictionary with execution result including success status.
        """
        run_item_id = run_item.run_item_id
        dataset_item_id = run_item.dataset_item_id
        message = run_item.message
        turn_id = run_item.turn_id
        raw_files: list[FileData] = run_item.files
        session_id: Optional[str] = None

        for turn_number in range(1, max_turns + 1):
            try:
                with SpanWrapper(
                    SPAN_NAME,
                    attributes={Config.TRACE_ORIGIN_KEY: Config.TRACE_ORIGIN_EVALUATION},
                    module_name=LOG_PREFIX,
                ) as span:
                    trace_id = ""
                    otel_span = span.get_current_span()
                    if otel_span:
                        span_context = otel_span.get_span_context()
                        trace_id = format_trace_id(span_context.trace_id)

                    with collect_prompts() as prompts:
                        try:
                            task_result = await execute_task(
                                task,
                                message,
                                session_id,
                                raw_files=raw_files,
                                setup_context=setup_context,
                            )
                        finally:
                            # Tag even when the task fails so the errored span keeps its prompt link.
                            if prompts and otel_span:
                                tag_span(otel_span, prompts)
                    if task_result.session_id:
                        session_id = task_result.session_id

                    response = self._client.trigger_conversation(
                        message=task_result.message,
                        turn_id=turn_id,
                        session_id=session_id or "",
                        trace_id=trace_id,
                        output=task_result.output,
                    )

                if response is None:
                    error_msg = "Failed to get conversation response"
                    item_result = {
                        "run_item_id": run_item_id,
                        "success": False,
                        "error": error_msg,
                        "turn_id": turn_id,
                    }
                    await self._run_after_hooks(run_id, run_item_id, dataset_item_id, hooks, item_result, setup_context)
                    return item_result

                if response.decision == ConversationStatus.STOP:
                    logger.info(
                        "%s: Completed run_item_id=%s reason=%s",
                        LOG_PREFIX,
                        run_item_id,
                        response.reason,
                    )
                    item_result = {
                        "run_item_id": run_item_id,
                        "success": True,
                        "final_turn_id": turn_id,
                    }
                    await self._run_after_hooks(run_id, run_item_id, dataset_item_id, hooks, item_result, setup_context)
                    return item_result

                message = response.next_user_message  # type:ignore[assignment]
                turn_id = response.next_turn_id  # type:ignore[assignment]
                raw_files = response.next_files

            except Exception as exc:
                error_msg = str(exc)
                logger.notice(
                    "%s: Task failed run_item_id=%s, turn_id=%s: %s",
                    LOG_PREFIX,
                    run_item_id,
                    turn_id,
                    error_msg,
                    level=NoticeLevel.ERROR,
                )
                self._client.report_failure(run_id=run_id, run_item_id=run_item_id, error=error_msg)
                item_result = {
                    "run_item_id": run_item_id,
                    "success": False,
                    "error": error_msg,
                    "turn_id": turn_id,
                }
                await self._run_after_hooks(run_id, run_item_id, dataset_item_id, hooks, item_result, setup_context)
                return item_result

        error_msg = f"Exceeded maximum turns ({max_turns}) for run_item_id={run_item_id}"
        logger.notice("%s: %s", LOG_PREFIX, error_msg, level=NoticeLevel.ERROR)
        self._client.report_failure(run_id=run_id, run_item_id=run_item_id, error=error_msg)
        item_result = {
            "run_item_id": run_item_id,
            "success": False,
            "error": error_msg,
            "turn_id": turn_id,
        }
        await self._run_after_hooks(run_id, run_item_id, dataset_item_id, hooks, item_result, setup_context)
        return item_result
