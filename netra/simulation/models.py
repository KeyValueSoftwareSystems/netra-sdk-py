"""Data models for the simulation module."""

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ConversationStatus(Enum):
    """Status indicating whether to continue or stop the conversation."""

    CONTINUE = "continue"
    STOP = "stop"


@dataclass(slots=True, frozen=True)
class FileData:
    """Raw file metadata received from the backend.

    Attributes:
        file_name: Name of the file.
        content_type: MIME type of the file content.
        description: Optional description of the file.
        download_url: Pre-signed URL to download the file.
    """

    file_name: str
    content_type: str
    description: Optional[str]
    download_url: str


@dataclass(slots=True, frozen=True)
class ProcessedFile:
    """File after download and base64 encoding, delivered to the user task.

    Attributes:
        file_name: Name of the file.
        content_type: MIME type of the file content.
        description: Optional description of the file.
        data: Base64-encoded file content.
    """

    file_name: str
    content_type: str
    description: Optional[str]
    data: str


@dataclass(slots=True, frozen=True)
class SimulationItem:
    """Represents a single item in a simulation run.

    Attributes:
        run_item_id: Unique identifier for the run item.
        dataset_item_id: Stable identifier from the dataset item.
        message: The user message content.
        turn_id: Identifier for the conversation turn.
        files: File metadata attached to this item.
    """

    run_item_id: str
    dataset_item_id: str
    message: str
    turn_id: str
    files: list[FileData] = field(default_factory=list)


@dataclass(slots=True)
class ConversationResponse:
    """Response from the conversation trigger API.

    Attributes:
        decision: Whether to continue or stop the conversation.
        reason: Optional reason for stopping the conversation.
        next_turn_id: Identifier for the next turn if continuing.
        next_user_message: The next user message if continuing.
        next_files: File metadata for the next turn if continuing.
    """

    decision: ConversationStatus
    reason: Optional[str] = None
    next_turn_id: Optional[str] = None
    next_user_message: Optional[str] = None
    next_files: list[FileData] = field(default_factory=list)


def _validate_output_files(files: Any) -> None:
    """Raise unless ``files`` is absent or a list of URL strings.

    Netra reads ``output["files"]`` only as a list of strings (the ``{{agent_documents}}`` variable) and
    refuses any other shape, so a mistake fails here, in the task, instead of in the middle of a run.
    """
    if files is None:
        return
    expected = 'TaskResult.output["files"] must be a list of file URL strings, e.g. ["https://..."]'
    if not isinstance(files, (list, tuple)):
        raise ValueError(f"{expected}; got {type(files).__name__}")
    for index, file in enumerate(files):
        if not isinstance(file, str):
            raise ValueError(f"{expected}; item {index} is {type(file).__name__}")


@dataclass(slots=True, frozen=True)
class TaskResult:
    """Result returned from the user's task function.

    Attributes:
        message: The response message from the task.
        session_id: The session identifier for conversation continuity.
        output: Optional structured fields sent with the reply. Netra stores them on
            the turn's ``agentResponse`` next to ``message``. Put links to files the
            agent created under ``"files"`` (``{"files": ["https://..."]}``): a
            multi-turn LLM judge gets every one of them, across the conversation, as
            the built-in ``{{agent_documents}}`` variable, read as document text when
            document parsing is on. Other fields are stored too, and judges see them in
            the turn's reply inside ``{{conversation}}``. Must be a JSON-serializable
            dict and must not contain a ``message`` key.
            The simulated user only ever sees ``message``.
    """

    message: str
    session_id: str
    output: Optional[dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.output is None:
            return
        if not isinstance(self.output, dict):
            raise ValueError(f"TaskResult.output must be a dict, got {type(self.output).__name__}")
        if "message" in self.output:
            raise ValueError("TaskResult.output must not contain 'message'; pass the reply text as message")
        _validate_output_files(self.output.get("files"))
        try:
            json.dumps(self.output)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"TaskResult.output must be JSON-serializable: {exc}") from exc
