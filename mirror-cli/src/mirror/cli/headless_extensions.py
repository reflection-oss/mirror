"""Native extension hosting without a terminal frontend.

Only operator-selected, pre-approved code belongs here. Python extension APIs
are not a security sandbox. The context factory owns execution isolation and
must not expose host credentials to externally controlled workspace execution.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import sys
import time
import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from typing import Protocol

from mirror.protocol import agent_pb2
from rich import console

from mirror.cli import (
  actions,
  effects,
  extension,
  host_tools,
  reducer,
  rpc_client,
  state,
)


_SUPPORTED_ACTIONS = (
  actions.RoutedExtensionAction,
  actions.ExtensionLoaded,
  actions.ExtensionUnloaded,
  actions.ExtensionConfigChanged,
  actions.HydrateExtensions,
  actions.ShowText,
  actions.InterruptRequested,
  actions.InterruptSent,
  actions.InputSubmitted,
  actions.InputAcknowledged,
  actions.UserMessageObserved,
  actions.SetStatus,
  actions.SetReplaying,
  actions.ReplayFinished,
  actions.TurnStarted,
  actions.AgentTurnStarted,
  actions.TurnFinished,
  actions.WorkerStarted,
)


class CapabilityError(RuntimeError):
  """A required headless extension service is unavailable."""


class ContextFactory(Protocol):
  """Supply a native context and own its workspace backend's lifetime.

  The host replaces session callbacks, not workspace execution, agent creation
  or the workspace controller. No local shell or controller is fabricated.
  """

  def __call__(
    self, workspace: pathlib.Path, conversation_id: str
  ) -> contextlib.AbstractAsyncContextManager[extension.Context]: ...


class Loader(Protocol):
  """Register only code already approved by the embedding application."""

  async def __call__(self, registry: extension.ExtensionRegistry) -> None: ...


@dataclasses.dataclass(frozen=True)
class Selection:
  """Explicit extension directories; selection is approval to execute their code."""

  directories: tuple[pathlib.Path, ...]
  """Absolute, operator-controlled directories, never discovered from a task."""

  def validate(self) -> None:
    """Check all sources before importing any of them."""
    names: set[str] = set()
    for directory in self.directories:
      if not directory.is_absolute():
        raise ValueError(f'Extension directory must be absolute: {directory}')
      if not (directory / 'extension.py').is_file():
        raise ValueError(f'Required extension is missing: {directory}')
      if directory.name in names:
        raise ValueError(f'Duplicate extension ID: {directory.name!r}')
      names.add(directory.name)

  async def load(self, registry: extension.ExtensionRegistry) -> None:
    """Load exactly the explicitly approved sources, with no discovery."""
    self.validate()
    for directory in self.directories:
      loaded = await registry.load(directory, overrides={'enabled': True})
      if loaded != directory.name:
        raise CapabilityError(f'Required extension is unavailable: {directory}')


class Host:
  """Bind native extension state, effects and tools to one ACP session."""

  def __init__(
    self,
    registry: extension.ExtensionRegistry,
    context: extension.Context,
    *,
    conversation_id: str,
    model: str,
    effort: str,
    required: Sequence[str],
  ) -> None:
    self.tools = host_tools.HostToolRegistry()
    """The registry passed directly to the native RPC client."""
    self._client: rpc_client.Client | None = None
    self._closed = False
    self._ready = False
    self._failure: CapabilityError | None = None
    self._records: dict[str, agent_pb2.AgentMessage] = {}
    self._state = state.State(
      activity=state.ActivityState(),
      status_bar=state.StatusBarState(model, effort, 'approve'),
      session=state.SessionState(conversation_id),
      lifecycle=state.LifecycleState(active=False),
      workspace=str(context.workspace.cwd),
    )
    self._host = registry.create_host(
      dataclasses.replace(
        context,
        dispatch=self.dispatch,
        get_state=self.get_state,
        enqueue=self._enqueue_from_extension,
        call_tool=self.call_tool,
        transcript=self.transcript,
        refresh_tools=self.refresh_tools,
        extension_tools=lambda: tuple(tool.name for tool in self.tools.tools()),
        # Catalogs outside callback tools are not yet attached by ACP.
        set_mcp_connections=None,
      ),
      self.tools,
      extensions=required,
    )
    self._required = tuple(required)
    self._state = dataclasses.replace(
      self._state, extensions=self._host.initial_states
    )

  async def start(self) -> None:
    """Finish native initialization without waiting for background effects."""
    self._host.validate_selection()
    await self._host.start()
    # on_config may change the declarations made by prepare.
    for name in self._required:
      await self._host.refresh_tools(name)
    self.check()
    self._ready = True

  def check(self) -> None:
    """Fail rather than continue with disabled extensions or missing services."""
    if self._failure is not None:
      raise self._failure
    if self._closed:
      raise CapabilityError('Extension host is closed')
    try:
      self._host.validate_selection()
      self.tools.validate_selection()
    except ValueError as error:
      raise CapabilityError(str(error)) from error
    if self._host.mcp_connections or self._host.skills:
      raise CapabilityError(
        'Headless extension MCP connections/skills are unsupported'
      )

  def bind(self, client: rpc_client.Client, conversation_id: str) -> None:
    """Bind the daemon's authoritative conversation ID before receiving events."""
    self._client = client
    self._state = dataclasses.replace(
      self._state,
      session=dataclasses.replace(
        self._state.session, conversation_id=conversation_id, replaying=True
      ),
    )

  def attached(self) -> None:
    """Notify native reducers after the execution-host attachment is ready."""
    self.dispatch(actions.WorkerStarted())
    self.check()

  def configured(self, model: str, effort: str) -> None:
    """Reflect an already applied native inference selection without UI effects."""
    self._state = dataclasses.replace(
      self._state,
      status_bar=dataclasses.replace(
        self._state.status_bar, model=model, reasoning_effort=effort
      ),
    )

  def get_state(self) -> state.State:
    """Return the native immutable session and extension state."""
    return self._state

  def transcript(self) -> tuple[agent_pb2.AgentMessage, ...]:
    """Return committed native records only after replay has finished."""
    if self._state.session.replaying:
      return ()
    return tuple(self._records.values())

  def dispatch(self, action: actions.Action) -> None:
    """Use native reducers; reject effects that need an unsupported frontend."""
    if self._closed:
      raise CapabilityError('Extension host is closed')
    if not isinstance(action, _SUPPORTED_ACTIONS):
      self._failure = CapabilityError(
        f'Unsupported headless extension action: {type(action).__name__}'
      )
      raise self._failure
    extension_states, pending = self._host.reduce(self._state, action)
    updated, core = reducer.reduce(
      self._state, action, observed_at=time.monotonic()
    )
    self._state = dataclasses.replace(updated, extensions=extension_states)
    for effect in (*core, *pending):
      self._effect(effect)

  def _effect(self, effect: effects.Effect) -> None:
    match effect:
      case effects.RunExtensionEffect():
        self._host.handle_effect(
          effect
        )  # The native host owns and cancels the task.
      case effects.EmitText(text, style):
        del style  # TUI theme tokens are not terminal-independent Rich styles.
        console.Console(file=sys.stderr).print(text)
      case effects.EmitError(message) | effects.RecordError(message):
        console.Console(file=sys.stderr).print(message)
      case effects.InterruptTurn():
        self._connected().send(
          agent_pb2.ClientMessage(
            session_id=self._state.session.conversation_id,
            message_id=uuid.uuid4().hex,
            interrupt=agent_pb2.Interrupt(),
          )
        )
      case _:
        self._failure = CapabilityError(
          f'Unsupported headless extension effect: {type(effect).__name__}'
        )
        raise self._failure

  def _connected(self) -> rpc_client.Client:
    if self._closed or self._client is None:
      raise CapabilityError('Extension requires an attached agent')
    return self._client

  def _enqueue_from_extension(self, message: agent_pb2.AgentMessage) -> None:
    # ACP owns prompt completion; an extension must not start an untracked turn.
    if message.HasField('chat') and message.chat.HasField('user'):
      raise CapabilityError(
        'Extension-initiated prompts are unsupported in ACP'
      )
    self.enqueue(message)

  def enqueue(self, message: agent_pb2.AgentMessage) -> None:
    """Submit through RPC, preserving native IDs and input tracking."""
    client = self._connected()
    client.enqueue(message)
    if message.HasField('chat') and message.chat.HasField('user'):
      if not self._state.activity.busy:
        self.dispatch(actions.TurnStarted())
      self.dispatch(
        actions.InputSubmitted(message.id, message.chat.user.content)
      )

  async def call_tool(
    self, name: str, arguments: Mapping[str, object]
  ) -> host_tools.ToolResult:
    """Delegate tool routing and native call origin to the RPC client."""
    return await self._connected().call_tool(name, arguments)

  async def refresh_tools(self, extension_id: str) -> None:
    """Refresh through the native catalog and worker-update mechanism."""
    await self._host.refresh_tools(extension_id)
    if self._ready:
      self.check()

  def handle_message(self, message: agent_pb2.SessionMessage) -> None:
    """Deliver unmodified native messages before applying their state changes."""
    self.check()
    self._host.handle_message(message)
    self.check()
    payload = message.WhichOneof('payload')
    if payload == 'agent_message':
      record = message.agent_message
      self._records[record.id] = record
      if record.HasField('chat') and record.chat.HasField('user'):
        self.dispatch(
          actions.UserMessageObserved(record.chat.user.content, record.id)
        )
    elif payload == 'replay_start':
      self._records.clear()
      self.dispatch(actions.SetReplaying(True))
    elif payload == 'replay_done':
      self.dispatch(actions.HydrateExtensions(tuple(self._records.values())))
      self.dispatch(
        actions.ReplayFinished(message.replay_done.has_user_message)
      )
    elif payload == 'input_ack':
      self.dispatch(actions.InputAcknowledged(message.input_ack.message_id))
    elif payload == 'runtime_delta':
      kind = message.runtime_delta.WhichOneof('payload')
      if kind == 'turn_started':
        self.dispatch(actions.AgentTurnStarted())
      elif kind in ('turn_completed', 'turn_error'):
        self.dispatch(actions.TurnFinished())

  async def cancel(self) -> None:
    """Cancel native extension effects and tool calls without unloading code."""
    for name in self._required:
      await self._host.cancel(name)

  async def close(self) -> None:
    """Stop catalog updates and extension tasks before releasing their context."""
    if self._closed:
      return
    await self.tools.worker_stopped()
    try:
      await self._host.close()
    finally:
      self._closed = True
      self._client = None
      await self.tools.close()


class Factory:
  """Own per-session registries and injected context resources."""

  def __init__(
    self,
    loader: Loader,
    context_factory: ContextFactory,
    *,
    required: Sequence[str],
  ) -> None:
    self._loader = loader
    self._context_factory = context_factory
    self._required = tuple(required)

  @contextlib.asynccontextmanager
  async def open(
    self,
    workspace: pathlib.Path,
    conversation_id: str,
    model: str,
    effort: str,
  ) -> AsyncGenerator[Host]:
    """Initialize before yielding; unwind partial startup and cancellation."""
    async with contextlib.AsyncExitStack() as cleanup:
      context = await cleanup.enter_async_context(
        self._context_factory(workspace, conversation_id)
      )
      registry = extension.ExtensionRegistry()
      cleanup.push_async_callback(registry.close)
      await self._loader(registry)
      missing = set(self._required) - set(registry.extension_ids())
      if missing:
        raise CapabilityError(
          f'Required extensions are unavailable: {sorted(missing)}'
        )
      if context.workspace.cwd != workspace or context.workspace.remote:
        raise CapabilityError(
          'Headless context must describe the supplied workspace'
        )
      host = Host(
        registry,
        context,
        conversation_id=conversation_id,
        model=model,
        effort=effort,
        required=registry.extension_ids(),
      )
      cleanup.push_async_callback(host.close)
      await host.start()
      yield host
