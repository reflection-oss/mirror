"""Local native services for headless extensions, not an isolation boundary.

The CLI and extensions must already be inside the task's credential-free
execution environment. Workspace commands use the ACP worker's daemon
attachment, never a second worker or a host-shell fallback. The shared daemon
retains its normal native lifetime; this factory owns only client resources.
"""

from __future__ import annotations

import contextlib
import pathlib
from collections.abc import (
  AsyncGenerator,
  Awaitable,
  Callable,
  Mapping,
  Sequence,
)
from typing import Never

import grpc.aio

from mirror.cli import (
  agents,
  daemon_client,
  extension,
  headless_extensions,
  local_rpc_client,
  rpc_client,
  shell,
  workspace_controller,
)

type WorkerConfigFactory = Callable[[str], Mapping[str, object]]
type TransportFactory = Callable[
  [Mapping[str, object], pathlib.Path, str, rpc_client.MessageHandler],
  Awaitable[tuple[rpc_client.Transport, str]],
]


def _unbound(*arguments: object) -> Never:
  del arguments
  raise headless_extensions.CapabilityError(
    'Session callbacks require an attached headless extension host'
  )


async def _unsupported_agent(*arguments: object) -> Never:
  del arguments
  raise headless_extensions.CapabilityError(
    'Extension-created agents are unsupported in the headless local context'
  )


def _unsupported_frontend(*arguments: object) -> Never:
  del arguments
  raise headless_extensions.CapabilityError(
    'Workspace frontends are unsupported in the headless local context'
  )


async def _unsupported_restart(updates: Mapping[str, object]) -> Never:
  del updates
  raise headless_extensions.CapabilityError(
    'Extension-requested worker restart is unsupported; ACP owns the worker'
  )


async def _unsupported_terminal(argv: tuple[str, ...], title: str) -> Never:
  del argv, title
  raise headless_extensions.CapabilityError(
    'Interactive terminals are unsupported in the headless local context'
  )


def validate_local(values: Mapping[str, object]) -> None:
  """Reject configurations that move execution outside the local CLI environment."""
  for name in (
    'remote_workspace',
    'remote_endpoint',
    'remote_insecure',
    'daemon_address',
    'daemon_host',
    'sandboxed',
  ):
    present = (
      values.get(name) is not None
      if name == 'remote_workspace'
      else bool(values.get(name))
    )
    if present:
      raise headless_extensions.CapabilityError(
        f'Native local extension context does not support {name!r}'
      )


class _Attachment:
  """Follow one session's transport across ACP worker replacement."""

  def __init__(self, workspace: pathlib.Path) -> None:
    self.workspace = workspace
    self.transport: local_rpc_client.Transport | None = None
    self.closed = False

  def connection(self) -> tuple[grpc.aio.Channel, str]:
    if self.closed:
      raise shell.ProcessError('Extension workspace context is closed')
    if self.transport is None:
      raise shell.ProcessError('Extension workspace is not attached yet')
    return self.transport.workspace_connection()

  async def close(self) -> None:
    self.closed = True
    if self.transport is not None:
      await self.transport.close()


def _context(
  attachment: _Attachment,
  controller: workspace_controller.WorkspaceController,
  worker_command: tuple[str, ...],
) -> extension.Context:
  return extension.Context(
    workspace=extension.Workspace(
      attachment.workspace,
      remote=False,
      shell=daemon_client.Shell(
        attachment.workspace, connection=attachment.connection
      ),
    ),
    dispatch=_unbound,
    get_state=_unbound,
    enqueue=_unbound,
    refresh_tools=_unbound,
    call_tool=_unbound,
    transcript=_unbound,
    create_agent=_unsupported_agent,
    builtins=agents.builtins,
    extension_tools=_unbound,
    workspace_controller=controller,
    restart_worker=_unsupported_restart,
    worker_command=worker_command,
    worker_cwd=attachment.workspace,
    run_terminal=_unsupported_terminal,
  )


class Factory:
  """Compose native contexts and bind their shells to ACP's local transport.

  Pass this instance as the headless context factory and wrap ACP's transport
  factory with `wrap_transport`. Close the RPC client before the context. Shell
  calls before attachment or after detach fail, as they do in the native CLI.
  Agent views are not fabricated: the real controller retains metadata services
  and explicitly rejects attempts to construct an unsupported frontend.
  """

  def __init__(
    self,
    worker_command: Sequence[str],
    worker_config: WorkerConfigFactory,
    *,
    reasoning_effort: str,
  ) -> None:
    self._worker_command = tuple(worker_command)
    self._worker_config = worker_config
    self._reasoning_effort = reasoning_effort
    self._attachments: dict[str, _Attachment] = {}

  @contextlib.asynccontextmanager
  async def __call__(
    self, workspace: pathlib.Path, conversation_id: str
  ) -> AsyncGenerator[extension.Context]:
    """Own metadata and shell connections without owning the shared daemon."""
    if not workspace.is_absolute() or workspace.resolve() != workspace:
      raise ValueError(
        'Native extension workspace must be an absolute resolved path'
      )
    if not workspace.is_dir():
      raise ValueError(
        f'Native extension workspace is not a directory: {workspace}'
      )
    if not conversation_id or conversation_id in self._attachments:
      raise ValueError(
        'Native extension context requires a unique conversation ID'
      )
    values = self._worker_config(conversation_id)
    validate_local(values)
    attachment = _Attachment(workspace)
    self._attachments[conversation_id] = attachment
    try:
      async with contextlib.AsyncExitStack() as cleanup:
        cleanup.push_async_callback(attachment.close)
        metadata_transport = local_rpc_client.Transport(
          self._worker_command, values, workspace=workspace, log_dir=workspace
        )
        cleanup.push_async_callback(metadata_transport.close)
        store = await metadata_transport.daemon_client()
        with contextlib.ExitStack() as unopened:
          unopened.callback(store.close)
          controller = workspace_controller.WorkspaceController(
            values,
            workspace=workspace,
            store=store,
            reasoning_effort=self._reasoning_effort,
            create_agent=_unsupported_frontend,
            startup='new',  # A metadata client must not restore terminal tabs.
          )
          cleanup.push_async_callback(controller.close)
          unopened.pop_all()
        try:
          yield _context(attachment, controller, self._worker_command)
        finally:
          attachment.closed = True
    finally:
      self._attachments = {
        identity: bound
        for identity, bound in self._attachments.items()
        if bound is not attachment
      }

  def wrap_transport(self, factory: TransportFactory) -> TransportFactory:
    """Bind the actual local transport, including daemon-assigned session IDs."""

    async def attached(
      values: Mapping[str, object],
      workspace: pathlib.Path,
      conversation_id: str,
      on_message: rpc_client.MessageHandler,
    ) -> tuple[rpc_client.Transport, str]:
      validate_local(values)
      binding = self._attachments.get(conversation_id)
      if binding is None or binding.closed:
        raise headless_extensions.CapabilityError(
          'Open the native extension context before attaching its worker'
        )
      if workspace != binding.workspace:
        raise headless_extensions.CapabilityError(
          'Native extension transport workspace does not match its context'
        )
      transport, identity = await factory(
        values, workspace, conversation_id, on_message
      )
      try:
        if not isinstance(transport, local_rpc_client.Transport):
          raise headless_extensions.CapabilityError(
            'Native extension execution requires a local daemon transport'
          )
        if (
          binding.closed
          or self._attachments.get(conversation_id) is not binding
        ):
          raise headless_extensions.CapabilityError(
            'Native extension context closed while attaching its worker'
          )
        if (
          identity in self._attachments
          and self._attachments[identity] is not binding
        ):
          raise headless_extensions.CapabilityError(
            'Daemon conversation is already bound to another extension context'
          )
        if binding.transport is not None:
          await binding.transport.close()
        binding.transport = transport
        self._attachments[identity] = binding
      except BaseException:
        await transport.close()
        raise
      return transport, identity

    return attached
