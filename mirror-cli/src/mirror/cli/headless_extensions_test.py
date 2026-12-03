"""Exercise the native extension lifecycle without starting a daemon or worker."""

import asyncio
import pathlib
from typing import override
from unittest import mock

import pytest
from mirror.protocol import daemon_pb2

from mirror.cli import (
  actions,
  daemon_client,
  extension,
  headless_extensions,
  local_rpc_client,
  native_extension_context,
  state,
  workspace_layout,
)


@pytest.mark.asyncio
async def test_session_opens_with_saved_tabs_and_a_long_lived_effect(
  tmp_path: pathlib.Path,
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv('HOME', str(tmp_path))
  database = str(tmp_path / 'state.db')
  layout = workspace_layout.path(tmp_path, database)
  tabs = daemon_pb2.WorkspaceTabs(
    workspace_ids=['terminal'], selected_workspace_id='terminal'
  )
  workspace_layout.save(layout, tabs)
  store = mock.Mock(spec=daemon_client.Client, remote_host=None)
  store.snapshot.return_value = daemon_pb2.WatchWorkspacesResponse(
    workspaces=[
      daemon_pb2.Workspace(
        id='terminal',
        directory=str(tmp_path),
        kind=daemon_pb2.WORKSPACE_KIND_DIRECTORY,
        state=daemon_pb2.WORKSPACE_STATE_AVAILABLE,
      )
    ]
  )
  monkeypatch.setattr(
    local_rpc_client.Transport,
    'daemon_client',
    mock.AsyncMock(return_value=store),
  )
  # Fail on any attempt to read the terminal layout, even for an untrusted tab.
  monkeypatch.setattr(
    workspace_layout,
    'load',
    mock.Mock(side_effect=AssertionError('unexpected terminal restore')),
  )
  started = asyncio.Event()
  stopped = asyncio.Event()

  class Poller(extension.Extension[None, None, None]):
    @classmethod
    @override
    def id(cls) -> str:
      return 'fixture'

    @override
    def reduce(
      self, global_state: state.State, action: actions.Action
    ) -> tuple[None, tuple[extension.PrivateEffect[None], ...]]:
      return None, (self.effect(None),) if isinstance(
        action, actions.ExtensionLoaded
      ) else ()

    @override
    async def handle_effect(
      self, context: extension.Context, effect: None
    ) -> None:
      started.set()
      try:
        await asyncio.Event().wait()
      finally:
        stopped.set()

  async def load(registry: extension.ExtensionRegistry) -> None:
    await registry.register(Poller(), None, overrides={'enabled': True})

  native = native_extension_context.Factory(
    ('fixture-worker',),
    lambda _: {'database': database},
    reasoning_effort='high',
  )
  factory = headless_extensions.Factory(load, native, required=('fixture',))
  async with asyncio.timeout(5):
    async with factory.open(tmp_path.resolve(), 'session', 'fixture', 'high'):
      await started.wait()
      assert not stopped.is_set()
  assert stopped.is_set()
  assert daemon_pb2.WorkspaceTabs.FromString(layout.read_bytes()) == tabs
  store.close.assert_called_once_with()
