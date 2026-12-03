"""Daemon announcements are verified before startup events reach the client."""

import asyncio
import hashlib
import json
import os
import pathlib
import sys
import tempfile
from collections.abc import AsyncIterator
from typing import override

import freezegun
import grpc.aio
import pytest
from mirror.protocol import (
  agent_pb2,
  agent_pb2_grpc,
  daemon_pb2,
  daemon_pb2_grpc,
)

from mirror.cli import local_rpc_client, rpc_client, shell


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ('code', 'details'),
  [
    (grpc.StatusCode.RESOURCE_EXHAUSTED, 'live session limit reached'),
    (
      grpc.StatusCode.RESOURCE_EXHAUSTED,
      'supervisor ingress is full or closed',
    ),
    (grpc.StatusCode.UNAVAILABLE, 'daemon starting'),
  ],
)
async def test_initial_admission_retries_preserve_unsent_input(
  tmp_path: pathlib.Path, code: grpc.StatusCode, details: str
) -> None:
  attachments: list[daemon_pb2.AttachWorkspaceRequest] = []
  inputs: asyncio.Queue[agent_pb2.ClientMessage] = asyncio.Queue()
  statuses: list[str | None] = []
  errors: list[str] = []

  class Daemon(daemon_pb2_grpc.DaemonRPCServicer):
    @override
    async def AttachWorkspace(  # noqa: N802, generated RPC name
      self,
      request: daemon_pb2.AttachWorkspaceRequest,
      context: grpc.aio.ServicerContext[
        daemon_pb2.AttachWorkspaceRequest, daemon_pb2.AttachWorkspaceResponse
      ],
    ) -> daemon_pb2.AttachWorkspaceResponse:
      attachments.append(request)
      if len(attachments) <= 2:
        await context.abort(code, details)
      return daemon_pb2.AttachWorkspaceResponse(
        attachment_id='attachment',
        worker_instance_id='worker',
        workspace=daemon_pb2.Workspace(id='workspace', session_id='session'),
      )

  class Agent(agent_pb2_grpc.AgentRPCServicer):
    @override
    async def Session(  # noqa: N802, generated RPC name
      self,
      request_iterator: AsyncIterator[agent_pb2.ClientMessage],
      context: grpc.aio.ServicerContext[
        agent_pb2.ClientMessage, agent_pb2.SessionMessage
      ],
    ) -> AsyncIterator[agent_pb2.SessionMessage]:
      del context
      async for request in request_iterator:
        if request.HasField('message'):
          inputs.put_nowait(request)
        yield agent_pb2.SessionMessage(
          input_ack=agent_pb2.InputAck(message_id=request.message_id)
        )

  loop = asyncio.get_running_loop()
  with (
    tempfile.TemporaryDirectory(prefix='mr-') as directory,
    freezegun.freeze_time('2000-01-01', ignore=['grpc']) as clock,
  ):
    address = f'unix:{directory}/daemon.sock'
    server = grpc.aio.server()
    daemon_pb2_grpc.add_DaemonRPCServicer_to_server(Daemon(), server)
    agent_pb2_grpc.add_AgentRPCServicer_to_server(Agent(), server)
    server.add_insecure_port(address)
    await server.start()

    def retrying(reason: str | None) -> None:
      statuses.append(reason)
      loop.call_soon(clock.tick, 5)

    async def failed(message: str) -> None:
      errors.append(message)

    client = rpc_client.Client(
      local_rpc_client.Transport(
        [str(tmp_path / 'mirror-agent')],
        {
          'daemon_address': address,
          'workspace_id': 'workspace',
          'conversation_id': 'session',
        },
        workspace=tmp_path,
        log_dir=tmp_path,
      ),
      'session',
      on_message=lambda _: None,
      on_error=failed,
      on_reconnect=statuses.append,
      on_startup_retry=retrying,
      on_settings_error=lambda _: None,
    )
    client.enqueue(agent_pb2.AgentMessage(id='one-input'))
    try:
      await client.start(replay=False, wait_for_attachment=True)
      request = await inputs.get()
      assert request.message_id == request.message.id == 'one-input'
      assert inputs.empty()
      assert len(attachments) == 3
      assert attachments[0] == attachments[1] == attachments[2]
      assert statuses == [f'AgentRPC {code.name}: {details}'] * 2
      assert not errors
    finally:
      await client.close()
      await server.stop(None)


async def _check_transport(root: pathlib.Path, reported_address: str) -> None:
  event = agent_pb2.SessionMessage(
    replay_done=agent_pb2.ReplayDone(conversation_id='synthetic')
  )
  requests: list[daemon_pb2.AttachWorkspaceRequest] = []

  class Daemon(daemon_pb2_grpc.DaemonRPCServicer):
    @override
    def AttachWorkspace(  # noqa: N802, generated RPC name
      self,
      request: daemon_pb2.AttachWorkspaceRequest,
      context: grpc.ServicerContext,
    ) -> daemon_pb2.AttachWorkspaceResponse:
      del context
      requests.append(request)
      return daemon_pb2.AttachWorkspaceResponse(
        attachment_id='attachment',
        execution_host=True,
        worker_instance_id='incarnation',
        workspace=daemon_pb2.Workspace(
          id=request.workspace_id, session_id='synthetic'
        ),
        startup_messages=[event],
      )

  state = pathlib.Path(os.environ['MIRROR_DAEMON_STATE_ROOT'])
  assert state.stat().st_mode & 0o777 == 0o700
  address = f'unix:{state / "daemon.sock"}'
  announcement = root / 'announcement'
  announcement.write_text(
    'MIRROR_DAEMON_ADDRESS=' + (reported_address or address)
  )
  ensures = root / 'ensures'
  daemon = root / 'mirror-daemon'
  daemon.write_text(
    f'#!{sys.executable}\n'
    'import pathlib, sys\n'
    "assert sys.argv[1] == '--ensure' and '--replace' not in sys.argv\n"
    "assert '--state-root' in sys.argv and '--database' in sys.argv\n"
    "assert '--socket' not in sys.argv and '--worker' not in sys.argv\n"
    "sys.stderr.buffer.write(b'x' * (1 << 18) + b'\\n')\n"
    "print('MIRROR_DAEMON_WARNING=synthetic deferred update', file=sys.stderr)\n"
    f'with pathlib.Path({str(ensures)!r}).open("a") as output:\n'
    '  output.write("ensure\\n")\n'
    f'print(pathlib.Path({str(announcement)!r}).read_text())\n'
  )
  daemon.chmod(0o700)
  server = grpc.aio.server()
  daemon_pb2_grpc.add_DaemonRPCServicer_to_server(Daemon(), server)  # pyright: ignore[reportUnknownMemberType] - generated registration has no stub.
  server.add_insecure_port(address)
  await server.start()
  received: list[agent_pb2.SessionMessage] = []
  warnings: list[str] = []

  async def receive(message: agent_pb2.SessionMessage) -> None:
    await asyncio.sleep(0)
    received.append(message)

  transport = local_rpc_client.Transport(
    [str(root / 'mirror-agent')],
    {
      'workspace_id': 'workspace',
      'root_search_guard': True,
      'conversation_id': 'synthetic',
      'api': 'anthropic-messages',
      'model_api': 'openai-codex-responses',
      'base_url': 'http://default.invalid',
      'model_base_url': 'http://selected.invalid',
      'api_key': 'synthetic-provider-key',
    },
    workspace=root,
    log_dir=root,
    on_message=receive,
    on_warning=warnings.append,
  )
  try:
    with pytest.raises(shell.ProcessError, match='Workspace is not attached'):
      transport.workspace_connection()
    if reported_address:
      with pytest.raises(RuntimeError, match='unexpected endpoint'):
        await asyncio.wait_for(transport.connect(), timeout=5)
      assert requests == []
      assert received == []
      assert warnings == ['synthetic deferred update']
    else:
      connection = await asyncio.wait_for(transport.connect(), timeout=5)
      assert received == [event]
      assert connection.execution_host
      assert connection.daemon_attachment_id == 'attachment'
      assert connection.attachment is not None
      assert connection.attachment.WhichOneof('payload') is None
      assert len(requests) == 1
      assert requests[0].workspace_id == 'workspace'
      assert requests[0].configuration.root_search_guard
      assert (
        requests[0].configuration.inference.api == 'openai-chat-completions'
      )
      assert (
        requests[0].configuration.inference.base_url
        == 'http://selected.invalid'
      )
      await transport.close()
      with pytest.raises(shell.ProcessError, match='Workspace is not attached'):
        transport.workspace_connection()
      assert connection.reconnect is not None
      reattached = await connection.reconnect(False)
      assert reattached.execution_host
      assert reattached.attachment is not None
      assert reattached.attachment.WhichOneof('payload') is None
      assert transport.workspace_connection() == (
        reattached.channel,
        reattached.daemon_attachment_id,
      )
      assert len(requests) == 2
      assert requests[1].existing_worker_id == 'incarnation'
      assert requests[1].workspace_id == 'workspace'
      assert not requests[1].require_new_worker
      assert not requests[1].configuration.HasField('inference')
      assert requests[0].configuration.api_key == 'synthetic-provider-key'
      assert not requests[1].configuration.HasField('api_key')
      assert received == [event]
      assert (state / 'daemon.sock').is_socket()
      await transport.close()
      await connection.reconnect(True)
      assert ensures.read_text() == 'ensure\n'
      await transport.close()
      await server.stop(None)
      with pytest.raises(grpc.aio.AioRpcError):
        await connection.reconnect(False)
      assert ensures.read_text() == 'ensure\n'
      address = f'unix:{state / "replacement.sock"}'
      announcement.write_text('MIRROR_DAEMON_ADDRESS=' + address)
      server = grpc.aio.server()
      daemon_pb2_grpc.add_DaemonRPCServicer_to_server(Daemon(), server)  # pyright: ignore[reportUnknownMemberType] - generated registration has no stub.
      server.add_insecure_port(address)
      await server.start()
      await connection.reconnect(True)
      assert ensures.read_text() == 'ensure\nensure\n'
      assert requests[-1].existing_worker_id == 'incarnation'
      assert not requests[-1].require_new_worker
      assert not requests[-1].configuration.HasField('api_key')
      assert received == [event]
      assert warnings == [
        'synthetic deferred update',
        'synthetic deferred update',
      ]
    assert not (root / 'stderr').exists()
    assert not (root / 'stdout').exists()
  finally:
    await transport.close()
    await server.stop(None)


@pytest.mark.asyncio
async def test_manage_restart_explicitly_replaces_a_connect_only_attachment(
  tmp_path: pathlib.Path,
) -> None:
  launcher = tmp_path / 'mirror-daemon'
  launcher.write_text(
    f'#!{sys.executable}\n'
    'import sys\n'
    "assert sys.argv[1:3] == ['--ensure', '--replace']\n"
    "print('MIRROR_DAEMON_ADDRESS=unix:/synthetic/daemon.sock')\n"
  )
  launcher.chmod(0o700)
  transport = local_rpc_client.Transport(
    [str(tmp_path / 'mirror-agent')],
    {'database': str(tmp_path / 'state.db'), 'daemon_connect_only': True},
    workspace=tmp_path,
    log_dir=tmp_path,
  )
  assert await transport.manage('restart') == (
    'Mirror daemon restarted; interrupted local turns remain paused.'
  )


@pytest.mark.asyncio
async def test_manage_restart_rejects_an_ssh_attachment(
  tmp_path: pathlib.Path,
) -> None:
  transport = local_rpc_client.Transport(
    [str(tmp_path / 'mirror-agent')],
    {'daemon_address': 'unix:/synthetic/forwarded.sock'},
    workspace=tmp_path,
    log_dir=tmp_path,
  )
  with pytest.raises(local_rpc_client.DaemonConnectionError, match='/ssh'):
    await transport.manage('restart')


@pytest.mark.asyncio
@pytest.mark.parametrize('reported_address', ['', '127.0.0.1:1'])
async def test_transport_drains_diagnostics_and_awaits_startup_events(
  tmp_path: pathlib.Path,
  reported_address: str,
) -> None:
  # Isolate discovery environment without changing other tests' process globals.
  with tempfile.TemporaryDirectory(prefix='mr-') as state:
    script = (
      'import asyncio, pathlib, runpy; '
      f'namespace = runpy.run_path({str(pathlib.Path(__file__).resolve())!r}); '
      f'asyncio.run(namespace[{_check_transport.__name__!r}]('
      f'pathlib.Path({str(tmp_path)!r}), {reported_address!r}))'
    )
    process = await asyncio.create_subprocess_exec(
      sys.executable,
      '-c',
      script,
      env={
        'HOME': str(tmp_path),
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'PYTHONPATH': os.environ.get('PYTHONPATH', ''),
        'MIRROR_DAEMON_STATE_ROOT': state,
        'MIRROR_RUST_WORKER': str(tmp_path / 'mirror-agent'),
        'GRPC_ENABLE_FORK_SUPPORT': '0',
      },
      stdout=asyncio.subprocess.PIPE,
      stderr=asyncio.subprocess.STDOUT,
    )
    try:
      output, _ = await asyncio.wait_for(process.communicate(), timeout=10)
      assert process.returncode == 0, output.decode()
    finally:
      if process.returncode is None:
        process.kill()
        await process.wait()


@pytest.mark.asyncio
async def test_manage_address_configures_host_mcp_references_without_printing_them(
  tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv('HOME', str(tmp_path))
  monkeypatch.setenv('MIRROR_MCP_DIR', str(tmp_path / 'mcp'))
  monkeypatch.setenv('FIXTURE_TOKEN', 'synthetic-host-secret')
  declaration = {
    'url': 'https://fixture.test/mcp',
    'auth': {'type': 'bearer', 'tokenEnvVar': 'FIXTURE_TOKEN'},
  }
  (tmp_path / 'mcp').mkdir()
  (tmp_path / 'mcp/fixture.json').write_text(json.dumps(declaration))
  requests: list[daemon_pb2.ConfigureDaemonRequest] = []

  class Daemon(daemon_pb2_grpc.DaemonRPCServicer):
    @override
    def ConfigureDaemon(  # noqa: N802, generated RPC name
      self,
      request: daemon_pb2.ConfigureDaemonRequest,
      context: grpc.ServicerContext,
    ) -> daemon_pb2.ConfigureDaemonResponse:
      del context
      requests.append(request)
      return daemon_pb2.ConfigureDaemonResponse()

  with tempfile.TemporaryDirectory(prefix='mr-') as state:
    address = f'unix:{state}/daemon.sock'
    launcher = tmp_path / 'mirror-daemon'
    launcher.write_text(
      f'#!{sys.executable}\n'
      'import sys\n'
      "assert sys.argv[1] == '--connect-only'\n"
      f"print('MIRROR_DAEMON_ADDRESS={address}')\n"
    )
    launcher.chmod(0o700)
    server = grpc.aio.server()
    daemon_pb2_grpc.add_DaemonRPCServicer_to_server(Daemon(), server)  # pyright: ignore[reportUnknownMemberType] - generated registration has no stub.
    server.add_insecure_port(address)
    await server.start()
    transport = local_rpc_client.Transport(
      [str(tmp_path / 'mirror-agent')], {}, workspace=tmp_path, log_dir=tmp_path
    )
    try:
      assert (
        await transport.manage('address') == f'MIRROR_DAEMON_ADDRESS={address}'
      )
    finally:
      await transport.close()
      await server.stop(None)
  assert len(requests) == 1
  assert requests[0].configurations[0].mcp_connections.connections[
    0
  ] == agent_pb2.McpConnection(
    name='fixture',
    config=agent_pb2.McpConnectionConfig(
      url='https://fixture.test/mcp', bearer_env_var='FIXTURE_TOKEN'
    ),
    credential_directory=str(tmp_path / 'mcp/credentials'),
  )
  assert 'synthetic-host-secret' not in str(requests[0])


@pytest.mark.asyncio
async def test_startup_failure_reports_outdated_daemon_on_bundle_mismatch(
  tmp_path: pathlib.Path,
) -> None:
  worker = tmp_path / 'mirror-agent'
  worker.write_bytes(b'new-worker')
  with tempfile.TemporaryDirectory(prefix='mr-') as state:
    address = f'unix:{state}/daemon.sock'
    launcher = tmp_path / 'mirror-daemon'
    launcher.write_text(
      f'#!{sys.executable}\n'
      'import sys\n'
      "print('MIRROR_DAEMON_UPDATE_AVAILABLE=1', file=sys.stderr)\n"
      f"print('MIRROR_DAEMON_ADDRESS={address}')\n"
    )
    launcher.chmod(0o700)
    digest = hashlib.sha256()
    for path in (launcher, worker):
      data = path.read_bytes()
      digest.update(len(data).to_bytes(8, 'little'))
      digest.update(data)
    expected_id = digest.hexdigest()
    daemon_info = daemon_pb2.GetDaemonInfoResponse(
      application_version='0.3540.1',
      installation_id='older-daemon-digest',
    )

    class Daemon(daemon_pb2_grpc.DaemonRPCServicer):
      @override
      def AttachWorkspace(  # noqa: N802, generated RPC name
        self,
        request: daemon_pb2.AttachWorkspaceRequest,
        context: grpc.ServicerContext,
      ) -> daemon_pb2.AttachWorkspaceResponse:
        del request, context
        return daemon_pb2.AttachWorkspaceResponse(
          startup_error='agent startup failed'
        )

      @override
      def GetDaemonInfo(  # noqa: N802, generated RPC name
        self,
        request: daemon_pb2.GetDaemonInfoRequest,
        context: grpc.ServicerContext,
      ) -> daemon_pb2.GetDaemonInfoResponse:
        del request, context
        return daemon_info

    server = grpc.aio.server()
    daemon_pb2_grpc.add_DaemonRPCServicer_to_server(Daemon(), server)  # pyright: ignore[reportUnknownMemberType] - generated registration has no stub.
    server.add_insecure_port(address)
    await server.start()
    transport = local_rpc_client.Transport(
      [str(worker)],
      {
        'workspace_id': 'workspace',
        'conversation_id': 'session',
        'api': 'anthropic-messages',
      },
      workspace=tmp_path,
      log_dir=tmp_path,
    )
    try:
      with pytest.raises(
        local_rpc_client.OutdatedDaemonError,
        match=r'0\.3540\.1.*/daemon-restart',
      ):
        await transport.connect()
      assert transport.update_available

      daemon_info.installation_id = expected_id
      with pytest.raises(RuntimeError, match='^agent startup failed$') as exc:
        await transport.connect()
      assert not isinstance(exc.value, local_rpc_client.OutdatedDaemonError)
    finally:
      await transport.close()
      await server.stop(None)
