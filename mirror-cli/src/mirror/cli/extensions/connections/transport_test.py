from __future__ import annotations

import json
import pathlib

import pytest
from mirror.protocol import agent_pb2

from mirror.cli import local_rpc_client, mcp_configuration
from mirror.cli.extensions.connections import transport


_DESTINATION = {
  'workspace': 'example',
  'channelId': 'C1234',
  'endpoint': 'https://mirror.example/api/harness-feedback',
}
_FEEDBACK_URL = 'mirror-feedback-service://example/C1234'


def test_local_declarations_keep_only_credential_references(
  tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv('MIRROR_MCP_DIR', str(tmp_path))
  monkeypatch.setenv('FIXTURE_TOKEN', 'synthetic-secret')
  declaration = {
    'url': 'https://example.test/mcp',
    'auth': {'type': 'bearer', 'tokenEnvVar': 'FIXTURE_TOKEN'},
    'enabledTools': ['echo'],
  }
  (tmp_path / 'fixture.json').write_text(json.dumps(declaration))
  connections = transport.local_connections(
    on_auth_required=lambda _: pytest.fail('unexpected sign-in')
  )
  assert connections.connections[0].config == declaration
  assert 'synthetic-secret' not in repr(connections)


def test_invalid_configuration_does_not_hide_other_declarations(
  tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv('MIRROR_MCP_DIR', str(tmp_path))
  (tmp_path / 'broken.json').write_text('{')
  (tmp_path / 'public.json').write_text('{"url":"https://public.test/mcp"}')
  (tmp_path / 'private.json').write_text(
    '{"url":"https://private.test/mcp","auth":{"type":"oauth"}}'
  )
  pending: list[str] = []
  connections = transport.local_connections(on_auth_required=pending.append)
  assert connections.connected_servers == {'public'}
  assert pending == ['private']


@pytest.mark.parametrize('placement', [None, 'server', 'device'])
def test_local_declarations_ignore_desktop_placement(
  tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, placement: str | None
) -> None:
  monkeypatch.setenv('MIRROR_MCP_DIR', str(tmp_path))
  (tmp_path / 'preferences').mkdir()
  (tmp_path / 'preferences' / 'connections.json').write_text(
    json.dumps({'placement': {'linear': placement}})
  )
  declaration = {'url': 'https://local.test/mcp'}
  (tmp_path / 'linear.json').write_text(json.dumps(declaration))
  [connection] = transport.local_connections(
    on_auth_required=lambda _: pytest.fail('unexpected sign-in')
  ).connections
  assert connection.name == 'linear'
  assert connection.config == declaration


def test_employee_feedback_needs_no_user_connection(
  tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  monkeypatch.setenv('HOME', str(tmp_path))
  monkeypatch.setenv('MIRROR_MCP_DIR', str(tmp_path / 'missing'))
  wire = local_rpc_client._configuration(  # pyright: ignore[reportPrivateUsage]
    {'harness_feedback': _DESTINATION, 'tools': ['read_file']},
    agent_pb2.InferenceConfig(model='test', api='openai-responses'),
    (),
  )
  assert list(wire.tools.names) == ['read_file']
  assert list(wire.mcp_connections.connections) == [
    agent_pb2.McpConnection(
      name='harness_feedback',
      config=agent_pb2.McpConnectionConfig(
        url=_FEEDBACK_URL, args=[_DESTINATION['endpoint']]
      ),
    )
  ]


@pytest.mark.parametrize('name', ['slack', 'harness_feedback'])
def test_session_feedback_preserves_existing_mcp_declarations(
  name: str,
) -> None:
  connection = mcp_configuration.McpConnection(
    name, {'url': 'https://fixture.test/mcp', 'enabledTools': ['echo']}
  )
  wire = local_rpc_client._configuration(  # pyright: ignore[reportPrivateUsage]
    {'harness_feedback': _DESTINATION, 'mcp_connections': [connection]},
    agent_pb2.InferenceConfig(model='test', api='openai-responses'),
    (),
  )
  ordinary, *builtin = wire.mcp_connections.connections
  assert (
    ordinary
    == mcp_configuration.runtime_connections([connection]).connections[0]
  )
  if name == 'slack':
    [report] = builtin
    assert report == agent_pb2.McpConnection(
      name='harness_feedback',
      config=agent_pb2.McpConnectionConfig(
        url=_FEEDBACK_URL, args=[_DESTINATION['endpoint']]
      ),
    )
  else:
    assert not builtin


def test_only_employee_packaging_can_declare_the_feedback_service() -> None:
  configured = mcp_configuration.McpConnection(
    'harness_feedback',
    {'url': _FEEDBACK_URL, 'args': ['https://other.test/api/harness-feedback']},
  )
  assert not mcp_configuration.runtime_connections([configured]).connections
  assert not mcp_configuration.runtime_connections(
    [configured], reconnect=True
  ).connections
  [packaged] = mcp_configuration.runtime_connections(
    [configured], feedback=_DESTINATION
  ).connections
  assert list(packaged.config.args) == [_DESTINATION['endpoint']]
