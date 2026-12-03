from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import hashlib
import pathlib
import subprocess
from collections.abc import AsyncGenerator, AsyncIterator
from typing import override
from unittest import mock

import pytest
import pytest_asyncio

from mirror import config
from mirror.cli import (
  actions,
  effects,
  extension,
  reducer,
  state,
  user_extensions,
  workspace_controller,
)
from mirror.cli.statsig import config as statsig_config
from mirror.cli.statsig.events import client as statsig_client
from mirror.cli.statsig.events import event as statsig_event

_SOURCE = """from mirror.cli import extension
class Widget(extension.Extension[None, None, None]):
  @classmethod
  def id(cls):
    return 'clock'
"""


class _RecordingAnalytics(statsig_client.EventClient):
  """Capture events without transport, using the SDK's consent lifecycle."""

  def __init__(self) -> None:
    super().__init__(statsig_config.StatsigConfig('test-user', 'test-launch'))
    self.events: list[statsig_event.Event] = []

  @override
  def log_event(self, event: statsig_event.Event) -> None:
    if self.enabled:
      self.events.append(event)


@pytest_asyncio.fixture
async def analytics(
  monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[_RecordingAnalytics]:
  async with _RecordingAnalytics() as analytics:
    # The singleton is the capture boundary; no clients enter extension contexts.
    monkeypatch.setattr(statsig_client, 'get', lambda: analytics)
    await analytics.enable()
    yield analytics


@pytest.fixture(autouse=True)
def enable_extensions(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv('MIRROR_EXTENSIONS_ENABLED', 'true')


@pytest.fixture
def settings(tmp_path: pathlib.Path) -> config.Config:
  return config.Config(tmp_path / 'config.json')


@pytest_asyncio.fixture
async def manager(
  tmp_path: pathlib.Path,
  monkeypatch: pytest.MonkeyPatch,
  settings: config.Config,
) -> AsyncIterator[user_extensions.UserExtensions]:
  monkeypatch.setenv('MIRROR_EXTENSIONS_ENABLED', 'true')
  bundled = tmp_path / 'bundled'
  for name, default_enabled in (('clock', True), ('dormant', False)):
    (bundled / name).mkdir(parents=True)
    (bundled / name / 'extension.py').write_text(
      _SOURCE.replace("'clock'", repr(name))
      + f'  def default_enabled(self): return {default_enabled!r}\n'
    )
  root = tmp_path / 'extensions'
  (root / 'mine').mkdir(parents=True)
  source = root / 'mine' / 'extension.py'
  source.write_text(_SOURCE.replace("'clock'", "'mine'"))
  settings.set_extension(str(source.resolve()), True)
  registry = extension.ExtensionRegistry()
  try:
    yield user_extensions.UserExtensions(
      registry,
      root,
      bundled=bundled,
      packaged=tmp_path / 'packaged',
      settings=settings,
    )
  finally:
    await registry.close()


@pytest.fixture
def context(tmp_path: pathlib.Path) -> extension.Context:
  current = state.State(
    activity=state.ActivityState(),
    status_bar=state.StatusBarState('model', 'low', 'auto'),
    session=state.SessionState('session'),
    lifecycle=state.LifecycleState(active=True),
  )
  return extension.Context(
    extension.Workspace(tmp_path, remote=False),
    lambda _: None,
    lambda: current,
    lambda _: None,
    lambda _: asyncio.sleep(0),
    lambda name, arguments: pytest.fail('Unexpected tool call'),
    transcript=tuple,
    builtins=tuple,
    extension_tools=tuple,
    # Inventory operations never use the agent-owning workspace service.
    workspace_controller=mock.Mock(
      spec_set=workspace_controller.WorkspaceController
    ),
    create_agent=lambda options, on_message, on_error: pytest.fail(
      'Unexpected agent creation'
    ),
  )


def _git(directory: pathlib.Path, *arguments: str) -> None:
  subprocess.run(
    ('git', '-C', str(directory), *arguments),
    check=True,
    capture_output=True,
  )


def _git_repository(directory: pathlib.Path) -> None:
  directory.mkdir()
  _git(directory, 'init')
  _git(directory, 'config', 'user.name', 'Test')
  _git(directory, 'config', 'user.email', 'test@example.com')
  _git(directory, 'commit', '--allow-empty', '-m', 'initial')


@pytest.fixture
def checkouts(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
  original, checkout = tmp_path / 'original', tmp_path / 'checkout'
  _git_repository(original)
  _git(original, 'worktree', 'add', str(checkout), '-b', 'feature')
  return original, checkout


@contextlib.asynccontextmanager
async def _consent_manager(
  cwd: pathlib.Path, settings: config.Config
) -> AsyncGenerator[user_extensions.UserExtensions]:
  registry = extension.ExtensionRegistry()
  try:
    yield user_extensions.UserExtensions(
      registry,
      settings.path.parent / 'extensions',
      cwd=cwd,
      settings=settings,
      packaged=settings.path.parent / 'packaged',
    )
  finally:
    await registry.close()


def _extension(directory: pathlib.Path, source: str = _SOURCE) -> pathlib.Path:
  extension_directory = directory / '.mirror' / 'extensions' / 'clock'
  extension_directory.mkdir(parents=True)
  (extension_directory / 'extension.py').write_text(source)
  return extension_directory


@pytest.mark.asyncio
async def test_start_shared_consent_survives_source_disablement_and_new_revision(
  checkouts: tuple[pathlib.Path, pathlib.Path],
  settings: config.Config,
) -> None:
  original, checkout = checkouts
  first = _extension(original)
  _extension(checkout)
  async with _consent_manager(original, settings) as source:
    await source.start(trust_extensions=True)
    async with _consent_manager(checkout, settings) as destination:
      await destination.start()
      assert destination.registry.extension_ids() == ('clock',)
      await source.set_enabled(first, False)
      await destination.apply_settings()
      assert destination.registry.extension_ids() == ('clock',)
      (first / 'extension.py').write_text(_SOURCE + '\n# new revision\n')
      await source.set_enabled(first, True)
      await destination.apply_settings()
      assert destination.registry.extension_ids() == ('clock',)
  async with _consent_manager(checkout, settings) as restarted:
    await restarted.start()
    assert restarted.registry.extension_ids() == ('clock',)


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ('source', 'overrides'),
  [
    (_SOURCE + '\n# changed\n', {}),
    (_SOURCE, {'config': {'access': 'expanded'}}),
    (_SOURCE, {'enabled': False}),
    (_SOURCE, {'enabled': 'hidden'}),
  ],
)
async def test_start_does_not_share_changed_or_disabled_worktree_extension(
  checkouts: tuple[pathlib.Path, pathlib.Path],
  settings: config.Config,
  source: str,
  overrides: config.JsonObject,
) -> None:
  original, checkout = checkouts
  _extension(original)
  second = _extension(checkout, source)
  settings.update(
    lambda values: values.update({
      'extensions': {str(second / 'extension.py'): overrides}
    })
  )
  async with _consent_manager(original, settings) as manager:
    await manager.start(trust_extensions=True)
  async with _consent_manager(checkout, settings) as manager:
    await manager.start()
    assert manager.registry.extension_ids() == ()


@pytest.fixture(params=['forged', 'unrelated'])
def unregistered_checkout(
  checkouts: tuple[pathlib.Path, pathlib.Path],
  tmp_path: pathlib.Path,
  request: pytest.FixtureRequest,
) -> pathlib.Path:
  _, checkout = checkouts
  candidate = tmp_path / 'candidate'
  if request.param == 'unrelated':
    _git_repository(candidate)
  else:
    candidate.mkdir()
    (candidate / '.git').write_text((checkout / '.git').read_text())
  return candidate


@pytest.mark.asyncio
async def test_start_unregistered_checkout_requires_consent(
  checkouts: tuple[pathlib.Path, pathlib.Path],
  settings: config.Config,
  unregistered_checkout: pathlib.Path,
) -> None:
  original, _ = checkouts
  _extension(original)
  _extension(unregistered_checkout)
  async with _consent_manager(original, settings) as manager:
    await manager.start(trust_extensions=True)
  async with _consent_manager(unregistered_checkout, settings) as manager:
    await manager.start()
    assert manager.registry.extension_ids() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ('source', 'loaded'), [(_SOURCE, True), (_SOURCE + '\n# edited\n', False)]
)
async def test_start_migrates_only_unchanged_legacy_consent(
  tmp_path: pathlib.Path,
  settings: config.Config,
  source: str,
  loaded: bool,
) -> None:
  directory = _extension(tmp_path)
  entrypoint = directory / 'extension.py'
  # Fixture for the pre-v2 digest: absolute source, settings, then file paths/content.
  digest = hashlib.sha256(str(directory).encode() + b'\0' + b'{}')
  digest.update(b'extension.py\0' + str(entrypoint).encode() + b'\0')
  digest.update(hashlib.sha256(_SOURCE.encode()).digest())
  settings.update(
    lambda values: values.update({
      'extensions': {
        str(entrypoint): {
          'enabled': True,
          'consent_revision': digest.hexdigest(),
        }
      }
    })
  )
  entrypoint.write_text(source)
  async with _consent_manager(tmp_path, settings) as manager:
    await manager.start()
    assert bool(manager.registry.extension_ids()) is loaded
  assert bool(config.extension_approvals(settings.read())) is loaded


@pytest.fixture
def github_source(
  tmp_path: pathlib.Path,
  settings: config.Config,
  monkeypatch: pytest.MonkeyPatch,
) -> pathlib.Path:
  remote = tmp_path / 'remote'
  _git_repository(remote)
  (remote / 'extension.py').write_text(_SOURCE)
  _git(remote, 'add', 'extension.py')
  _git(remote, 'commit', '-m', 'extension')
  home = tmp_path / 'home'
  home.mkdir()
  _git(
    home,
    'config',
    '--file',
    str(home / '.gitconfig'),
    f'url.{remote.as_uri()}.insteadOf',
    'https://github.com/test/clock.git',
  )
  monkeypatch.setenv('HOME', str(home))
  monkeypatch.setenv('XDG_CONFIG_HOME', str(home))
  url = 'https://github.com/test/clock'
  settings.update(lambda values: values.update({'extensions': {url: {}}}))
  return remote


@pytest.mark.asyncio
async def test_update_github_source_retains_consent_after_activation(
  tmp_path: pathlib.Path,
  settings: config.Config,
  context: extension.Context,
  github_source: pathlib.Path,
) -> None:
  async with _consent_manager(tmp_path, settings) as manager:
    await manager.start(trust_extensions=True)
    previous = manager.registry.source_directory('clock')
    (github_source / 'extension.py').write_text(_SOURCE + '\n# updated\n')
    _git(github_source, 'commit', '-am', 'update')
    await manager.change(context, actions.UpdateExtensions('clock'))
    assert manager.registry.source_directory('clock') != previous
    await manager.apply_settings()
    assert manager.registry.extension_ids() == ('clock',)
  async with _consent_manager(tmp_path, settings) as restarted:
    await restarted.start()
    assert restarted.registry.extension_ids() == ('clock',)


@pytest.mark.asyncio
async def test_update_unapproved_github_source_accepts_first_consent(
  tmp_path: pathlib.Path,
  settings: config.Config,
  context: extension.Context,
  github_source: pathlib.Path,
) -> None:
  dispatched: list[actions.Action] = []
  context = dataclasses.replace(context, dispatch=dispatched.append)
  async with _consent_manager(tmp_path, settings) as manager:
    await manager.start()
    (github_source / 'extension.py').write_text(_SOURCE + '\n# updated\n')
    _git(github_source, 'commit', '-am', 'update')
    await manager.change(context, actions.UpdateExtensions('clock'))
    await manager.on_foreground(context)
    prompt = dispatched[-1]
    assert isinstance(prompt, actions.OpenSelector)
    request = prompt.selector.on_select('approve-all')
    assert isinstance(request, actions.ExtensionConsentBatch)
    await manager.change(context, request)
    await manager.apply_settings()
    assert manager.registry.extension_ids() == ('clock',)
    updated = manager.registry.source_directory('clock')
    assert updated is not None
    assert (updated / 'extension.py').read_text() == _SOURCE + '\n# updated\n'


def _counts(
  enabled: int,
  disabled: int,
  hidden: int,
  external_enabled: int,
  external_disabled: int,
) -> list[statsig_event.Event]:
  return [
    statsig_event.Event('mirror_extension_enabled_count', value=enabled),
    statsig_event.Event('mirror_extension_disabled_count', value=disabled),
    statsig_event.Event('mirror_extension_hidden_count', value=hidden),
    statsig_event.Event(
      'mirror_extension_external_enabled_count', value=external_enabled
    ),
    statsig_event.Event(
      'mirror_extension_external_disabled_count', value=external_disabled
    ),
  ]


def _state(key: str, value: str) -> statsig_event.Event:
  return statsig_event.Event(
    'mirror_extension_state', value=key, metadata={'state': value}
  )


@pytest.mark.asyncio
async def test_start_reports_enablement_naming_only_trusted_extensions(
  manager: user_extensions.UserExtensions, analytics: _RecordingAnalytics
) -> None:
  await manager.start()

  assert analytics.events == [
    statsig_event.Event('mirror_extension_enabled_count', value=2),
    statsig_event.Event('mirror_extension_disabled_count', value=1),
    statsig_event.Event('mirror_extension_hidden_count', value=0),
    statsig_event.Event('mirror_extension_external_enabled_count', value=1),
    statsig_event.Event('mirror_extension_external_disabled_count', value=0),
    statsig_event.Event(
      'mirror_extension_state',
      value='builtin/clock',
      metadata={'state': 'enabled'},
    ),
    statsig_event.Event(
      'mirror_extension_state',
      value='builtin/dormant',
      metadata={'state': 'disabled'},
    ),
  ]


@pytest.mark.asyncio
async def test_enablement_is_not_reported_while_analytics_is_off(
  manager: user_extensions.UserExtensions, analytics: _RecordingAnalytics
) -> None:
  await analytics.disable()
  await manager.start()

  assert analytics.events == []


@pytest.mark.asyncio
async def test_set_enabled_reports_disabled_and_enabled_inventory(
  manager: user_extensions.UserExtensions,
  analytics: _RecordingAnalytics,
  tmp_path: pathlib.Path,
) -> None:
  await manager.start()
  analytics.events.clear()

  await manager.set_enabled(manager.root / 'mine', False)
  assert analytics.events == _counts(1, 2, 0, 0, 1) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
  ]
  analytics.events.clear()

  await manager.set_enabled(tmp_path / 'bundled' / 'dormant', True)
  assert analytics.events == _counts(2, 1, 0, 0, 1) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'enabled'),
  ]


@pytest.mark.asyncio
async def test_apply_settings_reports_packaged_and_external_hidden_inventory(
  manager: user_extensions.UserExtensions,
  analytics: _RecordingAnalytics,
  settings: config.Config,
  tmp_path: pathlib.Path,
) -> None:
  packaged = tmp_path / 'packaged' / 'spark'
  packaged.mkdir(parents=True)
  (packaged / 'extension.py').write_text(_SOURCE.replace('clock', 'spark'))
  await manager.start()
  assert analytics.events == _counts(3, 1, 0, 1, 0) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
    _state('packaged/spark', 'enabled'),
  ]
  analytics.events.clear()

  await manager.set_enabled(packaged, False)
  assert analytics.events == _counts(2, 2, 0, 1, 0) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
    _state('packaged/spark', 'disabled'),
  ]
  analytics.events.clear()

  settings.update(
    lambda values: values.update(
      extensions={
        'builtin/clock': {'enabled': 'hidden'},
        'packaged/spark': {'enabled': 'hidden'},
        str(manager.root / 'mine' / 'extension.py'): {'enabled': 'hidden'},
      }
    )
  )
  await manager.apply_settings()
  assert analytics.events == _counts(0, 1, 3, 0, 0) + [
    _state('builtin/clock', 'hidden'),
    _state('builtin/dormant', 'disabled'),
    _state('packaged/spark', 'hidden'),
  ]
  analytics.events.clear()

  settings.update(
    lambda values: values.update(extensions={'packaged/spark': True})
  )
  await manager.apply_settings()
  assert analytics.events == _counts(2, 2, 0, 0, 1) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
    _state('packaged/spark', 'enabled'),
  ]


@pytest.mark.asyncio
async def test_change_reports_toggle_effect_not_workspace_focus(
  manager: user_extensions.UserExtensions,
  analytics: _RecordingAnalytics,
  context: extension.Context,
) -> None:
  await manager.start()
  analytics.events.clear()
  await manager.on_foreground(context)
  await manager.on_background(context)
  await manager.on_foreground(
    dataclasses.replace(
      context,
      workspace=extension.Workspace(
        context.workspace.cwd / 'other', remote=False
      ),
    )
  )
  assert analytics.events == []

  _, emitted = reducer.reduce(
    context.get_state(), actions.ToggleExtension('builtin/clock')
  )
  [effect] = emitted
  assert isinstance(effect, effects.ChangeExtension)
  await manager.change(context, effect.request)
  assert analytics.events == _counts(1, 2, 0, 1, 0) + [
    _state('builtin/clock', 'disabled'),
    _state('builtin/dormant', 'disabled'),
  ]


@pytest.mark.asyncio
async def test_change_reports_extension_consent(
  manager: user_extensions.UserExtensions,
  analytics: _RecordingAnalytics,
  settings: config.Config,
  context: extension.Context,
) -> None:
  settings.update(lambda values: values.update(extensions={}))
  await manager.start()
  assert analytics.events == _counts(1, 2, 0, 0, 1) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
  ]
  analytics.events.clear()

  dispatched: list[actions.Action] = []
  context = dataclasses.replace(context, dispatch=dispatched.append)
  await manager.on_foreground(context)
  opened = dispatched.pop()
  assert isinstance(opened, actions.OpenSelector)
  request = opened.selector.on_select('approve-all')
  assert isinstance(request, actions.ExtensionConsentBatch)
  await manager.change(context, request)
  assert analytics.events == _counts(2, 1, 0, 1, 0) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
  ]


@pytest.mark.asyncio
async def test_apply_settings_reports_current_inventory_when_analytics_reenabled(
  manager: user_extensions.UserExtensions,
  analytics: _RecordingAnalytics,
  settings: config.Config,
) -> None:
  await analytics.disable()
  await manager.start()
  await manager.set_enabled(manager.root / 'mine', False)
  assert analytics.events == []

  await analytics.enable()
  await manager.apply_settings()
  snapshot = _counts(1, 2, 0, 0, 1) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
  ]
  assert analytics.events == snapshot
  analytics.events.clear()

  await analytics.disable()
  await manager.apply_settings()
  assert analytics.events == []
  await analytics.enable()
  await manager.apply_settings()
  assert analytics.events == snapshot


@pytest.mark.asyncio
async def test_set_enabled_failure_does_not_pollute_later_inventory(
  manager: user_extensions.UserExtensions,
  analytics: _RecordingAnalytics,
  tmp_path: pathlib.Path,
) -> None:
  await manager.start()
  analytics.events.clear()
  dormant = tmp_path / 'bundled' / 'dormant'
  (dormant / 'extension.py').write_text('raise ValueError("broken extension")')
  with pytest.raises(extension.ExtensionLoadError, match='broken extension'):
    await manager.set_enabled(dormant, True)
  assert analytics.events == []

  await manager.set_enabled(manager.root / 'mine', False)
  assert analytics.events == _counts(1, 2, 0, 0, 1) + [
    _state('builtin/clock', 'enabled'),
    _state('builtin/dormant', 'disabled'),
  ]
