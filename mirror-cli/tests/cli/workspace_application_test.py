"""Workspace handoffs retain one terminal owner and release views on shutdown."""

import asyncio
import base64
import io
import re
from typing import override

import pytest
from mirror_transcript import prompt_input
from mirror.protocol import agent_pb2
from prompt_toolkit import buffer, data_structures, utils
from prompt_toolkit.application import application, current
from prompt_toolkit.input import defaults
from prompt_toolkit.key_binding import key_bindings, key_processor
from prompt_toolkit.layout import containers, controls, layout
from prompt_toolkit.output import base, vt100

from mirror.cli import (
  actions,
  retained,
  screen_selection,
  terminal,
  transcript,
  workspace_application,
  workspace_tags,
)
from tests.cli import reference_transcript_view as transcript_view


class _Output(base.DummyOutput):
  def __init__(self, columns: int = 80) -> None:
    self.columns = columns
    self.entered = 0
    self.left = 0
    self.raw: list[str] = []
    self.text: list[str] = []
    self.titles: list[str | None] = []

  @override
  def set_title(self, title: str) -> None:
    self.titles.append(title)

  @override
  def clear_title(self) -> None:
    self.titles.append(None)

  @override
  def get_size(self) -> data_structures.Size:
    return data_structures.Size(rows=40, columns=self.columns)

  @override
  def write(self, data: str) -> None:
    self.text.append(data)

  @override
  def write_raw(self, data: str) -> None:
    self.raw.append(data)

  @override
  def enter_alternate_screen(self) -> None:
    self.entered += 1

  @override
  def quit_alternate_screen(self) -> None:
    self.left += 1


@pytest.mark.asyncio
async def test_background_failures_report_once_without_suspending_terminal() -> (
  None
):
  output = _Output()
  reports: list[str] = []
  started, handled = asyncio.Event(), asyncio.Event()
  loop = asyncio.get_running_loop()
  previous = loop.get_exception_handler()

  async def fail() -> None:
    raise RuntimeError('synthetic stream failure')

  with defaults.create_pipe_input() as pipe:
    app = workspace_application.WorkspaceApplication(
      input=pipe, output=output, full_screen=True
    )
    app.background_error_handler = reports.append
    running = asyncio.create_task(app.run_async(pre_run=started.set))
    await started.wait()
    first = app.create_background_task(fail())
    second = app.create_background_task(fail())
    second.add_done_callback(lambda _: handled.set())
    try:
      await handled.wait()
      assert first.done()
      assert len(reports) == 1
      assert (
        'RuntimeError' in reports[0]
        and 'synthetic stream failure' not in reports[0]
      )
      assert output.left == 0, (
        'Background errors must not expose the primary screen'
      )
      assert not any('Press ENTER' in text for text in output.text)
    finally:
      app.exit()
      await running
  assert loop.get_exception_handler() is previous


@pytest.mark.asyncio
async def test_callback_failure_during_handoff_reports_in_the_next_view() -> (
  None
):
  output = _Output()
  reports: list[str] = []
  started, ready, reported = asyncio.Event(), asyncio.Event(), asyncio.Event()
  with defaults.create_pipe_input() as pipe:
    screen = workspace_application.WorkspaceApplication(
      input=pipe, output=output, full_screen=True
    )
    view = workspace_application.WorkspaceApplication(input=pipe, output=output)

    def report(message: str) -> None:
      reports.append(message)
      reported.set()

    view.background_error_handler = report

    async def workspaces() -> None:
      started.set()
      await ready.wait()
      await screen.show_view(view)

    running = asyncio.create_task(screen.run_views(workspaces))
    await started.wait()
    try:
      loop = asyncio.get_running_loop()
      loop.call_exception_handler({'exception': OSError('daemon callback')})
      assert reports == []
      ready.set()
      await asyncio.wait_for(reported.wait(), 1)
      loop.call_exception_handler({'exception': OSError('daemon callback')})
      assert len(reports) == 1
      assert not running.done()
      assert output.left == 0
      assert not any('Press ENTER' in text for text in output.text)
    finally:
      screen.exit()
      await running


@pytest.mark.asyncio
async def test_terminal_output_failure_exits_once_without_an_enter_prompt() -> (
  None
):
  fail = asyncio.Event()

  class FailingOutput(_Output):
    @override
    def flush(self) -> None:
      if fail.is_set():
        fail.clear()
        raise OSError('synthetic terminal failure')

  output = FailingOutput()
  started = asyncio.Event()
  with defaults.create_pipe_input() as pipe:
    app = workspace_application.WorkspaceApplication(
      input=pipe, output=output, full_screen=True
    )
    running = asyncio.create_task(app.run_async(pre_run=started.set))
    await started.wait()
    fail.set()
    app.invalidate()
    with pytest.raises(OSError, match='synthetic terminal failure'):
      await asyncio.wait_for(running, 1)
    assert output.left == 1
    assert not any('Press ENTER' in text for text in output.text)


@pytest.mark.asyncio
async def test_refresh_key_change_repaints_static_retained_layer() -> None:
  label = 'before'
  output = _Output()
  rendered = asyncio.Event()
  with defaults.create_pipe_input() as pipe:
    app = workspace_application.WorkspaceApplication(
      layout=layout.Layout(
        retained.Layer(
          containers.Window(controls.FormattedTextControl(lambda: label)),
          animated=False,
        )
      ),
      input=pipe,
      output=output,
      refresh_interval=0.01,
      after_render=lambda _: rendered.set(),
    )
    app.refresh_key = lambda: label
    running = asyncio.create_task(app.run_async())
    try:
      await asyncio.wait_for(rendered.wait(), 1)
      assert 'before' in ''.join(output.text)
      revision = app.ui_revision
      rendered.clear()
      output.text.clear()
      label = 'AFTER'
      await asyncio.wait_for(rendered.wait(), 1)
      assert 'AFTER' in ''.join(output.text)
      assert app.ui_revision is not revision
    finally:
      app.exit()
      await asyncio.wait_for(running, 1)


@pytest.mark.asyncio
async def test_run_views_waits_for_the_first_layout_before_rendering() -> None:
  output = _Output()
  with defaults.create_pipe_input() as pipe:
    started, ready, rendered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    screen = workspace_application.WorkspaceApplication(
      full_screen=True,
      input=pipe,
      output=output,
      max_render_postpone_time=0,
      after_render=lambda _: rendered.set(),
    )
    view = workspace_application.WorkspaceApplication(
      layout=layout.Layout(
        containers.Window(controls.FormattedTextControl('launch screen'))
      ),
      input=pipe,
      output=output,
    )

    async def workspaces() -> None:
      started.set()
      await ready.wait()
      await screen.show_view(view)

    running = asyncio.create_task(screen.run_views(workspaces))
    try:
      await asyncio.wait_for(started.wait(), 1)
      screen.invalidate()
      await asyncio.sleep(0)
      assert output.entered == 0
      assert output.text == []
      assert not rendered.is_set()

      ready.set()
      await asyncio.wait_for(rendered.wait(), 1)
      assert screen.layout is view.layout
      assert ''.join(output.text).strip() == 'launch screen'
      assert output.entered == 1
    finally:
      screen.exit()
      await asyncio.wait_for(running, 1)
    assert 'No layout specified' not in ''.join(output.text)
    assert output.left == 1


@pytest.mark.asyncio
async def test_workspace_handoff_keeps_one_application_and_terminal_screen() -> (
  None
):
  output = _Output()
  with (
    defaults.create_pipe_input() as pipe,
    current.create_app_session(input=pipe, output=output),
  ):
    screen = workspace_application.WorkspaceApplication(full_screen=True)
    screen.enable_views()
    rendered = asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      rendered.set()

    screen.after_render += after_render
    started = asyncio.Event()
    run = asyncio.create_task(screen.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    for name in ('alpha', 'beta'):
      screen.set_workspace_title(name)
      view = workspace_application.WorkspaceApplication(
        layout=layout.Layout(
          containers.Window(controls.FormattedTextControl(name))
        )
      )
      view.ttimeoutlen = 0.05
      rendered.clear()
      selected = asyncio.create_task(screen.show_view(view))
      await asyncio.wait_for(rendered.wait(), 1)
      assert screen.layout is view.layout
      assert screen.vi_state is view.vi_state
      assert screen.emacs_state is view.emacs_state
      assert screen.clipboard is view.clipboard
      assert screen.ttimeoutlen == 0.05
      assert output.entered == 1
      assert output.left == 0
      if name == 'alpha':
        screen.exit_for_handoff('next')
        assert await asyncio.wait_for(selected, 1) == 'next'
        assert not run.done()
      else:
        screen.exit()
        await asyncio.wait_for(run, 1)
        screen.finish_views()
        assert await asyncio.wait_for(selected, 1) is None
    assert output.left == 1
    assert output.titles == ['Mirror · alpha', 'Mirror · beta', None]


@pytest.mark.asyncio
@pytest.mark.parametrize('term', ['xterm-256color', 'dumb'])
async def test_program_status_follows_selected_view_without_repeating_frames(
  term: str,
) -> None:
  stream = io.StringIO()
  output = vt100.Vt100_Output(
    stream, lambda: data_structures.Size(24, 80), term=term, enable_cpr=False
  )
  with defaults.create_pipe_input() as pipe:
    owner = workspace_application.WorkspaceApplication(
      input=pipe, output=output
    )
    view = workspace_application.WorkspaceApplication(input=pipe, output=output)
    view.program_status = lambda: terminal.ProgramStatus.PERMISSION
    rendered = asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      rendered.set()

    view.after_render += after_render

    async def run() -> None:
      selected = asyncio.create_task(owner.show_view(view))
      await rendered.wait()
      rendered.clear()
      owner.invalidate()
      await rendered.wait()
      owner.exit_for_handoff('quit')
      await selected

    await owner.run_views(run)
  reports = re.findall(r'\x1b\]7501;([^\x1b]*)\x1b\\', stream.getvalue())
  assert reports == (
    []
    if term == 'dumb'
    else ['state=blocked:kind=permission:app=mirror', 'state=idle:app=mirror']
  )


def test_set_workspace_title_tracks_metadata_without_repeating_writes() -> None:
  output = _Output()
  with defaults.create_pipe_input() as pipe:
    screen = workspace_application.WorkspaceApplication(
      input=pipe, output=output
    )
    tag = workspace_tags.DEFAULT_TAGS[1]
    screen.set_workspace_title(
      'alpha', status=actions.WorktreeAgentState.CREATING, tag=tag
    )
    screen.set_workspace_title(
      '\x1b]0;injected\x07\x1b[31malpha\x1b[0m\n\x9d0;injected\x9c',
      status=actions.WorktreeAgentState.RUNNING,
      tag=tag,
    )
    screen.set_workspace_title(
      'alpha', status=actions.WorktreeAgentState.ATTENTION, tag=tag
    )
    screen.set_workspace_title(
      'alpha', status=actions.WorktreeAgentState.ATTENTION
    )
    screen.set_workspace_title(
      'renamed', status=actions.WorktreeAgentState.FAILED
    )
    screen.set_workspace_title(
      'renamed', status=actions.WorktreeAgentState.IDLE
    )
    assert output.titles == [
      '● Mirror · ■ Blue · alpha',
      '! Mirror · ■ Blue · alpha',
      '! Mirror · alpha',
      '× Mirror · renamed',
      '○ Mirror · renamed',
    ]
    screen.set_workspace_title(
      '界' * 80, tag=workspace_tags.WorkspaceTag('long', 'x' * 64)
    )
    bounded = output.titles[-1]
    assert bounded is not None and len(bounded) <= 80
    assert utils.get_cwidth(bounded) <= 80 and '界' in bounded
    screen.set_workspace_title('\x1b[31m\n\x07')
    assert output.titles[-1] == 'Mirror'


@pytest.mark.asyncio
async def test_workspace_handoff_does_not_repaint_the_backgrounded_layout() -> (
  None
):
  output = _Output()
  with (
    defaults.create_pipe_input() as pipe,
    current.create_app_session(input=pipe, output=output),
  ):
    screen = workspace_application.WorkspaceApplication(
      full_screen=True, max_render_postpone_time=0
    )
    screen.enable_views()
    rendered = asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      rendered.set()

    screen.after_render += after_render
    started = asyncio.Event()
    run = asyncio.create_task(screen.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    body = containers.HSplit([
      containers.Window(controls.FormattedTextControl('alpha composer')),
      containers.Window(
        controls.FormattedTextControl('workspace tabs'), height=1
      ),
    ])
    first = workspace_application.WorkspaceApplication(
      layout=layout.Layout(body)
    )
    rendered.clear()
    selected = asyncio.create_task(screen.show_view(first))
    await asyncio.wait_for(rendered.wait(), 1)
    try:
      screen.exit_for_handoff('next')
      assert await asyncio.wait_for(selected, 1) == 'next'
      body.children.pop()
      previous_frame = output.raw.copy()
      rendered.clear()
      screen.invalidate()
      # Let the scheduled redraw run while the next workspace is not ready.
      await asyncio.sleep(0)
      assert not rendered.is_set()
      assert output.raw == previous_frame

      second = workspace_application.WorkspaceApplication(
        layout=layout.Layout(
          containers.Window(controls.FormattedTextControl('beta composer'))
        )
      )
      foreground_ready = asyncio.Event()

      async def before_input() -> None:
        await foreground_ready.wait()

      selected = asyncio.create_task(
        screen.show_view(second, before_input=before_input)
      )
      await asyncio.wait_for(rendered.wait(), 1)
      foreground_ready.set()
      assert screen.layout is second.layout
      assert output.entered == 1
      assert output.left == 0
    finally:
      screen.exit()
      await asyncio.wait_for(run, 1)
      screen.finish_views()
      await asyncio.wait_for(selected, 1)
    assert output.left == 1


@pytest.mark.asyncio
async def test_drag_through_terminal_input_requests_the_selected_clipboard_text() -> (
  None
):
  output = _Output()
  with defaults.create_pipe_input() as pipe:
    screen = workspace_application.WorkspaceApplication(
      input=pipe, output=output, full_screen=True, mouse_support=True
    )
    screen.enable_views()
    rendered = asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      rendered.set()

    screen.after_render += after_render
    started = asyncio.Event()
    run = asyncio.create_task(screen.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    view = workspace_application.WorkspaceApplication(
      layout=layout.Layout(
        containers.Window(
          controls.FormattedTextControl('alpha\ncomposer\ngit main')
        )
      )
    )
    rendered.clear()
    selected = asyncio.create_task(screen.show_view(view))
    await asyncio.wait_for(rendered.wait(), 1)
    rendered.clear()
    pipe.send_text('\x1b[<0;1;1M\x1b[<32;8;3M\x1b[<0;8;3m')
    await asyncio.wait_for(rendered.wait(), 1)
    encoded = base64.b64encode(b'alpha\ncomposer\ngit main').decode('ascii')
    assert f'\x1b]52;c;{encoded}\x1b\\' in output.raw
    screen.exit()
    await asyncio.wait_for(run, 1)
    screen.finish_views()
    assert await asyncio.wait_for(selected, 1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('drag', [False, True])
@pytest.mark.parametrize('width', [10, 80])
async def test_code_hover_copies_source_and_preserves_drag_selection(
  drag: bool,
  width: int,
) -> None:
  output = _Output(width)
  body = '\t界🙂e\u0301 ┃  ' + 'long ' * 25 + '\n\n'
  history = transcript.Transcript(
    view_mode=lambda: actions.ViewMode.DETAIL,
    skill_names=frozenset(),
    get_rewind_entry_id=lambda: None,
  )
  history.append(
    agent_pb2.AgentMessage(
      id='code',
      chat=agent_pb2.ChatRecord(
        assistant=agent_pb2.AssistantMessage(content=f'```text\n{body}```'),
        success=True,
      ),
    )
  )
  viewport = transcript_view.TranscriptView(history.blocks, lambda: ())
  with defaults.create_pipe_input() as pipe:
    owner = workspace_application.WorkspaceApplication(
      input=pipe,
      output=output,
      full_screen=True,
      mouse_support=True,
    )
    owner.enable_views()
    rendered, started = asyncio.Event(), asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      if viewport.create_content(width, 39).line_count:
        rendered.set()

    owner.after_render += after_render
    running = asyncio.create_task(owner.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    view = workspace_application.WorkspaceApplication(
      layout=layout.Layout(
        containers.HSplit([
          containers.Window(viewport, wrap_lines=False),
          containers.Window(
            controls.FormattedTextControl('composer'), height=1
          ),
        ])
      ),
      input=pipe,
      output=output,
    )
    selected = asyncio.create_task(owner.show_view(view))
    try:
      await asyncio.wait_for(rendered.wait(), 1)
      viewport.first()
      rendered.clear()
      owner.invalidate()
      await asyncio.wait_for(rendered.wait(), 1)
      content = viewport.create_content(width, 39)
      lines = [
        ''.join(part[1] for part in content.get_line(row))
        for row in range(content.line_count)
      ]
      row = next(index for index, line in enumerate(lines) if '┃' in line)
      rendered.clear()
      pipe.send_text(f'\x1b[<35;{lines[row].index("┃") + 1};{row + 1}M')
      await asyncio.wait_for(rendered.wait(), 1)
      row += 1
      line = ''.join(part[1] for part in content.get_line(row))
      column = line.index('⧉') + 1
      end = column - 1 if drag else column
      rendered.clear()
      pipe.send_text(f'\x1b[<0;{column};{row + 1}M')
      await asyncio.wait_for(rendered.wait(), 1)
      rendered.clear()
      pipe.send_text(f'\x1b[<32;{end};{row + 1}M\x1b[<0;{end};{row + 1}m')
      await asyncio.wait_for(rendered.wait(), 1)
      expected = ' ⧉' if drag else body
      encoded = base64.b64encode(expected.encode()).decode()
      assert [
        value for value in output.raw if value.startswith('\x1b]52;')
      ] == [f'\x1b]52;c;{encoded}\x1b\\']
      label = ''.join(
        part[1] for part in viewport.create_content(width, 39).get_line(row)
      )
      assert ('✓' in label) is not drag
      rendered.clear()
      pipe.send_text(f'\x1b[<35;{lines[row].index("┃") + 1};{row + 1}M')
      await asyncio.wait_for(rendered.wait(), 1)
      rendered.clear()
      pipe.send_text('\x1b[<35;1;40M')
      await asyncio.wait_for(rendered.wait(), 1)
      assert '⧉' not in ''.join(part[1] for part in content.get_line(row))
      assert '✓' not in ''.join(part[1] for part in content.get_line(row))
    finally:
      owner.exit()
      await asyncio.wait_for(running, 1)
      owner.finish_views()
      await asyncio.wait_for(selected, 1)


@pytest.mark.asyncio
async def test_code_copy_feedback_and_pointer_reset_without_disabling_clicks(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  monkeypatch.setenv('TERM_PROGRAM', 'ghostty')
  monkeypatch.delenv('TMUX', raising=False)
  monkeypatch.delenv('STY', raising=False)
  output = _Output(40)
  history = transcript.Transcript(
    view_mode=lambda: actions.ViewMode.DETAIL,
    skill_names=frozenset(),
    get_rewind_entry_id=lambda: None,
  )
  history.append(
    agent_pb2.AgentMessage(
      id='code',
      chat=agent_pb2.ChatRecord(
        assistant=agent_pb2.AssistantMessage(content='```\nrepeat\n```'),
        success=True,
      ),
    )
  )
  viewport = transcript_view.TranscriptView(history.blocks, lambda: ())
  selected = screen_selection.ScreenSelection(
    containers.HSplit([
      containers.Window(viewport, wrap_lines=False),
      containers.Window(controls.FormattedTextControl('composer'), height=1),
    ]),
    workspace_application.copy_text,
  )
  rendered, reset = asyncio.Event(), asyncio.Event()

  def after_render(_: application.Application[str | None]) -> None:
    content = viewport.create_content(40, 39)
    if content.line_count < 3:
      return
    rendered.set()
    if '⧉' in ''.join(part[1] for part in content.get_line(1)):
      reset.set()

  with defaults.create_pipe_input() as pipe:
    owner = workspace_application.WorkspaceApplication(
      input=pipe,
      output=output,
      layout=layout.Layout(selected),
      full_screen=True,
      mouse_support=True,
      after_render=after_render,
    )
    running = asyncio.create_task(owner.run_async())

    async def send(sequence: str) -> None:
      rendered.clear()
      pipe.send_text(sequence)
      await asyncio.wait_for(rendered.wait(), 1)

    try:
      await asyncio.wait_for(rendered.wait(), 1)
      await send('\x1b[<35;38;2M')
      assert '\x1b]22;pointer\x1b\\' in output.raw
      await send('\x1b[<0;38;2M\x1b[<0;38;2m')
      await send('\x1b[<0;38;2M\x1b[<0;38;2m')
      content = viewport.create_content(40, 39)
      assert 'Copied ✓' in ''.join(part[1] for part in content.get_line(1))
      assert (
        len([value for value in output.raw if value.startswith('\x1b]52;')])
        == 2
      )
      reset.clear()
      await send('\x1b[<0;38;2M')
      await asyncio.wait_for(reset.wait(), 3)
      assert 'Copied' not in ''.join(part[1] for part in content.get_line(1))
      await send('\x1b[<0;38;2m')
      assert (
        len([value for value in output.raw if value.startswith('\x1b]52;')])
        == 3
      )
      await send('\x1b[<35;1;40M')
      assert [value for value in output.raw if value.startswith('\x1b]22;')][
        -1
      ] == '\x1b]22;\x1b\\'
      await send('\x1b[<0;5;3M\x1b[<32;8;3M\x1b[<0;8;3m')
      await send('\x1b[<35;38;2M')
      assert [value for value in output.raw if value.startswith('\x1b]22;')][
        -1
      ] == '\x1b]22;pointer\x1b\\'
    finally:
      owner.exit()
      await asyncio.wait_for(running, 1)
  assert [value for value in output.raw if value.startswith('\x1b]22;')] == [
    '\x1b]22;pointer\x1b\\',
    '\x1b]22;\x1b\\',
    '\x1b]22;pointer\x1b\\',
    '\x1b]22;\x1b\\',
  ]


def test_copy_text_bounds_payload_without_touching_the_terminal_clipboard() -> (
  None
):
  output = _Output()
  with defaults.create_pipe_input() as pipe:
    app = application.Application[str | None](input=pipe, output=output)
    with current.set_app(app):
      with pytest.raises(ValueError, match='75 KB'):
        workspace_application.copy_text('界' * 25_001)
      assert output.raw == []
      workspace_application.copy_text('界' * 25_000)
      assert len(output.raw) == 1
      assert len(output.raw[0]) == 100_009


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ('first', 'second', 'quoted'),
  [('\x1b', 'l', 'alpha\ncomposer'), ('x', '\x1bl', '')],
)
async def test_selected_text_survives_a_chord_but_not_a_dismissing_key(
  first: str, second: str, quoted: str
) -> None:
  output = _Output()
  with defaults.create_pipe_input() as pipe:
    screen = workspace_application.WorkspaceApplication(
      input=pipe, output=output, full_screen=True, mouse_support=True
    )
    screen.enable_views()
    rendered = asyncio.Event()
    pressed = asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      rendered.set()

    def after_key_press(_: key_processor.KeyProcessor) -> None:
      pressed.set()

    screen.after_render += after_render
    screen.key_processor.after_key_press += after_key_press
    started = asyncio.Event()
    run = asyncio.create_task(screen.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    seen: list[str] = []
    bindings = key_bindings.KeyBindings()
    bindings.add('escape', 'l')(lambda _: seen.append(screen.selected_text()))
    view = workspace_application.WorkspaceApplication(
      layout=layout.Layout(
        containers.Window(controls.FormattedTextControl('alpha\ncomposer'))
      ),
      key_bindings=bindings,
    )
    rendered.clear()
    selected = asyncio.create_task(screen.show_view(view))
    await asyncio.wait_for(rendered.wait(), 1)
    rendered.clear()
    pipe.send_text('\x1b[<0;1;1M\x1b[<32;8;2M\x1b[<0;8;2m')
    await asyncio.wait_for(rendered.wait(), 1)
    pressed.clear()
    pipe.send_text(first)
    await asyncio.wait_for(pressed.wait(), 2)
    pressed.clear()
    pipe.send_text(second)
    await asyncio.wait_for(pressed.wait(), 2)
    assert seen == [quoted]
    screen.exit()
    await asyncio.wait_for(run, 1)
    screen.finish_views()
    assert await asyncio.wait_for(selected, 1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
  ('first', 'second', 'quoted'),
  [(b'\x1b', b'l', 'alpha'), (b'x', b'\x1bl', '')],
)
async def test_selected_text_reads_the_selection_native_input_dismissed(
  first: bytes, second: bytes, quoted: str
) -> None:
  with defaults.create_pipe_input() as pipe:
    native = prompt_input.Input(pipe)
    screen = workspace_application.WorkspaceApplication(
      input=native, output=_Output(), full_screen=True
    )
    screen.enable_views()
    pressed = asyncio.Event()

    def after_key_press(_: key_processor.KeyProcessor) -> None:
      pressed.set()

    screen.key_processor.after_key_press += after_key_press
    started = asyncio.Event()
    run = asyncio.create_task(screen.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    seen: list[str] = []
    bindings = key_bindings.KeyBindings()
    bindings.add('escape', 'l')(lambda _: seen.append(screen.selected_text()))
    view = workspace_application.WorkspaceApplication(key_bindings=bindings)
    selected = asyncio.create_task(screen.show_view(view))
    await asyncio.sleep(0)
    native.feed(1, first, 'alpha')
    await asyncio.wait_for(pressed.wait(), 2)
    pressed.clear()
    native.feed(2, second)
    await asyncio.wait_for(pressed.wait(), 2)
    assert seen == [quoted]
    screen.exit()
    await asyncio.wait_for(run, 1)
    screen.finish_views()
    assert await asyncio.wait_for(selected, 1) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('modal', [False, True])
async def test_keys_in_the_handoff_burst_reach_only_the_next_workspace(
  modal: bool,
) -> None:
  with (
    defaults.create_pipe_input() as pipe,
    current.create_app_session(
      input=pipe,
      output=_Output(),
    ),
  ):
    screen = workspace_application.WorkspaceApplication(full_screen=True)
    screen.enable_views()
    rendered = asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      rendered.set()

    screen.after_render += after_render
    started = asyncio.Event()
    run = asyncio.create_task(screen.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    alpha, beta = buffer.Buffer(), buffer.Buffer()
    bindings = key_bindings.KeyBindings()

    @bindings.add('tab', eager=True)
    def next_view(_: key_processor.KeyPressEvent) -> None:
      screen.exit_for_handoff('next')

    first = workspace_application.WorkspaceApplication(
      layout=layout.Layout(containers.Window(controls.BufferControl(alpha))),
      key_bindings=bindings,
    )
    second = workspace_application.WorkspaceApplication(
      layout=layout.Layout(containers.Window(controls.BufferControl(beta))),
    )
    selected = asyncio.create_task(screen.show_view(first))
    rendered.clear()
    await asyncio.wait_for(rendered.wait(), 1)
    pipe.send_text('\tqueued')
    assert await asyncio.wait_for(selected, 1) == 'next'
    assert alpha.text == ''
    next_selection = asyncio.create_task(
      screen.show_view(second, accept_buffered_input=lambda: not modal)
    )
    rendered.clear()
    await asyncio.wait_for(rendered.wait(), 1)
    assert beta.text == ('' if modal else 'queued')
    screen.exit()
    await asyncio.wait_for(run, 1)
    screen.finish_views()
    await asyncio.wait_for(next_selection, 1)


@pytest.mark.asyncio
async def test_startup_can_be_cancelled_before_a_view_is_ready() -> None:
  output = _Output()
  with (
    defaults.create_pipe_input() as pipe,
    current.create_app_session(input=pipe, output=output),
  ):
    screen = workspace_application.WorkspaceApplication(full_screen=True)
    screen.enable_views()
    started = asyncio.Event()
    run = asyncio.create_task(screen.run_async(pre_run=started.set))
    await asyncio.wait_for(started.wait(), 1)
    pipe.send_text('\x03')
    assert await asyncio.wait_for(run, 1) is None
    assert output.text == []
    assert output.entered == output.left == 0


class _ResizeOutput(_Output):
  def __init__(self) -> None:
    super().__init__()
    self.synchronized = False
    self.unsynchronized_erases = 0

  @override
  def write_raw(self, data: str) -> None:
    if data == '\x1b[?2026h':
      self.synchronized = True
    elif data == '\x1b[?2026l':
      self.synchronized = False

  @override
  def erase_down(self) -> None:
    if not self.synchronized:
      self.unsynchronized_erases += 1


@pytest.mark.asyncio
async def test_fullscreen_resize_does_not_flush_an_erase_before_the_next_frame() -> (
  None
):
  output = _ResizeOutput()
  with defaults.create_pipe_input() as pipe:
    app = workspace_application.WorkspaceApplication(
      full_screen=True,
      input=pipe,
      output=output,
      layout=layout.Layout(
        containers.Window(controls.FormattedTextControl('visible frame'))
      ),
    )
    rendered = asyncio.Event()

    def after_render(_: application.Application[str | None]) -> None:
      rendered.set()

    app.after_render += after_render
    run = asyncio.create_task(app.run_async())
    try:
      await asyncio.wait_for(rendered.wait(), 1)
      rendered.clear()
      app._on_resize()  # pyright: ignore[reportPrivateUsage] - exercise the native SIGWINCH callback.
      assert output.unsynchronized_erases == 0
      await asyncio.wait_for(rendered.wait(), 1)
      assert output.entered == 1
      assert output.left == 0
      assert output.unsynchronized_erases == 0
    finally:
      app.exit()
      await run


@pytest.mark.asyncio
@pytest.mark.parametrize('failure', [False, True])
async def test_run_views_propagates_completion_and_failure(
  failure: bool,
) -> None:
  output = _Output()
  with defaults.create_pipe_input() as pipe:
    screen = workspace_application.WorkspaceApplication(
      full_screen=True,
      input=pipe,
      output=output,
    )

    async def workspaces() -> None:
      if failure:
        raise ValueError('workspace failure')

    if failure:
      with pytest.raises(ValueError, match='workspace failure'):
        await screen.run_views(workspaces)
    else:
      await screen.run_views(workspaces)
    assert output.text == []
    assert output.entered == output.left == 0


@pytest.mark.asyncio
async def test_run_views_can_quit_during_workspace_handoff() -> None:
  output = _Output()
  with defaults.create_pipe_input() as pipe:
    screen = workspace_application.WorkspaceApplication(
      full_screen=True, input=pipe, output=output
    )
    rendered, between_views = asyncio.Event(), asyncio.Event()
    view = workspace_application.WorkspaceApplication(
      layout=layout.Layout(
        containers.Window(controls.FormattedTextControl('alpha'))
      ),
      input=pipe,
      output=output,
      after_render=lambda _: rendered.set(),
    )

    async def workspaces() -> None:
      assert await screen.show_view(view) == 'next'
      between_views.set()
      await asyncio.Event().wait()

    running = asyncio.create_task(screen.run_views(workspaces))
    await asyncio.wait_for(rendered.wait(), 1)
    screen.exit_for_handoff('next')
    await asyncio.wait_for(between_views.wait(), 1)
    pipe.send_text('\x03')
    await asyncio.wait_for(running, 1)
    assert output.entered == 1
    assert output.left == 1


@pytest.mark.asyncio
async def test_run_views_waits_for_workspace_cleanup_on_terminal_exit() -> None:
  with defaults.create_pipe_input() as pipe:
    screen = workspace_application.WorkspaceApplication(
      full_screen=True,
      input=pipe,
      output=_Output(),
    )
    started, cleaned = asyncio.Event(), asyncio.Event()

    async def workspaces() -> None:
      started.set()
      try:
        await asyncio.Event().wait()
      finally:
        cleaned.set()

    running = asyncio.create_task(screen.run_views(workspaces))
    await asyncio.wait_for(started.wait(), 1)
    screen.exit()
    await asyncio.wait_for(running, 1)
    assert cleaned.is_set()
