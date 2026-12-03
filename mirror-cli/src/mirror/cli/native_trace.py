"""Export native typed history, never ACP display text or an SFT transcript."""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import tempfile
import zipfile
from collections.abc import Awaitable, Sequence
from typing import Protocol

from google.protobuf import descriptor, descriptor_pb2
from mirror.protocol import agent_pb2


class HistoryReader(Protocol):
  """A session-bound native RPC reader; authentication stays in the adapter."""

  def GetMessages(  # noqa: N802, generated RPC name
    self, request: agent_pb2.GetMessagesRequest
  ) -> Awaitable[agent_pb2.GetMessagesResponse]: ...


class IncompleteHistoryError(RuntimeError):
  """Native history could not be verified; no export was published."""


@dataclasses.dataclass(frozen=True)
class ExportSummary:
  """Counts for a verified committed-history export, not inference coverage."""

  records: int
  """Number of committed records, including non-chat records."""
  pages: int
  """Number of RPC responses, including the empty terminal probe."""


@dataclasses.dataclass(frozen=True)
class _Page:
  request: agent_pb2.GetMessagesRequest
  response: agent_pb2.GetMessagesResponse


async def export_native_history(
  reader: HistoryReader,
  session_id: str,
  destination: pathlib.Path,
  *,
  page_size: int = 128,
) -> ExportSummary:
  """Publish a private ZIP of native protobuf pages and their reader schema.

  Call after quiescing the session. GetMessages has no snapshot token; stable
  totals, contiguous sequences, unique IDs and an empty terminal probe verify
  an append-only committed history, not model requests or future appends.

  Records are preserved verbatim, including unknown protobuf fields. Only use
  credential-isolated sessions: secrets already present in conversation text
  cannot be removed without changing the raw history. This function never
  reads host configuration, environment, RPC authentication or inference logs.
  The existing native model-call diagnostic capture is a separate artifact;
  history alone cannot establish full inference coverage or SFT validity.

  Args:
    reader: Native GetMessages implementation, not an ACP transcript adapter.
    session_id: The immutable native conversation identity.
    destination: A new archive path in an existing trusted directory.
    page_size: Maximum records requested per RPC, from 1 through 1000.

  Returns:
    Counts for the successfully published archive.

  Raises:
    IncompleteHistoryError: Pagination or native record identities are invalid.
    FileExistsError: The destination already exists; it is never overwritten.
    OSError: The archive could not be written or published.
  """
  if not session_id:
    raise ValueError('native session_id must not be empty')
  if not 1 <= page_size <= 1000:
    raise ValueError('page_size must be between 1 and 1000')
  pages = await _read_pages(reader, session_id, page_size)
  _write_archive(destination, pages)
  return ExportSummary(records=pages[0].response.total, pages=len(pages))


async def _read_pages(
  reader: HistoryReader, session_id: str, page_size: int
) -> list[_Page]:
  """Read to a terminal probe, rejecting growth rather than exporting a prefix."""
  pages: list[_Page] = []
  identities: set[str] = set()
  offset = 0
  total: int | None = None
  while True:
    request = agent_pb2.GetMessagesRequest(
      session_id=session_id,
      offset=offset,
      limit=page_size
      if total is None
      else min(page_size, max(1, total - offset)),
    )
    try:
      response = await reader.GetMessages(request)
    except Exception:
      # Transport errors can contain URLs, headers or response bodies.
      raise IncompleteHistoryError('native history RPC failed') from None
    if total is None:
      total = response.total
    elif response.records_turn_ends != pages[0].response.records_turn_ends:
      raise IncompleteHistoryError('native history capabilities changed')
    _validate_page(request, response, total, identities)
    retained = agent_pb2.GetMessagesResponse()
    retained.CopyFrom(response)
    pages.append(_Page(request, retained))
    if not response.messages:
      return pages
    offset += len(response.messages)


def _validate_page(
  request: agent_pb2.GetMessagesRequest,
  response: agent_pb2.GetMessagesResponse,
  total: int,
  identities: set[str],
) -> None:
  """Validate native store invariants without placing payloads in diagnostics."""
  if response.total != total:
    raise IncompleteHistoryError('native history total changed')
  count = len(response.messages)
  if count > request.limit or request.offset + count > total:
    raise IncompleteHistoryError('native history page exceeds requested bounds')
  if not count and request.offset != total:
    raise IncompleteHistoryError('native history pagination made no progress')
  for sequence, record in enumerate(
    response.messages, start=request.offset + 1
  ):
    if not record.HasField('sequence') or record.sequence != sequence:
      raise IncompleteHistoryError(
        'native history sequence is missing or noncontiguous'
      )
    if not record.id or record.id in identities:
      raise IncompleteHistoryError(
        'native history record ID is missing or duplicated'
      )
    identities.add(record.id)


def _schema() -> descriptor_pb2.FileDescriptorSet:
  """Preserve the reader's schema, with dependencies before their consumers."""
  schema = descriptor_pb2.FileDescriptorSet()
  seen: set[str] = set()

  def append(file: descriptor.FileDescriptor) -> None:
    if file.name in seen:
      return
    seen.add(file.name)
    for dependency in file.dependencies:
      append(dependency)
    schema.file.add().ParseFromString(file.serialized_pb)

  append(agent_pb2.DESCRIPTOR)
  return schema


def _write_archive(destination: pathlib.Path, pages: Sequence[_Page]) -> None:
  """Publish only a finished archive, with mode 0600 and no overwrite."""
  first = pages[0]
  manifest = {
    'source': {
      'rpc': 'mirror.agent.v1.AgentRPC.GetMessages',
      'session_id': first.request.session_id,
      'request_type': first.request.DESCRIPTOR.full_name,
      'response_type': first.response.DESCRIPTOR.full_name,
      'schema': 'schema.pb',
      'schema_scope': 'reader_descriptor_set',
    },
    'pagination': {
      'page_count': len(pages),
      'record_count': str(first.response.total),
      'requested_page_size': first.request.limit,
      'terminal_probe': True,
    },
    'completeness': {
      'committed_history': True,
      'scope': 'append_only_history_at_terminal_probe',
      'inference_requests_and_responses': False,
      'sft_validated': False,
      'limitations': [
        'No provider wire request/response bodies or per-attempt coverage.',
        'No inference role coverage (primary, compaction, extension or child).',
        'No transient stream deltas, aborted partial output or future appends.',
        'Reader schema may not describe preserved unknown protobuf fields.',
        'Verbatim history; not a credential scan or redacted diagnostic copy.',
      ],
    },
  }
  # NamedTemporaryFile prevents partial or world-readable destination artifacts.
  with tempfile.NamedTemporaryFile(
    dir=destination.parent, prefix='.native-trace-'
  ) as output:
    with zipfile.ZipFile(
      output, mode='w', compression=zipfile.ZIP_DEFLATED
    ) as archive:
      archive.writestr('manifest.json', json.dumps(manifest, indent=2) + '\n')
      archive.writestr('schema.pb', _schema().SerializeToString())
      for index, page in enumerate(pages):
        prefix = f'pages/{index:06d}'
        archive.writestr(
          f'{prefix}.request.pb', page.request.SerializeToString()
        )
        archive.writestr(
          f'{prefix}.response.pb', page.response.SerializeToString()
        )
    output.flush()
    os.fsync(output.fileno())
    os.link(output.name, destination)
