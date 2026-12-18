from __future__ import annotations

import itertools
import json
import logging
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from iantirta.telemetry import netsvc

from iantirta.karaoke import ClientKaraokeWorker

logger = logging.getLogger(__name__)

HF_HOST = "huggingface.co"

ILLEGAL_CHARS_RE = re.compile(r'[<>:"/\\|?*.\x00-\x1f]')
RESERVED_NAMES_RE = re.compile(
    r"^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?$", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    record_id: int | None
    code: str
    message: str
    uri: str | None = None


@dataclass(slots=True)
class AuditReport:
    total_records: int = 0
    valid_records: int = 0
    total_files_checked: int = 0
    orphan_files: list[str] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)

    def add_issue(
        self,
        record_id: int | None,
        code: str,
        message: str,
        uri: str | None = None,
    ) -> None:
        self.issues.append(ValidationIssue(record_id, code, message, uri))

    def summary(self) -> dict[str, Any]:
        counts = Counter(issue.code for issue in self.issues)
        return {
            "total_records": self.total_records,
            "valid_records": self.valid_records,
            "invalid_records": self.total_records - self.valid_records,
            "total_files_checked": self.total_files_checked,
            "total_issues": len(self.issues),
            "orphan_files_count": len(self.orphan_files),
            "issues_by_code": dict(counts),
        }


@dataclass(slots=True)
class ErrorReport:
    issues: list = field(default_factory=list)

    def add(self, record, code, reason, uri=None):
        self.issues.append((
            record, code, reason, uri
        ))


class KaraokeRecordsValidator:
    def __init__(self):
        self.api = ClientKaraokeWorker(
            endpoint="https://karaoke.iantirta.com",
            access_token=os.environ["IANTIRTA_KARAOKE_API_TOKEN"],
            storage_options={
                "provider": "hf_dataset",
                "access_token": os.environ["IANTIRTA_HF_TOKEN"],
                "repo_id": os.environ["IANTIRTA_HF_DATASET_REPO_ID"],
            },
        )
        self._files = None
        self._records = None
        self.seen_title = {}
        self.repo_id = self.api.storage.repo_id

        self.error_report = ErrorReport()

        self.total_records = 0
        self.incomplete_records = 0
        self.error_records = 0
        self.valid_records = 0

        self.cache_path = Path(__file__).with_name("cache_hf_files.json")
        self.outpath = Path(__file__).with_name("validation_report.json")

        self.to_update_title = []
        self.to_update_duplicate_title = []

    def _get_files(self, use_cache: bool = True):
        """
        Build a `{repo_path: byte_size}`
        map in a single recursive tree scan.
        """
        if use_cache and self.cache_path.exists():
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        repo_id = self.api.storage.repo_id
        client = self.api.storage.client
        logger.info("Indexing Hugging Face dataset files for repo '%s'...", repo_id)
    
        index: dict[str, int | None] = {}
        if hasattr(client, "list_repo_tree"):
            for entry in client.list_repo_tree(
                repo_id=repo_id,
                repo_type="dataset",
                recursive=True,
            ):
                # RepoFolder lacks a file size; RepoFile exposes `.path` and `.size`
                if hasattr(entry, "size"):
                    index[entry.path] = entry.size
        else:
            for path in client.list_repo_files(repo_id=repo_id, repo_type="dataset"):
                index[path] = None

        logger.info("Indexed %d files from storage.", len(index))
        # logger.debug(f"HF Indexed Path scheme: {dict(itertools.islice(index.items(), 10))}")
        self.cache_path.write_text(json.dumps(index), encoding="utf-8")
        return index

    def _get_records(self):
        res = self.api.make_json_request(
            "POST",
            "/json/2/karaoke.karaoke/search_read",
            {
                "domain": [],
                "fields": ["id", "download_uris", "status", "title"],
                "order": "id asc",
            },
        )
        return res.get("result", res) if isinstance(res, dict) else res

    @property
    def files(self):
        if self._files is None:
            self._files = self._get_files()
        return self._files

    @property
    def records(self):
        if self._records is None:
            self._records = self._get_records()
        return self._records

    def parse_download_repo_path(self, uri):
        """
        Parse a Hugging Face dataset resolve URL and return `(repo_path, error_reason)`.

        Expected format:
          https://huggingface.co/datasets/{repo_id}/resolve/{revision}/{repo_path}
        """
        if not isinstance(uri, str) or not uri.strip():
            return None, "URI is empty or not a string"

        parsed = urlsplit(uri.strip())
        if parsed.scheme != "https" or parsed.netloc.lower() != HF_HOST:
            return None, f"Unexpected scheme or host: {parsed.scheme}://{parsed.netloc}"

        # Split '/datasets/{owner}/{name}/resolve/{rev}/{repo_path...}' -> 6 parts
        parts = parsed.path.lstrip("/").split("/", 5)
        if len(parts) < 6 or parts[0] != "datasets" or parts[3] != "resolve":
            return None, f"Malformed HF dataset resolve path: {parsed.path}"

        actual_repo_id = f"{parts[1]}/{parts[2]}"
        if actual_repo_id != self.repo_id:
            return None, f"Repo mismatch: expected '{self.repo_id}', got '{actual_repo_id}'"

        repo_path = unquote(parts[5]).lstrip("/")
        if not repo_path:
            return None, "Missing file path inside repository"

        return repo_path, None

    def validate_record(self, record):
        record_id = record.get("id")
        status = record.get("status")
        metadata = record.get("download_uris")
        title = record.get("title")

        issue_count_before = len(self.error_report.issues)

        if status != "completed":
            self.incomplete_records += 1
            return

        if ILLEGAL_CHARS_RE.search(title):
            self.error_records += 1
            self.error_report.add(
                record_id,
                code="ILLEGAL_TITLE",
                reason=f"title is illegal for filename: {title}"
            )
            self.to_update_title.append((record_id, title))
            return

        if RESERVED_NAMES_RE.match(title):
            self.error_records += 1
            self.error_report.add(
                record_id,
                code="WINDOWS_RESERVED_CHAR",
                reason=f"Matches a Windows-reserved device name for filename: {title}"
            )
            return

        if len(title.encode("utf-8")) > 255:
            self.error_records += 1
            self.error_report.add(
                record_id,
                code="EXCEEDS_255BYTE_LIMIT",
                reason=f"Exceeds 255-byte filename limit for filename: {title}"
            )
            return

        if title in self.seen_title:
            duplicate_id = self.seen_title[title]
            self.error_records += 1
            self.error_report.add(
                record_id,
                code="DUPLICATED_TITLE",
                reason=f"Duplicate title for filename: {title} | for id: {duplicate_id}"
            )
            self.to_update_duplicate_title.append(
                (record_id, duplicate_id, title)
            )
            return
        self.seen_title[title] = record_id

        if not isinstance(metadata, dict) or not metadata:
            self.error_records += 1
            self.error_report.add(
                record_id,
                code="MISSING_METADATA",
                reason="download_uris is empty or invalid"
            )
            return

        declared_size = metadata.get("size")
        declared_count = metadata.get("count")
        files = metadata.get("files")

        if not isinstance(declared_size, (int, float)) or declared_size <= 0:
            self.error_records += 1
            self.error_report.add(
                record_id,
                "ZERO_DECLARED_SIZE",
                f"Invalid or zero declared size: {declared_size!r}",
            )
            return
    
        if not isinstance(files, list) or len(files) == 0:
            self.error_records += 1
            self.error_report.add(
                record_id,
                "EMPTY_FILES_LIST",
                "download_uris['files'] is missing or empty"
            )
            return
    
        if not isinstance(declared_count, int) or declared_count != len(files):
            self.error_records += 1
            self.error_report.add(
                record_id,
                "COUNT_MISMATCH",
                f"Declared count ({declared_count!r}) != actual file list length ({len(files)})",
            )
            return

        seen_in_record: set[str] = set()
        actual_total_size = 0
        all_sizes_known = True
        is_error = False

        for uri in files:
            repo_path, err = self.parse_download_repo_path(uri)
            if err or repo_path is None:
                self.error_report.add(
                    record_id,
                    "INVALID_URL",
                    err or "Invalid URL",
                    uri=uri
                )
                all_sizes_known = False
                is_error = True
                continue

            if repo_path in seen_in_record:
                self.error_report.add(
                    record_id,
                    "DUPLICATE_URI",
                    "Duplicate URI in record",
                    uri=uri
                )
                is_error = True
            seen_in_record.add(repo_path)

            if repo_path not in self.files:
                self.error_report.add(
                    record_id,
                    "MISSING_IN_STORAGE",
                    f"File not found in HF repo: {repo_path}",
                    uri=uri,
                )
                all_sizes_known = False
                is_error = True
                continue

            actual_size = self.files[repo_path]
            if actual_size is None:
                all_sizes_known = False
            elif actual_size <= 0:
                self.error_report.add(
                    record_id,
                    "ZERO_BYTE_FILE",
                    f"Stored file is 0 bytes: {repo_path}",
                    uri=uri,
                )
                is_error = True
            else:
                actual_total_size += actual_size

        if is_error:
            self.error_records += 1
            return

        if (
            all_sizes_known
            and isinstance(declared_size, (int, float))
            and declared_size > 0
            and actual_total_size != int(declared_size)
        ):
            self.error_records += 1
            self.error_report.add(
                record_id,
                "SIZE_MISMATCH",
                f"Declared size ({int(declared_size)}) != sum of HF file sizes ({actual_total_size})",
            )
            return

        return len(self.error_report.issues) == issue_count_before

    def print_summary(self):
        summary = {
            "total_records": self.total_records,
            "incomplete_records": self.incomplete_records,
            "valid_records": self.valid_records,
            "error_records": self.error_records,
            "total_issues": len(self.error_report.issues),
            #"issues_by_code": dict(counts),
        }
        logger.info("Audit complete: %s", json.dumps(summary, indent=2))
        if self.total_records != (self.valid_records + self.error_records + self.incomplete_records):
            logger.error("Missmatch count error and valid to total records.")

        self.outpath.write_text(
                json.dumps(
                    {
                        "summary": summary,
                        "issues": self.error_report.issues,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        logger.info("Full report written to %s", self.outpath.resolve())

    def run(self):
        for record in self.records:
            self.total_records += 1
            if self.validate_record(record):
                self.valid_records += 1

        self.print_summary()

        if self.to_update_title:
            for _id, _title in self.to_update_title:
                res = self.api.make_json_request(
                    "POST",
                    "/json/2/karaoke.karaoke/write",
                    {
                        "ids": [_id],
                        "vals": {"title": ILLEGAL_CHARS_RE.sub("_", _title)},
                    },
                )
                print(_id, res)

        if self.to_update_duplicate_title:
            for _id, _dup_id, _title in self.to_update_duplicate_title:
                res = self.api.make_json_request(
                    "POST",
                    "/json/2/karaoke.karaoke/write",
                    {
                        "ids": [_id],
                        "vals": {"title": _title + "(2)"},
                    },
                )
                print(_id, res)


if __name__ == "__main__":
    netsvc.setup_logger(__name__, default_level=logging.DEBUG)
    validator = KaraokeRecordsValidator()
    validator.run()
