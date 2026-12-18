import json
import logging
import os
import tempfile
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from pathlib import Path
from time import perf_counter


TIMING_FILE_ENV = "STUDYROUTE_TIMING_FILE"
_active_profile = ContextVar("studyroute_profile", default=None)
logger = logging.getLogger(__name__)


class RequestTimings:
    def __init__(self, server_file):
        self.server_file = server_file
        self.events = []
        self.offset = server_file.stat().st_size if server_file.exists() else 0

    def collect_server_events(self):
        try:
            if self.server_file.exists():
                with self.server_file.open("rb") as source:
                    source.seek(self.offset)
                    for line in source:
                        try:
                            self.events.append(json.loads(line))
                        except json.JSONDecodeError:
                            logger.warning("Incomplete server timing entry.")
        except OSError:
            logger.warning("Could not read server timings.")


@contextmanager
def capture_timings(server_file=None):
    # Kalıcı sunucuda yalnızca bu isteğe eklenen süreleri okuyoruz.
    directory_context = (
        tempfile.TemporaryDirectory(prefix="studyroute-timing-")
        if server_file is None else nullcontext()
    )
    with directory_context as directory:
        profile = RequestTimings(
            Path(directory) / "server.jsonl" if server_file is None else Path(server_file)
        )
        token = _active_profile.set(profile)
        try:
            yield profile
        finally:
            _active_profile.reset(token)
            profile.collect_server_events()


def current_profile():
    return _active_profile.get()


def record_timing(stage, started):
    event = {
        "stage": stage,
        "seconds": perf_counter() - started,
        "pid": os.getpid(),
    }
    profile = current_profile()
    if profile is not None:
        profile.events.append(event)
    elif server_file := os.getenv(TIMING_FILE_ENV):
        # MCP stdout protokole ait olduğu için süreleri ayrı dosyaya yazıyoruz.
        try:
            with open(server_file, "a", encoding="utf-8") as output:
                output.write(json.dumps(event) + "\n")
        except OSError:
            logger.warning("Could not write server timing.")


@contextmanager
def measure(stage):
    started = perf_counter()
    try:
        yield
    finally:
        record_timing(stage, started)


def format_timings(events):
    groups = {}
    for event in events:
        groups.setdefault(event["stage"], []).append(event)

    lines = [f"{'Stage':<29} {'Count':>5} {'Total (s)':>10}"]
    for stage, samples in groups.items():
        total = sum(sample["seconds"] for sample in samples)
        lines.append(f"{stage:<29} {len(samples):>5} {total:>10.3f}")
        if len(samples) > 1:
            for index, sample in enumerate(samples, 1):
                lines.append(f"  #{index} (PID {sample['pid']}) {sample['seconds']:.3f} s")
        if stage in ("classifier.load", "embedding.load"):
            pids = sorted({sample["pid"] for sample in samples})
            lines.append("  Process IDs: " + ", ".join(map(str, pids)))
    return "\n".join(lines)
