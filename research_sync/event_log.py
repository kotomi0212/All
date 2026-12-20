"""Session event logs. The original events.jsonl remains the entry point."""
import json
from pathlib import Path


def part_path(first, number):
    return first if number == 1 else first.with_name(f'events_{number:04d}.jsonl')


class EventLog:
    def __init__(self, directory, max_bytes=40_000_000):
        self.first = Path(directory) / 'events.jsonl'
        self.max_bytes = max_bytes
        self.number = 1
        self.stream = self.first.open('xb')

    def write(self, line):
        data = line.encode('utf-8')
        size = self.stream.tell()
        # Keep an oversized single event intact in its own file.
        if size and size + len(data) > self.max_bytes:
            following = part_path(self.first, self.number + 1).open('xb')
            self.stream.close()
            self.stream = following
            self.number += 1
        self.stream.write(data)
        self.stream.flush()

    def close(self):
        self.stream.close()


def read_events(path):
    first = Path(path)
    parts = [first]
    if first.name == 'events.jsonl':
        for candidate in first.parent.glob('events_*.jsonl'):
            suffix = candidate.stem[len('events_'):]
            if suffix.isdecimal() and candidate == part_path(first, int(suffix)):
                parts.append(candidate)
        parts[1:] = sorted(parts[1:], key=lambda p: int(p.stem.split('_')[-1]))

    records = []
    for number, part in enumerate(parts, 1):
        if part != part_path(first, number):
            raise FileNotFoundError(part_path(first, number))
        with part.open('rb') as stream:
            records.extend(json.loads(line) for line in stream)
    return records
