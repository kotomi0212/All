import json
import tempfile
import unittest
from pathlib import Path

from .event_log import EventLog, read_events


class EventLogTests(unittest.TestCase):
    def test_utf8_boundary_and_missing_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            line = json.dumps({'name': '計測'}, ensure_ascii=False) + '\n'
            limit = 2 * len(line.encode())
            log = EventLog(tmp, max_bytes=limit)
            try:
                for _ in range(5):
                    log.write(line)
                self.assertEqual(log.first.stat().st_size, limit)
                self.assertEqual(read_events(log.first), [{'name': '計測'}] * 5)
            finally:
                log.close()
            (Path(tmp) / 'events_0002.jsonl').unlink()
            with self.assertRaises(FileNotFoundError):
                read_events(log.first)
