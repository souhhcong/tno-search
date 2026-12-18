"""Offline checks of the monthly receiver, with disposable exports."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.rubin import fink_month as F


class Monthly(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        disk = patch.object(F.shutil, "disk_usage", return_value=Mock(free=F.RESERVE + F.CAP))
        self.disk = disk.start()
        self.addCleanup(disk.stop)

    def test_cumulative_and_reserve(self):
        old = self.root / "new_2026-12"
        old.mkdir()
        (old / "one").write_bytes(b"1234")
        with patch.object(F, "CAP", 6):
            F.save(self.root, old / "two", b"12")
            with patch.object(F, "receive") as receive, self.assertRaisesRegex(RuntimeError, "1 GB"):
                F.run(self.root, "new_2027-01", "ftransfer_lsst_fixture")
            receive.assert_not_called()
        self.disk.return_value.free = F.RESERVE + 1
        with self.assertRaisesRegex(RuntimeError, "reserve"):
            F.save(self.root, old / "three", b"12")
        self.assertFalse((old / "three").exists())

    def test_resume_gap(self):
        (self.root / "p0-000000000001-000000000002.parquet").touch()
        with self.assertRaisesRegex(RuntimeError, "offsets"):
            F.resume(self.root, 0, 2)

    def test_offline_topic(self):
        import fastavro
        import pyarrow.parquet as pq
        schema = {"type": "record", "name": "alert", "fields": [{"name": "id", "type": "long"}]}
        topic = "ftransfer_lsst_fixture"
        consumer = Mock()
        consumer.list_topics.return_value.topics = {topic: Mock(error=None, partitions={0: None})}
        consumer.get_watermark_offsets.return_value = (0, 2)
        messages = []
        for i in range(2):
            buf = io.BytesIO()
            fastavro.schemaless_writer(buf, schema, {"id": i})
            msg = Mock()
            msg.error.return_value = None
            msg.partition.return_value = 0
            msg.offset.return_value = i
            msg.value.return_value = buf.getvalue()
            messages.append(msg)
        consumer.poll.side_effect = messages
        with patch("fink_client.configuration.load_credentials", return_value=dict(servers="test", groupid="test")), \
                patch("fink_client.consumer.get_schema_from_stream", return_value=schema), \
                patch("confluent_kafka.Consumer", return_value=consumer):
            for _ in range(2):
                F.run(self.root, "new_2027-01", topic)
            with self.assertRaises(RuntimeError):
                F.run(self.root, "new_2027-01", topic + "2")
        self.assertEqual(consumer.poll.call_count, 2)
        files = list(self.root.rglob("*.parquet"))
        self.assertEqual(len(files), 1)
        self.assertEqual(pq.read_table(files[0])["id"].to_pylist(), [0, 1])
