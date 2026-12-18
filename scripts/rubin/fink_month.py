"""Receive a completed monthly Fink export after approval. Budget is total Parquet bytes.

    .venv/bin/python -B -m scripts.rubin.fink_month new_2026-12 TOPIC

One writer, one partition at a time. Resume from local filenames, never commit
remote offsets. A partial write must be investigated before resuming.
"""
import argparse
import fcntl
import io
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "data/rubin/fink_transfer"
CAP = 1_000_000_000
RESERVE = 20 * 1024**3
BATCH = 10000


def check(root, size=1):
    used = sum(p.stat().st_size for p in root.glob("new_*/**/*") if p.is_file())
    if used + size > CAP:
        raise RuntimeError("monthly exports would exceed 1 GB in total")
    if shutil.disk_usage(root).free - size < RESERVE:
        raise RuntimeError("would breach the 20 GiB disk reserve")


def save(root, path, data):
    check(root, len(data))
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        f.write(data)
    tmp.rename(path)


def resume(folder, partition, high):
    offset = 0
    for path in sorted(folder.glob(f"p{partition}-*.parquet")):
        _, start, end = path.stem.split("-")
        if int(start) != offset or not offset < int(end) <= high:
            raise RuntimeError(f"non-contiguous offsets at {path}")
        offset = int(end)
    return offset


def receive(root, folder, topic):
    import confluent_kafka as kafka
    import fastavro
    import pyarrow.parquet as pq
    from fink_client.avro2arrow import avro_to_arrow
    from fink_client.configuration import load_credentials
    from fink_client.consumer import get_schema_from_stream

    conf = load_credentials(survey="lsst")
    config = {"bootstrap.servers": conf["servers"], "group.id": conf.get("groupid") or conf["group_id"],
              "auto.offset.reset": "earliest", "enable.auto.commit": False, "enable.auto.offset.store": False}
    schema = get_schema_from_stream(config, topic, 60)
    if not schema:
        raise RuntimeError("Fink returned no schema")
    consumer = kafka.Consumer(config)
    try:
        meta = consumer.list_topics(topic, timeout=60).topics[topic]
        if meta.error or not meta.partitions:
            raise RuntimeError(f"unavailable topic: {meta.error}")
        for pid in sorted(meta.partitions):
            tp = kafka.TopicPartition(topic, pid)
            low, high = consumer.get_watermark_offsets(tp, timeout=60)
            offset = resume(folder, pid, high)
            if offset < low:
                raise RuntimeError("missing offsets due to topic retention")
            consumer.assign([kafka.TopicPartition(topic, pid, offset)])
            while offset < high:
                check(root)
                end = min(offset + BATCH, high)
                records = []
                for expected in range(offset, end):
                    msg = consumer.poll(60)
                    if msg is None or msg.error() or msg.partition() != pid or msg.offset() != expected:
                        raise RuntimeError(f"missing or invalid message at {pid}/{expected}")
                    records.append(fastavro.schemaless_reader(io.BytesIO(msg.value()), schema))
                table, _ = avro_to_arrow(schema, records)
                buf = io.BytesIO()
                pq.write_table(table, buf)
                save(root, folder / f"p{pid}-{offset:012d}-{end:012d}.parquet", buf.getvalue())
                offset = end
            print(f"partition {pid}: {offset} records", flush=True)
    finally:
        consumer.close()


def run(root, job, topic):
    if not re.fullmatch(r"new_(2026-12|2027-0[123])", job) or not re.fullmatch(r"ftransfer_lsst_[\w-]+", topic):
        raise ValueError("expected a monthly job and an LSST transfer topic")
    with (root / ".monthly.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(root)
        folder = root / job / "parquet"
        marker = folder.parent / "topic"
        if folder.parent.exists():
            if not marker.is_file() or marker.read_text() != topic or any(folder.glob("*.partial")):
                raise RuntimeError("unrecognised, interrupted or different export")
        else:
            folder.mkdir(parents=True)
            save(root, marker, topic.encode())
        receive(root, folder, topic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("topic")
    args = parser.parse_args()
    run(ROOT, args.job, args.topic)
