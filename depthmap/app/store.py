"""Where accounts, reports and tests are kept: Firestore on Google Cloud, a JSON file elsewhere."""
import json, os, threading, zlib
from pathlib import Path


class FileStore:
    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def all(self, kind):
        return json.loads(json.dumps(list(self.data.get(kind, {}).values())))

    def get(self, kind, key):
        return json.loads(json.dumps(self.data.get(kind, {}).get(key)))

    def put(self, kind, key, value):
        with self.lock:
            self.data.setdefault(kind, {})[key] = json.loads(json.dumps(value))
            self._write()

    def delete(self, kind, key):
        with self.lock:
            self.data.get(kind, {}).pop(key, None)
            self._write()

    def _write(self):
        new = self.path.with_suffix(".new")
        new.write_text(json.dumps(self.data))
        new.replace(self.path)


class Firestore:
    """Each record is one document holding compressed JSON: Firestore takes no nested lists, and at most 1 MiB."""

    def __init__(self, project):
        from google.cloud import firestore
        self.db = firestore.Client(project=project)

    @staticmethod
    def unpack(document):
        return json.loads(zlib.decompress(document.get("json")))

    def all(self, kind):
        return [self.unpack(d) for d in self.db.collection(kind).stream()]

    def get(self, kind, key):
        d = self.db.collection(kind).document(key).get()
        return self.unpack(d) if d.exists else None

    def put(self, kind, key, value):
        self.db.collection(kind).document(key).set({"json": zlib.compress(json.dumps(value).encode(), 9)})

    def delete(self, kind, key):
        self.db.collection(kind).document(key).delete()


def connect():
    project = os.environ.get("FIRESTORE_PROJECT")
    return Firestore(project) if project else FileStore(os.environ.get("DEPTHMAP_STORE", "depthmap-store.json"))
