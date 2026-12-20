"""Opt-in Metal placement and nightly filtering for the v17_fast worker."""
import json
import os
import subprocess
import sys
import time

import v17_build_worker as worker


class Builder(worker.Builder):
    """Use with multiseason_search_v17.search(fast=True, builder=...)."""

    program = __file__

    def build(self, driver, code_dir, args, log_path):
        start = time.perf_counter()
        with self.lock:
            if self.child is None:
                self.child = subprocess.Popen(
                    [sys.executable, "-B", self.program], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    text=True, env=worker.environment(), cwd=worker.REPO,
                )
            job = dict(driver=driver, entry=str(code_dir / "s2_process.py"), args=list(args), log=str(log_path))
            self.child.stdin.write(json.dumps(job) + "\n")
            self.child.stdin.flush()
            answer = self.child.stdout.readline()
            if not answer or not json.loads(answer)["ok"]:
                self.close()
                detail = log_path.read_text()[-2000:] if log_path.exists() else "worker exited"
                raise RuntimeError(f"Metal map build failed: {detail}")
        return time.perf_counter() - start


if __name__ == "__main__":
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import v10_prep_gpu
    import v19_maps

    v10_prep_gpu.Backend = v19_maps.Backend
    worker.serve()
