"""Exact streaming worker for the v17_fast research runner.

Uses the v38_process Metal GPU median for 17..256 exposures per filter (byte-identical to np.nanmedian).
"""
import os

import metal_builder


class Builder(metal_builder.Builder):
    program = __file__


def serve():
    if os.environ.get("V10_DEVICE") != "metal":
        raise SystemExit("V10_DEVICE=metal required")
    import v10_process
    import v10_prep_gpu
    import v19_maps
    import v20_stream
    import v10_decode
    import v20_decode
    import v16_process
    import v38_process

    class Prep10(v20_stream.HeaderCache, v38_process.Preparation):
        pass

    class Prep16(v20_stream.HeaderCache, v16_process.Preparation):
        pass

    v10_process.Preparation = Prep10
    v16_process.Preparation = Prep16
    v10_decode.Decoder = v20_decode.Decoder

    # Use the lower-cost placement on Metal. Leave the faster coadd on
    # the original path, including its two double-precision convolutions.
    class Backend(v19_maps.Backend):
        def __init__(self):
            super().__init__()
            self.lib.combine_night = self.reference_combine

    build = v10_process.build

    def stream_build(entry, *args):
        return build(v20_stream.stage(entry), *args)

    v10_process.build = stream_build
    v10_prep_gpu.Backend = Backend
    metal_builder.worker.serve()


if __name__ == "__main__":
    serve()
