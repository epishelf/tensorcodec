"""TensorCodec-specific ownership and torch-free guarantees."""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest


def test_invalid_exact_mapping_does_not_return_a_different_frame(tensorcodec, videos):
    frames = [{"pts": 50, "duration": 100, "key_frame": 1}]
    with (
        tensorcodec.decoders.VideoDecoder(
            videos["cfr"].path, custom_frame_mappings=json.dumps({"frames": frames})
        ) as dec,
        pytest.raises(RuntimeError, match="exact PTS"),
    ):
        dec.get_frame_at(0)


@pytest.fixture
def tensorcodec(request):
    if request.config.getoption("--backend") != "tensorcodec":
        pytest.skip("Production-runtime tests apply to TensorCodec")
    import tensorcodec

    return tensorcodec


def test_arrays_survive_close_and_dlpack(tensorcodec, videos):
    dec = tensorcodec.decoders.VideoDecoder(videos["cfr"].path)
    batch = dec.get_frames_at([3, 0, 3])
    saved = batch.data.copy()
    dec.close()
    np.testing.assert_array_equal(batch.data, saved)
    shared = np.from_dlpack(batch.data)
    assert np.shares_memory(shared, batch.data)
    batch.data[0, 0, 0, 0] = 123
    assert shared[0, 0, 0, 0] == 123
    with pytest.raises(RuntimeError, match="closed"):
        dec.get_frame_at(0)
    dec.close()


def test_context_and_concurrent_instances(tensorcodec, videos):
    def decode(i):
        with tensorcodec.decoders.VideoDecoder(videos["bframes"].path) as dec:
            return dec.get_frame_at(i).pts_seconds

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(decode, range(12))) == pytest.approx(np.arange(12) / 10)


def test_import_and_decode_without_torch_or_pyav(tensorcodec, videos):
    script = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'torchcodec', 'av'}:
            raise ImportError('forbidden dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from tensorcodec.decoders import VideoDecoder
with VideoDecoder(sys.argv[1]) as dec:
    assert dec.get_frame_at(0).data.shape == (3, 24, 32)
assert not {'torch', 'torchcodec', 'av'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script, str(videos["cfr"].path)], check=True)


def test_unsupported_options_are_explicit(tensorcodec, videos):
    with pytest.raises(NotImplementedError):
        tensorcodec.decoders.VideoDecoder(videos["cfr"].path, device="cuda")
    with pytest.raises(ValueError, match="Unsupported transform"):
        tensorcodec.decoders.VideoDecoder(videos["cfr"].path, transforms=[object()])


def test_file_like_is_read_on_demand_and_remains_owned_by_caller(tensorcodec, videos):
    import io

    class Source(io.BytesIO):
        def read(self, size):
            assert size > 0, "do not eagerly read the entire source"
            return super().read(size)

    source = Source(videos["bframes"].path.read_bytes())
    with tensorcodec.decoders.VideoDecoder(source) as dec:
        assert dec.get_frame_at(11).pts_seconds == pytest.approx(1.1)
    assert not source.closed


def test_interleaved_access_is_deterministic(tensorcodec, videos):
    case = videos["vfr"]
    dec = tensorcodec.decoders.VideoDecoder(case.path)
    for i in [4, 1, 7, 0, 11, 5, 5]:
        t = float(case.pts[i] + 0.01)
        assert dec.get_frame_played_at(t).pts_seconds == pytest.approx(case.pts[i])
        assert dec.get_frames_played_at([t]).pts_seconds[0] == pytest.approx(case.pts[i])
        assert dec.get_frame_at(i).pts_seconds == pytest.approx(case.pts[i])


def test_file_like_reference_cycles_are_collectable(tensorcodec, videos):
    import gc
    import io
    import weakref

    source = io.BytesIO(videos["bframes"].path.read_bytes())
    dec = tensorcodec.decoders.VideoDecoder(source)
    source.decoder = dec
    reference = weakref.ref(dec)
    source_reference = weakref.ref(source)
    del dec, source
    gc.collect()
    assert reference() is None
    assert source_reference() is None


def _ffprobe_frames(path, stream_index):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", str(stream_index), "-show_frames",
         "-show_entries", "frame=pts,duration,key_frame", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(out.stdout)["frames"]


@pytest.mark.parametrize("case", ["cfr", "vfr", "offset", "bframes"])
def test_array_mappings_match_json_mappings(tensorcodec, videos, case):
    video = videos[case]
    frames = _ffprobe_frames(video.path, video.stream_index or 0)
    arrays = {
        "pts": np.array([f["pts"] for f in frames], np.int64),
        "duration": np.array([f["duration"] for f in frames], np.int64),
        "key_frame": np.array([f["key_frame"] for f in frames], bool),
    }
    open_ = lambda m: tensorcodec.decoders.VideoDecoder(
        video.path, stream_index=video.stream_index, custom_frame_mappings=m
    )
    with open_(json.dumps({"frames": frames})) as by_json, open_(arrays) as by_arrays:
        assert by_json.metadata == by_arrays.metadata
        n = len(by_json)
        indices = [n - 1, 0, n // 2, 0]
        a, b = by_json.get_frames_at(indices), by_arrays.get_frames_at(indices)
        np.testing.assert_array_equal(a.data, b.data)
        np.testing.assert_array_equal(a.pts_seconds, b.pts_seconds)
        times = [float(t) + 1e-6 for t in a.pts_seconds]
        np.testing.assert_array_equal(
            by_json.get_frames_played_at(times).data, by_arrays.get_frames_played_at(times).data
        )


def test_array_mappings_are_validated(tensorcodec, videos):
    path = videos["cfr"].path
    good = {"pts": np.arange(12) * 100, "duration": np.full(12, 100), "key_frame": np.arange(12) == 0}
    for bad in (
        {**good, "pts": good["pts"][::-1]},  # out of PTS order
        {**good, "duration": good["duration"][:5]},  # unequal lengths
        {**good, "pts": good["pts"].astype(float)},  # not integers
        {k: v for k, v in good.items() if k != "key_frame"},  # missing
    ):
        with pytest.raises(ValueError, match="custom_frame_mappings"):
            tensorcodec.decoders.VideoDecoder(path, custom_frame_mappings=bad)


def test_long_array_mappings_open_without_per_frame_parsing(tensorcodec, videos):
    import time

    n = 30 * 3600  # one hour at 30 fps; only the first frames exist, opening reads the map alone
    big = {"pts": np.arange(n) * 100, "duration": np.full(n, 100), "key_frame": np.arange(n) % 60 == 0}
    frames = [{"pts": int(p), "duration": 100, "key_frame": int(k)} for p, k in zip(big["pts"], big["key_frame"])]
    as_json = json.dumps({"frames": frames})

    def open_seconds(mappings):
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            tensorcodec.decoders.VideoDecoder(videos["cfr"].path, custom_frame_mappings=mappings).close()
            best = min(best, time.perf_counter() - started)
        return best

    # relative to the JSON path's per-frame parsing on this machine, so a slow runner does not decide it
    assert open_seconds(big) * 10 < open_seconds(as_json)


def test_mapping_bounds_and_end_without_overflow(tensorcodec, videos):
    path = videos["cfr"].path
    big = {"pts": np.array([0, 2**63 - 4096]), "duration": np.array([100, 8192]), "key_frame": np.array([1, 0])}
    with tensorcodec.decoders.VideoDecoder(path, custom_frame_mappings=big) as dec:
        assert dec.metadata.end_stream_seconds > 1e15  # the exact end, not a wrapped one
    low = {"pts": np.array([-(2**63), 0]), "duration": np.array([-1, 100]), "key_frame": np.array([True, False])}
    with tensorcodec.decoders.VideoDecoder(path, custom_frame_mappings=low) as dec:
        assert dec.metadata.end_stream_seconds == pytest.approx(0.1)  # INT64_MIN does not defeat the guard
    as_json = json.dumps({"frames": [{"pts": 0, "duration": 2**63, "key_frame": 1}]})
    unsigned = {
        "pts": np.array([2**64 - 1, 0], np.uint64),
        "duration": np.ones(2, np.uint64),
        "key_frame": np.ones(2, bool),
    }
    for bad in (as_json, unsigned):
        with pytest.raises(ValueError, match="custom_frame_mappings"):
            tensorcodec.decoders.VideoDecoder(path, custom_frame_mappings=bad)
