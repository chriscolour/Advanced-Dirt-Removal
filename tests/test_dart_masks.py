"""tools/dart_masks.py: DART's chunk plan, the matte file contract, provenance checks
and the command line, with a stand-in for the DART network (no PyTorch needed).

    python3 -m unittest discover -s tests -p 'test_dart_masks.py' -v
"""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('dart_masks', Path(__file__).parents[1] / 'tools/dart_masks.py')
dart = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dart)

try:
    import numpy as np
except ImportError:  # the DART environment always has numpy; plain Python skips those tests
    np = None
needs_numpy = unittest.skipUnless(np is not None, 'numpy is not installed')

# Shared with ofx/tests/dart_test.cpp: the effect must read these bytes as
# top row 0 128 255, bottom row 127 1 0.
GOLDEN8 = b'P5\n3 2\n255\n' + bytes([0, 128, 255, 127, 1, 0])
GOLDEN16 = b'P5\n3 2\n65535\n' + bytes([0, 0, 0x80, 0x00, 0xff, 0xff, 0x7f, 0xff, 0x00, 0x01, 0, 0])


def expected_plan(n, chunk, stride):
    """Independent statement of DART's windowing: frame -> (window start, position)."""
    overlap, plan, start = chunk - stride, {}, 0
    while True:
        end = min(start + chunk, n)
        for t in range(0 if start == 0 else min(end, start + overlap), end):
            plan[t] = (start, t - start)
        if end >= n:
            return plan
        start += stride


class ChunkPlan(unittest.TestCase):
    def run_plan(self, n, chunk, stride):
        windows = []

        def infer(frames):
            windows.append(list(frames))
            return [(frames[0], position) for position in range(len(frames))]  # (window start, position)

        return list(dart.run_chunks(((t, t) for t in range(n)), chunk, stride, infer)), windows

    def test_every_frame_once_in_order_from_its_dart_window(self):
        for chunk, stride in ((7, 3), (5, 5), (4, 1), (7, 7), (3, 2)):
            for n in range(2, 30):
                if chunk == stride and n > chunk and n % chunk == 1:
                    continue  # without overlap the last window has one frame: DART refuses it (tested below)
                out, windows = self.run_plan(n, chunk, stride)
                self.assertEqual([key for key, _ in out], list(range(n)), (n, chunk, stride))
                plan = expected_plan(n, chunk, stride)
                self.assertEqual({key: mask for key, mask in out}, plan, (n, chunk, stride))
                for window in windows:  # consecutive frames, at most one chunk
                    self.assertEqual(window, list(range(window[0], window[0] + len(window))))
                    self.assertLessEqual(len(window), chunk)

    def test_streams_without_reading_ahead_of_one_window(self):
        read = []

        def source():
            for t in range(20):
                read.append(t)
                yield t, t
        it = dart.run_chunks(source(), 7, 3, lambda frames: list(frames))
        next(it)
        self.assertEqual(len(read), 7)

    def test_dart_minimum_and_arguments(self):
        with self.assertRaises(ValueError):
            list(dart.run_chunks([(0, 0)], 7, 3, lambda f: f))
        with self.assertRaises(ValueError):  # 2+2+1: the last window has one frame
            list(dart.run_chunks(((t, t) for t in range(5)), 2, 2, lambda f: f))
        with self.assertRaises(ValueError):
            list(dart.run_chunks([], 7, 8, lambda f: f))
        with self.assertRaises(RuntimeError):
            list(dart.run_chunks(((t, t) for t in range(5)), 7, 3, lambda f: f[:-1]))


@needs_numpy
class MatteFile(unittest.TestCase):
    def test_golden_bytes_shared_with_the_effect(self):
        mask8 = np.array([[0, 128 / 255, 1], [127 / 255, 1 / 255, 0]], dtype=np.float32)
        self.assertEqual(dart.pgm_bytes(mask8, 8), GOLDEN8)
        mask16 = np.array([[0, 32768 / 65535, 1], [32767 / 65535, 1 / 65535, 0]], dtype=np.float32)
        self.assertEqual(dart.pgm_bytes(mask16, 16), GOLDEN16)

    def test_8_bit_samples_equal_dart_saved_masks(self):
        mask = np.random.default_rng(0).random((37, 53), dtype=np.float32)
        upstream = (mask * 255).round().astype(np.uint8)  # DART scripts/inference.py --save-masks
        data = dart.pgm_bytes(mask, 8)
        self.assertTrue(data.startswith(b'P5\n53 37\n255\n'))
        self.assertEqual(data[len(b'P5\n53 37\n255\n'):], upstream.tobytes())

    def test_rows_are_top_down_and_values_clamped(self):
        mask = np.zeros((4, 5), dtype=np.float32)
        mask[0, 2] = 1.5  # top row
        mask[3, 0] = -.5
        payload = dart.pgm_bytes(mask, 8)[len(b'P5\n5 4\n255\n'):]
        self.assertEqual(payload[2], 255)
        self.assertEqual(sum(payload), 255)
        with self.assertRaises(ValueError):
            dart.pgm_bytes(np.full((2, 2), np.nan, dtype=np.float32), 8)
        with self.assertRaises(ValueError):
            dart.pgm_bytes(np.zeros((2, 2, 1), dtype=np.float32), 8)


class Provenance(unittest.TestCase):
    def test_git_head_without_git(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            git = repo / '.git'
            (git / 'refs/heads').mkdir(parents=True)
            (git / 'HEAD').write_text('ref: refs/heads/main\n')
            self.assertIsNone(dart.git_head(repo))
            (git / 'packed-refs').write_text(f'# pack-refs\n{dart.DART_COMMIT} refs/heads/main\n')
            self.assertEqual(dart.git_head(repo), dart.DART_COMMIT)
            (git / 'refs/heads/main').write_text('a' * 40 + '\n')  # a loose ref wins
            self.assertEqual(dart.git_head(repo), 'a' * 40)
            (git / 'HEAD').write_text('b' * 40 + '\n')  # detached
            self.assertEqual(dart.git_head(repo), 'b' * 40)
            worktree = repo / 'wt'
            (worktree / 'meta').mkdir(parents=True)
            (worktree / '.git').write_text('gitdir: meta\n')
            (worktree / 'meta/HEAD').write_text('ref: refs/heads/main\n')
            (worktree / 'meta/commondir').write_text('../../.git\n')
            self.assertEqual(dart.git_head(worktree), 'a' * 40)

    def test_unpinned_checkout_is_refused_unless_allowed(self):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            (repo / 'scripts').mkdir()
            with self.assertRaises(ValueError):
                dart.check_dart(repo, False)  # no scripts/inference.py
            (repo / 'scripts/inference.py').write_text('')
            with self.assertRaisesRegex(ValueError, 'pinned'):
                dart.check_dart(repo, False)
            self.assertEqual(dart.check_dart(repo, True), 'unknown')
            (repo / '.git').mkdir()
            (repo / '.git/HEAD').write_text(dart.DART_COMMIT + '\n')
            self.assertEqual(dart.check_dart(repo, False), dart.DART_COMMIT)

    def test_weights_must_be_official(self):
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / 'dart.safetensors'
            fake.write_bytes(b'not the weights')
            with self.assertRaisesRegex(ValueError, 'SHA-256'):
                dart.check_weights(fake)
            with self.assertRaisesRegex(ValueError, 'official'):
                dart.check_weights(Path(d) / 'dart.ckpt')
            with self.assertRaisesRegex(ValueError, 'not found'):
                dart.check_weights(Path(d) / 'dart.pth')
            with patch.dict(dart.WEIGHTS_SHA256, {'.safetensors': hashlib.sha256(b'not the weights').hexdigest()}):
                self.assertEqual(dart.check_weights(fake), hashlib.sha256(b'not the weights').hexdigest())


class Frames(unittest.TestCase):
    def test_numbers_gaps_and_duplicates(self):
        self.assertEqual(dart.frame_number('A001C003_230101.0086400'), 86400)
        self.assertEqual(dart.frame_number('shot_v2.0101'), 101)
        with self.assertRaises(ValueError):
            dart.frame_number('poster')
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for n in (9, 10, 11):
                (folder / f'shot.{n:04d}.png').write_bytes(b'')
            (folder / 'notes.txt').write_text('ignored')
            self.assertEqual([n for n, _ in dart.list_frames(folder)], [9, 10, 11])
            (folder / 'shot.0013.png').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'missing'):
                dart.list_frames(folder)
            (folder / 'shot.0013.png').unlink()
            (folder / 'other.11.tif').write_bytes(b'')
            with self.assertRaisesRegex(ValueError, 'twice'):
                dart.list_frames(folder)


@needs_numpy
class CommandLine(unittest.TestCase):
    """main() with the DART network and the image reader replaced."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.repo, self.frames, self.out = root / 'DART', root / 'frames', root / 'mattes'
        (self.repo / 'scripts').mkdir(parents=True)
        (self.repo / 'scripts/inference.py').write_text('')
        (self.repo / '.git').mkdir()
        (self.repo / '.git/HEAD').write_text(dart.DART_COMMIT + '\n')
        self.weights = root / 'dart.safetensors'
        self.weights.write_bytes(b'weights')
        self.frames.mkdir()
        for n in range(1001, 1011):
            (self.frames / f'scan.{n}.png').write_bytes(b'')
        self.calls = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake_infer(self, frames):
        self.calls.append(len(frames))
        # Frame value v -> mask v/100 everywhere, top row 1 (damage at the top).
        masks = np.stack([np.full((64, 80), f[0, 0, 0] / 100, dtype=np.float32) for f in frames])
        masks[:, 0, :] = 1
        return masks

    def run_main(self, *extra):
        read = lambda path: np.full((64, 80, 3), dart.frame_number(path.stem) - 1000, dtype=np.uint8)
        with patch.object(dart, 'make_infer', lambda *a: (self.fake_infer, 'cpu')), \
                patch.object(dart, 'read_frame', read), \
                patch.object(dart, 'WEIGHTS_SHA256', {'.safetensors': hashlib.sha256(b'weights').hexdigest()}):
            return dart.main(['--dart', str(self.repo), '--weights', str(self.weights), '--input', str(self.frames),
                              '--output', str(self.out), *extra])

    def test_writes_one_matte_per_frame_with_offset_and_manifest(self):
        self.assertEqual(self.run_main('--frame-offset', '-1000'), 0)
        self.assertEqual(self.calls, [7, 7])  # frames 0–6, then 3–9 (commit 7–9)
        names = sorted(p.name for p in self.out.glob('frame-*.pgm'))
        self.assertEqual(names, sorted(f'frame-{n}.pgm' for n in range(1, 11)))
        data = (self.out / 'frame-4.pgm').read_bytes()
        header = b'P5\n80 64\n255\n'
        self.assertTrue(data.startswith(header))
        payload = data[len(header):]
        self.assertEqual(set(payload[:80]), {255})  # top row first
        self.assertEqual(set(payload[80:]), {round(4 / 100 * 255)})
        manifest = json.loads((self.out / dart.MANIFEST).read_text())
        self.assertEqual((manifest['first_frame'], manifest['last_frame'], manifest['count']), (1, 10, 10))
        self.assertEqual((manifest['width'], manifest['height'], manifest['bits']), (80, 64, 8))
        self.assertEqual(manifest['dart_commit'], dart.DART_COMMIT)
        self.assertTrue(manifest['dart_commit_pinned'])
        self.assertEqual(manifest['format'], dart.FORMAT)

    def test_existing_mattes_are_not_mixed(self):
        self.assertEqual(self.run_main(), 0)
        first = json.loads((self.out / dart.MANIFEST).read_text())['run_id']
        self.assertEqual(self.run_main(), 2)  # no --overwrite
        self.assertEqual(self.run_main('--overwrite'), 0)
        self.assertNotEqual(json.loads((self.out / dart.MANIFEST).read_text())['run_id'], first)
        self.assertEqual(self.run_main('--overwrite', '--frame-offset', '5'), 2)  # would leave other frames

    def test_refuses_an_unfinished_export(self):
        self.out.mkdir()
        (self.out / dart.WRITING).write_text('unfinished')
        self.assertEqual(self.run_main('--overwrite'), 2)
        self.assertFalse((self.out / dart.MANIFEST).exists())

    def test_refuses_unpinned_dart_and_wrong_weights(self):
        (self.repo / '.git/HEAD').write_text('c' * 40 + '\n')
        self.assertEqual(self.run_main(), 2)
        self.assertFalse(self.out.exists())
        self.assertEqual(self.run_main('--allow-unpinned'), 0)
        self.assertFalse(json.loads((self.out / dart.MANIFEST).read_text())['dart_commit_pinned'])
        self.weights.write_bytes(b'tampered')
        self.assertEqual(self.run_main('--allow-unpinned', '--overwrite'), 2)

    def test_16_bit(self):
        self.assertEqual(self.run_main('--bits', '16'), 0)
        data = (self.out / 'frame-1001.pgm').read_bytes()
        self.assertTrue(data.startswith(b'P5\n80 64\n65535\n'))
        self.assertEqual(len(data), len(b'P5\n80 64\n65535\n') + 80 * 64 * 2)


if __name__ == '__main__':
    unittest.main()
