"""验证多帧规则的关键边界，不依赖 GPU 或模型下载。"""
import unittest
from src.temporal import TemporalFilter, MAX_WEAK_FRAMES, MAX_MISSES

def box(score=0.8, x=0, cls=0):
    return [x, 0, x+100, 100, score, cls]

class TemporalTests(unittest.TestCase):
    def confirm(self, f):
        self.assertEqual(f.update([box()]), [])
        self.assertEqual(f.update([box()]), [])
        self.assertEqual(f.update([box()]), [0])

    def test_confirmation_requires_three_hits(self):
        self.confirm(TemporalFilter())

    def test_low_score_cannot_create_track(self):
        f=TemporalFilter()
        for _ in range(20):
            self.assertEqual(f.update([box(0.35)]), [])
        self.assertEqual(f.tracks, [])

    def test_low_score_continuation_expires(self):
        f=TemporalFilter(); self.confirm(f)
        for _ in range(MAX_WEAK_FRAMES):
            self.assertEqual(f.update([box(0.35)]), [0])
        self.assertEqual(f.update([box(0.35)]), [])

    def test_high_score_recovers_at_weak_boundary(self):
        f=TemporalFilter(); self.confirm(f)
        for _ in range(MAX_WEAK_FRAMES):
            f.update([box(0.35)])
        self.assertEqual(f.update([box()]), [0])

    def test_no_stale_box_on_empty_frame(self):
        f=TemporalFilter(); self.confirm(f)
        self.assertEqual(f.update([]), [])
        self.assertEqual(f.update([box(0.35)]), [0])

    def test_unrelated_locations_do_not_share_votes(self):
        f=TemporalFilter()
        for x in [0, 300, 600, 900, 1200]:
            self.assertEqual(f.update([box(x=x)]), [])

    def test_classes_do_not_share_votes(self):
        f=TemporalFilter()
        self.assertEqual(f.update([box(cls=0)]), [])
        self.assertEqual(f.update([box(cls=1)]), [])
        self.assertEqual(f.update([box(cls=2)]), [])

    def test_expired_track_requires_reconfirmation(self):
        f=TemporalFilter(); self.confirm(f)
        for _ in range(MAX_MISSES+1):
            self.assertEqual(f.update([]), [])
        self.assertEqual(f.update([box()]), [])

if __name__ == '__main__':
    unittest.main()
