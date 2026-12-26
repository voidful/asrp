import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    import numpy as np
    from asrp.voice2code import HubertCode
except ImportError as exc:
    raise unittest.SkipTest(f"speech dependencies unavailable: {exc}")


class HubertCodeTests(unittest.TestCase):
    def setUp(self):
        # Exercise the real assignment and batching code without downloading weights.
        self.hc = HubertCode.__new__(HubertCode)
        self.hc.device = "cpu"
        self.hc.C = 500 * torch.randn(128, 1024, generator=torch.Generator().manual_seed(10)).T
        self.hc.C_np = self.hc.C.numpy()
        self.hc.return_diff = True
        self.hc.worker = 0
        self.hc.max_batch = 1
        self.hc.sampling_rate = 16000
        self.hc.chunk_length = 16000
        self.hc.km_layer = 0
        self.hc.processor = lambda x, **kw: SimpleNamespace(input_values=x[None, :])
        self.hc.model = lambda batch, **kw: SimpleNamespace(hidden_states=[self.hc.C.T[None, :2]])

    def test_self_distance_and_nearby_frame(self):
        frames = self.hc.C.T.clone()
        out = self.hc._process_feature(frames, top_k=3)
        self.assertEqual(out["code"], list(range(len(frames))))
        d = np.stack(out["distance"])
        self.assertTrue(np.isfinite(d).all())
        np.testing.assert_array_equal(d.min(axis=1), 0)
        frames[:, 0] += 0.1
        out = self.hc._process_feature(frames, top_k=3)
        np.testing.assert_allclose(np.stack(out["distance"]).min(axis=1), 0.1, atol=1e-4)

    def test_nonfinite_features(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            self.hc._process_feature(torch.full((1, 1024), torch.nan))

    def test_exact_match_does_not_divide_by_zero_in_beam_search(self):
        with np.errstate(divide="raise", invalid="raise"):
            out = self.hc._process_feature(self.hc.C.T[:2], top_k=3, beamsearch=True)
        self.assertEqual(len(out["beam_code"]), 2)

    def test_path_is_a_single_recording(self):
        for path in ["example.wav", Path("example.wav")]:
            with patch("asrp.voice2code.torchaudio.load", return_value=(torch.zeros(1, 8000), 16000)) as load:
                out = self.hc(path)
                load.assert_called_once_with(path)
                self.assertEqual(out["code"], [0, 1])

    def test_tensor_output_follows_number_of_clips(self):
        self.assertEqual(self.hc(input_values=torch.zeros(8000))["code"], [0, 1])
        results = self.hc(input_values=torch.zeros(2, 8000))
        self.assertEqual([item["code"] for item in results], [[0, 1], [0, 1]])
