"""Run the optional parity check with DS_CHECK_CLIP=1 on the desktop."""
import os
import unittest
from unittest.mock import patch

from PIL import Image

if os.getenv("DS_CHECK_CLIP") == "1":
    from backend import wardrobe  # select CPU packages before any test imports torch


class FastVision(unittest.TestCase):
    def test_different_checkpoint_and_missing_bank_use_full_model(self):
        from backend import phone
        import torch
        from backend import fast_clip
        key = phone.text_key(phone.names, phone.templates)
        self.addCleanup(phone._fast_vision.cache_clear)
        with patch.object(phone, "checkpoint_digest", return_value="different"), \
                patch.object(phone, "fixed_text") as menus, patch.object(fast_clip, "Encoder") as encoder:
            for vectors in ({}, {key: torch.ones(len(phone.names), 512)}):
                menus.return_value = vectors
                phone._fast_vision.cache_clear()
                self.assertIsNone(phone._fast_vision())
            encoder.assert_not_called()

    def test_text_cache_miss_uses_full_encoder(self):
        from backend import phone
        import torch
        with patch.object(phone, "load_model") as full:
            encoder = full.return_value = (unittest.mock.Mock(), None, None)
            expected = torch.ones((1, 512))
            encoder[0].encode_text.return_value = expected
            actual = phone.encode_batch(object(), torch.zeros((1, 77)))
            self.assertTrue(torch.equal(expected, actual))
            full.assert_called_once()

    def test_opt_out_and_reuse(self):
        from backend import phone
        with patch.object(phone, "load_model") as full, patch.object(phone, "_fast_vision") as fast, \
                patch.object(phone.sys, "platform", "win32"), patch.dict(os.environ, DS_FAST_SCAN="0"):
            self.assertIs(phone.scan_model(), full.return_value)
            os.environ["DS_FAST_SCAN"] = "1"
            full.cache_info.return_value.currsize = 1
            self.assertIs(phone.scan_model(), full.return_value)
            fast.assert_not_called()

    @unittest.skipUnless(os.getenv("DS_CHECK_CLIP") == "1", "Requires local desktop weights")
    def test_exact_visual_features(self):
        from backend import phone
        from backend import fast_clip
        import torch
        self.assertEqual(phone.checkpoint_digest(), fast_clip.SHA256)
        self.assertFalse(torch.cuda.is_available())
        ref, prep, _ = phone.load_model()
        fast = fast_clip.Encoder(phone.CHECKPOINT)
        rng = torch.Generator().manual_seed(109)
        pixels = torch.randint(256, (319, 417, 3), dtype=torch.uint8, generator=rng)
        photo = Image.fromarray(pixels.numpy())
        views = []
        for mode in ("RGB", "L", "RGBA"):
            for im in (photo, photo.transpose(Image.Transpose.ROTATE_90)):
                image = im.convert(mode)
                views.append(fast_clip.preprocess(image))
                self.assertTrue(torch.equal(views[-1], prep(image)))
        with torch.inference_mode():
            for size in (1, 2, 4, 6):
                batch = torch.stack(views[:size])
                for normalize in (False, True):
                    self.assertTrue(torch.equal(ref.encode_image(batch, normalize=normalize),
                                                fast.encode_image(batch, normalize=normalize)))
