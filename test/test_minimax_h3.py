"""Unit tests for the imperative MiniMax-H3 engine.

Most tests are CPU-only and use synthetic tensors; GPU/kernel dispatch is
exercised only when CUDA is available. Run with:

    .venv/bin/python -m unittest discover -s test -v
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from minimax_h3 import (
    BetaScheduler,
    H3AudioVAE,
    H3Config,
    H3Pipeline,
    H3RunConfig,
    H3VideoVAE,
    Conditioning,
    align_frame_count,
    beta_sigma_schedule,
    euler_steps,
    euler_update,
    latent_shapes,
    pack_audio,
    patchify_video,
    save_sampling_checkpoint,
    load_sampling_checkpoint,
    time_shift_sigma,
    unpack_audio,
    unpatchify_video,
    video_temporal_config,
)
from minimax_h3.quantization import (
    Int8ConvRotLinear,
    NVFP4Linear,
    W4A8Linear,
)
from minimax_h3.tensor_io import load_tensor_bundle, save_tensor_bundle


class ConfigAndSchedulerTests(unittest.TestCase):
    def test_run_config_and_geometry(self):
        config = H3RunConfig.from_seconds(1.0)
        self.assertEqual((config.width, config.height), (256, 256))
        self.assertEqual(config.frame_count, 39)
        self.assertEqual(
            config.latent_shape,
            {"video": (1, 24, 12, 16, 16), "audio": (1, 32, 2, 65)},
        )
        self.assertEqual(align_frame_count(5), 5)
        self.assertEqual(align_frame_count(22), 22)
        self.assertEqual(align_frame_count(23), 39)
        self.assertEqual(len(H3RunConfig().prompt), 669)

    def test_beta_schedule_matches_donor_bitwise(self):
        donor_root = ROOT / "donor" / "h3"
        if not donor_root.is_dir():
            self.skipTest("donor/h3 is not available for numerical comparison")
        sys.path.insert(0, str(donor_root))
        try:
            from source.sampling import beta_sigma_schedule as donor_schedule
        finally:
            sys.path.remove(str(donor_root))
        for steps in (2, 8, 16):
            ours = beta_sigma_schedule(steps, video_shift=12.0)
            theirs = donor_schedule(steps, video_shift=12.0)
            self.assertEqual(ours.shape, theirs.shape)
            self.assertTrue(torch.equal(ours, theirs), f"sigma grids differ at {steps} steps")
        self.assertEqual(float(beta_sigma_schedule(8)[0]), 1.0)
        self.assertEqual(float(beta_sigma_schedule(8)[-1]), 0.0)

    def test_euler_update_and_audio_shift(self):
        x = torch.tensor([2.0])
        v = torch.tensor([-0.5])
        torch.testing.assert_close(euler_update(x, v, 1.0, 0.25), torch.tensor([2.375]))
        self.assertAlmostEqual(float(time_shift_sigma(torch.tensor(1.0), 12.0, 3.0)), 1.0)
        self.assertLess(float(time_shift_sigma(torch.tensor(0.5), 12.0, 3.0)), 0.5)

    def test_euler_checkpoint_boundary_and_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "step.npz"
            generator = torch.Generator().manual_seed(7)
            save_sampling_checkpoint(
                path,
                video_latent=torch.randn(1, 24, 2, 2, 2),
                audio_latent=torch.randn(1, 32, 2, 4),
                next_step=1,
                sigmas=torch.tensor([1.0, 0.5, 0.0]),
                scheduler={"name": "beta", "steps": 2},
                rng_state=generator.get_state(),
                conditioning={"prompt": "x", "embeddings": torch.ones(1, 2, 3)},
                model_identity={},
                flow_shifts={"video": 12.0, "audio": 3.0},
                generation={},
            )
            state = load_sampling_checkpoint(path)
            self.assertEqual(state["next_step"], 1)
            self.assertEqual(state["last_completed_step"], 0)

            def fn(v, a, sigma, cond):
                return torch.zeros_like(v), torch.zeros_like(a)

            states = list(
                euler_steps(
                    torch.ones(1),
                    torch.ones(1) * 2,
                    torch.tensor([1.0, 0.5, 0.0]),
                    fn,
                    {"prompt": "x"},
                    checkpoint_dir=tmpdir,
                )
            )
            self.assertEqual([s["next_step"] for s in states], [1, 2])
            self.assertTrue((Path(tmpdir) / "step-001.npz").is_file())


class LayoutTests(unittest.TestCase):
    def test_patch_and_stereo_roundtrip(self):
        latent = torch.randn(1, 24, 2, 4, 6)
        restored = unpatchify_video(patchify_video(latent), 2, 2, 3)
        torch.testing.assert_close(restored, latent)
        audio = torch.randn(1, 32, 2, 5)
        self.assertEqual(tuple(pack_audio(audio).shape), (10, 32))
        self.assertEqual(tuple(unpack_audio(pack_audio(audio)).shape), tuple(audio.shape))

    def test_quantized_layers_keep_native_buffers(self):
        w4a8 = W4A8Linear(
            torch.ones(3, 4, dtype=torch.int8),
            torch.ones(3, 2, dtype=torch.float8_e4m3fn),
            torch.ones(3),
            None,
            None,
            in_features=8,
            quantization={
                "format": "asym_w4a8_int8",
                "group_size": 16,
                "convrot": True,
                "convrot_groupsize": 256,
            },
        )
        self.assertEqual(w4a8.qdata.dtype, torch.int8)
        self.assertEqual(tuple(w4a8.qdata.shape), (3, 4))
        self.assertGreater(w4a8.get_memory_footprint(), 0)

        nvfp4 = NVFP4Linear(
            torch.ones(2, 2, dtype=torch.uint8),
            torch.ones(2, 1, dtype=torch.float8_e4m3fn),
            torch.tensor(0.5),
            torch.ones(4, dtype=torch.float16),
            None,
            in_features=4,
            full_precision_matrix_mult=True,
        )
        self.assertEqual(nvfp4.qdata.dtype, torch.uint8)
        self.assertEqual(tuple(nvfp4.pre_quant_scale.shape), (4,))

        int8 = Int8ConvRotLinear(
            torch.ones(6, 4, dtype=torch.int8),
            torch.ones(6),
            None,
            in_features=4,
            quantization={"format": "int8_tensorwise", "convrot": True},
        )
        self.assertTrue(int8.convrot)
        self.assertEqual(int8.get_memory_footprint(), 6 * 4 + 6 * 4)


class VAEPlanningTests(unittest.TestCase):
    def _video_vae_stub(self):
        vae = H3VideoVAE.__new__(H3VideoVAE)
        vae.vae_ratio = 16
        vae.vae_ratio_t = 4
        vae.clip_length = 17
        vae.token_drop = 3
        for name, value in video_temporal_config(17, 3, 4).items():
            setattr(vae, name, value)
        vae.decoder = SimpleNamespace(out_channels=3)
        return vae

    def test_temporal_planning(self):
        self.assertEqual(
            video_temporal_config(17, 3, 4),
            {
                "frame_pre_padding": 3,
                "tokens_chunk_size": 5,
                "token_overlap": 2,
                "frame_overlap": 5,
            },
        )
        vae = self._video_vae_stub()
        self.assertEqual(vae.decode_output_shape((1, 24, 37, 34, 44)), (1, 3, 124, 544, 704))
        self.assertEqual(vae.decode_output_shape((1, 24, 2, 34, 44)), (1, 3, 5, 544, 704))
        vae.tile_size, vae.tile_overlap_min = 256, 64
        starts, lengths, overlaps = vae.split_tiles(544)
        self.assertEqual((starts[-1] + lengths[-1], len(starts)), (544, 3))
        self.assertTrue(all(o > 64 for o in overlaps))

    def test_blend_is_continuous(self):
        vae = self._video_vae_stub()
        a, b = torch.zeros(1, 3, 8, 4), torch.ones(1, 3, 8, 4)
        blended = vae.blend(a, b, 4, dim=2)
        self.assertEqual(tuple(blended.shape), tuple(a.shape))
        torch.testing.assert_close(blended[0, 0, :4, 0], torch.tensor([0.0, 0.25, 0.5, 0.75]))

    def test_audio_vae_cpu_decode_shape(self):
        vae = H3AudioVAE(
            latent_dim=16,
            decoder_dim=128,
            decoder_rates=(5, 5, 2, 2, 2, 2, 2),
            vae_latent_channels=32,
            sample_rate=32000,
            device="cpu",
        )
        # The up/downsample filters are stored in the checkpoint, so a strict
        # state_dict load requires them to be persistent buffers.
        state_keys = set(vae.state_dict())
        self.assertIn("decoder.activation_post.upsample.filter", state_keys)
        self.assertIn("decoder.activation_post.downsample.lowpass.filter", state_keys)
        with torch.no_grad():
            for parameter in vae.parameters():
                parameter.zero_()
            vae.latents_mean.zero_()
            vae.latents_std.fill_(1.0)
        waveform = vae.decode(torch.zeros(1, 32, 2, 4))
        self.assertEqual(tuple(waveform.shape), (1, 2, 3200))
        self.assertTrue(torch.isfinite(waveform).all())


class StorageAndPipelineTests(unittest.TestCase):
    def test_tensor_bundle_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "bundle.npz"
            save_tensor_bundle(
                path,
                {
                    "embeddings": torch.ones(1, 2, 4, dtype=torch.bfloat16),
                    "meta": {"width": 256, "steps": 8},
                },
            )
            loaded = load_tensor_bundle(path)
            self.assertEqual(loaded["embeddings"].dtype, torch.bfloat16)
            self.assertEqual(loaded["meta"]["width"], 256)

    def test_conditioning_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "cond.npz"
            cond = Conditioning(
                prompt="p",
                embeddings=torch.randn(1, 3, 8, dtype=torch.bfloat16),
                token_tags=torch.zeros(3, dtype=torch.long),
            )
            cond.save(path)
            restored = Conditioning.load(path)
            self.assertEqual(restored.prompt, "p")
            torch.testing.assert_close(restored.embeddings, cond.embeddings)

    def test_pipeline_registers_components_and_runs_stub_stages(self):
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.loaded = False

            def load(self, device):
                self.loaded = True

            def unload(self):
                self.loaded = False

            def encode(self, prompt):
                return {
                    "embeddings": torch.ones(1, 3, 8, dtype=torch.bfloat16),
                    "token_tags": torch.zeros(3, dtype=torch.long),
                }

        class VideoVAE(nn.Module):
            handles_tiling = True

            def __init__(self):
                super().__init__()
                self.loaded = False

            def load(self, device):
                self.loaded = True

            def unload(self):
                self.loaded = False

            def forward(self, z):
                return torch.zeros(1, 3, 2, z.shape[-2] * 16, z.shape[-1] * 16)

        class AudioVAE(nn.Module):
            sample_rate = 32000

            def __init__(self):
                super().__init__()
                self.loaded = False

            def load(self, device):
                self.loaded = True

            def unload(self):
                self.loaded = False

            def forward(self, z):
                return torch.zeros(1, 2, 800)

        with tempfile.TemporaryDirectory() as tmpdir:
            config = H3RunConfig(length=5, steps=2)
            pipeline = H3Pipeline(
                components={
                    "text_encoder": Encoder(),
                    "video_vae": VideoVAE(),
                    "audio_vae": AudioVAE(),
                    # Tensor-valued schedulers must be registerable: identity
                    # comparison, not dataclass field comparison.
                    "video_scheduler": BetaScheduler.from_recipe(steps=2),
                    "audio_scheduler": BetaScheduler.from_recipe(steps=2, video_shift=3.0),
                },
                config=config,
                device="cpu",
                output_dir=tmpdir,
            )
            self.assertIsNotNone(pipeline.component("text_encoder"))
            conditioning = pipeline.encode_conditioning("hello")
            self.assertEqual(tuple(conditioning.embeddings.shape), (1, 3, 8))
            self.assertFalse(pipeline.component("text_encoder").loaded)
            decoded = pipeline.decode(
                {
                    "video_latent": torch.zeros(1, 24, 2, 2, 2),
                    "audio_latent": torch.zeros(1, 32, 2, 4),
                }
            )
            self.assertEqual(tuple(decoded["video"].frames.shape), (1, 3, 2, 32, 32))
            self.assertEqual(decoded["sample_rate"], 32000)
            self.assertFalse(pipeline.component("video_vae").loaded)


if __name__ == "__main__":
    unittest.main()
