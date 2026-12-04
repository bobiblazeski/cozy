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
    H3FL2VAPipeline,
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
            donor_root = ROOT / "_donor" / "h3"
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


class KeyframeLayoutTests(unittest.TestCase):
    """The fl2va packed layout: cond rows, tags and pinned timesteps."""

    def _builder(self):
        from minimax_h3.transformer import PackedLayoutBuilder
        return PackedLayoutBuilder(H3Config())

    def test_t2va_layout_unchanged(self):
        layout = self._builder().build(text_len=42, latent_t=12, latent_h=16, latent_w=16, audio_t=65)
        kinds = [segment.kind for segment in layout.segments]
        self.assertEqual(kinds, ["text", "audio", "video"])
        self.assertIsNone(layout.img_update)
        self.assertEqual(layout.num_condition_video_rows, 0)
        self.assertEqual(layout.sequence_length, 42 + 65 * 2 + 12 * 8 * 8)

    def test_layout_with_one_first_keyframe(self):
        latent = torch.zeros(1, 24, 1, 16, 16)
        from minimax_h3.transformer import Keyframe
        layout = self._builder().build(
            text_len=42, latent_t=12, latent_h=16, latent_w=16, audio_t=65,
            keyframes=[Keyframe(latent, 0)],
        )
        self.assertEqual(
            [(s.kind, s.stop - s.start) for s in layout.segments],
            [("text", 42), ("cond", 64), ("audio", 130), ("video", 768)],
        )
        # The first keyframe's rotary time is the end of the text span.
        cond = [s for s in layout.segments if s.kind == "cond"][0]
        self.assertTrue(
            torch.allclose(layout.position_ids[cond.start:cond.stop, 0], torch.full((64,), 42.0, dtype=torch.float64))
        )
        # Condition rows are pinned; the target video rows are the generated ones.
        self.assertEqual(int(layout.img_update.sum()), 768)
        self.assertEqual(int((~layout.img_update).sum()), 64)
        self.assertTrue(bool(layout.img_update[:64].eq(False).all()))
        self.assertTrue(bool(layout.img_update[64:].all()))
        # Spatial coordinates of the cond rows are the target frame grid.
        frame, _ = __import__("minimax_h3.transformer", fromlist=["_frame_grid"])._frame_grid(16, 16)
        torch.testing.assert_close(layout.position_ids[cond.start:cond.stop, 1:], frame)
        # The audio rows all update and sit right after the condition rows.
        audio = [s for s in layout.segments if s.kind == "audio"][0]
        self.assertTrue(bool(layout.audio_update.all()))
        torch.testing.assert_close(
            layout.position_ids[audio.start:audio.stop, 0],
            torch.arange(42, 42 + 65, dtype=torch.float64).repeat(2),
        )

    def test_layout_with_two_keyframes(self):
        from minimax_h3.transformer import Keyframe, FRAME_RESCALE
        layout = self._builder().build(
            text_len=42, latent_t=12, latent_h=16, latent_w=16, audio_t=65,
            keyframes=[Keyframe(torch.zeros(1, 24, 1, 16, 16), 0), Keyframe(torch.zeros(1, 24, 1, 16, 16), 38)],
        )
        self.assertEqual(
            [(s.kind, s.stop - s.start) for s in layout.segments],
            [("text", 42), ("cond", 64), ("cond", 64), ("audio", 130), ("video", 768)],
        )
        last_cond = [s for s in layout.segments if s.kind == "cond"][1]
        # ComfyUI: cond_t = text_len + 5/3 * resolved_frame_index, frame 38 of 39.
        expected = 42.0 + FRAME_RESCALE * 38
        torch.testing.assert_close(
            layout.position_ids[last_cond.start:last_cond.stop, 0],
            torch.full((64,), expected, dtype=torch.float64),
        )
        # The last keyframe's t sits one token span past the last latent
        # frame's start: spans[-1] - FRAME_RESCALE = 20/3 - 5/3 = 5.
        video = layout.segment("video")
        last_video_t = float(layout.position_ids[video.stop - 1, 0])
        self.assertAlmostEqual(expected, last_video_t + 5.0, places=6)

    def test_keyframe_latent_must_match_the_canvas(self):
        from minimax_h3.transformer import Keyframe
        with self.assertRaises(ValueError):
            self._builder().build(
                text_len=8, latent_t=2, latent_h=16, latent_w=16, audio_t=4,
                keyframes=[Keyframe(torch.zeros(1, 24, 1, 8, 8), 0)],
            )

    def test_tag_runs(self):
        from minimax_h3.transformer import _tag_runs
        runs = _tag_runs(10, 16, 3, [1, 1, 0, 0, 0, 1])
        self.assertEqual(runs, [(10, 12, 4), (12, 15, 3), (15, 16, 4)])
        self.assertEqual(_tag_runs(0, 3, 0, [1, 1, 1]), [(0, 3, 1)])


class KeyframeConditioningTests(unittest.TestCase):
    """The denoise payload: condition rows are pinned and seed-reproducible."""

    def test_payload_roundtrip(self):
        from minimax_h3.transformer import KeyframeConditioning
        payload = KeyframeConditioning(
            latents=[torch.arange(24, dtype=torch.float32).reshape(1, 24, 1, 1, 1)],
            resolved_frame_indices=[7],
            token_tags=torch.ones(9, dtype=torch.long),
            visual_cond_noise_aug=0.999,
            seed=1234,
        ).to_payload()
        restored = KeyframeConditioning.from_payload(payload, torch.ones(9, dtype=torch.long))
        self.assertEqual(restored.resolved_frame_indices, [7])
        self.assertEqual(restored.seed, 1234)
        self.assertEqual(restored.visual_cond_noise_aug, 0.999)
        torch.testing.assert_close(restored.latents[0], payload["keyframe_latents"][0])

    def test_condition_rows_are_noise_augmented_and_reproducible(self):
        from minimax_h3.transformer import H3Transformer
        model = H3Transformer.__new__(H3Transformer)
        model.config = H3Config()
        from minimax_h3.transformer import KeyframeConditioning
        latent = torch.randn(1, 24, 1, 16, 16)
        first = KeyframeConditioning([latent], [0], seed=99)
        second = KeyframeConditioning([latent], [0], seed=99)
        other = KeyframeConditioning([latent], [0], seed=100)
        rows = model._cond_video_rows(first, torch.device("cpu"))
        same = model._cond_video_rows(second, torch.device("cpu"))
        different = model._cond_video_rows(other, torch.device("cpu"))
        self.assertEqual(tuple(rows.shape), (64, 96))
        torch.testing.assert_close(rows, same)
        self.assertFalse(torch.allclose(rows, different))
        # 0.999 of the latent: the anchor is held just short of clean.
        expected = 0.999 * __import__("minimax_h3").patchify_video(latent)
        self.assertTrue(torch.allclose(rows, expected, atol=0.05))
        self.assertIsNone(model._cond_video_rows(None, torch.device("cpu")))

    def test_embedded_rows_keep_the_condition_rows_first(self):
        from minimax_h3.transformer import H3Transformer, KeyframeConditioning, Keyframe, PackedLayoutBuilder
        model = H3Transformer.__new__(H3Transformer)
        model.config = H3Config()
        torch.manual_seed(11)
        video_proj = torch.randn(96, model.config.hidden_size)
        audio_proj = torch.randn(32, model.config.hidden_size)
        model.video_patch_proj = lambda rows: rows @ video_proj
        model.audio_patch_proj = lambda rows: rows @ audio_proj
        layout = PackedLayoutBuilder(model.config).build(
            text_len=42, latent_t=2, latent_h=16, latent_w=16, audio_t=4,
            keyframes=[Keyframe(torch.zeros(1, 24, 1, 16, 16), 0)],
        )
        context = torch.zeros(1, 42, model.config.hidden_size)
        video = torch.randn(1, 24, 2, 16, 16)
        audio = torch.randn(1, 32, 2, 4)
        keyframes = KeyframeConditioning([torch.randn(1, 24, 1, 16, 16)], [0])
        hidden = model._embed(video, audio, context, layout, keyframes)
        self.assertEqual(hidden.shape, (layout.sequence_length, model.config.hidden_size))
        cond = layout.segment("cond")
        video_segment = layout.segment("video")
        # The condition rows embed the keyframe latent, the video segment the
        # sampler's latent: the first 64 rows of the target differ from the
        # cond block, and the sampler's rows are untouched by the cond rows.
        self.assertFalse(torch.allclose(
            hidden[cond.start:cond.stop], hidden[video_segment.start : video_segment.start + 64]
        ))
        self.assertTrue(torch.isfinite(hidden).all())
        # Without keyframes the layout has no cond rows at all.
        plain = model._embed(
            video, audio, context,
            PackedLayoutBuilder(model.config).build(
                text_len=42, latent_t=2, latent_h=16, latent_w=16, audio_t=4
            ),
        )
        self.assertEqual(plain.shape, (42 + 8 + 2 * 64, model.config.hidden_size))


class PresentationTests(unittest.TestCase):
    """The fl2va presentation: token ids, tags, spans, masks and mrope."""

    @classmethod
    def setUpClass(cls):
        from transformers import Qwen2Tokenizer
        from minimax_h3.text_encoder import TOKENIZER_PATH
        cls.tokenizer = Qwen2Tokenizer.from_pretrained(str(TOKENIZER_PATH), local_files_only=True)

    def _encoder(self, grids, tokens):
        from minimax_h3.text_encoder import H3TextEncoder

        class Vision:
            def encode(self, images):
                merged = [torch.full((tokens, 5120), float(index + 1)) for index in range(len(images))]
                deepstack = [[torch.full((tokens, 5120), 1.0)] for _ in range(3)]
                return merged, deepstack, list(grids)

        encoder = H3TextEncoder.__new__(H3TextEncoder)
        encoder.tokenizer = self.tokenizer
        encoder._vision = Vision()
        encoder.device = torch.device("cpu")
        return encoder

    def test_presentation_structure(self):
        grids = [torch.tensor([[1, 4, 4]])]  # 4 image tokens
        encoder = self._encoder(grids, tokens=4)
        presentation = encoder.build_presentation("hello", [torch.zeros(8, 8, 3)])
        ids = presentation["input_ids"].tolist()
        tags = presentation["token_tags"].tolist()
        label = self.tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
        prompt_ids = self.tokenizer("hello", add_special_tokens=False)["input_ids"]
        self.assertEqual(ids[: len(label)], label)
        self.assertEqual(ids[len(label)], 151652)  # <|vision_start|>
        self.assertEqual(ids[len(label) + 1 : len(label) + 5], [151655] * 4)
        self.assertEqual(ids[len(label) + 5], 151653)  # <|vision_end|>
        self.assertEqual(ids[len(label) + 6 :], prompt_ids)
        # The whole vision block (markers included) carries the video tag.
        self.assertEqual(tags[: len(label)], [1] * len(label))
        self.assertEqual(tags[len(label) : len(label) + 6], [0] * 6)
        self.assertEqual(tags[len(label) + 6 :], [1] * len(prompt_ids))
        # The mask and the mrope spans cover the pads only, markers excluded.
        span = presentation["spans"][0]
        self.assertEqual(span, (len(label) + 1, 4))
        mask = presentation["mask"]
        self.assertEqual(int(mask.sum()), 4)
        self.assertTrue(bool(mask[span[0] : span[0] + span[1]].all()))
        self.assertFalse(bool(mask[len(label)]))  # vision_start stays text

    def test_mrope_matches_the_reference_positions(self):
        grids = [torch.tensor([[1, 4, 4]])]
        encoder = self._encoder(grids, tokens=4)
        presentation = encoder.build_presentation("hi", [torch.zeros(8, 8, 3)])
        sequence = presentation["input_ids"].numel()
        matrix = encoder._mrope_matrix(sequence, presentation["spans"], presentation["grids"])

        # Independent rebuild of Qwen3-VL's position ids + interleaved mrope,
        # following ComfyUI's qwen2vl_mrope_position_ids arithmetic: the
        # leading text (label + <|vision_start|>) runs 0..start-1, the pads
        # take the grid positions, and the trailing text resumes at
        # start + len_max (the span's width in merged tokens).
        start, size = presentation["spans"][0]
        end = start + size
        positions = torch.zeros(3, sequence, dtype=torch.float64)
        positions[:, :start] = torch.arange(start, dtype=torch.float64)
        len_max = 4 // 2  # max(t, h, w) // merge_size for a (1, 4, 4) grid
        start_next = len_max + start
        positions[:, end:] = torch.arange(start_next, start_next + (sequence - end), dtype=torch.float64)
        positions[0, start:end] = float(start)
        positions[1, start:end] = torch.arange(start, start + len_max, dtype=torch.float64).repeat_interleave(2)
        positions[2, start:end] = torch.arange(start, start + len_max, dtype=torch.float64).repeat(2)
        dimensions = torch.arange(0, 128, 2, dtype=torch.float32)
        inverse = 5_000_000.0 ** (-dimensions / 128)
        freqs = positions[:, :, None].float() * inverse
        interleaved = freqs[0].clone()
        interleaved[:, 1:60:3] = freqs[1][:, 1:60:3]
        interleaved[:, 2:60:3] = freqs[2][:, 2:60:3]
        angles = torch.cat((interleaved, interleaved), dim=-1)
        half = angles.shape[-1] // 2
        expected = torch.stack(
            (angles.cos()[..., :half], -angles.sin()[..., half:], angles.sin()[..., :half], angles.cos()[..., half:]),
            dim=-1,
        ).reshape(1, 1, sequence, half, 2, 2)
        torch.testing.assert_close(matrix, expected)


class VisionEncoderTests(unittest.TestCase):
    """The Qwen3-VL vision tower: shapes, determinism and checkpoint wiring."""

    def _write_checkpoint(self, path):
        from safetensors.torch import save_file

        state = {
            "visual.patch_embed.proj.weight": torch.randn(1152, 3, 2, 16, 16) * 0.02,
            "visual.patch_embed.proj.bias": torch.zeros(1152),
            "visual.pos_embed.weight": torch.randn(2304, 1152) * 0.02,
        }
        for index in range(27):
            prefix = f"visual.blocks.{index}."
            for name in ("norm1", "norm2"):
                state[prefix + name + ".weight"] = torch.ones(1152)
                state[prefix + name + ".bias"] = torch.zeros(1152)
            state[prefix + "attn.qkv.weight"] = torch.randn(3 * 1152, 1152) * 0.02
            state[prefix + "attn.qkv.bias"] = torch.zeros(3 * 1152)
            state[prefix + "attn.proj.weight"] = torch.randn(1152, 1152) * 0.02
            state[prefix + "attn.proj.bias"] = torch.zeros(1152)
            state[prefix + "mlp.linear_fc1.weight"] = torch.randn(4304, 1152) * 0.02
            state[prefix + "mlp.linear_fc1.bias"] = torch.zeros(4304)
            state[prefix + "mlp.linear_fc2.weight"] = torch.randn(1152, 4304) * 0.02
            state[prefix + "mlp.linear_fc2.bias"] = torch.zeros(1152)
        state["visual.merger.norm.weight"] = torch.ones(1152)
        state["visual.merger.norm.bias"] = torch.zeros(1152)
        state["visual.merger.linear_fc1.weight"] = torch.randn(4608, 4608) * 0.02
        state["visual.merger.linear_fc1.bias"] = torch.zeros(4608)
        state["visual.merger.linear_fc2.weight"] = torch.randn(5120, 4608) * 0.02
        state["visual.merger.linear_fc2.bias"] = torch.zeros(5120)
        for slot in range(3):
            prefix = f"visual.deepstack_merger_list.{slot}."
            state[prefix + "norm.weight"] = torch.ones(4608)
            state[prefix + "norm.bias"] = torch.zeros(4608)
            state[prefix + "linear_fc1.weight"] = torch.randn(4608, 4608) * 0.02
            state[prefix + "linear_fc1.bias"] = torch.zeros(4608)
            state[prefix + "linear_fc2.weight"] = torch.randn(5120, 4608) * 0.02
            state[prefix + "linear_fc2.bias"] = torch.zeros(5120)
        torch.manual_seed(7)
        save_file(state, str(path))
        return path

    def test_tower_runs_and_is_deterministic(self):
        from minimax_h3.vision_encoder import H3VisionEncoder, smart_resize
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = self._write_checkpoint(Path(tmpdir) / "vision.safetensors")
            encoder = H3VisionEncoder(checkpoint, device="cpu", dtype=torch.float32)
            encoder.load("cpu")
            images = [torch.rand(64, 64, 3), torch.rand(96, 64, 3)]
            merged, deepstack, grids = encoder.encode(images)
            self.assertEqual(len(merged), 2)
            self.assertEqual(len(deepstack), 3)
            # 64x64 -> grid (1, 4, 4) -> 4 merged tokens; 96x64 -> (1, 6, 4) -> 6.
            self.assertEqual([int(grid[0, 1]) for grid in grids], [4, 6])
            for index, features in enumerate(merged):
                count = (4 * 4) // 4 if index == 0 else (6 * 4) // 4
                self.assertEqual(tuple(features.shape), (count, 5120))
                self.assertTrue(torch.isfinite(features).all())
                for layer_features in deepstack:
                    self.assertEqual(tuple(layer_features[index].shape), (count, 5120))
            self.assertEqual(smart_resize(64, 64), (64, 64))
            first_again, _, _ = encoder.encode(images[:1])
            torch.testing.assert_close(first_again[0], merged[0])

    def test_smart_resize_respects_the_pixel_budget(self):
        from minimax_h3.vision_encoder import smart_resize
        h, w = smart_resize(4096, 8192)
        self.assertEqual(h % 32, 0)
        self.assertEqual(w % 32, 0)
        self.assertLessEqual(h * w, 12845086)
        small_h, small_w = smart_resize(16, 16)
        self.assertEqual((small_h, small_w), (64, 64))  # lifted to the min_pixels budget
        self.assertGreaterEqual(small_h * small_w, 3136)


class VideoEncodeTests(unittest.TestCase):
    """The video VAE encoder: causal convs, the CNN encoder and encode()."""

    def test_causal_conv_keeps_the_current_tap(self):
        from minimax_h3.video_vae import CausalConv3d
        # A 3x3 spatial kernel that only fires on its centre tap reflects away
        # at the borders and passes the interior through, for both the causal
        # (T > 1) and single-frame (T == 1) paths.
        weight = torch.zeros(2, 2, 3, 3, 3)
        weight[:, :, 2, 1, 1] = torch.eye(2)
        conv = CausalConv3d({"weight": weight, "bias": torch.zeros(2)}, "")
        frames = torch.randn(1, 2, 3, 6, 6)
        torch.testing.assert_close(conv(frames), frames)
        torch.testing.assert_close(conv(frames[:, :, :1]), frames[:, :, :1])

    def test_encoder_packs_a_single_frame(self):
        from minimax_h3.video_vae import EncoderFCN3D
        state = {}
        widths = [128, 128, 256, 256, 256, 512, 512, 512, 512, 512, 1024, 1024, 1024]
        state["conv_in.weight"] = torch.randn(128, 3, 3, 3, 3) * 0.02
        state["conv_in.bias"] = torch.zeros(128)
        levels = [(128, 128), (128, 256), (256, 256), (256, 512), (512, 512), (512, 1024)]
        for level, (in_channels, out_channels) in enumerate(levels):
            for block in range(2):
                prefix = f"down.{level}.block.{block}."
                block_in = in_channels if block == 0 else out_channels
                for name, norm_width in (("norm1", block_in), ("norm2", out_channels)):
                    state[prefix + name + ".weight"] = torch.randn(norm_width) + 1
                    state[prefix + name + ".bias"] = torch.randn(norm_width) * 0.1
                state[prefix + "conv1.weight"] = torch.randn(out_channels, block_in, 3, 3, 3) * 0.02
                state[prefix + "conv1.bias"] = torch.zeros(out_channels)
                state[prefix + "conv2.weight"] = torch.randn(out_channels, out_channels, 3, 3, 3) * 0.02
                state[prefix + "conv2.bias"] = torch.zeros(out_channels)
                if block_in != out_channels:
                    state[prefix + "nin_shortcut.weight"] = torch.randn(out_channels, block_in, 1, 1, 1) * 0.02
                    state[prefix + "nin_shortcut.bias"] = torch.zeros(out_channels)
            if level < 4:
                downsample_out = levels[level + 1][0] if level < 3 else 512
                prefix = f"down.{level}.downsample.conv."
                state[prefix + "weight"] = torch.randn(downsample_out, out_channels, 3, 3, 3) * 0.02
                state[prefix + "bias"] = torch.zeros(downsample_out)
        state["norm_out.weight"] = torch.randn(1024) + 1
        state["norm_out.bias"] = torch.randn(1024) * 0.1
        state["conv_out.weight"] = torch.randn(48, 1024, 3, 3, 3) * 0.02
        state["conv_out.bias"] = torch.zeros(48)
        encoder = EncoderFCN3D(state)
        self.assertEqual(len(state), 0)
        moments = encoder(torch.randn(1, 3, 1, 64, 64))
        self.assertEqual(tuple(moments.shape), (1, 48, 1, 4, 4))

    def test_encode_normalizes_like_the_decoder_inverts(self):
        from minimax_h3.video_vae import H3VideoVAE
        vae = H3VideoVAE.__new__(H3VideoVAE)
        vae.vae_ratio = 16
        vae.device = torch.device("cpu")
        vae.latents_mean = torch.full((24,), 0.5)
        vae.latents_std = torch.full((24,), 2.0)
        vae.pixel_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
        vae.pixel_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
        vae.encoder = lambda pixels: torch.ones(1, 48, 1, 4, 4)
        vae.quant_conv = lambda moments: torch.ones(1, 48, 1, 4, 4)
        pixels = torch.full((1, 1, 64, 64), 0.5).repeat(1, 3, 1, 1).unsqueeze(2)
        latent = vae.encode(pixels)
        self.assertEqual(tuple(latent.shape), (1, 24, 1, 4, 4))
        # mean chunk is 1.0 -> (1 - 0.5) / 2.0
        torch.testing.assert_close(latent, torch.full((1, 24, 1, 4, 4), 0.25))
        # A [H, W, 3] frame is accepted as well.
        frame = torch.rand(32, 48, 3)
        vae.encoder = lambda pixels: torch.ones(1, 48, 1, 2, 3)
        vae.quant_conv = lambda moments: torch.ones(1, 48, 1, 2, 3)
        self.assertEqual(tuple(vae.encode(frame).shape), (1, 24, 1, 2, 3))
        # A checkpoint without encoder weights refuses to encode.
        without = H3VideoVAE.__new__(H3VideoVAE)
        without.encoder = None
        without.quant_conv = None
        with self.assertRaises(RuntimeError):
            without.encode(pixels)


class Fl2vaPipelineTests(unittest.TestCase):
    """The pipeline stages: keyframes, conditioning, payload and workflow gating."""

    def _components(self):
        class Encoder(nn.Module):
            """A Qwen stand-in that grows the presentation for every image."""

            def __init__(self):
                super().__init__()
                self.loaded = False
                self.seen_images = None

            def load(self, device):
                self.loaded = True

            def unload(self):
                self.loaded = False

            def encode(self, prompt, images=None):
                self.seen_images = images
                per_image = 9  # "<Picture i>: " (3) + vision block (6)
                tokens = 6 + per_image * len(images or [])
                tags = torch.ones(tokens, dtype=torch.long)
                if images:
                    tags[3 : 3 + per_image * len(images)] = 0
                return {
                    "embeddings": torch.arange(tokens * 8, dtype=torch.float32).reshape(1, tokens, 8),
                    "token_tags": tags,
                    "layers_executed": 50,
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

            def encode(self, pixels):
                if pixels.ndim == 3 and pixels.shape[-1] == 3:
                    height, width = pixels.shape[0], pixels.shape[1]
                else:
                    height, width = pixels.shape[-2], pixels.shape[-1]
                return torch.zeros(1, 24, 1, height // 16, width // 16)

            def forward(self, z):
                return torch.zeros(1, 3, 4, z.shape[-2] * 16, z.shape[-1] * 16)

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

        class Transformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Identity() for _ in range(2)])
                self.global_device = torch.device("cpu")
                self.keyframes_seen = None

            def load(self, device):
                self.global_device = torch.device(device)
                return self

            def unload(self):
                pass

            def prepare_conditioning(self, conditioning):
                return conditioning

            def denoise(self, video, audio, sigma, conditioning, residency, *, prefetch=True, keyframes=None):
                self.keyframes_seen = keyframes
                return torch.zeros_like(video), torch.zeros_like(audio)

            @property
            def audio_scale(self):
                return 4.0

            def checkpoint_report(self):
                return {}

        return {
            "text_encoder": Encoder(),
            "video_vae": VideoVAE(),
            "audio_vae": AudioVAE(),
            "transformer": Transformer(),
            "video_scheduler": BetaScheduler.from_recipe(steps=2),
            "audio_scheduler": BetaScheduler.from_recipe(steps=2, video_shift=3.0),
        }

    def test_t2va_run_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = H3RunConfig(length=5, steps=2)
            pipeline = H3Pipeline(
                components=self._components(), config=config, device="cpu", output_dir=tmpdir
            )
            self.assertEqual(pipeline.workflow.name, "t2va")
            with self.assertRaises(ValueError):
                pipeline.run(first_frame=torch.zeros(8, 8, 3))
            conditioning_path = Path(tmpdir) / "t2va-cond.npz"
            conditioning = pipeline.encode_conditioning("hi", save_to=conditioning_path)
            self.assertIsNone(conditioning.payload.get("keyframes"))
            result = pipeline.run(
                output_path=Path(tmpdir) / "t2va.mp4", conditioning_file=conditioning_path
            )
            self.assertTrue(result["output_path"].is_file())
            self.assertIsNone(result["keyframes"])

    def test_fl2va_runs_with_one_and_two_keyframes(self):
        first = torch.rand(64, 96, 3)
        last = torch.rand(64, 96, 3)
        for frames in ((first, None), (first, last), (None, last)):
            with tempfile.TemporaryDirectory() as tmpdir:
                config = H3RunConfig(length=5, steps=2)
                pipeline = H3FL2VAPipeline(
                    components=self._components(), config=config, device="cpu", output_dir=tmpdir
                )
                keyframes = pipeline.encode_keyframes(frames[0], frames[1])
                self.assertEqual(
                    [k.anchor for k in keyframes],
                    ["first"] * (frames[0] is not None) + ["last"] * (frames[1] is not None),
                )
                for keyframe in keyframes:
                    self.assertEqual(tuple(keyframe.image.shape), (256, 256, 3))
                    self.assertEqual(tuple(keyframe.latent.shape), (1, 24, 1, 16, 16))
                    self.assertFalse(pipeline.component("video_vae").loaded)
                # 5 frames -> the last frame index is 4.
                self.assertEqual(keyframes[-1].resolved_frame_index, 0 if frames[1] is None else 4)
                result = pipeline.run(
                    first_frame=frames[0],
                    last_frame=frames[1],
                    output_path=Path(tmpdir) / "fl2va.mp4",
                    conditioning_file=Path(tmpdir) / "cond.npz",
                )
                self.assertTrue(result["output_path"].is_file())
                # The conditioning boundary carries the anchors and the latents.
                restored = Conditioning.load(Path(tmpdir) / "cond.npz")
                saved = restored.payload["keyframes"]
                self.assertEqual(
                    saved["resolved_frame_indices"], [k.resolved_frame_index for k in keyframes]
                )
                self.assertEqual(len(saved["latents"]), len(keyframes))
                # The stub's tags: 3 text rows before the vision blocks + 3 after.
                self.assertEqual(int(restored.token_tags.sum()), 6)
                # The transformer saw the keyframe conditioning on every step.
                transformer = pipeline.component("transformer")
                self.assertIsNotNone(transformer.keyframes_seen)
                self.assertEqual(
                    [kf.resolved_frame_index for kf in transformer.keyframes_seen.keyframes],
                    [k.resolved_frame_index for k in keyframes],
                )

    def test_fl2va_requires_a_keyframe(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = H3FL2VAPipeline(
                components=self._components(),
                config=H3RunConfig(length=5, steps=2),
                device="cpu",
                output_dir=tmpdir,
            )
            with self.assertRaises(ValueError):
                pipeline.run()

    def test_fl2va_runs_on_the_minimal_32x32_canvas(self):
        # MiniMax canvases are 32-pixel multiples; the smallest one still runs.
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = H3FL2VAPipeline(
                components=self._components(),
                config=H3RunConfig(width=32, height=32, length=5, steps=2),
                device="cpu",
                output_dir=tmpdir,
            )
            keyframes = pipeline.encode_keyframes(torch.rand(64, 64, 3), torch.rand(64, 64, 3))
            self.assertEqual(tuple(keyframes[0].image.shape), (32, 32, 3))
            self.assertEqual(tuple(keyframes[0].latent.shape), (1, 24, 1, 2, 2))
            result = pipeline.run(
                first_frame=torch.rand(64, 64, 3),
                output_path=Path(tmpdir) / "tiny.mp4",
            )
            self.assertTrue(result["output_path"].is_file())

    def test_keyframe_images_are_resized_the_nodes_way(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline = H3FL2VAPipeline(
                components=self._components(),
                config=H3RunConfig(length=5, steps=2),
                device="cpu",
                output_dir=tmpdir,
            )
            # The first keyframe is stretched: any input size lands on the canvas.
            stretched = pipeline.resolve_keyframes(torch.rand(32, 128, 3))[0].image
            self.assertEqual(tuple(stretched.shape), (256, 256, 3))
            # The last keyframe is cover-cropped: a tall frame keeps its middle
            # band (rows 96..159 of a 256-row frame, by common_upscale arithmetic).
            rows = torch.arange(256, dtype=torch.float32) / 255.0
            tall = rows[:, None, None].expand(256, 64, 3).contiguous()
            cropped = pipeline.resolve_keyframes(last_frame=tall)[0].image
            self.assertEqual(tuple(cropped.shape), (256, 256, 3))
            self.assertGreaterEqual(float(cropped.min()), 96.0 / 255.0 - 1e-3)
            self.assertLessEqual(float(cropped.max()), 160.0 / 255.0 + 1e-3)


if __name__ == "__main__":
    unittest.main()
