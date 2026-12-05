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
                self.refs_seen = None

            def load(self, device):
                self.global_device = torch.device(device)
                return self

            def unload(self):
                pass

            def prepare_conditioning(self, conditioning):
                return conditioning

            def denoise(self, video, audio, sigma, conditioning, residency, *, prefetch=True, keyframes=None, refs=None):
                self.keyframes_seen = keyframes
                self.refs_seen = refs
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


class ReferenceLayoutTests(unittest.TestCase):
    """The ref2va packed layout: ref rows, cursor arithmetic and pinned masks."""

    def _builder(self):
        from minimax_h3.transformer import PackedLayoutBuilder
        return PackedLayoutBuilder(H3Config())

    def test_reference_image_rows(self):
        from minimax_h3.transformer import ReferenceBlock
        blocks = [ReferenceBlock(kind="image", latent=torch.zeros(1, 24, 1, 16, 16))]
        layout = self._builder().build(
            text_len=125, latent_t=13, latent_h=16, latent_w=16, audio_t=93, refs=blocks
        )
        # 256x256 image ref -> 16x16 latent -> 64 ref_img rows at the cursor.
        self.assertEqual(
            [(s.kind, s.stop - s.start) for s in layout.segments],
            [("text", 125), ("ref_img", 64), ("audio", 186), ("video", 832)],
        )
        ref = layout.segments[1]
        torch.testing.assert_close(
            layout.position_ids[ref.start:ref.stop, 0],
            torch.full((64,), 125.0, dtype=torch.float64),
        )
        # The image's own spatial grid, not the target's.
        frame, _ = __import__("minimax_h3.transformer", fromlist=["_frame_grid"])._frame_grid(16, 16)
        torch.testing.assert_close(layout.position_ids[ref.start:ref.stop, 1:], frame)

    def test_video_block_packs_its_audio_before_its_frames(self):
        from minimax_h3.transformer import ReferenceBlock
        blocks = [
            ReferenceBlock(kind="image", latent=torch.zeros(1, 24, 1, 16, 16)),
            ReferenceBlock(
                kind="video_audio",
                latent=torch.zeros(1, 24, 7, 16, 16),
                audio_latent=torch.zeros(1, 32, 2, 7),
            ),
        ]
        layout = self._builder().build(
            text_len=125, latent_t=13, latent_h=16, latent_w=16, audio_t=93, refs=blocks
        )
        self.assertEqual(
            [(s.kind, s.stop - s.start) for s in layout.segments],
            [("text", 125), ("ref_img", 64), ("ref_audio", 14), ("ref_img", 448),
             ("audio", 186), ("video", 832)],
        )
        # The block's audio rows pack immediately before its video rows, both
        # sharing the cursor origin (text_len + the image block's 1.0 span).
        audio, video = layout.segments[2], layout.segments[3]
        torch.testing.assert_close(
            layout.position_ids[audio.start:audio.stop, 0],
            torch.arange(126, 133, dtype=torch.float64).repeat(2),
        )
        # Each video latent frame's t advances by its FRAME_PER_TOKEN span.
        from minimax_h3.transformer import _video_t_spans
        video_t = layout.position_ids[video.start:video.stop, 0].unique()
        expected = [126.0 + sum(_video_t_spans(k)) for k in range(7)]
        torch.testing.assert_close(video_t, torch.tensor(expected, dtype=torch.float64))
        # The block advances the timeline by max(ref_audio_t, video spans):
        # 7 latent frames span 110/3, which beats the 7 audio frames.
        cursor = 125.0 + 1.0 + max(7.0, float(sum(_video_t_spans(7))))
        audio_segment, video_segment = layout.segment("audio"), layout.segment("video")
        self.assertAlmostEqual(float(layout.position_ids[audio_segment.start, 0]), cursor, places=6)
        self.assertAlmostEqual(float(layout.position_ids[video_segment.start, 0]), cursor, places=6)

    def test_standalone_audio_uses_the_target_w_grid(self):
        from minimax_h3.transformer import ReferenceBlock
        layout = self._builder().build(
            text_len=10, latent_t=2, latent_h=16, latent_w=16, audio_t=4,
            refs=[ReferenceBlock(kind="audio", audio_latent=torch.zeros(1, 32, 2, 3))],
        )
        self.assertEqual(
            [(s.kind, s.stop - s.start) for s in layout.segments],
            [("text", 10), ("ref_audio", 6), ("audio", 8), ("video", 128)],
        )
        # A standalone block's w-grid extremes are the target's (ComfyUI's
        # target_audio_w), while its t advances by ref_audio_t.
        ref_audio = layout.segments[1]
        audio = layout.segments[2]
        torch.testing.assert_close(
            layout.position_ids[ref_audio.start:ref_audio.stop, 0],
            torch.arange(10, 13, dtype=torch.float64).repeat(2),
        )
        self.assertEqual(
            float(layout.position_ids[ref_audio.start, 2]),
            float(layout.position_ids[audio.start, 2]),
        )
        self.assertEqual(
            float(layout.position_ids[ref_audio.start + 3, 2]),
            float(layout.position_ids[audio.start + 4, 2]),
        )
        self.assertAlmostEqual(float(layout.position_ids[audio.start, 0]), 13.0, places=6)

    def test_reference_rows_are_pinned_forever(self):
        from minimax_h3.transformer import ReferenceBlock
        blocks = [ReferenceBlock(kind="image", latent=torch.zeros(1, 24, 1, 16, 16))]
        layout = self._builder().build(
            text_len=10, latent_t=2, latent_h=16, latent_w=16, audio_t=4, refs=blocks
        )
        self.assertIsNotNone(layout.img_update)
        self.assertEqual(int(layout.img_update.sum()), 128)  # target video rows update
        self.assertEqual(int((~layout.img_update).sum()), 64)  # reference rows never do
        self.assertTrue(bool(layout.img_update[:64].eq(False).all()))
        self.assertTrue(bool(layout.img_update[64:].all()))
        self.assertTrue(bool(layout.audio_update.all()))

    def test_keyframes_and_refs_together(self):
        from minimax_h3.transformer import Keyframe, ReferenceBlock
        # AddGuide's shape: keyframe cond rows pack first (anchored past the
        # reference spans), then the reference blocks themselves.
        layout = self._builder().build(
            text_len=50, latent_t=2, latent_h=16, latent_w=16, audio_t=4,
            keyframes=[Keyframe(torch.zeros(1, 24, 1, 16, 16), 0)],
            refs=[ReferenceBlock(kind="image", latent=torch.zeros(1, 24, 1, 16, 16))],
        )
        self.assertEqual(
            [(s.kind, s.stop - s.start) for s in layout.segments],
            [("text", 50), ("cond", 64), ("ref_img", 64), ("audio", 8), ("video", 128)],
        )
        cond = layout.segments[1]
        self.assertAlmostEqual(float(layout.position_ids[cond.start, 0]), 51.0, places=6)

    def test_reference_payload_roundtrip(self):
        from minimax_h3.transformer import ReferenceBlock, ReferenceConditioning
        blocks = [
            ReferenceBlock(kind="image", latent=torch.zeros(1, 24, 1, 8, 8)),
            ReferenceBlock(
                kind="video_audio",
                latent=torch.zeros(1, 24, 3, 8, 8),
                audio_latent=torch.zeros(1, 32, 2, 5),
            ),
            ReferenceBlock(kind="audio", audio_latent=torch.zeros(1, 32, 2, 4)),
        ]
        original = ReferenceConditioning(
            blocks, token_tags=torch.ones(9, dtype=torch.long), seed=4321
        )
        restored = ReferenceConditioning.from_payload(original.to_payload(), torch.ones(9, dtype=torch.long))
        self.assertEqual([b.kind for b in restored.blocks], ["image", "video_audio", "audio"])
        self.assertEqual(len(restored.video_latents), 2)
        self.assertEqual(len(restored.audio_latents), 2)
        self.assertEqual(restored.seed, 4321)
        self.assertEqual(restored.visual_cond_noise_aug, 0.999)
        self.assertEqual(restored.audio_cond_noise_aug, 1.0)
        torch.testing.assert_close(restored.blocks[0].latent, blocks[0].latent)


class ReferenceConditioningTests(unittest.TestCase):
    """The denoise payload: reference rows are pinned and seed-reproducible."""

    def test_condition_rows_are_noise_augmented_and_reproducible(self):
        from minimax_h3.transformer import _condition_audio_rows, _condition_video_rows
        latent = torch.randn(1, 24, 1, 16, 16)
        first = _condition_video_rows([latent], 0.999, 99, torch.device("cpu"))
        same = _condition_video_rows([latent], 0.999, 99, torch.device("cpu"))
        other = _condition_video_rows([latent], 0.999, 100, torch.device("cpu"))
        self.assertEqual(tuple(first.shape), (64, 96))
        torch.testing.assert_close(first, same)
        self.assertFalse(torch.allclose(first, other))
        # Audio conditions pin at 1.0: the rows are the pure normalized latent.
        audio = torch.randn(1, 32, 2, 4)
        rows = _condition_audio_rows([audio], 1.0, 7, torch.device("cpu"))
        torch.testing.assert_close(rows, __import__("minimax_h3").pack_audio(audio))

    def test_embedded_rows_fill_the_reference_rows(self):
        from minimax_h3.transformer import (
            H3Transformer,
            PackedLayoutBuilder,
            ReferenceBlock,
            ReferenceConditioning,
        )
        model = H3Transformer.__new__(H3Transformer)
        model.config = H3Config()
        torch.manual_seed(13)
        model.video_patch_proj = lambda rows: rows @ torch.randn(96, model.config.hidden_size)
        model.audio_patch_proj = lambda rows: rows @ torch.randn(32, model.config.hidden_size)
        layout = PackedLayoutBuilder(model.config).build(
            text_len=42, latent_t=2, latent_h=16, latent_w=16, audio_t=4,
            refs=[ReferenceBlock(kind="image", latent=torch.zeros(1, 24, 1, 16, 16))],
        )
        context = torch.zeros(1, 42, model.config.hidden_size)
        video = torch.randn(1, 24, 2, 16, 16)
        audio = torch.randn(1, 32, 2, 4)
        refs = ReferenceConditioning(
            [ReferenceBlock(kind="image", latent=torch.randn(1, 24, 1, 16, 16))]
        )
        hidden = model._embed(video, audio, context, layout, None, refs)
        self.assertEqual(hidden.shape, (layout.sequence_length, model.config.hidden_size))
        ref = layout.segment("ref_img")
        video_segment = layout.segment("video")
        self.assertFalse(torch.allclose(
            hidden[ref.start:ref.stop], hidden[video_segment.start : video_segment.start + 64]
        ))
        self.assertTrue(torch.isfinite(hidden).all())


class RefPresentationTests(unittest.TestCase):
    """The ref2va presentation: token ids, tags, spans and ordering."""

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

    def test_ref_presentation_structure(self):
        image_grid = torch.tensor([[1, 4, 4]])  # 4 image tokens
        encoder = self._encoder([image_grid], tokens=4)
        ref_items = [
            {"type": "image", "data": torch.zeros(64, 64, 3)},
            {"type": "audio"},
        ]
        presentation = encoder.build_ref_presentation("a fox", ref_items)
        ids = presentation["input_ids"].tolist()
        tags = presentation["token_tags"].tolist()
        label = self.tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
        audio_label = self.tokenizer("<Audio 1>: ", add_special_tokens=False)["input_ids"]
        prompt_ids = self.tokenizer("a fox", add_special_tokens=False)["input_ids"]
        self.assertEqual(ids[: len(label)], label)
        self.assertEqual(ids[len(label)], 151652)  # <|vision_start|>
        self.assertEqual(ids[len(label) + 1 : len(label) + 5], [151655] * 4)
        self.assertEqual(ids[len(label) + 5], 151653)  # <|vision_end|>
        self.assertEqual(ids[len(label) + 6 : len(label) + 6 + len(audio_label)], audio_label)
        self.assertEqual(ids[-len(prompt_ids) :], prompt_ids)
        self.assertEqual(tags[: len(label)], [1] * len(label))
        self.assertEqual(tags[len(label) : len(label) + 6], [0] * 6)
        self.assertEqual(int(sum(1 - t for t in tags)), 6)  # only the vision rows are tag 0
        span = presentation["spans"][0]
        self.assertEqual(span, (len(label) + 1, 4))
        self.assertEqual(len(presentation["grids"]), 1)
        self.assertEqual(presentation["workflow"], "ref2va")

    def test_video_block_timestamps_and_repeat_padding(self):
        grids = [torch.tensor([[1, 4, 4]])] * 2  # one grid per 2-frame block
        encoder = self._encoder(grids, tokens=4)
        frames = torch.rand(3, 64, 64, 3)  # odd: repeat-pad to 4 -> 2 blocks
        ref_items = [{"type": "video", "data": frames, "timestamps": [0.0, 0.5, 1.0]}]
        presentation = encoder.build_ref_presentation("hi", ref_items)
        decoded = self.tokenizer.decode(presentation["input_ids"].tolist())
        self.assertIn("<Video 1>: ", decoded)
        # Block midpoints: (0.0 + 0.5) / 2 = 0.25 -> "<0.2 seconds>" and (1.0 + 1.0) / 2.
        self.assertIn("<0.2 seconds>", decoded)
        self.assertIn("<1.0 seconds>", decoded)
        self.assertEqual(len(presentation["spans"]), 2)
        self.assertEqual(len(presentation["grids"]), 2)
        # Every vision block's pads carry the video tag; the labels do not.
        tags = presentation["token_tags"].tolist()
        self.assertEqual(int(sum(1 - t for t in tags)), 2 * (4 + 2))

    def test_mixed_reference_order(self):
        grids = [torch.tensor([[1, 4, 4]])] * 4
        encoder = self._encoder(grids, tokens=4)
        ref_items = [
            {"type": "image", "data": torch.zeros(64, 64, 3)},
            {"type": "audio"},  # the soundtrack's label, before its <Video k>
            {"type": "video", "data": torch.rand(2, 64, 64, 3), "timestamps": [0.0, 0.5]},
            {"type": "audio"},  # a standalone reference audio
        ]
        presentation = encoder.build_ref_presentation("hi", ref_items)
        decoded = self.tokenizer.decode(presentation["input_ids"].tolist())
        positions = [
            decoded.index("<Picture 1>: "),
            decoded.index("<Audio 1>: "),
            decoded.index("<Video 1>: "),
            decoded.index("<Audio 2>: "),
        ]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(len(presentation["spans"]), 2)  # image + one video block


class VideoClipEncodeTests(unittest.TestCase):
    """The video VAE's clip encode path: chunking and the token drop."""

    def test_clip_is_chunked_and_token_dropped(self):
        from minimax_h3.video_vae import H3VideoVAE
        vae = H3VideoVAE.__new__(H3VideoVAE)
        vae.vae_ratio = 16
        vae.clip_length = 17
        vae.token_drop = 3
        for name, value in video_temporal_config(17, 3, 4).items():
            setattr(vae, name, value)
        vae.device = torch.device("cpu")
        vae.latents_mean = torch.zeros(24)
        vae.latents_std = torch.ones(24)
        seen = []
        def fake_encode(pixels):
            seen.append(pixels.shape[2])
            return torch.zeros(1, 48, 5, 4, 4)  # one chunk -> 5 latent frames
        vae.encoder = lambda pixels: torch.zeros(1, 48, 1, 4, 4)
        vae.quant_conv = lambda moments: moments
        vae._adaptive_encode = fake_encode
        vae._normalize_pixels = lambda pixels: pixels
        latent = vae.encode(torch.rand(22, 64, 64, 3))
        # 22 frames -> chunks of 17 (the second padded back to 17), latents
        # concatenated (5 + 5) and the trailing token_drop=3 dropped.
        self.assertEqual(seen, [17, 17])
        self.assertEqual(tuple(latent.shape), (1, 24, 7, 4, 4))
        # A single frame still takes the still path (one latent frame).
        still = vae.encode(torch.rand(64, 64, 3))
        self.assertEqual(tuple(still.shape), (1, 24, 1, 4, 4))


class AudioEncodeTests(unittest.TestCase):
    """The audio VAE encoder: shapes, padding math and the resampler."""

    # The encoder's strides must multiply to hop_length (800 in the shipped
    # configuration), exactly like the decoder's rates do.
    RATES = (5, 5, 2, 2, 2, 2, 2)

    def _tiny_vae(self):
        vae = H3AudioVAE(
            latent_dim=16,
            decoder_dim=32,
            decoder_rates=self.RATES,
            encoder_dim=4,
            encoder_rates=self.RATES,
            vae_latent_channels=32,
            sample_rate=32000,
            device="cpu",
        )
        with torch.no_grad():
            for parameter in vae.parameters():
                parameter.normal_(0.0, 0.02)
            vae.latents_mean.zero_()
            vae.latents_std.fill_(1.0)
        return vae

    def test_encode_shapes_and_padding(self):
        vae = self._tiny_vae()
        self.assertEqual(vae.hop_length, 800)
        self.assertEqual(vae.latents_per_second, 40)
        wave = torch.randn(1, 2, 1601)
        latent = vae.encode(wave)
        # T = ceil(L / hop_length): 1601 -> 3 latent frames.
        self.assertEqual(tuple(latent.shape), (1, 32, 2, 3))
        self.assertTrue(torch.isfinite(latent).all())
        # A multiple of the hop length pads to nothing extra: 1.0 s -> 40.
        self.assertEqual(tuple(vae.encode(torch.randn(1, 2, 32000)).shape), (1, 32, 2, 40))
        with self.assertRaises(ValueError):
            vae.encode(torch.randn(2, 800))

    def test_encode_normalizes_like_the_decoder_inverts(self):
        vae = H3AudioVAE.__new__(H3AudioVAE)
        vae.device = torch.device("cpu")
        vae.hop_length = 800
        vae.latents_mean = torch.full((32,), 0.5)
        vae.latents_std = torch.full((32,), 2.0)
        vae.encoder = lambda x: torch.full((1, 32, 2), 0.25)
        vae.pre_block = lambda x: x
        vae.mean_proj = lambda x: x
        wave = torch.full((1, 1, 1600), 0.25)
        latent = vae.encode(wave)
        torch.testing.assert_close(latent, torch.full((1, 32, 1, 2), (0.25 - 0.5) / 2.0))

    def test_resample_waveform_lengths(self):
        from minimax_h3.audio_vae import resample_waveform
        wave = torch.randn(1, 2, 32000)
        same = resample_waveform(wave, 32000, 32000)
        self.assertIs(same, wave)
        resampled = resample_waveform(wave, 44100, 32000)
        # TorchAudio's float32 target-length arithmetic: ceil(320 * 32000 / 441).
        self.assertEqual(tuple(resampled.shape), (1, 2, 23220))
        with self.assertRaises(ValueError):
            resample_waveform(wave, 0, 32000)
        with self.assertRaises(TypeError):
            resample_waveform(torch.zeros(1, 2, 16, dtype=torch.long), 44100, 32000)


class Ref2vaPipelineTests(unittest.TestCase):
    """The pipeline stages: references, conditioning, payload and workflow gating."""

    def _components(self):
        class Encoder(nn.Module):
            """A Qwen stand-in that grows the presentation for every reference."""

            def __init__(self):
                super().__init__()
                self.loaded = False
                self.seen_ref_items = None

            def load(self, device):
                self.loaded = True

            def unload(self):
                self.loaded = False

            def encode(self, prompt, images=None, ref_items=None):
                self.seen_ref_items = ref_items
                per_item = {"image": 9, "audio": 3, "video": 12}
                vision_rows = {"image": 6, "video": 7}
                tokens = 6
                tags = [1] * 6
                for item in ref_items or ():
                    size = per_item[item["type"]]
                    tokens += size
                    tags += [0] * vision_rows.get(item["type"], 0) + [1] * (size - vision_rows.get(item["type"], 0))
                return {
                    "embeddings": torch.arange(tokens * 8, dtype=torch.float32).reshape(1, tokens, 8),
                    "token_tags": torch.tensor(tags, dtype=torch.long),
                    "workflow": "ref2va" if ref_items else "t2va",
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
                    return torch.zeros(1, 24, 1, height // 16, width // 16)
                frames, height, width = pixels.shape[0], pixels.shape[1], pixels.shape[2]
                latent_t = 2 if frames <= 5 else ((frames - 5) // 17) * 5 + 2
                return torch.zeros(1, 24, latent_t, height // 16, width // 16)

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

            def encode(self, waveform):
                import math

                return torch.zeros(1, 32, 2, math.ceil(waveform.shape[-1] / 800))

            def forward(self, z):
                return torch.zeros(1, 2, 800)

        class Transformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Identity() for _ in range(2)])
                self.global_device = torch.device("cpu")
                self.keyframes_seen = None
                self.refs_seen = None

            def load(self, device):
                self.global_device = torch.device(device)
                return self

            def unload(self):
                pass

            def prepare_conditioning(self, conditioning):
                return conditioning

            def denoise(self, video, audio, sigma, conditioning, residency, *, prefetch=True, keyframes=None, refs=None):
                self.keyframes_seen = keyframes
                self.refs_seen = refs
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

    def _pipeline(self, tmpdir, workflow="ref2va", **config):
        components = self._components()
        config.setdefault("length", 5)
        pipeline = H3Pipeline(
            components=components,
            config=H3RunConfig(steps=2, **config),
            device="cpu",
            output_dir=tmpdir,
            workflow=workflow,
        )
        return pipeline, components

    def test_ref2va_runs_with_an_image_reference(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline, components = self._pipeline(tmpdir)
            self.assertEqual(pipeline.workflow.name, "ref2va")
            self.assertEqual(pipeline.status()["workflow"], "ref2va")
            references = pipeline.encode_references(ref_images=[torch.rand(512, 512, 3)])
            self.assertEqual([r.kind for r in references], ["image"])
            # "match" scales the image down to the canvas's pixel area, 32-rounded.
            self.assertEqual(references[0].geometry["size"], (256, 256))
            self.assertEqual(tuple(references[0].block.latent.shape), (1, 24, 1, 16, 16))
            result = pipeline.run(
                ref_images=[torch.rand(512, 512, 3)],
                output_path=Path(tmpdir) / "ref2va.mp4",
                conditioning_file=Path(tmpdir) / "cond.npz",
            )
            self.assertTrue(result["output_path"].is_file())
            transformer = pipeline.component("transformer")
            seen = transformer.refs_seen
            self.assertIsNotNone(seen)
            self.assertEqual([b.kind for b in seen.blocks], ["image"])
            self.assertEqual(seen.visual_cond_noise_aug, 0.999)
            self.assertEqual(seen.audio_cond_noise_aug, 1.0)
            # The presentation grew the image's vision block and its tags.
            encoder = pipeline.component("text_encoder")
            self.assertEqual([item["type"] for item in encoder.seen_ref_items], ["image"])
            self.assertEqual(int(encoder.seen_ref_items[0]["data"].shape[0]), 256)

    def test_ref2va_runs_with_a_video_clip_and_soundtrack(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # A target longer than the clip (124 frames) keeps the clip whole.
            pipeline, _ = self._pipeline(tmpdir, length=124)
            clip = torch.rand(22, 64, 64, 3)
            soundtrack = {"waveform": torch.randn(1, 2, 32000), "sample_rate": 32000}
            references = pipeline.encode_references(
                ref_videos=[clip], ref_video_audios=[soundtrack]
            )
            # The soundtrack's <Audio j> label precedes its <Video k>.
            self.assertEqual([r.kind for r in references], ["audio", "video"])
            video_geometry = references[1].geometry
            self.assertEqual(video_geometry["canvas"], (64, 64))  # a small clip keeps its size
            self.assertEqual(video_geometry["frames"], 22)
            self.assertEqual(video_geometry["qwen_frames"], 2)  # 22 frames at 2 fps
            block = references[1].block
            self.assertEqual(block.kind, "video_audio")
            self.assertEqual(block.latent_t, 7)  # (22-5)//17*5+2
            self.assertEqual(block.ref_audio_t, 40)  # 32000 samples at 40 latents/s
            self.assertEqual(tuple(block.audio_latent.shape), (1, 32, 2, 40))
            result = pipeline.run(
                ref_videos=[clip], ref_video_audios=[soundtrack],
                output_path=Path(tmpdir) / "ref2va.mp4",
            )
            self.assertTrue(result["output_path"].is_file())
            seen = pipeline.component("transformer").refs_seen
            self.assertEqual([b.kind for b in seen.blocks], ["video_audio"])
            # The soundtrack audio rides in the video block, not its own.
            self.assertEqual(len(seen.audio_latents), 1)

    def test_ref2va_runs_with_standalone_audio_and_resamples(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline, _ = self._pipeline(tmpdir)
            # 44.1 kHz reference audio is resampled to the VAE's 32 kHz.
            audio = {"waveform": torch.randn(1, 2, 44100), "sample_rate": 44100}
            references = pipeline.encode_references(ref_audios=[audio])
            self.assertEqual([r.kind for r in references], ["audio"])
            self.assertEqual(references[0].geometry["ref_audio_t"], 40)
            self.assertEqual(tuple(references[0].block.audio_latent.shape), (1, 32, 2, 40))
            result = pipeline.run(ref_audios=[audio], output_path=Path(tmpdir) / "ref2va.mp4")
            self.assertTrue(result["output_path"].is_file())

    def test_text_only_references_condition_the_presentation_only(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline, components = self._pipeline(tmpdir)
            # Without encoder-capable VAEs the references have no DiT blocks.
            components["video_vae"].encode = None
            components["audio_vae"].encode = None
            references = pipeline.encode_references(
                ref_images=[torch.rand(64, 64, 3)],
                ref_audios=[{"waveform": torch.randn(1, 2, 800), "sample_rate": 32000}],
            )
            self.assertTrue(all(reference.block is None for reference in references))
            result = pipeline.run(
                ref_images=[torch.rand(64, 64, 3)],
                output_path=Path(tmpdir) / "ref2va.mp4",
                conditioning_file=Path(tmpdir) / "cond.npz",
            )
            self.assertTrue(result["output_path"].is_file())
            self.assertIsNone(pipeline.component("transformer").refs_seen)

    def test_reference_image_sizing_match_and_max(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline, _ = self._pipeline(tmpdir)
            match = pipeline.encode_references(ref_images=[torch.rand(512, 512, 3)])
            self.assertEqual(match[0].geometry["size"], (256, 256))  # down-only to the canvas area
            big = pipeline.encode_references(
                ref_images=[torch.rand(1024, 2048, 3)], ref_image_size="max"
            )
            # "max": a 2048-short-edge image already fits, so it keeps its own size.
            self.assertEqual(big[0].geometry["size"], (2048, 1024))
            # A small image is never upscaled.
            small = pipeline.encode_references(ref_images=[torch.rand(32, 32, 3)])
            self.assertEqual(small[0].geometry["size"], (32, 32))
            with self.assertRaises(ValueError):
                pipeline.encode_references(ref_images=[torch.rand(8, 8, 3)], ref_image_size="wide")

    def test_reference_video_canvas_and_frame_cropping(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            long_run, _ = self._pipeline(tmpdir, length=124)
            from minimax_h3.pipeline import adapt_canvas
            # A source smaller than the adapted 768-short-edge canvas keeps
            # its own (32-multiple) size.
            small = long_run.encode_references(ref_videos=[torch.rand(22, 400, 1600, 3)])
            self.assertEqual(small[0].geometry["canvas"], (1600, 384))
            # A source larger than the area-capped canvas lands on the
            # adapted one (768 short edge, 768*1344 cap).
            wide = long_run.encode_references(ref_videos=[torch.rand(22, 4000, 8000, 3)])
            self.assertEqual(wide[0].geometry["canvas"], adapt_canvas(8000, 4000))
            # A longer clip is capped at the target frame count (124) and kept
            # whole (124 is already 17k+5).
            capped = long_run.encode_references(ref_videos=[torch.rand(200, 64, 64, 3)])
            self.assertEqual(capped[0].geometry["frames"], 124)
            # A 39-frame clip on a 5-frame target is cropped to 5 frames.
            with tempfile.TemporaryDirectory() as other:
                tiny, _ = self._pipeline(other)
                cropped = tiny.encode_references(ref_videos=[torch.rand(39, 64, 64, 3)])
                self.assertEqual(cropped[0].geometry["frames"], 5)
            # Fewer than 5 frames is an error, like the node.
            with self.assertRaises(ValueError):
                long_run.encode_references(ref_videos=[torch.rand(3, 64, 64, 3)])

    def test_ref2va_rejects_keyframes_and_other_workflows_reject_references(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline, _ = self._pipeline(tmpdir)
            with self.assertRaises(ValueError):
                pipeline.run(ref_images=[torch.rand(8, 8, 3)], first_frame=torch.rand(8, 8, 3))
            with self.assertRaises(ValueError):
                pipeline.run(ref_images=[torch.rand(8, 8, 3)], last_frame=torch.rand(8, 8, 3))
            t2va, _ = self._pipeline(tmpdir, workflow="t2va")
            with self.assertRaises(ValueError):
                t2va.run(ref_images=[torch.rand(8, 8, 3)])

    def test_reference_conditioning_boundary_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pipeline, _ = self._pipeline(tmpdir)
            references = pipeline.encode_references(ref_images=[torch.rand(64, 64, 3)])
            conditioning_path = Path(tmpdir) / "refs-cond.npz"
            conditioning = pipeline.encode_conditioning(
                "a red fox", refs=references, save_to=conditioning_path
            )
            self.assertIn("refs", conditioning.payload)
            self.assertEqual(len(conditioning.payload["refs"]["blocks"]), 1)
            restored = Conditioning.load(conditioning_path)
            rebuilt = pipeline._refs_from_conditioning(restored)
            self.assertEqual([r.kind for r in rebuilt], ["image"])
            self.assertEqual(tuple(rebuilt[0].block.latent.shape), (1, 24, 1, 4, 4))
            # A frame-less request may resume straight from the saved boundary.
            result = pipeline.run(
                output_path=Path(tmpdir) / "resumed.mp4", conditioning_file=conditioning_path
            )
            self.assertTrue(result["output_path"].is_file())
            seen = pipeline.component("transformer").refs_seen
            self.assertEqual([b.kind for b in seen.blocks], ["image"])


if __name__ == "__main__":
    unittest.main()
