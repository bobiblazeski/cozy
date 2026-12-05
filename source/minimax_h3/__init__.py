"""Imperative MiniMax-H3 engine for the fixed distilled / quantized ComfyUI checkpoints.

The package exposes standalone components (text encoder, transformer, VAEs and
schedulers), checkpoint loaders that register them in a ``ComponentsManager``,
and a thin pipeline that chains the stages. The quantized weights stay packed
and run through ``comfy_kitchen`` kernels; nothing is dequantized at load.
"""

from .config import (
    DEFAULT_MODEL_ROOT,
    H3_PROMPT,
    H3Config,
    H3RunConfig,
    align_frame_count,
    audio_latent_frames,
    diffusion_model_path,
    latent_shapes,
    video_latent_frames,
)
from .quantization import (
    Int8ConvRotLinear,
    NVFP4Linear,
    QuantizedLinear,
    W4A8Linear,
    parse_quant_marker,
)
from .block_store import BlockStore, H3BlockStore, TensorDescriptor
from .residency import BlockResidency
from .tensor_io import (
    load_tensor_bundle,
    save_named_artifact,
    save_tensor_bundle,
)
from .scheduler import (
    BetaScheduler,
    beta_quantile,
    beta_sigma_schedule,
    euler_steps,
    euler_update,
    flow_sigma_grid,
    load_sampling_checkpoint,
    make_initial_noise,
    regularized_beta,
    resume_euler,
    save_latent_artifact,
    save_sampling_checkpoint,
)
from .transformer import (
    H3Transformer,
    Keyframe,
    KeyframeConditioning,
    PackedLayout,
    PackedLayoutBuilder,
    ReferenceBlock,
    ReferenceConditioning,
    build_rope_table,
    pack_audio,
    patchify_video,
    time_shift_sigma,
    unpack_audio,
    unpatchify_video,
    VISUAL_COND_TIMESTEP,
)
from .text_encoder import H3TextEncoder
from .vision_encoder import H3VisionEncoder, process_video_block
from .video_vae import H3VideoVAE, video_temporal_config
from .audio_vae import H3AudioVAE, resample_waveform
from .decode import VideoOutput, create_video, decode_video_tiled, save_video
from .loaders import (
    build_components,
    load_audio_vae,
    load_text_encoder,
    load_transformer,
    load_video_vae,
    quantization_metadata,
)
from .workflows import H3WorkflowSpec, WORKFLOWS, get_workflow
from .pipeline import (
    Conditioning,
    H3FL2VAPipeline,
    H3Pipeline,
    H3ReferenceToVideoPipeline,
    MiniMaxH3ComfyPipeline,
    ResolvedKeyframe,
    ResolvedReference,
    adapt_canvas,
    prepare_keyframe_image,
)

__all__ = [
    "DEFAULT_MODEL_ROOT",
    "H3_PROMPT",
    "H3Config",
    "H3RunConfig",
    "align_frame_count",
    "audio_latent_frames",
    "diffusion_model_path",
    "latent_shapes",
    "video_latent_frames",
    "QuantizedLinear",
    "W4A8Linear",
    "NVFP4Linear",
    "Int8ConvRotLinear",
    "parse_quant_marker",
    "BlockStore",
    "H3BlockStore",
    "TensorDescriptor",
    "BlockResidency",
    "save_tensor_bundle",
    "load_tensor_bundle",
    "save_named_artifact",
    "save_sampling_checkpoint",
    "load_sampling_checkpoint",
    "save_latent_artifact",
    "regularized_beta",
    "beta_quantile",
    "flow_sigma_grid",
    "beta_sigma_schedule",
    "euler_update",
    "euler_steps",
    "resume_euler",
    "make_initial_noise",
    "BetaScheduler",
    "H3Transformer",
    "PackedLayout",
    "PackedLayoutBuilder",
    "ReferenceBlock",
    "ReferenceConditioning",
    "build_rope_table",
    "patchify_video",
    "unpatchify_video",
    "pack_audio",
    "unpack_audio",
    "time_shift_sigma",
    "H3TextEncoder",
    "H3VisionEncoder",
    "process_video_block",
    "H3VideoVAE",
    "video_temporal_config",
    "H3AudioVAE",
    "resample_waveform",
    "VideoOutput",
    "create_video",
    "decode_video_tiled",
    "save_video",
    "quantization_metadata",
    "load_transformer",
    "load_text_encoder",
    "load_video_vae",
    "load_audio_vae",
    "build_components",
    "Conditioning",
    "H3Pipeline",
    "MiniMaxH3ComfyPipeline",
    "H3FL2VAPipeline",
    "H3ReferenceToVideoPipeline",
    "ResolvedKeyframe",
    "ResolvedReference",
    "adapt_canvas",
    "prepare_keyframe_image",
]
