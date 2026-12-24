"""Nodes that split one MiniMax H3 generation across several GPUs."""
import logging

from typing_extensions import override

import comfy.ldm.minimax.parallel
import comfy.multigpu_split
from comfy_api.latest import ComfyExtension, io


def _max_gpus():
    return io.Int.Input("max_gpus", default=0, min=0, max=64, tooltip="How many GPUs to use, counting the main one. 0 uses every GPU ComfyUI can see.")


class MiniMaxH3MultiGPU(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiGPU",
            display_name="MiniMax H3 Multi-GPU",
            category="advanced/multigpu",
            description="Splits every MiniMax H3 model call across several GPUs, so one generation uses all of them at once. The math is the same as on one GPU.",
            inputs=[io.Model.Input("model"), _max_gpus()],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, max_gpus=0) -> io.NodeOutput:
        return io.NodeOutput(comfy.ldm.minimax.parallel.split_model(model, max_gpus))


class MiniMaxH3MultiGPUCLIP(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiGPUCLIP",
            display_name="MiniMax H3 Multi-GPU Text Encoder",
            category="advanced/multigpu",
            description="Splits the MiniMax H3 text encoder across several GPUs. Helps with long prompts, reference pictures and reference videos.",
            inputs=[io.Clip.Input("clip"), _max_gpus()],
            outputs=[io.Clip.Output()],
        )

    @classmethod
    def execute(cls, clip, max_gpus=0) -> io.NodeOutput:
        if not hasattr(clip.cond_stage_model, "multigpu_split"):
            logging.warning("MiniMax H3 multi-GPU: this is not the MiniMax H3 text encoder, it runs on one GPU.")
            return io.NodeOutput(clip)
        clip = clip.clone()
        clip.patcher = comfy.multigpu_split.split_patcher(clip.patcher, max_gpus)
        return io.NodeOutput(clip)


class MiniMaxH3MultiGPUVAE(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MiniMaxH3MultiGPUVAE",
            display_name="MiniMax H3 Multi-GPU VAE",
            category="advanced/multigpu",
            description="Shares the tiles the MiniMax H3 video VAE encodes and decodes between several GPUs.",
            inputs=[io.Vae.Input("vae"), _max_gpus()],
            outputs=[io.Vae.Output()],
        )

    @classmethod
    def execute(cls, vae, max_gpus=0) -> io.NodeOutput:
        if not hasattr(vae.first_stage_model, "multigpu_split"):
            logging.warning("MiniMax H3 multi-GPU: this is not the MiniMax H3 video VAE, it runs on one GPU.")
            return io.NodeOutput(vae)
        vae = vae.clone()
        vae.patcher = comfy.multigpu_split.split_patcher(vae.patcher, max_gpus)
        vae.first_stage_model.current_patcher = vae.patcher
        return io.NodeOutput(vae)


class MiniMaxH3MultiGPUExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MiniMaxH3MultiGPU, MiniMaxH3MultiGPUCLIP, MiniMaxH3MultiGPUVAE]


async def comfy_entrypoint() -> MiniMaxH3MultiGPUExtension:
    return MiniMaxH3MultiGPUExtension()
