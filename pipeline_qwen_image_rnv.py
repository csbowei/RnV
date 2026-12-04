"""
One-step Qwen-Image-2.1 pipeline for RnV makeup transfer and makeup removal.
"""

from __future__ import annotations

import functools
from pathlib import Path

from accelerate.utils import convert_outputs_to_fp32
from diffusers import QwenImage21Pipeline
from diffusers.loaders import QwenImageLoraLoaderMixin
import numpy as np
from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image
import torch

SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
LORA_TARGET_SUFFIXES = (
    "attn.to_q",
    "attn.to_k",
    "attn.to_v",
    "attn.to_out.0",
    "img_mlp.proj",
    "img_mlp.gate_layer",
    "img_mlp.out",
)


class QwenImage21Pipeline_RnV(QwenImage21Pipeline):
    """Minimal one-step inference pipeline for RnV (sigma = 1 -> 0)."""

    def load_rnv_lora(
        self,
        lora_path: str | Path,
        weight_name: str = "pytorch_lora_weights.safetensors",
        adapter_name: str = "default",
    ):
        local = Path(lora_path).expanduser()
        if local.is_file():
            state = QwenImageLoraLoaderMixin.lora_state_dict(str(local.parent), weight_name=local.name)
        elif local.is_dir():
            state = QwenImageLoraLoaderMixin.lora_state_dict(str(local), weight_name=weight_name)
        else:
            state = QwenImageLoraLoaderMixin.lora_state_dict(str(lora_path), weight_name=weight_name)

        state = state[0] if isinstance(state, tuple) else state
        weights = {k.removeprefix("transformer."): v for k, v in state.items() if k.startswith("transformer.")}
        ranks = {v.shape[0] for k, v in weights.items() if k.endswith("lora_A.weight")}
        if len(ranks) != 1:
            raise ValueError("Expected a uniform-rank RnV LoRA checkpoint.")
        rank = ranks.pop()

        targets = [
            name
            for name, module in self.transformer.named_modules()
            if isinstance(module, torch.nn.Linear) and name.endswith(LORA_TARGET_SUFFIXES)
        ]
        self.transformer.add_adapter(
            LoraConfig(r=rank, lora_alpha=float(rank), target_modules=targets), adapter_name=adapter_name
        )
        for key, param in self.transformer.named_parameters():
            if "lora_" in key:
                param.data = param.data.float()
        expected = get_peft_model_state_dict(self.transformer, adapter_name=adapter_name)
        if set(expected) != set(weights) or any(expected[k].shape != v.shape for k, v in weights.items()):
            raise ValueError("Incompatible RnV LoRA adapter keys or shapes.")
        set_peft_model_state_dict(self.transformer, weights, adapter_name=adapter_name)
        self.set_rnv_adapter(adapter_name)

        device = next(self.transformer.parameters()).device
        dtype = next(p.dtype for n, p in self.transformer.named_parameters() if "lora_" not in n)
        native_forward = getattr(self.transformer, "_rnv_native_forward", self.transformer.forward)
        self.transformer._rnv_native_forward = native_forward
        self.transformer.forward = convert_outputs_to_fp32(
            torch.autocast(
                device.type,
                dtype=dtype if dtype != torch.float32 else torch.bfloat16,
                enabled=dtype != torch.float32,
            )(native_forward)
        )

        # Enable channels_last_3d on Qwen3-VL 3D patch embed and bypass temporal VAE cache for single frames
        proj = self.text_encoder.model.visual.patch_embed.proj
        if isinstance(proj, torch.nn.Conv3d) and not getattr(proj, "_rnv_fast_patch", False):
            orig_proj = proj.forward
            proj.forward = lambda x: orig_proj(x.contiguous(memory_format=torch.channels_last_3d)) if x.ndim == 5 else orig_proj(x)
            proj._rnv_fast_patch = True

        if not getattr(self.vae.decoder, "_rnv_single_frame", False):
            orig_dec = self.vae.decoder.forward

            @functools.wraps(orig_dec)
            def _dec_forward(x, feat_cache=None, feat_idx=None, first_chunk=False):
                if x.ndim == 5 and x.shape[2] == 1 and first_chunk:
                    return orig_dec(x, feat_cache=None, feat_idx=[0], first_chunk=True)
                return orig_dec(x, feat_cache=feat_cache, feat_idx=feat_idx, first_chunk=first_chunk)

            self.vae.decoder.forward = _dec_forward
            self.vae.decoder._rnv_single_frame = True

        for module in (self.transformer, self.vae, self.text_encoder):
            module.eval().requires_grad_(False)

    def set_rnv_adapter(self, adapter_name: str) -> None:
        """Switch active PEFT LoRA adapter on the shared DiT backbone."""
        if hasattr(self.transformer, "set_adapters"):
            self.transformer.set_adapters([adapter_name], weights=[1.0])
        else:
            self.transformer.set_adapter(adapter_name)

    def _encode_image_latent(self, img: Image.Image, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        vae_dtype = next(self.vae.parameters()).dtype
        vae_device = next(self.vae.parameters()).device
        arr = np.array(img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        rgb = torch.from_numpy(np.stack([arr])).permute(0, 3, 1, 2).to(device=device, dtype=dtype)
        rgba = torch.cat([rgb, torch.ones_like(rgb[:, :1])], dim=1).unsqueeze(2).to(vae_device, vae_dtype)
        try:
            latents = self.vae.encode(rgba).latent_dist.mode().squeeze(2)
        finally:
            if hasattr(self.vae, "clear_cache"):
                self.vae.clear_cache()
        shape = (1, self.vae.config.z_dim, 1, 1)
        mean = torch.tensor(self.vae.config.latents_mean, device=latents.device, dtype=latents.dtype).view(shape)
        std = torch.tensor(self.vae.config.latents_std, device=latents.device, dtype=latents.dtype).view(shape)
        return ((latents - mean) / std).to(device=device, dtype=dtype)

    @torch.no_grad()
    def encode_conditions(
        self,
        images: list[Image.Image],
        prompt: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]], tuple[int, ...]]:
        """Encode LoRA-independent Qwen3-VL multimodal features and VAE condition latents."""
        device = next(self.transformer.parameters()).device
        dtype = next(p.dtype for n, p in self.transformer.named_parameters() if "lora_" not in n)
        if not hasattr(self, "_rnv_drop_index"):
            sys_msg = [{"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]}]
            self._rnv_drop_index = len(self.processor.apply_chat_template(sys_msg, tokenize=True, return_dict=False)[0])
            self._rnv_image_token_id = self.processor.tokenizer.encode("<|image_pad|>")[0]

        refs = " ".join(f"<image{i + 1}>{VISION_BLOCK}" for i in range(len(images)))
        chat_text = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{refs}{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        vl_inputs = self.processor(
            text=[chat_text], images=images, padding=True, padding_side="left", return_tensors="pt"
        ).to(device)
        vl_kwargs = {
            "input_ids": vl_inputs.input_ids,
            "attention_mask": vl_inputs.attention_mask,
            "pixel_values": vl_inputs.pixel_values,
            "image_grid_thw": vl_inputs.image_grid_thw,
        }
        if hasattr(vl_inputs, "mm_token_type_ids"):
            vl_kwargs["mm_token_type_ids"] = vl_inputs.mm_token_type_ids

        language_model = getattr(self.text_encoder.model, "language_model", self.text_encoder.model)
        hook = language_model.norm.register_forward_hook(lambda module, args, output: args[0])
        try:
            hidden = self.text_encoder.model(**vl_kwargs, output_hidden_states=False, use_cache=False).last_hidden_state
        finally:
            hook.remove()

        valid = vl_inputs.attention_mask[0].bool()
        prompt_embeds = hidden[0][valid][self._rnv_drop_index :].unsqueeze(0).to(device, dtype)
        slot_mask = (vl_inputs.input_ids[0][valid] == self._rnv_image_token_id)[self._rnv_drop_index :].unsqueeze(0).to(device)
        del vl_inputs, vl_kwargs, hidden, valid

        cond_latents = [self._encode_image_latent(im, device, dtype) for im in images]
        cond_shapes = [(z.shape[2], z.shape[3]) for z in cond_latents]
        cond_shape0 = tuple(cond_latents[0].shape)
        cond_packed = torch.cat([z.flatten(2).transpose(1, 2) for z in cond_latents], dim=1)
        del cond_latents
        return prompt_embeds, slot_mask, cond_packed, cond_shapes, cond_shape0

    @torch.no_grad()
    def __call__(
        self,
        image: Image.Image,
        prompt: str,
        cond: Image.Image | None = None,
        generator: torch.Generator | None = None,
        cond_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[tuple[int, int]], tuple[int, ...]] | None = None,
    ) -> Image.Image:
        device = next(self.transformer.parameters()).device
        dtype = next(p.dtype for n, p in self.transformer.named_parameters() if "lora_" not in n)
        images = [image.convert("RGB")] + ([cond.convert("RGB")] if cond is not None else [])
        for idx, im in enumerate(images):
            w_px, h_px = im.size
            if w_px <= 0 or h_px <= 0 or w_px % 32 != 0 or h_px % 32 != 0:
                raise ValueError(
                    f"Input image {idx} size ({w_px}x{h_px}) must have width and height divisible by 32."
                )

        if cond_state is None:
            prompt_embeds, slot_mask, cond_packed, cond_shapes, cond_shape0 = self.encode_conditions(images, prompt)
        else:
            pe_cpu, mask_cpu, packed_cpu, cond_shapes, cond_shape0 = cond_state
            prompt_embeds = pe_cpu.to(device=device, dtype=dtype)
            slot_mask = mask_cpu.to(device=device)
            cond_packed = packed_cpu.to(device=device, dtype=dtype)

        # Run one-step DiT prediction (sigma = 1 -> 0)
        noise = torch.randn(cond_shape0, device=device, dtype=torch.float32, generator=generator)
        _, c, h, w = noise.shape
        target_tokens = h * w
        hidden_states = torch.cat([cond_packed, noise.to(dtype).flatten(2).transpose(1, 2)], dim=1)
        img_shapes = [[*[(1, ch, cw) for ch, cw in cond_shapes], (1, h, w)]]
        img_mask = torch.cat([slot_mask, slot_mask.new_ones((1, target_tokens // 4))], dim=1)
        sigma = torch.ones((1,), device=device, dtype=dtype)
        del cond_packed

        out = self.transformer(
            hidden_states=hidden_states,
            encoder_hidden_states=prompt_embeds,
            encoder_hidden_states_mask=None,
            timestep=sigma,
            img_shapes=img_shapes,
            img_mask=img_mask,
            return_dict=False,
        )[0]
        velocity = out[:, -target_tokens:].transpose(1, 2).reshape(1, c, h, w)
        pred_latents = noise - velocity.float()
        del prompt_embeds, slot_mask, hidden_states, img_mask, sigma, noise, out, velocity

        # Decode predicted clean latents to RGB image
        vae_dtype = next(self.vae.parameters()).dtype
        z = pred_latents.to(device=next(self.vae.parameters()).device, dtype=vae_dtype)
        del pred_latents
        shape = (1, self.vae.config.z_dim, 1, 1)
        mean = torch.tensor(self.vae.config.latents_mean, device=z.device, dtype=z.dtype).view(shape)
        std = torch.tensor(self.vae.config.latents_std, device=z.device, dtype=z.dtype).view(shape)
        try:
            pixels = self.vae.decode((z * std + mean).unsqueeze(2)).sample.squeeze(2)[:, :3]
        finally:
            if hasattr(self.vae, "clear_cache"):
                self.vae.clear_cache()

        rgb_np = (pixels[0].float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()
        del z, mean, std, pixels
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return Image.fromarray((rgb_np * 255).round().astype(np.uint8), mode="RGB")
