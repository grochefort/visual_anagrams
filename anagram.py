import torch
from diffusers import PRXPixelPipeline
from PIL import ImageOps

# One (prompt, view) per interpretation. Each view here is its own inverse.
prompts = ["a charcoal sketch of a duck head, showing its profile", "a charcoal sketch of a rabbit head, showing its profile"]
seed, size, steps, guidance_scale = 3, 256, 50, 3.5

# Campfire 
# prompts = ["an oil painting of people at a campfire", "an oil painting of an old man"]
# seed, size, steps, guidance_scale = 0, 256, 50, 5

# Horse
# prompts = ["an oil painting of a horse", "an oil painting of a snowy mountain village"]
# seed, size, steps, guidance_scale = 0, 256, 50, 5

# cat and dog
#prompts = ["an charcoal drawing of a dog", "an charcoal drawing of a cat"]
#seed, size, steps, guidance_scale = 3, 256, 50, 5.0

# Boat
# prompts = ["a water painting of an ocean landscape with a boat at sunset", "a water painting of a women face half visible"]
# seed, size, steps, guidance_scale = 3, 256, 50, 5

# Transformation is a clockwise rotation
views = [(lambda x: x, lambda x: x),
         (lambda x: x.rot90(-1, (-2, -1)), lambda x: x.rot90(1, (-2, -1)))]

# CPU as last resort
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Photoroom is working in the pixel space
pipe = PRXPixelPipeline.from_pretrained("Photoroom/prxpixel-t2i", dtype=torch.bfloat16).to(device)

pos, pos_mask, neg, neg_mask = pipe.encode_prompt(prompts)
pipe.text_encoder = None  # no longer needed, frees memory

def progress(pipe, i, t, kwargs):
    getattr(torch, device).synchronize()  # wait for the GPU, so the step is really done
    print(f"step {i + 1}/{steps}", flush=True)

def apply_views(module, args, kwargs):
    x = kwargs["hidden_states"][:1]  # the uncond and cond copies are identical
    kwargs["hidden_states"] = torch.cat([view(x) for view, _ in views]).repeat(2, 1, 1, 1)
    kwargs["timestep"] = kwargs["timestep"][:1]
    kwargs["encoder_hidden_states"] = torch.cat([neg, pos])
    kwargs["attention_mask"] = torch.cat([neg_mask, pos_mask])
    return args, kwargs

def undo_views_and_average(module, args, out):
    y = out[0].unflatten(0, (2, len(views)))  # (uncond/cond, view, C, H, W)
    return (torch.stack([inverse(y[:, i]) for i, (_, inverse) in enumerate(views)]).mean(0),)


# Add the hook to the model
pipe.transformer.register_forward_pre_hook(apply_views, with_kwargs=True)
pipe.transformer.register_forward_hook(undo_views_and_average)


torch.manual_seed(seed)

image = pipe(
    prompt_embeds=pos[:1], prompt_attention_mask=pos_mask[:1],
    negative_prompt_embeds=neg[:1], negative_prompt_attention_mask=neg_mask[:1],
    height=size, width=size, use_resolution_binning=False,
    num_inference_steps=steps, guidance_scale=guidance_scale,
    generator=torch.Generator("cpu").manual_seed(seed),
    callback_on_step_end=progress,
).images[0]


image.save("anagram.png")
image.rotate(-90).save("anagram_rotated.png")  # PIL: negative = clockwise
