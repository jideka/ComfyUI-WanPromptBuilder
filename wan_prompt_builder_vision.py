import requests
import json
import os
import base64
import numpy as np

CAMERA_MOVES = [
    "free",
    "slow push in",
    "slow pull out",
    "orbit left",
    "orbit right",
    "crane up",
    "crane down",
    "static",
    "handheld shake",
]

LIGHTING_MOODS = [
    "none",
    "dramatic",
    "golden hour",
    "overcast",
    "neon",
    "studio",
    "moonlight",
    "harsh sunlight",
]

DEFAULT_NEGATIVE = (
    "blurry, static camera, low quality, watermark, text, "
    "deformed, artifacts, flickering, overexposed"
)

INTENSITY_DESCRIPTIONS = {
    1: "almost no movement — micro-motions only, like breathing, a slight sway, leaves trembling. The scene feels frozen in time.",
    2: "slow and deliberate — gentle, unhurried motion. The subject moves with calm intention, nothing rushed.",
    3: "steady and clear — moderate, purposeful movement. The subject is clearly active but controlled.",
    4: "energetic and driven — strong, dynamic motion. The subject is fully engaged, moving with power and intent.",
    5: "peak intensity — maximum kinetic energy, full force. Every movement is at its limit, the scene pulses with raw energy.",
}

BASE_SYSTEM_PROMPT = """You are an expert at writing video generation prompts for the WAN 2.2 model.
{context_line}
Generate exactly 3 prompts for 3 consecutive video segments of ~7 seconds each.
The segments must feel like one continuous scene — same subject, same environment, fluid progression.

CRITICAL rules for WAN 2.2 — the model is sensitive to complexity:
- Each prompt describes ONE single frozen moment, barely in motion. Not a story, not a sequence.
- ONE action only per prompt. Never chain actions with "then", "as", "and then", "while", "starts to".
- No dramatic scene changes between segments. Same environment, same light, just a different angle.
- Camera progression across 3 segments: wide -> medium -> close (or similar smooth progression).
- Sentence 1: subject doing ONE simple thing, described vividly.
- Sentence 2: camera movement and overall mood/atmosphere.

ACTION INTENSITY LEVEL: {intensity}/5
{intensity_description}
All 3 prompts must reflect this energy level consistently.

GOOD prompt example (intensity 2):
"A baby T-Rex nudges a colorful ball gently with its snout, tail swaying slowly in the mud. A wide establishing shot holds steady, warm golden light filtering through the forest canopy."

BAD prompt example (too many actions, too narrative):
"The baby T-Rex pounces on the ball, jaws wide open, and the ball rolls to a stop right in front of its face. The camera zooms in capturing its excited expression."

{extra_instructions}

Output only valid JSON in this exact format, nothing else:
{{
  "prompt_1": "...",
  "prompt_2": "...",
  "prompt_3": "..."
}}"""

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")

MODEL_VISION = "meta-llama/llama-4-scout-17b-16e-instruct"
MODEL_TEXT = "llama-3.3-70b-versatile"


def load_api_key():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            config = json.load(f)
            return config.get("groq_api_key", "")
    return ""


def build_system_prompt(has_image, intensity, camera_mode):
    if has_image:
        context_line = "You will receive a reference image and optional text hints."
        extra = (
            "If an image is provided, use it as the visual reference for subject, environment, lighting and mood.\n"
            "If text hints are provided, use them to guide the action and style.\n"
            "If neither text nor image gives enough context, invent something cinematic."
        )
    else:
        context_line = "You will receive text hints to guide the generation."
        extra = "If text hints are provided, use them to guide the action and style. Otherwise invent something cinematic."

    if camera_mode == "free":
        extra += "\nCamera movement is free — choose the most cinematic progression across the 3 segments."

    return BASE_SYSTEM_PROMPT.format(
        context_line=context_line,
        intensity=intensity,
        intensity_description=INTENSITY_DESCRIPTIONS[intensity],
        extra_instructions=extra,
    )


def tensor_to_base64(image_tensor):
    img = image_tensor[0].cpu().numpy()
    img = (img * 255).clip(0, 255).astype(np.uint8)

    from PIL import Image
    import io
    pil_img = Image.fromarray(img)

    max_size = 1024
    w, h = pil_img.size
    if max(w, h) > max_size:
        scale = max_size / max(w, h)
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=85)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


class WanPromptBuilderVision:
    CATEGORY = "WAN/prompting"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "camera_move": (CAMERA_MOVES,),
                "lighting": (LIGHTING_MOODS,),
                "action_intensity": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 5,
                    "step": 1,
                }),
                "camera_move": (CAMERA_MOVES,),
                "api_key": ("STRING", {
                    "default": load_api_key(),
                    "multiline": False,
                }),
            },
            "optional": {
                "image": ("IMAGE",),
                "subject": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "action": ("STRING", {
                    "default": "",
                    "multiline": False,
                }),
                "style": ("STRING", {
                    "default": "cinematic, 4K, photorealistic",
                    "multiline": False,
                }),
                "negative": ("STRING", {
                    "default": DEFAULT_NEGATIVE,
                    "multiline": True,
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt_1", "prompt_2", "prompt_3", "negative")
    FUNCTION = "build_prompts"

    def build_prompts(self, camera_move, lighting, action_intensity, api_key, image=None, subject="", action="", style="cinematic, 4K, photorealistic", negative=DEFAULT_NEGATIVE):

        has_image = image is not None
        lighting_str = f"{lighting} lighting, " if lighting != "none" else ""

        text_hints = []
        if subject.strip():
            text_hints.append(f"Subject: {subject}")
        if action.strip():
            text_hints.append(f"Action: {action}")
        if camera_move != "free":
            text_hints.append(f"Camera movement: {camera_move}")
        if camera_move != "free":
            text_hints.append(f"Camera movement: {camera_move}")
        if camera_move != "free":
            text_hints.append(f"Camera movement: {camera_move}")
        if style.strip():
            text_hints.append(f"Style: {style}")

        user_text = "\n".join(text_hints) if text_hints else "Generate a cinematic WAN video sequence."

        subj = subject if subject.strip() else "the subject"
        fallback_1 = f"{subj} {action}. Wide establishing shot, {lighting_str}{style}."
        fallback_2 = f"{subj} {action}. Medium orbit shot, {lighting_str}{style}."
        fallback_3 = f"{subj} {action}. Close push in, {lighting_str}{style}."

        system_prompt = build_system_prompt(has_image, action_intensity, camera_move)

        try:
            if has_image:
                img_b64 = tensor_to_base64(image)
                messages = [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                            {"type": "text", "text": user_text}
                        ]
                    }
                ]
                model = MODEL_VISION
            else:
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text}
                ]
                model = MODEL_TEXT

            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": messages,
                    "max_tokens": 400,
                    "temperature": 0.7,
                },
                timeout=30,
            )

            response.raise_for_status()
            result = response.json()
            content = result["choices"][0]["message"]["content"].strip()

            data = json.loads(content)
            prompt_1 = data.get("prompt_1", fallback_1)
            prompt_2 = data.get("prompt_2", fallback_2)
            prompt_3 = data.get("prompt_3", fallback_3)

            print(f"[WanPromptBuilderVision] Model: {model} | Intensity: {action_intensity}/5 | Camera: {camera_move}")
            print(f"[WanPromptBuilderVision] prompt_1: {prompt_1}")
            print(f"[WanPromptBuilderVision] prompt_2: {prompt_2}")
            print(f"[WanPromptBuilderVision] prompt_3: {prompt_3}")

        except requests.exceptions.Timeout:
            print("[WanPromptBuilderVision] Timeout - falling back")
            prompt_1, prompt_2, prompt_3 = fallback_1, fallback_2, fallback_3

        except json.JSONDecodeError as e:
            print(f"[WanPromptBuilderVision] JSON parse error: {e} - falling back")
            prompt_1, prompt_2, prompt_3 = fallback_1, fallback_2, fallback_3

        except Exception as e:
            print(f"[WanPromptBuilderVision] Error: {e} - falling back")
            prompt_1, prompt_2, prompt_3 = fallback_1, fallback_2, fallback_3

        return (prompt_1, prompt_2, prompt_3, negative)


NODE_CLASS_MAPPINGS = {
    "WanPromptBuilderVision": WanPromptBuilderVision,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanPromptBuilderVision": "WAN Prompt Builder Vision",
}
