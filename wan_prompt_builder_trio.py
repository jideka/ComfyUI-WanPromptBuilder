import requests
import json
import os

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

BASE_SYSTEM_PROMPT_TRIO = """You are an expert at writing video generation prompts for the WAN 2.2 model.
The video is split into 3 short segments of ~7 seconds each. Same scene, same subject, continuous action.
Generate exactly 3 prompts that form a natural visual progression.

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

Output only valid JSON in this exact format, nothing else:
{{
  "prompt_1": "...",
  "prompt_2": "...",
  "prompt_3": "..."
}}"""

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


def load_api_key():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            config = json.load(f)
            return config.get("groq_api_key", "")
    return ""


class WanPromptBuilderTrio:
    CATEGORY = "WAN/prompting"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "subject": ("STRING", {
                    "default": "a T-Rex",
                    "multiline": False,
                }),
                "action": ("STRING", {
                    "default": "charging through mud",
                    "multiline": False,
                }),
                "camera_move": (CAMERA_MOVES,),
                "lighting": (LIGHTING_MOODS,),
                "action_intensity": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 5,
                    "step": 1,
                }),
                "style": ("STRING", {
                    "default": "cinematic, 4K, photorealistic",
                    "multiline": False,
                }),
                "api_key": ("STRING", {
                    "default": load_api_key(),
                    "multiline": False,
                }),
            },
            "optional": {
                "negative": ("STRING", {
                    "default": DEFAULT_NEGATIVE,
                    "multiline": True,
                }),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt_1", "prompt_2", "prompt_3", "negative")
    FUNCTION = "build_trio"

    def build_trio(self, subject, action, camera_move, lighting, action_intensity, style, api_key, negative=DEFAULT_NEGATIVE):

        lighting_str = f"{lighting} lighting, " if lighting != "none" else ""

        user_message = f"Subject: {subject}\nAction: {action}\n"
        if camera_move != "free":
            user_message += f"Camera movement: {camera_move}\n"
        if lighting != "none":
            user_message += f"Lighting: {lighting}\n"
        user_message += f"Style: {style}"

        system_prompt = BASE_SYSTEM_PROMPT_TRIO.format(
            intensity=action_intensity,
            intensity_description=INTENSITY_DESCRIPTIONS[action_intensity],
        )

        fallback_1 = f"{subject} {action}. Wide establishing shot, {lighting_str}{style}."
        fallback_2 = f"{subject} {action}. Medium orbit shot, {lighting_str}{style}."
        fallback_3 = f"{subject} {action}. Close push in, {lighting_str}{style}."

        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "llama-3.3-70b-versatile",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message},
                    ],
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

            print(f"[WanPromptBuilderTrio] Intensity: {action_intensity}/5 | Camera: {camera_move}")
            print(f"[WanPromptBuilderTrio] prompt_1: {prompt_1}")
            print(f"[WanPromptBuilderTrio] prompt_2: {prompt_2}")
            print(f"[WanPromptBuilderTrio] prompt_3: {prompt_3}")

        except requests.exceptions.Timeout:
            print("[WanPromptBuilderTrio] Timeout - falling back")
            prompt_1, prompt_2, prompt_3 = fallback_1, fallback_2, fallback_3

        except json.JSONDecodeError as e:
            print(f"[WanPromptBuilderTrio] JSON parse error: {e} - falling back")
            prompt_1, prompt_2, prompt_3 = fallback_1, fallback_2, fallback_3

        except Exception as e:
            print(f"[WanPromptBuilderTrio] Error: {e} - falling back")
            prompt_1, prompt_2, prompt_3 = fallback_1, fallback_2, fallback_3

        return (prompt_1, prompt_2, prompt_3, negative)


NODE_CLASS_MAPPINGS = {
    "WanPromptBuilderTrio": WanPromptBuilderTrio,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanPromptBuilderTrio": "WAN Prompt Builder Trio",
}
