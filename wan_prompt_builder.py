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

BASE_SYSTEM_PROMPT = """You are an expert at writing video generation prompts for the WAN 2.2 model.
Your prompt must follow this strict format:
- Exactly 2 sentences
- Sentence 1: describe the subject and their action vividly — ONE action only, no chaining
- Sentence 2: describe the camera movement and the overall mood/atmosphere
- Be concise but evocative. No fluff, no filler words.
- Never chain actions with "then", "as", "and then", "while", "starts to"
- Output only the prompt, nothing else. No explanations, no quotes.

ACTION INTENSITY LEVEL: {intensity}/5
{intensity_description}
The prompt must reflect this energy level."""

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


def load_api_key():
    if os.path.exists(CONFIG_PATH):
        with open(CONFIG_PATH, "r") as f:
            config = json.load(f)
            return config.get("groq_api_key", "")
    return ""


class WanPromptBuilderGrok:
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

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("positive", "negative")
    FUNCTION = "build_prompt"

    def build_prompt(self, subject, action, camera_move, lighting, action_intensity, style, api_key, negative=DEFAULT_NEGATIVE):

        lighting_str = f"{lighting} lighting, " if lighting != "none" else ""

        user_message = (
            f"Subject: {subject}\n"
            f"Action: {action}\n"
        )
        if camera_move != "free":
            user_message += f"Camera movement: {camera_move}\n"
        if lighting != "none":
            user_message += f"Lighting: {lighting}\n"
        user_message += f"Style: {style}"

        system_prompt = BASE_SYSTEM_PROMPT.format(
            intensity=action_intensity,
            intensity_description=INTENSITY_DESCRIPTIONS[action_intensity],
        )

        cam_str = f"{camera_move} shot, " if camera_move != "free" else ""
        fallback = f"{subject} {action}. {cam_str}{lighting_str}{style}."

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
                    "max_tokens": 200,
                    "temperature": 0.7,
                },
                timeout=30,
            )

            response.raise_for_status()
            result = response.json()
            positive = result["choices"][0]["message"]["content"].strip()

        except requests.exceptions.Timeout:
            print("[WanPromptBuilder] Timeout - falling back")
            positive = fallback

        except Exception as e:
            print(f"[WanPromptBuilder] Error: {e} - falling back")
            positive = fallback

        return (positive, negative)


NODE_CLASS_MAPPINGS = {
    "WanPromptBuilderGrok": WanPromptBuilderGrok,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "WanPromptBuilderGrok": "WAN Prompt Builder (Groq)",
}
