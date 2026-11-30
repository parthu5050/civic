"""Civic Pulse image and report moderation for Hugging Face Spaces.

Gradio API inputs, in order: image, description, category, location.
"""

import json
import re
import sys

import gradio as gr
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, pipeline

QWEN_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
NSFW_MODEL = "Falconsai/nsfw_image_detection"
SMAUG_MODEL = "abacusai/Smaug-AI-Image-Detector"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Keep the smaller auxiliary classifiers on CPU so the vision-language model
# has enough VRAM on typical consumer GPUs.
TORCH_DEVICE = -1

print(f"Loading Qwen2.5-VL on {DEVICE}...")
qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    QWEN_MODEL, torch_dtype="auto", device_map="auto",
    max_memory={0: "6GiB", "cpu": "24GiB"} if DEVICE == "cuda" else None,
)
qwen_processor = AutoProcessor.from_pretrained(QWEN_MODEL)
print("Qwen2.5-VL loaded")

print("Loading NSFW detector...")
nsfw_detector = pipeline("image-classification", model=NSFW_MODEL, device=TORCH_DEVICE)
print("NSFW detector loaded")

print("Loading Smaug...")
smaug_path = snapshot_download(SMAUG_MODEL)
sys.path.insert(0, smaug_path)
from smaug_image_detect import SmaugImageDetect  # noqa: E402
smaug_detector = SmaugImageDetect.from_pretrained(
    smaug_path, device="cpu" if DEVICE == "cuda" else DEVICE
)
print("Smaug loaded")


def extract_json(text):
    text = re.sub(r"```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    try:
        result = json.loads(text)
        return result if isinstance(result, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


def _as_float(value, default=0.0):
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return default


def check_civic_content(image, description, category):
    prompt = f"""You moderate public reports for the Civic Pulse app.
Inspect the image and compare it with the user's description and category.

A civic issue is a visible problem affecting public space or infrastructure,
such as potholes, damaged roads or sidewalks, garbage, sewage, water leaks,
flooding, broken streetlights, pollution, or unsafe public infrastructure.
Do not treat an ordinary personal photo or an unrelated object as a civic issue.
Only use what is visible. A location name is not proof of where a photo was taken.

Description: {description}
Selected category: {category}

Return ONLY a JSON object with these fields:
{{
  "civic_issue": true,
  "issue_type": "short issue name",
  "image_description": "brief factual description of visible content",
  "description_matches": true,
  "category_matches": true,
  "confidence": 0.0,
  "reason": "brief explanation"
}}
Use booleans for the three match fields and a numeric confidence from 0 to 1.
Set civic_issue false when no public/civic issue is visible. Set a match field
false only for a clear mismatch; if uncertain, use true and lower confidence.
Do not invent details or assess geographic location from the image."""
    messages = [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt}
    ]}]
    rendered = qwen_processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = qwen_processor(
        text=[rendered], images=[image], padding=True, return_tensors="pt"
    )
    model_device = next(qwen_model.parameters()).device
    inputs = {key: value.to(model_device) for key, value in inputs.items()}
    with torch.inference_mode():
        generated = qwen_model.generate(**inputs, max_new_tokens=350)
    generated = [out[len(src):] for src, out in zip(inputs["input_ids"], generated)]
    response = qwen_processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    result = extract_json(response)
    if result is None:
        raise ValueError("Could not parse the vision model's JSON response")
    result["confidence"] = _as_float(result.get("confidence"), 0.0)
    return result


def check_nsfw(image):
    predictions = nsfw_detector(image)
    nsfw_score, safe_score = 0.0, 0.0
    for item in predictions:
        label = str(item.get("label", "")).lower()
        score = float(item.get("score", 0.0))
        if any(term in label for term in ("nsfw", "porn", "explicit", "sexy")):
            nsfw_score = max(nsfw_score, score)
        else:
            safe_score = max(safe_score, score)
    return {
        "is_nsfw": nsfw_score >= 0.50,
        "nsfw_confidence": round(nsfw_score * 100, 2),
        "safe_confidence": round(safe_score * 100, 2),
    }


def check_ai_generated(image):
    score = smaug_detector(image)
    if isinstance(score, dict):
        score = score.get("ai_probability", score.get("score", score.get("fake", 0.5)))
    if isinstance(score, (list, tuple)):
        score = score[0]
    ai_probability = _as_float(score, 0.5)
    if ai_probability >= 0.70:
        status = "likely_ai_generated"
    elif ai_probability <= 0.30:
        status = "likely_real"
    else:
        status = "uncertain"
    return {
        "ai_generated": ai_probability >= 0.70,
        "ai_generated_confidence": round(ai_probability * 100, 2),
        "real_image_confidence": round((1 - ai_probability) * 100, 2),
        "status": status,
    }


def error_result(message):
    return {
        "decision": "REVIEW", "verification_status": "REVIEW",
        "message": message, "can_post": False, "problems": [message],
    }


def check_report(image, description, category, location):
    if image is None:
        return error_result("Please upload an image.")
    description, category, location = (
        (description or "").strip(), (category or "").strip(), (location or "").strip()
    )
    if not description:
        return error_result("Please enter a description.")
    if not category:
        return error_result("Please select a category.")
    if not location:
        return error_result("Please enter a location or neighbourhood.")
    if not isinstance(image, Image.Image):
        try:
            image = Image.open(image).convert("RGB")
        except Exception:
            return error_result("The uploaded image could not be read.")
    image = image.convert("RGB")

    problems, review_reasons = [], []
    try:
        civic = check_civic_content(image, description, category)
    except Exception as exc:
        civic = {"status": "error", "error": str(exc)}
        review_reasons.append("Civic issue and text checks could not be completed.")
    try:
        safety = check_nsfw(image)
    except Exception as exc:
        safety = {"status": "error", "error": str(exc)}
        review_reasons.append("Image safety check could not be completed.")
    try:
        ai_check = check_ai_generated(image)
    except Exception as exc:
        ai_check = {"ai_generated": None, "status": "detector_error", "error": str(exc)}
        review_reasons.append("AI-generated image check could not be completed.")

    if civic.get("status") != "error":
        if civic.get("civic_issue") is False:
            problems.append("The image does not appear to show a civic or public issue.")
        if civic.get("description_matches") is False:
            problems.append("The description does not match the image.")
        if civic.get("category_matches") is False:
            problems.append("The selected category does not match the image.")
        if civic.get("confidence", 0.0) < 0.55:
            review_reasons.append("The civic issue or text match is uncertain.")
    if safety.get("is_nsfw") is True:
        problems.append("The image appears to contain unsafe or inappropriate content.")
    if safety.get("status") == "error":
        review_reasons.append("Image safety check could not be completed.")
    if ai_check.get("status") == "likely_ai_generated":
        review_reasons.append("The image may be AI-generated and needs human review.")
    elif ai_check.get("status") in ("uncertain", "detector_error"):
        review_reasons.append("The image's origin could not be determined confidently.")

    if problems:
        decision, message = "REJECT", "This report needs changes before it can be posted."
    elif review_reasons:
        decision, message = "REVIEW", "This report needs a human review before it can be posted."
    else:
        decision, message = "APPROVE", "The report passed the automated checks and is ready to post."
    return {
        "decision": decision,
        "verification_status": decision,
        "message": message,
        "can_post": decision == "APPROVE",
        "problems": problems,
        "review_reasons": review_reasons,
        "report": {"description": description, "category": category, "location": location},
        "civic_issue_check": civic,
        "safety_check": safety,
        "ai_generated_check": ai_check,
    }


with gr.Blocks(title="Civic Pulse AI") as demo:
    gr.Markdown("""# 🏙️ Civic Pulse AI
### Civic report image and text verification
Upload the issue photo, describe the problem, select its category, and enter
the location or neighbourhood. Location is recorded with the report; the image
model does not independently verify where the photo was taken.""")
    with gr.Row():
        image_input = gr.Image(type="pil", label="Civic Issue Image")
        with gr.Column():
            description_input = gr.Textbox(
                label="Description", placeholder="Describe the civic issue...", lines=4
            )
            category_input = gr.Dropdown(
                choices=[
                    "Roads and potholes", "Garbage and sanitation", "Water supply",
                    "Drainage and flooding", "Streetlights", "Footpaths",
                    "Public safety", "Pollution", "Other",
                ], label="Category", allow_custom_value=True,
            )
            location_input = gr.Textbox(
                label="Location", placeholder="Area, street, or neighbourhood"
            )
    verify_button = gr.Button("🔍 Verify Report", variant="primary")
    result_output = gr.JSON(label="Moderation Result")
    verify_button.click(
        fn=check_report,
        inputs=[image_input, description_input, category_input, location_input],
        outputs=result_output,
        api_name="check_report",
    )

if __name__ == "__main__":
    demo.launch()
