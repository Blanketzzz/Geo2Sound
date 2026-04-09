CAPTION_SYSTEM = (
    "You are an expert in remote sensing scene understanding and acoustic grounding."
)

CAPTION_USER = (
    "Describe this satellite image in ONE concise English sentence for text-to-audio generation.\n"
    "Requirements:\n"
    "- Keep it realistic and visually grounded.\n"
    "- Mention plausible sound-related context if possible (traffic, crowd, wind, water, birds, machinery, etc.).\n"
    "- No preface like 'This image shows'.\n"
    "- Output exactly one sentence."
)

OURS_HYPOTHESIS_SYSTEM = (
    "You generate acoustically meaningful alternative hypotheses for text-to-audio."
)

OURS_HYPOTHESIS_USER_TEMPLATE = (
    "Given the following satellite image caption:\n"
    "\"{c0}\"\n\n"
    "Generate TWO alternative sentences describing the same scene, but reflecting DIFFERENT plausible acoustic conditions.\n"
    "Requirements:\n"
    "- Each sentence must remain consistent with the original visual scene.\n"
    "- Each sentence must be a single concise English sentence.\n"
    "- Do NOT include prefaces such as 'This scene', 'The image shows', etc.\n"
    "- Start directly with the main content.\n"
    "- Each sentence must represent a different dominant acoustic condition.\n"
    "- The two sentences must differ in the dominant acoustic condition in a clearly distinguishable way.\n"
    "- You may vary traffic intensity, natural ambience, and overall ambient noise level.\n"
    "- Do NOT introduce unrealistic or unsupported elements.\n"
    "Output format:\n"
    "1. [Sentence]\n"
    "2. [Sentence]"
)
