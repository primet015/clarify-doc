import io
import os
import re
import time
import pymupdf
import streamlit as st
from PIL import Image, ImageEnhance
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors
from pydantic import BaseModel, Field

load_dotenv()
st.set_page_config(page_title="Clarify-Doc | Engineering PDF Tutor", layout="centered")


class ToughPoint(BaseModel):
    target_phrase: str = Field(
        description="Complete, reconstructed equation or phrase from the page with proper EE symbols (e.g. 'Ia = I0 + I1 + I2', 'Ip / Is = Ns / Np', '1.009 ∠ 102°')"
    )
    category: str = Field(
        description="Either 'Skipped Math Step', 'Unclear Parameter', or 'Dense Jargon'"
    )
    simple_explanation: str = Field(
        description="Concise plain-English breakdown (max 2 sentences) using clean math symbols (∠, °, ×, √, ^-1)"
    )
    box_2d: list[int] = Field(
        description="Tight bounding box [ymin, xmin, ymax, xmax] (0-1000 scale) hugging ONLY the printed characters of target_phrase"
    )


class PageBreakdown(BaseModel):
    page_summary: str = Field(
        description="2-sentence plain-English summary of what this page is teaching"
    )
    tough_points: list[ToughPoint]


def get_unicode_font() -> tuple[str, str | None]:
    """Use Windows Segoe UI or Arial so ∠, °, ×, √, and superscripts render cleanly."""
    candidates = [
        ("segoe", r"C:\Windows\Fonts\segoeui.ttf"),
        ("arial", r"C:\Windows\Fonts\arial.ttf"),
    ]
    for name, path in candidates:
        if os.path.exists(path):
            return name, path
    return "helv", None


def clean_ee_math(text: str, use_unicode: bool = True) -> str:
    """Fix common scan OCR confusions (I vs 1 vs l) and standardize EE notation."""
    # Fix current variables misread as 'l' or '1' (la, lb, lc, ls, lp, lbase, 1s, 1p)
    text = re.sub(r"\bl([abcp012]|base)\b", r"I\1", text)
    text = re.sub(r"\b1([sp]|base)\b", r"I\1", text)
    # Fix stray space inside numbers like '1 1000' -> '11000'
    text = re.sub(r"\b(\d)\s+(\d{3,})\b", r"\1\2", text)
    # Fix phasor angle '1.009<102^0' or '<102 deg' -> '1.009 ∠ 102°'
    text = re.sub(r"<\s*(-?\d+(?:\.\d+)?)\s*(?:\^0|deg|°)?", r" ∠ \1°", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\^0\b", r"\1°", text)

    if not use_unicode:
        replacements = {"∠": "<", "°": " deg", "×": "*", "√": "sqrt", "⁻¹": "^-1"}
        for k, v in replacements.items():
            text = text.replace(k, v)
        return text.encode("latin-1", errors="ignore").decode("latin-1")
    return text


def enhance_scan_to_jpeg(pix: pymupdf.Pixmap) -> bytes:
    """Boost contrast and sharpness on faint scanned pages before JPEG compression."""
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
    img = ImageEnhance.Contrast(img).enhance(1.4)
    img = ImageEnhance.Sharpness(img).enhance(1.3)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def analyze_page(client: genai.Client, image_bytes: bytes) -> PageBreakdown:
    prompt = """
    You are an expert Electrical Engineering tutor helping a student understand a scanned textbook page.
    Identify up to 4 specific areas where students commonly get lost (skipped math steps, unclear parameters, or dense jargon).

    CRITICAL MATH & SPATIAL RULES:
    1. FIX SCAN OCR ERRORS IN EQUATIONS: Scanned pages often blur 'I' (current) into '1' or 'l', or clip the first character at the margin. Always write proper EE variables: 'I0, I1, I2, Ia, Ib, Ic, Is, Ip, Ibase' (never '10, 11, 12, la, ls, lbase' or clipped 'p/Is').
    2. CLEAN ENGINEERING SYMBOLS: Use standard math symbols: '∠' and '°' for phasor angles (e.g. '1.009 ∠ 102°'), '×' for multiplication, '√' for square root, and 'Z^-1' or 'Y0' for matrices/subscripts.
    3. TIGHT TEXT-ONLY BOXES: Return a tight 2D bounding box [ymin, xmin, ymax, xmax] (0-1000 scale) wrapping ONLY the ink of the printed text or equation in `target_phrase`. Never place boxes in blank whitespace or inside circuit drawings.
    """
    models_to_try = ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.1-flash-lite", "gemini-3.8-flash"]

    for model_name in models_to_try:
        for _ in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"), prompt],
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=PageBreakdown,
                        temperature=0.1,
                    ),
                )
                return PageBreakdown.model_validate_json(response.text)
            except Exception as e:
                if isinstance(e, errors.ClientError) and getattr(e, "code", None) == 404:
                    break
                time.sleep(1.5)
    raise RuntimeError("All Gemini endpoints are temporarily busy. Please try again.")


def process_pdf(pdf_bytes: bytes, start_page: int, end_page: int, progress_bar, status_text) -> bytes:
    client = genai.Client(http_options=types.HttpOptions(timeout=45000))
    src_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    out_doc = pymupdf.open()
    font_name, font_path = get_unicode_font()
    use_unicode = font_path is not None

    colors = {
        "Skipped Math Step": (0.92, 0.58, 0.05),
        "Unclear Parameter": (0.05, 0.62, 0.78),
        "Dense Jargon": (0.55, 0.32, 0.88),
    }

    indices = list(range(start_page - 1, end_page))
    for step, idx in enumerate(indices, start=1):
        status_text.text(f"Clarifying Page {idx + 1} ({step} of {len(indices)})...")
        src_page = src_doc[idx]
        orig_rect = src_page.rect
        w, h = orig_rect.width, orig_rect.height

        pix = src_page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6))
        jpeg_bytes = enhance_scan_to_jpeg(pix)

        breakdown = analyze_page(client, jpeg_bytes)
        sorted_points = sorted(breakdown.tough_points, key=lambda p: p.box_2d[0])

        margin_w = 250
        new_page = out_doc.new_page(width=w + margin_w, height=h)
        if font_path:
            new_page.insert_font(fontname=font_name, fontfile=font_path)
        new_page.show_pdf_page(orig_rect, src_doc, idx)

        panel_rect = pymupdf.Rect(w + 6, 12, w + margin_w - 10, h - 12)
        new_page.draw_rect(panel_rect, color=(0.85, 0.87, 0.9), fill=(0.97, 0.98, 0.99), width=0.8)

        summary_h = 85
        summary_rect = pymupdf.Rect(w + 14, 18, w + margin_w - 18, 18 + summary_h)
        clean_summary = clean_ee_math(breakdown.page_summary, use_unicode)
        new_page.insert_textbox(
            summary_rect,
            f"PAGE {idx + 1} OVERVIEW\n{clean_summary}",
            fontsize=8.2,
            fontname=font_name,
            color=(0.15, 0.2, 0.3),
        )

        num_cards = max(len(sorted_points), 1)
        available_h = (h - 24) - (18 + summary_h + 10)
        gap = 8
        card_height = min(125, (available_h - gap * (num_cards - 1)) / num_cards)
        cursor_y = 18 + summary_h + 10

        for i, pt in enumerate(sorted_points, start=1):
            ymin, xmin, ymax, xmax = pt.box_2d
            hl_rect = pymupdf.Rect(
                (xmin / 1000.0) * w - 2,
                (ymin / 1000.0) * h - 1,
                (xmax / 1000.0) * w + 2,
                (ymax / 1000.0) * h + 1,
            )
            c = colors.get(pt.category, (0.92, 0.58, 0.05))
            new_page.draw_rect(hl_rect, color=c, fill=None, width=1.4)

            note_top = cursor_y
            new_page.draw_line(
                pymupdf.Point(hl_rect.x1, (hl_rect.y0 + hl_rect.y1) / 2),
                pymupdf.Point(w + 14, note_top + 10),
                color=c,
                width=0.9,
            )

            card_rect = pymupdf.Rect(w + 14, note_top, w + margin_w - 18, note_top + card_height)
            new_page.draw_rect(card_rect, color=c, fill=(1, 1, 1), width=1.1)
            text_rect = pymupdf.Rect(w + 19, note_top + 4, w + margin_w - 22, note_top + card_height - 4)

            clean_phrase = clean_ee_math(pt.target_phrase, use_unicode)
            clean_expl = clean_ee_math(pt.simple_explanation, use_unicode)
            card_text = f"[{i}] {pt.category.upper()}\n\"{clean_phrase}\"\n{clean_expl}"
            new_page.insert_textbox(text_rect, card_text, fontsize=7.6, fontname=font_name, color=(0.1, 0.12, 0.16))
            cursor_y += card_height + gap

        progress_bar.progress(step / len(indices))

    return out_doc.tobytes()


st.title("Clarify-Doc")
st.caption("Upload a scanned engineering PDF to add plain-English margin breakdowns without covering diagrams.")

uploaded_file = st.file_uploader("Upload Textbook or Handout (PDF)", type=["pdf"])

if uploaded_file:
    pdf_bytes = uploaded_file.read()
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    st.info(f"Loaded **{uploaded_file.name}** ({total_pages} pages)")

    col1, col2 = st.columns(2)
    start_p = col1.number_input("Start Page", min_value=1, max_value=total_pages, value=1)
    end_p = col2.number_input("End Page", min_value=start_p, max_value=total_pages, value=min(total_pages, start_p + 4))

    if st.button("Clarify Selected Pages", type="primary"):
        progress = st.progress(0)
        status = st.empty()
        try:
            result_bytes = process_pdf(pdf_bytes, int(start_p), int(end_p), progress, status)
            status.success("Done! Your annotated PDF is ready.")
            st.download_button(
                label="Download Clarified PDF",
                data=result_bytes,
                file_name=f"clarified_{uploaded_file.name}",
                mime="application/pdf",
            )
        except Exception as e:
            status.error(f"Error: {e}")