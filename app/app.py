import os
import gradio as gr
from gradio.themes import Default, GoogleFont
from gradio.themes.utils import colors
from ultralytics import YOLO
import cv2
import tempfile
import numpy as np
from PIL import Image

# Load custom CSS at module load time (Gradio 5.x: pass via Blocks(css=...))
_css_path = os.path.join(os.path.dirname(__file__), "custom.css")
with open(_css_path, "r", encoding="utf-8") as f:
    CUSTOM_CSS = f.read()

# ──────────────────────────────────────────────
# Class remapping  (source → AquaGuard labels)
# ──────────────────────────────────────────────
CLASS_REMAP = {
    "civilians": "citizen",
    "civilian": "citizen",
    "rescuers": "rescuer",
    "rescuer": "rescuer",
    "animals": "vehicle",
    "cat": "vehicle",
    "cow": "vehicle",
    "dog": "vehicle",
    "horse": "vehicle",
}

AG_CLASSES = ["citizen", "rescuer", "vehicle"]

# ──────────────────────────────────────────────
# Custom Color — electric cyan
# ──────────────────────────────────────────────
AG_CYAN = colors.Color(
    c50="#e0f9ff",
    c100="#b3ecff",
    c200="#80dfff",
    c300="#4dd2ff",
    c400="#1ac5ff",
    c500="#00b8f0",
    c600="#0096c7",
    c700="#0077a8",
    c800="#005a85",
    c900="#004061",
    c950="#002840",
    name="ag-cyan",
)

# ──────────────────────────────────────────────
# Custom Gradio theme
# Uses Default() with custom primary color + Google Fonts.
# CSS variables are defined ON .gradio-container via .set()
# so they cascade into all Gradio shadow-DOM components.
# Dark mode is handled by CSS — see custom.css
# ──────────────────────────────────────────────
theme = Default(
    primary_hue=AG_CYAN,
    font=[
        GoogleFont("Plus Jakarta Sans", weights=(300, 400, 500, 600, 700, 800)),
        "ui-sans-serif",
        "system-ui",
        "sans-serif",
    ],
    font_mono=[
        GoogleFont("IBM Plex Mono", weights=(400, 600)),
        "ui-monospace",
        "Consolas",
        "monospace",
    ],
).set(
    # Body / surface colors — light mode
    body_background_fill="#f0f4f8",
    body_text_color="#1a2a3a",
    body_text_color_subdued="#526070",
    background_fill_primary="#ffffff",
    background_fill_secondary="#e8eef5",
    border_color_primary="#c8d6e5",
    border_color_accent="#0096c7",
    border_color_accent_subdued="#dde6f0",
    # Text
    link_text_color="#0096c7",
    # Input fields
    input_background_fill="#ffffff",
    input_border_color="#c8d6e5",
    input_border_color_focus="#0096c7",
    input_placeholder_color="#7a8fa0",
    input_radius="8px",
    input_padding="10px 12px",
    input_shadow="none",
    input_shadow_focus="0 0 0 3px rgba(0,150,199,0.15)",
    # Blocks / panels
    block_background_fill="#ffffff",
    block_border_color="#c8d6e5",
    block_border_width="1px",
    block_radius="16px",
    block_padding="16px",
    block_shadow="0 1px 3px rgba(26,42,58,0.07), 0 1px 2px rgba(26,42,58,0.05)",
    block_label_background_fill="#f0f4f8",
    block_label_border_color="#c8d6e5",
    block_label_border_width="1px",
    block_label_radius="8px 8px 0 0",
    block_label_margin="0",
    block_label_padding="8px 14px",
    block_label_text_color="#526070",
    block_label_text_size="12px",
    block_label_text_weight="600",
    # Slider
    slider_color="#0096c7",
    slider_color_dark="#00b4d8",
    # Dropdown
    checkbox_border_color="#c8d6e5",
    # Buttons
    button_large_padding="12px 24px",
    button_large_radius="12px",
    button_large_text_size="14px",
    button_large_text_weight="700",
    button_small_padding="8px 16px",
    button_small_radius="8px",
    button_medium_padding="10px 20px",
    button_medium_radius="10px",
    button_primary_background_fill="#0096c7",
    button_primary_shadow="0 4px 14px rgba(0,150,199,0.35)",
    button_primary_shadow_hover="0 6px 20px rgba(0,150,199,0.5)",
    button_primary_shadow_active="0 2px 8px rgba(0,150,199,0.25)",
    button_secondary_shadow="none",
    # Checkbox
    checkbox_background_color_selected="#0096c7",
    checkbox_border_color_selected="#0096c7",
    # Spacing / layout
    embed_radius="16px",
    container_radius="0px",
    # Shadows
    shadow_drop="0 1px 3px rgba(26,42,58,0.07)",
    shadow_drop_lg="0 12px 40px rgba(26,42,58,0.15)",
    shadow_spread="3px",
    # Dark mode body colors (Gradio 5.x: suffix _dark)
    body_background_fill_dark="#0d1117",
    background_fill_primary_dark="#161b22",
    background_fill_secondary_dark="#21262d",
    body_text_color_dark="#e6edf3",
    body_text_color_subdued_dark="#b1bac4",
    border_color_primary_dark="#30363d",
    link_text_color_dark="#58a6ff",
    block_label_text_color_dark="#b1bac4",
    block_title_text_color_dark="#b1bac4",
    block_info_text_color_dark="#b1bac4",
    accordion_text_color_dark="#b1bac4",
    table_text_color_dark="#b1bac4",
    input_background_fill_dark="#0d1117",
    input_border_color_dark="#30363d",
    input_placeholder_color_dark="#6e7681",
    panel_background_fill_dark="#161b22",
)

# ──────────────────────────────────────────────
# Static HTML fragments
# ──────────────────────────────────────────────
HEADER_HTML = """
<div class="ag-header">
  <div class="ag-header-left">
    <svg class="ag-logo" viewBox="0 0 38 38" fill="none" xmlns="http://www.w3.org/2000/svg">
      <rect width="38" height="38" rx="10" fill="#0096c7"/>
      <path d="M19 9L29 15V23L19 29L9 23V15L19 9Z" stroke="white" stroke-width="1.5" fill="none"/>
      <circle cx="19" cy="19" r="4.5" fill="white"/>
      <path d="M19 14.5V9M19 29V23.5M14.5 19H9M29 19H23.5" stroke="white" stroke-width="1.3" stroke-linecap="round"/>
    </svg>
    <div>
      <div class="ag-app-name">Aqua<span>Guard</span> Drone CV</div>
      <div class="ag-app-sub">Flood Rescue &middot; YOLOv11 Detection</div>
    </div>
  </div>
  <div class="ag-header-right"></div>
</div>
"""

FOOTER_HTML = """
<div class="ag-footer">
  Powered by <a href="https://gradio.app" target="_blank" rel="noopener">Gradio</a>
  &nbsp;&middot;&nbsp; AquaGuard Drone CV &nbsp;&middot;&nbsp; Flood Rescue Computer Vision
</div>
"""

EMPTY_STATE_HTML = """
<div class="ag-empty-state">
  <div class="ag-empty-icon-wrap">
    <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>
    </svg>
  </div>
  <div class="ag-empty-text">No detections yet</div>
  <div class="ag-empty-sub">Upload an image or video to begin detection</div>
</div>
"""

PROCESSING_HTML = """
<div class="ag-processing-state">
  <div class="ag-spinner"></div>
  <div class="ag-processing-text">Processing — this may take a moment...</div>
</div>
"""

ABOUT_HTML = """
<div class="ag-about-wrap">

  <!-- What is AquaGuard? -->
  <div class="ag-about-section">
    <div class="ag-about-section-header">
      <div class="ag-section-tag">Overview</div>
      <h2>What is AquaGuard Drone CV?</h2>
    </div>
    <p>A flood rescue detection system powered by YOLOv11 — an AI model trained to spot
    people and vehicles in aerial drone footage. Upload any image or video from a flood
    zone and it draws labeled boxes around every detection with a confidence score,
    helping rescue teams prioritize where to act first.</p>

    <div class="ag-about-stats">
      <div class="ag-stat-card">
        <div class="ag-stat-num">2</div>
        <div class="ag-stat-label">Classes trained</div>
      </div>
      <div class="ag-stat-card">
        <div class="ag-stat-num">86.9%</div>
        <div class="ag-stat-label">Best mAP@0.5</div>
      </div>
      <div class="ag-stat-card">
        <div class="ag-stat-num">1,280</div>
        <div class="ag-stat-label">Max resolution (px)</div>
      </div>
    </div>
  </div>

  <!-- Detection Classes -->
  <div class="ag-about-section">
    <div class="ag-about-section-header">
      <div class="ag-section-tag">Detection</div>
      <h2>Classes</h2>
    </div>
    <div class="ag-about-card-grid ag-class-grid">
      <!-- citizen -->
      <div class="ag-about-card">
        <div class="ag-class-card-header">
          <div class="ag-class-icon-lg citizen">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
              <circle cx="12" cy="7" r="4"/>
              <path d="M5.5 21a7.5 7.5 0 0 1 13 0"/>
            </svg>
          </div>
          <div>
            <div class="ag-class-name-row">
              citizen
              <span class="ag-class-dot" style="background:#e05252;"></span>
            </div>
            <div class="ag-class-trained">trained &amp; active</div>
          </div>
        </div>
        <div class="ag-class-detail">People needing rescue — in water, on rooftops, stranded. The model identifies human silhouettes in varied postures and environments to help first responders locate survivors quickly.</div>
      </div>

      <!-- rescuer (untrained) -->
      <div class="ag-about-card ag-card-untrained">
        <div class="ag-class-card-header">
          <div class="ag-class-icon-lg rescuer">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
              <path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/>
            </svg>
          </div>
          <div>
            <div class="ag-class-name-row">
              rescuer
              <span class="ag-class-dot" style="background:#2d9c5a;"></span>
            </div>
            <div class="ag-class-untrained-badge">
              <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/></svg>
              not yet trained
            </div>
          </div>
        </div>
        <div class="ag-class-detail">Rescue team members, volunteers, and emergency personnel in uniform. A dedicated dataset is being assembled to distinguish responders from civilians and support team coordination tools.</div>
      </div>

      <!-- vehicle -->
      <div class="ag-about-card">
        <div class="ag-class-card-header">
          <div class="ag-class-icon-lg vehicle">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
              <path d="M5 17H3a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v9a2 2 0 0 1-2 2h-1"/>
              <circle cx="7.5" cy="17.5" r="2.5"/>
              <circle cx="17.5" cy="17.5" r="2.5"/>
            </svg>
          </div>
          <div>
            <div class="ag-class-name-row">
              vehicle
              <span class="ag-class-dot" style="background:#d4850a;"></span>
            </div>
            <div class="ag-class-trained">trained &amp; active</div>
          </div>
        </div>
        <div class="ag-class-detail">Cars, boats, trucks, and rescue vehicles. Recognizing vehicle types supports route planning, resource allocation, and identifying accessible roadways versus impassable terrain in the flood zone.</div>
      </div>
    </div>
  </div>

  <!-- Model Variants -->
  <div class="ag-about-section">
    <div class="ag-about-section-header">
      <div class="ag-section-tag">Models</div>
      <h2>YOLOv11 Variants</h2>
    </div>
    <div class="ag-about-card">
      <table class="ag-model-table">
        <thead>
          <tr>
            <th>Variant</th>
            <th>Size</th>
            <th>Speed</th>
            <th>mAP@0.5</th>
            <th>Best for</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>yolov11n</td>
            <td>5.2 MB</td>
            <td class="ag-speed-fast">Fastest</td>
            <td>85.3%</td>
            <td class="ag-table-note">Real-time inference, limited hardware</td>
          </tr>
          <tr class="highlighted">
            <td class="recommended">yolov11s <span class="ag-recommended-tag">recommended</span></td>
            <td>18 MB</td>
            <td class="ag-speed-fast">Fast</td>
            <td>86.9%</td>
            <td class="ag-table-note">Best accuracy of all four variants</td>
          </tr>
          <tr>
            <td>yolov11m <span class="ag-default-tag">default</span></td>
            <td>39 MB</td>
            <td class="ag-speed-medium">Medium</td>
            <td>86.2%</td>
            <td class="ag-table-note">Balanced accuracy and speed</td>
          </tr>
          <tr>
            <td>yolov11l</td>
            <td>49 MB</td>
            <td class="ag-speed-slow">Slowest</td>
            <td>86.1%</td>
            <td class="ag-table-note">Diminishing returns vs. medium</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <!-- How It Works -->
  <div class="ag-about-section">
    <div class="ag-about-section-header">
      <div class="ag-section-tag">Pipeline</div>
      <h2>How It Works</h2>
    </div>
    <div class="ag-steps">
      <div class="ag-step-card">
        <div class="ag-step-num">01</div>
        <div class="ag-step-icon-wrap">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="2"/>
            <circle cx="9" cy="9" r="2"/>
            <path d="M21 15l-3.086-3.086a2 2 0 0 0-2.828 0L6 21"/>
          </svg>
        </div>
        <div class="ag-step-title">Upload</div>
        <div class="ag-step-desc">Drop an image or video captured by a drone over the flood zone</div>
      </div>
      <div class="ag-step-connector"></div>
      <div class="ag-step-card">
        <div class="ag-step-num">02</div>
        <div class="ag-step-icon-wrap">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
            <rect x="4" y="4" width="16" height="16" rx="2"/>
            <rect x="9" y="9" width="6" height="6"/>
            <path d="M9 1v3M15 1v3M9 20v3M15 20v3M1 9h3M1 15h3M20 9h3M20 15h3"/>
          </svg>
        </div>
        <div class="ag-step-title">YOLO detects</div>
        <div class="ag-step-desc">Citizens and vehicles are identified and localized in every frame</div>
      </div>
      <div class="ag-step-connector"></div>
      <div class="ag-step-card">
        <div class="ag-step-num">03</div>
        <div class="ag-step-icon-wrap">
          <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">
            <rect x="3" y="3" width="18" height="18" rx="2"/>
            <path d="M3 9h18M9 21V9"/>
          </svg>
        </div>
        <div class="ag-step-title">Results + summary</div>
        <div class="ag-step-desc">Annotated output with bounding boxes and per-class confidence summary</div>
      </div>
    </div>
  </div>

  <!-- Known Limitations -->
  <div class="ag-about-section">
    <div class="ag-about-section-header">
      <div class="ag-section-tag">Caveats</div>
      <h2>Known Limitations</h2>
    </div>
    <div class="ag-about-card">
      <div class="ag-limitations-list">
        <div class="ag-limitation-item">
          <div class="ag-limitation-icon">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="10"/><path d="M12 8v4m0 4h.01"/></svg>
          </div>
          <div>
            <div class="ag-limitation-title">Aerial vehicle perspective</div>
            <div class="ag-limitation-desc">Cars look very different from directly above — the model is less reliable for aerial vehicle detection than pedestrian detection. Always verify vehicle detections manually.</div>
          </div>
        </div>
        <div class="ag-limitation-item">
          <div class="ag-limitation-icon">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="10"/><path d="M12 8v4m0 4h.01"/></svg>
          </div>
          <div>
            <div class="ag-limitation-title">Partial occlusion</div>
            <div class="ag-limitation-desc">Objects behind or underneath other objects — e.g., a person on a car roof — are often missed. Detection quality degrades in densely cluttered scenes.</div>
          </div>
        </div>
        <div class="ag-limitation-item">
          <div class="ag-limitation-icon">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="10"/><path d="M12 8v4m0 4h.01"/></svg>
          </div>
          <div>
            <div class="ag-limitation-title">Small and distant objects</div>
            <div class="ag-limitation-desc">At 640x640 px input resolution, small objects below ~16x16 px in the source image may fall below the detection threshold. Increase input resolution (up to 1280 px) for better small-object recall.</div>
          </div>
        </div>
        <div class="ag-limitation-item">
          <div class="ag-limitation-icon">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="10"/><path d="M12 8v4m0 4h.01"/></svg>
          </div>
          <div>
            <div class="ag-limitation-title">Rescuer class not yet active</div>
            <div class="ag-limitation-desc">The rescuer class requires a dedicated labeled dataset to differentiate responders in uniform from civilians. Until then, rescue personnel may be classified as citizens.</div>
          </div>
        </div>
      </div>
    </div>
    <div class="ag-training-note">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
      Models trained on VisDrone + FloodNet aerial imagery. Run <code>./venv/bin/python training/pipeline.py</code> to reproduce training.
    </div>
  </div>

</div>
"""

# ──────────────────────────────────────────────
# Detection helpers
# ──────────────────────────────────────────────
def get_model_path(model_variant):
    local_path = os.path.join(os.path.dirname(__file__), "weights", f"{model_variant}.pt")
    if os.path.exists(local_path):
        return local_path
    root_path = os.path.join(os.path.dirname(__file__), "..", "experiments", model_variant, "best.pt")
    if os.path.exists(root_path):
        return root_path
    raise FileNotFoundError(
        f"Model weights not found for {model_variant}. "
        f"Place {model_variant}.pt in app/weights/ or experiments/{model_variant}/"
    )


def remap_class_name(name):
    return CLASS_REMAP.get(name, name)


def costum_bounding_box(image, results):
    annotated_image = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1

    class_names = results[0].names
    class_colors = {0: (255, 0, 0), 1: (255, 255, 0), 2: (0, 255, 0),
                    3: (0, 0, 255), 4: (255, 0, 255), 5: (0, 255, 255)}
    font_colors  = {0: (255, 255, 255), 1: (0, 0, 0), 2: (0, 0, 0),
                    3: (255, 255, 255), 4: (255, 255, 255), 5: (0, 0, 0)}

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        box_color  = class_colors.get(int(box.cls[0]), (255, 255, 255))
        text_color = font_colors.get(int(box.cls[0]), (0, 0, 0))
        raw_name   = class_names[int(box.cls[0])]
        display_name = remap_class_name(raw_name)
        label = f"{display_name} {float(box.conf[0]):.2f}"

        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, thickness)
        text_x = x1
        text_y = y1 if y1 - text_h < 0 else y1
        cv2.rectangle(annotated_image, (text_x, text_y - text_h), (text_x + text_w, text_y), box_color, -1)
        cv2.putText(annotated_image, label, (text_x, text_y - 2), font, font_scale, text_color, thickness, cv2.LINE_AA)
        cv2.rectangle(annotated_image, (x1, y1), (x2, y2), box_color, 2)

    return annotated_image


def build_summary_html(class_counts):
    total = sum(class_counts.values())

    legend_html = """
    <div class="ag-legend">
        <span><span class="ag-legend-dot" style="background:#e05252;"></span>citizen</span>
        <span><span class="ag-legend-dot" style="background:#2d9c5a;"></span>rescuer</span>
        <span><span class="ag-legend-dot" style="background:#d4850a;"></span>vehicle</span>
    </div>"""

    def class_icon(cls):
        if cls == "citizen":
            return """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="7" r="4"/><path d="M5.5 21a7.5 7.5 0 0 1 13 0"/></svg>"""
        if cls == "rescuer":
            return """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z"/></svg>"""
        return """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M5 17H3a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v9a2 2 0 0 1-2 2h-1"/><circle cx="7.5" cy="17.5" r="2.5"/><circle cx="17.5" cy="17.5" r="2.5"/></svg>"""

    def untrained_warning_icon():
        return """<svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round"><path d="M12 9v4m0 4h.01M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/></svg>"""

    if total == 0:
        return f"""
        <div class="ag-results-panel">
            <div class="ag-results-header">
                <div class="ag-results-title">Detection Results</div>
                <div class="ag-results-badge">0 total</div>
            </div>
            <div class="ag-results-body">
                {legend_html}
                <div class="ag-empty-state">
                    <div class="ag-empty-icon-wrap">
                        <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
                    </div>
                    <div class="ag-empty-text">No detections found</div>
                    <div class="ag-empty-sub">Try lowering the confidence threshold</div>
                </div>
            </div>
        </div>"""

    cards_html = ""
    for cls, count in class_counts.items():
        pct = min(100, int((count / max(total, 1)) * 100))
        cards_html += f"""
        <div class="ag-class-card">
            <div class="ag-class-icon {cls}">{class_icon(cls)}</div>
            <div class="ag-class-info">
                <div class="ag-class-name">{cls}</div>
                <div class="ag-confidence-bar">
                    <div class="ag-confidence-fill" style="width:{pct}%"></div>
                </div>
            </div>
            <div class="ag-class-count">
                <span class="ag-count-badge">{count} found</span>
            </div>
        </div>"""

    rescuer_count = class_counts.get("rescuer", 0)
    rescuer_notice = ""
    if rescuer_count == 0:
        rescuer_notice = f"""
        <div class="ag-class-card" style="opacity:0.55;">
            <div class="ag-class-icon rescuer">{class_icon("rescuer")}</div>
            <div class="ag-class-info">
                <div class="ag-class-name">rescuer</div>
            </div>
            <div class="ag-class-count">
                <span class="ag-class-badge-untrained">{untrained_warning_icon()} not yet trained</span>
            </div>
        </div>"""
    disclaimer_html = """
    <div class="ag-disclaimer">
        Vehicles from above, partially occluded objects, and small/distant figures may be missed.
        Trained on VisDrone + FloodNet aerial imagery.
    </div>"""

    return f"""
    <div class="ag-results-panel">
        <div class="ag-results-header">
            <div class="ag-results-title">Detection Results</div>
            <div class="ag-results-badge">{total} total</div>
        </div>
        <div class="ag-results-body">
            {legend_html}
            {cards_html}
            {rescuer_notice}
            {disclaimer_html}
        </div>
    </div>"""


# ──────────────────────────────────────────────
# Detection functions
# ──────────────────────────────────────────────
def image_detection(image, conf_threshold, model_variant):
    image_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    weights_path = get_model_path(model_variant)
    model_image = YOLO(weights_path)
    results = model_image(image_bgr, conf=conf_threshold)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    annotated_image = costum_bounding_box(image_rgb, results)

    class_counts = {}
    for box in results[0].boxes:
        raw_name = results[0].names[int(box.cls[0])]
        remapped = remap_class_name(raw_name)
        class_counts[remapped] = class_counts.get(remapped, 0) + 1

    summary_html = build_summary_html(class_counts)
    return Image.fromarray(annotated_image), summary_html


def video_detection(video_path, conf_threshold, model_variant, frame_skip=3):
    cap = cv2.VideoCapture(video_path)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)

    temp_video_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    out = cv2.VideoWriter(temp_video_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_count = 0
    last_annotated_frame = None
    class_counts = {}

    weights_path = get_model_path(model_variant)
    model_video = YOLO(weights_path)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_skip == 0:
            results = model_video(frame, conf=conf_threshold)
            annotated_frame = costum_bounding_box(frame, results)
            for c in results[0].boxes.cls:
                raw_name = results[0].names[int(c)]
                remapped = remap_class_name(raw_name)
                class_counts[remapped] = class_counts.get(remapped, 0) + 1
            last_annotated_frame = annotated_frame
        else:
            annotated_frame = last_annotated_frame if last_annotated_frame is not None else frame
        out.write(annotated_frame)
        frame_count += 1

    cap.release()
    out.release()
    summary_html = build_summary_html(class_counts)
    return temp_video_path, summary_html, PROCESSING_HTML


# ──────────────────────────────────────────────
# Gradio UI
# ──────────────────────────────────────────────
with gr.Blocks(title="AquaGuard Drone CV") as app:
    gr.HTML(HEADER_HTML)

    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label="Upload an Image", type="pil")
                gr.Markdown("**Confidence Threshold**")
                conf_threshold = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.05, value=0.30,
                    info="Scores below this threshold are hidden. Default 0.30 — lower to see more detections, higher for fewer but more confident ones.",
                    show_label=False,
                )
                gr.Markdown("**Select Model**")
                output_model = gr.Dropdown(
                    ["yolov11n", "yolov11s", "yolov11m", "yolov11l"],
                    value="yolov11m",
                    show_label=False,
                    info="yolov11n: 5.2 MB / Fastest / 85.3% mAP  &mdash;  yolov11s: 18 MB / Fast / 86.9% mAP  &mdash;  yolov11m: 39 MB / Medium / 86.2% (default)  &mdash;  yolov11l: 49 MB / Slowest / 86.1% mAP",
                )
                run_image_btn = gr.Button("Analyze Image", variant="primary", interactive=False, elem_classes="ag-analyze-btn")
            with gr.Column(scale=1):
                output_image = gr.Image(label="Processed Image", elem_classes="ag-output-media")
                output_summary = gr.HTML(value=EMPTY_STATE_HTML, show_label=False)

        run_image_btn.click(fn=image_detection, inputs=[image, conf_threshold, output_model], outputs=[output_image, output_summary])

        def enable_image_btn():
            return gr.update(interactive=True)

        image.change(fn=enable_image_btn, outputs=run_image_btn)

    with gr.Tab("Video"):
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Upload a Video", autoplay=True)
                gr.Markdown("**Confidence Threshold**")
                conf_threshold_v = gr.Slider(
                    minimum=0.0, maximum=1.0, step=0.05, value=0.30,
                    info="Scores below this threshold are hidden. Default 0.30.",
                    show_label=False,
                )
                gr.Markdown("**Select Model**")
                output_model_v = gr.Dropdown(
                    ["yolov11n", "yolov11s", "yolov11m", "yolov11l"],
                    value="yolov11m",
                    show_label=False,
                    info="Same model variants as the Image tab.",
                )
                run_video_btn = gr.Button("Analyze Video", variant="primary", interactive=False, elem_classes="ag-analyze-btn")
            with gr.Column(scale=1):
                output_video = gr.Video(label="Processed Video", autoplay=True, elem_classes="ag-output-media")
                output_summary_v = gr.HTML(value=EMPTY_STATE_HTML, show_label=False)
                video_status = gr.HTML(value=EMPTY_STATE_HTML, show_label=False)

        run_video_btn.click(fn=video_detection, inputs=[video, conf_threshold_v, output_model_v],
                            outputs=[output_video, output_summary_v, video_status])

        def enable_video_btn():
            return gr.update(interactive=True)

        video.change(fn=enable_video_btn, outputs=run_video_btn)
        video.change(fn=lambda: PROCESSING_HTML, outputs=video_status)

    with gr.Tab("About"):
        gr.HTML(ABOUT_HTML)

    gr.HTML(FOOTER_HTML)

app.launch(
    theme=theme,
    css=CUSTOM_CSS,
)
