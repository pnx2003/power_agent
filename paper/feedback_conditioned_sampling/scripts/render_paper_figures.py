"""Render publication-grade vector SVG, PDF, and PNG figures matching the manuscript's editorial style."""
import math
import subprocess
import tempfile
from pathlib import Path

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUT_DIR = Path(__file__).resolve().parents[1] / "figures"

# Editorial palette matching Figures 3 & 4 (success_cases & credit_review_case)
BG = "#F8F9FB"
WHITE = "#FFFFFF"
BORDER = "#C9D1DC"
INK = "#1E293B"
MUTED = "#526071"
SUBTLE = "#7A8699"
NAVY = "#2D4468"
NAVY_BG = "#EDF2F8"
NAVY_BD = "#B8C7DC"
VIOLET = "#5D5488"
VIOLET_BG = "#F2EFF9"
VIOLET_BD = "#C2B8DF"
EMERALD = "#2B7A62"
EMERALD_BG = "#ECF7F3"
EMERALD_BD = "#A7D4C5"
TERRA = "#A94438"
TERRA_BG = "#FCEFED"
TERRA_BD = "#E5B4AE"
AMBER = "#8A5A10"
AMBER_BG = "#FEF7E8"
AMBER_BD = "#E5C98E"
SLATE_BAR = "#A7B5C4"


def svg_to_pdf_and_png(svg_code: str, stem: str, width_px: int, height_px: int):
    svg_path = OUT_DIR / f"{stem}.svg"
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    svg_path.write_text(svg_code, encoding="utf-8")

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@page {{ size: {width_px}px {height_px}px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: {width_px}px; height: {height_px}px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: {width_px}px; height: {height_px}px; }}
</style></head><body>{svg_code}</body></html>"""

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
        html_path = Path(f.name)

    try:
        subprocess.run(
            [
                CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
                f"--print-to-pdf={pdf_path}",
                "--no-pdf-header-footer",
                html_path.as_uri(),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        subprocess.run(
            [
                CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
                f"--screenshot={png_path}",
                f"--window-size={width_px},{height_px + 140}",
                "--force-device-scale-factor=2",
                html_path.as_uri(),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        from PIL import Image
        img = Image.open(png_path)
        img = img.crop((0, 0, width_px * 2, height_px * 2))
        img.save(png_path)
    finally:
        html_path.unlink(missing_ok=True)


def mini_dist_paths(x0: float, y0: float, w: float, h: float, mode: str):
    """Generate SVG path strings for reference p0 (dashed) and reweighted q_phi (solid+fill)."""
    n = 64
    p0_pts, q_pts = [], []
    for i in range(n + 1):
        u = i / n
        p0 = 0.88 * math.exp(-((u - 0.28) / 0.14) ** 2) + 0.19 * math.exp(-((u - 0.74) / 0.16) ** 2)
        if mode == "broaden":
            q = 0.45 * math.exp(-((u - 0.28) / 0.23) ** 2) + 0.56 * math.exp(-((u - 0.72) / 0.23) ** 2)
        else:
            q = 0.96 * math.exp(-((u - 0.28) / 0.085) ** 2) + 0.05 * math.exp(-((u - 0.74) / 0.12) ** 2)
        px = x0 + u * w
        p0_pts.append(f"{px:.1f},{y0 - p0 * h:.1f}")
        q_pts.append(f"{px:.1f},{y0 - q * h:.1f}")

    p0_d = "M " + " L ".join(p0_pts)
    q_d = "M " + " L ".join(q_pts)
    fill_d = f"M {x0:.1f},{y0:.1f} L " + " L ".join(q_pts) + f" L {x0 + w:.1f},{y0:.1f} Z"
    return p0_d, q_d, fill_d


def build_method_overview():
    W, H = 1040, 412
    p0_b, q_b, fill_b = mini_dist_paths(712, 195, 72, 48, "broaden")
    p0_s, q_s, fill_s = mini_dist_paths(712, 326, 72, 48, "sharpen")

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .serif {{ font-family: Georgia, "Times New Roman", serif; }}
      .sans {{ font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; }}
      .mono {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; }}
      .italic {{ font-style: italic; }}
    </style>
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="{NAVY}"/>
    </marker>
    <marker id="arr-violet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="{VIOLET}"/>
    </marker>
    <marker id="arr-emerald" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="{EMERALD}"/>
    </marker>
  </defs>

  <!-- Outer card -->
  <rect x="6" y="6" width="{W - 12}" height="{H - 12}" rx="12" fill="{BG}" stroke="{BORDER}" stroke-width="1.2"/>

  <!-- Top formula bar -->
  <rect x="22" y="18" width="{W - 44}" height="44" rx="8" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <text x="38" y="45" class="serif" font-size="14" font-weight="700" fill="{NAVY}">Exponential Policy Reweighting:</text>
  <text x="278" y="45" class="serif" font-size="15.5" fill="{INK}">
    <tspan class="italic">q</tspan><tspan dy="3" font-size="11" class="italic">φ</tspan><tspan dy="-3">(</tspan><tspan class="italic">v</tspan> | <tspan class="italic">h</tspan>) ∝ <tspan class="italic">p</tspan><tspan dy="3" font-size="11">0</tspan><tspan dy="-3">(</tspan><tspan class="italic">v</tspan> | <tspan class="italic">h</tspan>)<tspan dy="-6" font-size="11"><tspan class="italic">α</tspan>(<tspan class="italic">h</tspan>)</tspan><tspan dy="6"> exp[−</tspan><tspan class="italic">λ</tspan>(<tspan class="italic">h</tspan>)<tspan class="italic">c</tspan>(<tspan class="italic">v</tspan>, <tspan class="italic">h</tspan>)]
  </text>
  <line x1="688" y1="27" x2="688" y2="53" stroke="{BORDER}" stroke-width="1"/>
  <text x="706" y="45" class="serif" font-size="14.5" fill="{VIOLET}">
    <tspan class="italic">α</tspan>(<tspan class="italic">h</tspan>) = <tspan class="italic">T</tspan><tspan dy="3" font-size="10">0</tspan><tspan dy="-3"> / </tspan><tspan class="italic">T</tspan>,   <tspan class="italic">λ</tspan>(<tspan class="italic">h</tspan>) = (<tspan class="italic">ρ</tspan> − <tspan class="italic">ρ</tspan><tspan dy="3" font-size="10">0</tspan><tspan dy="-3">) / </tspan><tspan class="italic">T</tspan>
  </text>

  <!-- STAGE 1: Public Feedback -->
  <rect x="22" y="78" width="204" height="262" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.1"/>
  <path d="M 22 87 Q 22 78 31 78 L 217 78 Q 226 78 226 87 L 226 112 L 22 112 Z" fill="{NAVY_BG}" stroke="{BORDER}" stroke-width="1"/>
  <text x="124" y="100" class="serif" font-size="13.5" font-weight="700" fill="{NAVY}" text-anchor="middle">1. Public Feedback</text>

  <rect x="34" y="124" width="180" height="58" rx="6" fill="{TERRA_BG}" stroke="{TERRA_BD}" stroke-width="0.9"/>
  <text x="124" y="146" class="sans" font-size="12" font-weight="700" fill="{TERRA}" text-anchor="middle">Explicit Error (e<tspan dy="3" font-size="9">t</tspan><tspan dy="-6" font-size="9">err</tspan><tspan dy="3">)</tspan></text>
  <text x="124" y="168" class="sans" font-size="11" fill="{MUTED}" text-anchor="middle">Tool failure · exit ≠ 0 · syntax</text>

  <rect x="34" y="194" width="180" height="58" rx="6" fill="{AMBER_BG}" stroke="{AMBER_BD}" stroke-width="0.9"/>
  <text x="124" y="216" class="sans" font-size="12" font-weight="700" fill="{AMBER}" text-anchor="middle">Recurrence (e<tspan dy="3" font-size="9">t</tspan><tspan dy="-6" font-size="9">loop</tspan><tspan dy="3">)</tspan></text>
  <text x="124" y="238" class="sans" font-size="11" fill="{MUTED}" text-anchor="middle">Repeated (action, output) pair</text>

  <rect x="34" y="264" width="180" height="36" rx="6" fill="{BG}" stroke="{BORDER}" stroke-width="0.8"/>
  <text x="124" y="286" class="sans" font-size="11.2" fill="{INK}" text-anchor="middle">Error type <tspan class="serif italic">κ</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2"> (when typed)</tspan></text>

  <text x="124" y="324" class="sans italic" font-size="10.5" fill="{SUBTLE}" text-anchor="middle">Consumes public outputs only</text>

  <!-- STAGE 2: Bounded Intervention State -->
  <rect x="258" y="78" width="206" height="262" rx="9" fill="{VIOLET_BG}" stroke="{VIOLET_BD}" stroke-width="1.1"/>
  <path d="M 258 87 Q 258 78 267 78 L 455 78 Q 464 78 464 87 L 464 112 L 258 112 Z" fill="#E4DDF3" stroke="{VIOLET_BD}" stroke-width="1"/>
  <text x="361" y="100" class="serif" font-size="13.5" font-weight="700" fill="{VIOLET}" text-anchor="middle">2. Intervention State</text>

  <text x="361" y="135" class="sans" font-size="11.8" font-weight="700" fill="{INK}" text-anchor="middle">Trigger:  <tspan class="serif italic">e</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2"> = </tspan><tspan class="serif italic">e</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-5" font-size="8.5">err</tspan><tspan dy="3"> ∨ </tspan><tspan class="serif italic">e</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-5" font-size="8.5">loop</tspan></text>

  <rect x="270" y="148" width="182" height="62" rx="6" fill="{WHITE}" stroke="{VIOLET_BD}" stroke-width="0.9"/>
  <text x="282" y="171" class="sans" font-size="11.5" fill="{INK}">Window:   <tspan class="serif italic">r</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2"> ∈ {{0, …, </tspan><tspan class="serif italic">W</tspan>}}</text>
  <text x="282" y="196" class="sans" font-size="11.5" fill="{INK}">Pressure:  <tspan class="serif italic">u</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2"> ∈ [0, 1]</tspan></text>

  <text x="272" y="236" class="sans" font-size="11.2" fill="{VIOLET}" font-weight="600">• On trigger (e<tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2">=1):</tspan></text>
  <text x="284" y="254" class="sans" font-size="11" fill="{MUTED}"><tspan class="serif italic">r</tspan><tspan dy="2" font-size="8">t</tspan><tspan dy="-2"> ← </tspan><tspan class="serif italic">W</tspan>,  <tspan class="serif italic">u</tspan><tspan dy="2" font-size="8">t</tspan><tspan dy="-2"> ← min(1, </tspan><tspan class="serif italic">u</tspan><tspan dy="2" font-size="8">t−1</tspan><tspan dy="-2">+</tspan><tspan class="serif italic">η</tspan>)</text>

  <text x="272" y="280" class="sans" font-size="11.2" fill="{INK}" font-weight="600">• Clean cycle (e<tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2">=0):</tspan></text>
  <text x="284" y="298" class="sans" font-size="11" fill="{MUTED}"><tspan class="serif italic">r</tspan><tspan dy="2" font-size="8">t</tspan><tspan dy="-2"> ← max(0, </tspan><tspan class="serif italic">r</tspan><tspan dy="2" font-size="8">t−1</tspan><tspan dy="-2">−1),  </tspan><tspan class="serif italic">u</tspan><tspan dy="2" font-size="8">t</tspan><tspan dy="-2"> ← </tspan><tspan class="serif italic">γu</tspan><tspan dy="2" font-size="8">t−1</tspan></text>

  <text x="272" y="324" class="sans" font-size="11" fill="{EMERALD}" font-weight="600">• When r<tspan dy="2" font-size="8">t</tspan><tspan dy="-2">=0: revert to anchor p</tspan><tspan dy="2" font-size="8">0</tspan></text>

  <!-- STAGE 3a: Exploratory Recovery (Thought) -->
  <rect x="502" y="78" width="292" height="122" rx="9" fill="{WHITE}" stroke="{VIOLET_BD}" stroke-width="1.1"/>
  <path d="M 502 87 Q 502 78 511 78 L 785 78 Q 794 78 794 87 L 794 109 L 502 109 Z" fill="{VIOLET_BG}" stroke="{VIOLET_BD}" stroke-width="0.9"/>
  <text x="514" y="99" class="serif" font-size="12.5" font-weight="700" fill="{VIOLET}">3a. Exploratory Recovery (Thought)</text>

  <text x="514" y="131" class="sans" font-size="11.4" font-weight="700" fill="{INK}">Broaden thought (<tspan class="serif italic">α</tspan> &lt; 1, <tspan class="serif italic">λ</tspan> &gt; 0)</text>
  <text x="514" y="153" class="serif" font-size="11.8" fill="{VIOLET}"><tspan class="italic">T</tspan><tspan dy="2" font-size="8.5">z</tspan><tspan dy="-2"> = </tspan><tspan class="italic">T</tspan><tspan dy="2" font-size="8.5">z</tspan><tspan dy="-5" font-size="8.5">0</tspan><tspan dy="3"> + Δ</tspan><tspan dy="2" font-size="8.5">T</tspan><tspan dy="-2"><tspan class="italic">u</tspan></tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2">,  </tspan><tspan class="italic">ρ</tspan><tspan dy="2" font-size="8.5">z</tspan><tspan dy="-2"> = </tspan><tspan class="italic">ρ</tspan><tspan dy="2" font-size="8.5">z</tspan><tspan dy="-5" font-size="8.5">0</tspan><tspan dy="3"> + Δ</tspan><tspan dy="2" font-size="8.5">ρ</tspan><tspan dy="-2"><tspan class="italic">u</tspan></tspan><tspan dy="2" font-size="8.5">t</tspan></text>
  <text x="514" y="176" class="sans" font-size="10.8" fill="{MUTED}">Action stays at reference anchor</text>
  <text x="514" y="191" class="sans italic" font-size="9.8" fill="{SUBTLE}">Escapes loops without harming syntax</text>

  <!-- Mini dist 3a -->
  <line x1="710" y1="195" x2="786" y2="195" stroke="{BORDER}" stroke-width="0.9"/>
  <path d="{fill_b}" fill="#DDD6F3" opacity="0.72"/>
  <path d="{p0_b}" fill="none" stroke="#8A99AD" stroke-width="1.2" stroke-dasharray="3,2"/>
  <path d="{q_b}" fill="none" stroke="{VIOLET}" stroke-width="1.8"/>

  <!-- Split pill between 3a and 3b -->
  <rect x="526" y="206" width="244" height="19" rx="9" fill="{BG}" stroke="{BORDER}" stroke-width="0.8"/>
  <text x="648" y="219" class="sans" font-size="9.8" fill="{MUTED}" text-anchor="middle">Split at reasoning delimiter (prefix reuse) · or coupled</text>

  <!-- STAGE 3b: Precision Repair (Action) -->
  <rect x="502" y="231" width="292" height="109" rx="9" fill="{WHITE}" stroke="{EMERALD_BD}" stroke-width="1.1"/>
  <path d="M 502 240 Q 502 231 511 231 L 785 231 Q 794 231 794 240 L 794 261 L 502 261 Z" fill="{EMERALD_BG}" stroke="{EMERALD_BD}" stroke-width="0.9"/>
  <text x="514" y="251" class="serif" font-size="12.5" font-weight="700" fill="{EMERALD}">3b. Precision Repair (Action)</text>

  <text x="514" y="282" class="sans" font-size="11.4" font-weight="700" fill="{INK}">Sharpen action (<tspan class="serif italic">α</tspan> &gt; 1)</text>
  <text x="514" y="303" class="sans" font-size="10.8" fill="{EMERALD}">Syntax / arg error → (<tspan class="serif italic">T</tspan><tspan dy="2" font-size="8.2">a</tspan><tspan dy="-5" font-size="8.2">prec</tspan><tspan dy="3">, </tspan><tspan class="serif italic">ρ</tspan><tspan dy="2" font-size="8.2">a</tspan><tspan dy="-5" font-size="8.2">prec</tspan><tspan dy="3">)</tspan></text>
  <text x="514" y="324" class="sans" font-size="10.8" fill="{MUTED}">Thought stays at reference anchor</text>

  <!-- Mini dist 3b -->
  <line x1="710" y1="326" x2="786" y2="326" stroke="{BORDER}" stroke-width="0.9"/>
  <path d="{fill_s}" fill="#C8E9DD" opacity="0.72"/>
  <path d="{p0_s}" fill="none" stroke="#8A99AD" stroke-width="1.2" stroke-dasharray="3,2"/>
  <path d="{q_s}" fill="none" stroke="{EMERALD}" stroke-width="1.8"/>

  <!-- STAGE 4: Single-Trajectory Execution -->
  <rect x="826" y="78" width="192" height="262" rx="9" fill="{WHITE}" stroke="{BORDER}" stroke-width="1.1"/>
  <path d="M 826 87 Q 826 78 835 78 L 1009 78 Q 1018 78 1018 87 L 1018 112 L 826 112 Z" fill="{NAVY_BG}" stroke="{BORDER}" stroke-width="1"/>
  <text x="922" y="100" class="serif" font-size="13.5" font-weight="700" fill="{NAVY}" text-anchor="middle">4. Single Rollout</text>

  <text x="922" y="142" class="serif" font-size="12.5" fill="{VIOLET}" text-anchor="middle">Sample <tspan class="italic">z</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2"> ~ </tspan><tspan class="italic">q</tspan><tspan dy="2" font-size="9">z</tspan><tspan dy="-2">(· | </tspan><tspan class="italic">h</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">)</tspan></text>
  <text x="922" y="170" class="serif" font-size="12.5" fill="{EMERALD}" text-anchor="middle">Sample <tspan class="italic">a</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2"> ~ </tspan><tspan class="italic">q</tspan><tspan dy="2" font-size="9">a</tspan><tspan dy="-2">(· | </tspan><tspan class="italic">h</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">, </tspan><tspan class="italic">z</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">)</tspan></text>

  <rect x="840" y="192" width="164" height="62" rx="7" fill="{NAVY_BG}" stroke="{NAVY_BD}" stroke-width="0.9"/>
  <text x="922" y="217" class="sans" font-size="12" font-weight="700" fill="{NAVY}" text-anchor="middle">Execute action <tspan class="serif italic">a</tspan><tspan dy="2" font-size="9">t</tspan></text>
  <text x="922" y="239" class="sans" font-size="11.2" fill="{MUTED}" text-anchor="middle">Observe public <tspan class="serif italic">o</tspan><tspan dy="2" font-size="9">t</tspan></text>

  <text x="922" y="286" class="sans" font-size="11" fill="{INK}" font-weight="600" text-anchor="middle">Frozen model weights</text>
  <text x="922" y="306" class="sans italic" font-size="10.4" fill="{SUBTLE}" text-anchor="middle">Zero extra rollouts</text>
  <text x="922" y="323" class="sans italic" font-size="10.4" fill="{SUBTLE}" text-anchor="middle">Zero auxiliary models</text>

  <!-- Arrows -->
  <line x1="226" y1="209" x2="255" y2="209" stroke="{NAVY}" stroke-width="1.6" marker-end="url(#arr-navy)"/>
  <path d="M 464 185 Q 483 185 499 145" fill="none" stroke="{VIOLET}" stroke-width="1.6" marker-end="url(#arr-violet)"/>
  <path d="M 464 233 Q 483 233 499 282" fill="none" stroke="{EMERALD}" stroke-width="1.6" marker-end="url(#arr-emerald)"/>
  <path d="M 794 145 Q 810 185 823 185" fill="none" stroke="{VIOLET}" stroke-width="1.6" marker-end="url(#arr-violet)"/>
  <path d="M 794 282 Q 810 233 823 233" fill="none" stroke="{EMERALD}" stroke-width="1.6" marker-end="url(#arr-emerald)"/>

  <!-- Bottom feedback loop -->
  <path d="M 922 340 L 922 378 L 124 378 L 124 344" fill="none" stroke="{NAVY}" stroke-width="1.5" marker-end="url(#arr-navy)"/>
  <rect x="276" y="366" width="492" height="23" rx="6" fill="{BG}"/>
  <text x="522" y="382" class="sans" font-size="11.2" fill="{NAVY}" font-weight="600" text-anchor="middle">
    Append (<tspan class="serif italic">z</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2">, </tspan><tspan class="serif italic">a</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2">, </tspan><tspan class="serif italic">o</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-2">) to history </tspan><tspan class="serif italic">h</tspan><tspan dy="2" font-size="8.5">t+1</tspan><tspan dy="-2"> and pass completed cycle to controller</tspan>
  </text>

  <!-- Mini-curve legend -->
  <text x="792" y="356" class="sans italic" font-size="9.6" fill="{SUBTLE}" text-anchor="end">Mini curves: dashed = reference p<tspan dy="2" font-size="7.5">0</tspan><tspan dy="-2">, solid = reweighted q</tspan><tspan dy="2" font-size="7.5">φ</tspan></text>
</svg>"""
    svg_to_pdf_and_png(svg, "method_overview", W, H)


def build_audio_results():
    W, H = 560, 292
    models = ["Qwen3.5", "Qwen3.6", "GLM-5.3"]
    base_vals = [56.49, 61.07, 65.65]
    fcd_vals = [63.36, 64.12, 70.23]

    # Plot coordinates
    left, right, top, bottom = 64, 536, 48, 246
    plot_w = right - left
    plot_h = bottom - top
    y_max = 86.0

    def y_pos(v):
        return bottom - (v / y_max) * plot_h

    grid_lines = []
    for tick in [0, 20, 40, 60, 80]:
        yp = y_pos(tick)
        if tick > 0:
            grid_lines.append(
                f'<line x1="{left}" y1="{yp:.1f}" x2="{right}" y2="{yp:.1f}" stroke="{BORDER}" stroke-width="0.8" stroke-dasharray="3,3"/>'
            )
        grid_lines.append(
            f'<text x="{left - 10}" y="{yp + 4:.1f}" class="sans" font-size="11" fill="{MUTED}" text-anchor="end">{tick}</text>'
        )

    bars = []
    centers = [left + plot_w * (i + 0.5) / 3 for i in range(3)]
    bw = 44
    gap = 6
    for i, (m, b, f) in enumerate(zip(models, base_vals, fcd_vals)):
        cx = centers[i]
        bx = cx - bw - gap / 2
        fx = cx + gap / 2
        by, fy = y_pos(b), y_pos(f)
        bh, fh = bottom - by, bottom - fy
        delta = f - b

        # Base bar
        bars.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="3" fill="{SLATE_BAR}" stroke="#8B9BAC" stroke-width="0.8"/>')
        bars.append(f'<text x="{bx + bw / 2:.1f}" y="{by - 6:.1f}" class="sans" font-size="11" fill="{MUTED}" font-weight="600" text-anchor="middle">{b:.1f}</text>')

        # FCD bar
        bars.append(f'<rect x="{fx:.1f}" y="{fy:.1f}" width="{bw}" height="{fh:.1f}" rx="3" fill="{NAVY}" stroke="#1E304B" stroke-width="0.8"/>')
        bars.append(f'<text x="{fx + bw / 2:.1f}" y="{fy - 6:.1f}" class="sans" font-size="11.3" fill="{NAVY}" font-weight="700" text-anchor="middle">{f:.1f}</text>')

        # Delta pill
        pill_y = min(by, fy) - 34
        bars.append(f'<rect x="{cx - 32:.1f}" y="{pill_y:.1f}" width="64" height="20" rx="10" fill="{EMERALD_BG}" stroke="{EMERALD_BD}" stroke-width="0.9"/>')
        bars.append(f'<text x="{cx:.1f}" y="{pill_y + 13.8:.1f}" class="sans" font-size="10.5" font-weight="700" fill="{EMERALD}" text-anchor="middle">+{delta:.1f} pp</text>')

        # X-axis label
        bars.append(f'<text x="{cx:.1f}" y="{bottom + 24}" class="serif" font-size="13" font-weight="700" fill="{INK}" text-anchor="middle">{m}</text>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .serif {{ font-family: Georgia, "Times New Roman", serif; }}
      .sans {{ font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; }}
    </style>
  </defs>

  <rect x="4" y="4" width="{W - 8}" height="{H - 8}" rx="10" fill="{WHITE}" stroke="{BORDER}" stroke-width="1"/>
  <rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="{BG}"/>

  {''.join(grid_lines)}
  {''.join(bars)}

  <!-- Axes -->
  <line x1="{left}" y1="{top}" x2="{left}" y2="{bottom}" stroke="#94A3B8" stroke-width="1.1"/>
  <line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#94A3B8" stroke-width="1.1"/>

  <!-- Y label -->
  <text x="22" y="{(top + bottom) / 2:.1f}" class="serif" font-size="12.5" font-weight="700" fill="{NAVY}" text-anchor="middle" transform="rotate(-90 22 {(top + bottom) / 2:.1f})">Audio Execution Success (%)</text>

  <!-- Legend -->
  <rect x="{left + 8}" y="14" width="290" height="25" rx="6" fill="{BG}" stroke="{BORDER}" stroke-width="0.8"/>
  <rect x="{left + 18}" y="21" width="14" height="11" rx="2" fill="{SLATE_BAR}" stroke="#8B9BAC" stroke-width="0.7"/>
  <text x="{left + 38}" y="30.5" class="sans" font-size="11" fill="{INK}">Base (fixed)</text>
  <rect x="{left + 132}" y="21" width="14" height="11" rx="2" fill="{NAVY}" stroke="#1E304B" stroke-width="0.7"/>
  <text x="{left + 152}" y="30.5" class="sans" font-size="11" font-weight="600" fill="{NAVY}">FCD (manager only)</text>
</svg>"""
    svg_to_pdf_and_png(svg, "audio_results", W, H)


if __name__ == "__main__":
    build_method_overview()
    build_audio_results()
    print("Successfully rendered method_overview and audio_results (SVG, PDF, PNG).")
