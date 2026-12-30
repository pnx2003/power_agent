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


def density_curve_paths(x0: float, y0: float, w: float, h: float, fn):
    """Sample a 1D density function fn(u) on u in [0, 1] into SVG stroke and fill paths."""
    n = 96
    pts = []
    for i in range(n + 1):
        u = i / n
        val = fn(u)
        px = x0 + u * w
        py = y0 - val * h
        pts.append(f"{px:.1f},{py:.1f}")
    stroke_d = "M " + " L ".join(pts)
    fill_d = f"M {x0:.1f},{y0:.1f} L " + " L ".join(pts) + f" L {x0 + w:.1f},{y0:.1f} Z"
    return stroke_d, fill_d


def build_method_overview():
    """Render Figure 1 closely matching the user's reference aesthetic:
    - Airy white canvas, minimal boxes, zero redundant filler lines
    - Compact pale-blue highlight zone + pale-cream inner routing card (matching reference)
    - Sparkline drawn directly on pale-blue zone (no nested white box)
    - Crisp Helvetica Neue + STIXGeneral math, 100% planar clockwise loop (0 crossings)
    """
    W, H = 980, 396

    BLK = "#111111"
    DARK = "#2B2B2B"
    DASH_GRAY = "#525252"
    ICE_BLUE = "#DCE8F7"
    CREAM = "#FDF0C8"
    MINT = "#D9EFE0"
    GOLD = "#FDE073"
    CORAL_BG = "#FADBD8"
    GAUSS_BLUE = "#7AB8E8"
    GAUSS_RED = "#F27970"
    GAUSS_GREEN = "#62B88B"
    SNOW_BLUE = "#2E6FD1"
    RED_TXT = "#B91C1C"
    GREEN_TXT = "#15803D"

    # Sparkline directly on pale-blue zone (x=366..506, baseline y=330, peak y=282)
    spark_pts = [
        (368, 330), (382, 330),
        (382, 306), (400, 306),
        (400, 282), (422, 282),
        (422, 298), (440, 298),
        (440, 314), (458, 314),
        (458, 330), (502, 330),
    ]
    spark_d = "M " + " L ".join(f"{x},{y}" for x, y in spark_pts)
    spark_fill = "M 368,330 L " + " L ".join(f"{x},{y}" for x, y in spark_pts) + " L 502,330 Z"

    # Panel (b) Top Graph: Exploratory Recovery (x=730..960, w=230, baseline y=126, h=60)
    def p0_exp(u):
        return 0.88 * math.exp(-((u - 0.28) / 0.12) ** 2) + 0.18 * math.exp(-((u - 0.74) / 0.13) ** 2)

    def fcd_exp(u):
        return 0.44 * math.exp(-((u - 0.28) / 0.16) ** 2) + 0.66 * math.exp(-((u - 0.74) / 0.14) ** 2)

    def stat_exp(u):
        return 0.99 * math.exp(-((u - 0.28) / 0.068) ** 2) + 0.03 * math.exp(-((u - 0.74) / 0.09) ** 2)

    p0_e_s, p0_e_f = density_curve_paths(730, 126, 230, 60, p0_exp)
    fq_e_s, fq_e_f = density_curve_paths(730, 126, 230, 60, fcd_exp)
    st_e_s, _ = density_curve_paths(730, 126, 230, 60, stat_exp)

    # Panel (b) Middle Graph: Precision Repair (x=730..960, w=230, baseline y=238, h=58)
    def p0_prc(u):
        return 0.56 * math.exp(-((u - 0.30) / 0.15) ** 2) + 0.30 * math.exp(-((u - 0.68) / 0.17) ** 2)

    def fcd_prc(u):
        return 0.96 * math.exp(-((u - 0.30) / 0.078) ** 2) + 0.05 * math.exp(-((u - 0.68) / 0.13) ** 2)

    p0_p_s, p0_p_f = density_curve_paths(730, 238, 230, 58, p0_prc)
    fq_p_s, fq_p_f = density_curve_paths(730, 238, 230, 58, fcd_prc)

    def snowflake_svg(cx, cy, r=6.8):
        lines = []
        for deg in (0, 60, 120):
            rad = math.radians(deg)
            dx, dy = r * math.cos(rad), r * math.sin(rad)
            lines.append(f'<line x1="{cx-dx:.1f}" y1="{cy-dy:.1f}" x2="{cx+dx:.1f}" y2="{cy+dy:.1f}" stroke="{SNOW_BLUE}" stroke-width="1.35" stroke-linecap="round"/>')
            for sgn in (-1, 1):
                bx, by = cx + sgn * 0.62 * dx, cy + sgn * 0.62 * dy
                for bdeg in (deg + 42, deg - 42):
                    brad = math.radians(bdeg)
                    tx, ty = bx + sgn * 2.4 * math.cos(brad), by + sgn * 2.4 * math.sin(brad)
                    lines.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{SNOW_BLUE}" stroke-width="1.05" stroke-linecap="round"/>')
        return "\n    ".join(lines)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .hdr {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-weight: 700; fill: {BLK}; }}
      .lbl {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-weight: 400; fill: {BLK}; }}
      .lbl-b {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-weight: 700; fill: {BLK}; }}
      .math {{ font-family: "STIXGeneral", "Times New Roman", Times, serif; font-style: italic; fill: {BLK}; }}
      .math-rm {{ font-family: "STIXGeneral", "Times New Roman", Times, serif; font-style: normal; fill: {BLK}; }}
      .mono {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; fill: {BLK}; }}
    </style>

    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">
      <path d="M 0 1.4 L 9 5 L 0 8.6 z" fill="{BLK}"/>
    </marker>
    <marker id="arr-sm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.2" markerHeight="5.2" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{BLK}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{RED_TXT}"/>
    </marker>
  </defs>

  <!-- Pure white academic canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}"/>

  <!-- Vertical panel divider -->
  <line x1="706" y1="8" x2="706" y2="388" stroke="#B0B7C3" stroke-width="1.0"/>

  <!-- =================================================================== -->
  <!-- PANEL (a): Online Feedback-Conditioned Decoding                     -->
  <!-- =================================================================== -->
  <text x="12" y="24" class="hdr" font-size="16.5">(a) Online Feedback-Conditioned Decoding (FCD)</text>

  <!-- Clean top return loop: o_t -> History h_t+1 -->
  <path d="M 622 86 L 622 44 L 68 44 L 68 70" fill="none" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>
  <rect x="264" y="34" width="174" height="20" fill="{WHITE}"/>
  <text x="351" y="48.5" class="lbl" font-size="12.5" text-anchor="middle">Append (<tspan class="math" font-size="13.5">z</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">, </tspan><tspan class="math" font-size="13.5">a</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">, </tspan><tspan class="math" font-size="13.5">o</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">) → </tspan><tspan class="math" font-size="13.5">h</tspan><tspan dy="2" font-size="9.5" class="math-rm">t+1</tspan></text>

  <!-- 1. History Strip -->
  <text x="68" y="85" class="lbl-b" font-size="13" text-anchor="middle">History <tspan class="math" font-size="14">h</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan></text>
  <rect x="12" y="93" width="112" height="58" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.05" stroke-dasharray="4,3"/>
  <rect x="18" y="109" width="22" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="29" y="126.5" class="math" font-size="13.5" text-anchor="middle">x</text>
  <rect x="40" y="109" width="26" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="53" y="126.5" class="math" font-size="13" text-anchor="middle">z<tspan dy="2.5" font-size="8.5" class="math-rm">&lt;t</tspan></text>
  <rect x="66" y="109" width="26" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="79" y="126.5" class="math" font-size="13" text-anchor="middle">a<tspan dy="2.5" font-size="8.5" class="math-rm">&lt;t</tspan></text>
  <rect x="92" y="109" width="26" height="26" fill="{GOLD}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="105" y="126.5" class="math" font-size="13" text-anchor="middle">o<tspan dy="2.5" font-size="8.5" class="math-rm">&lt;t</tspan></text>

  <!-- Arrow History -> Frozen LLM -->
  <line x1="124" y1="122" x2="144" y2="122" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- 2. Frozen LLM Trapezoid -->
  <polygon points="148,78 212,92 212,152 148,166" fill="#EEF4FC" stroke="{DARK}" stroke-width="1.2"/>
  {snowflake_svg(163, 98, 6.5)}
  <text x="181" y="122" class="lbl-b" font-size="13" text-anchor="middle">Frozen</text>
  <text x="181" y="139" class="lbl-b" font-size="13" text-anchor="middle">LLM</text>

  <!-- Arrow LLM -> Reweight circle -->
  <line x1="212" y1="122" x2="241" y2="122" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>
  <text x="227" y="113" class="math" font-size="13.5" text-anchor="middle">p<tspan dy="2" font-size="9.5" class="math-rm">0</tspan></text>

  <!-- 3. Exponential Reweighting Operator Circle (cx=257, cy=122) -->
  <circle cx="257" cy="122" r="13.5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.25"/>
  <line x1="248" y1="113" x2="266" y2="131" stroke="{BLK}" stroke-width="1.15"/>
  <line x1="266" y1="113" x2="248" y2="131" stroke="{BLK}" stroke-width="1.15"/>
  <text x="257" y="96" class="math" font-size="14" font-weight="700" text-anchor="middle">q<tspan dy="2" font-size="9.5">φ</tspan></text>

  <!-- Arrow Reweight -> Phase-Separated Generation -->
  <line x1="270.5" y1="122" x2="292" y2="122" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- 4. Phase-Separated Decoding Output -->
  <text x="398" y="85" class="lbl-b" font-size="13" text-anchor="middle">Split at &lt;/think&gt; (Prefix Reuse)</text>
  <rect x="296" y="93" width="204" height="66" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.05" stroke-dasharray="4,3"/>

  <rect x="304" y="104" width="22" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="315" y="121.5" class="math" font-size="13" text-anchor="middle">z<tspan dy="2" font-size="9" class="math-rm">1</tspan></text>
  <text x="335" y="121" class="lbl" font-size="13" text-anchor="middle">…</text>
  <rect x="344" y="104" width="24" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="356" y="121.5" class="math" font-size="13" text-anchor="middle">z<tspan dy="2" font-size="9" class="math-rm">m</tspan></text>
  <text x="336" y="148" class="lbl" font-size="12" text-anchor="middle">Thought <tspan class="math" font-size="13">z</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan></text>

  <line x1="398" y1="97" x2="398" y2="155" stroke="{BLK}" stroke-width="1.15" stroke-dasharray="3,2.5"/>
  <rect x="372" y="108" width="52" height="19" rx="3" fill="{WHITE}" stroke="{BLK}" stroke-width="0.95"/>
  <text x="398" y="121" class="mono" font-size="9.5" font-weight="700" text-anchor="middle">&lt;/think&gt;</text>

  <rect x="428" y="104" width="22" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="439" y="121.5" class="math" font-size="13" text-anchor="middle">a<tspan dy="2" font-size="9" class="math-rm">1</tspan></text>
  <text x="459" y="121" class="lbl" font-size="13" text-anchor="middle">…</text>
  <rect x="468" y="104" width="24" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="480" y="121.5" class="math" font-size="13" text-anchor="middle">a<tspan dy="2" font-size="9" class="math-rm">k</tspan></text>
  <text x="460" y="148" class="lbl" font-size="12" text-anchor="middle">Action <tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan></text>

  <!-- Arrow Generation -> Sandbox -->
  <line x1="500" y1="122" x2="517" y2="122" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- 5. Sandbox + Stacked Observation Cards -->
  <rect x="521" y="100" width="66" height="44" rx="5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.2"/>
  <text x="554" y="119" class="lbl-b" font-size="12.5" text-anchor="middle">Sandbox</text>
  <text x="554" y="136" class="lbl" font-size="12" text-anchor="middle">Exec <tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan></text>

  <line x1="587" y1="122" x2="601" y2="122" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <rect x="611" y="92" width="38" height="44" rx="4" fill="{WHITE}" stroke="{DARK}" stroke-width="0.95"/>
  <rect x="607" y="96" width="38" height="44" rx="4" fill="#FFF8DC" stroke="{DARK}" stroke-width="0.95"/>
  <rect x="603" y="100" width="38" height="44" rx="4" fill="{GOLD}" stroke="{DARK}" stroke-width="1.05"/>
  <text x="622" y="127" class="math" font-size="15.5" font-weight="700" text-anchor="middle">o<tspan dy="2" font-size="10.5" class="math-rm">t</tspan></text>
  <text x="622" y="160" class="lbl" font-size="12" text-anchor="middle">Public Obs</text>

  <!-- Bare, clean equation in open whitespace (just like L_OKP / L_OMB in reference!) -->
  <text x="438" y="186" class="math-rm" font-size="13.5" text-anchor="middle">
    <tspan class="math">q</tspan><tspan dy="2" font-size="9.5" class="math">φ</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>) ∝ <tspan class="math">p</tspan><tspan dy="2" font-size="9.5">0</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>)<tspan dy="-4.5" font-size="10" class="math">α</tspan><tspan dy="4.5"> exp[−</tspan><tspan class="math">λc</tspan>(<tspan class="math">v</tspan>,<tspan class="math">h</tspan>)],   <tspan class="math">α</tspan>=<tspan class="math">T</tspan><tspan dy="2" font-size="9.5">0</tspan><tspan dy="-2">/</tspan><tspan class="math">T</tspan>,  <tspan class="math">λ</tspan>=(<tspan class="math">ρ</tspan>−<tspan class="math">ρ</tspan><tspan dy="2" font-size="9.5">0</tspan><tspan dy="-2">)/</tspan><tspan class="math">T</tspan>
  </text>

  <!-- =================================================================== -->
  <!-- BOTTOM RIGHT (OPEN WHITE CANVAS!): Public Feedback Extraction       -->
  <!-- =================================================================== -->
  <line x1="622" y1="166" x2="622" y2="206" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <text x="622" y="224" class="lbl-b" font-size="13" text-anchor="middle">Public Feedback</text>

  <rect x="556" y="234" width="132" height="38" rx="5" fill="{CORAL_BG}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="622" y="250" class="lbl-b" font-size="12" text-anchor="middle">Error (<tspan class="math" font-size="12.5">e</tspan><tspan dy="1.5" font-size="8" class="math-rm">t</tspan><tspan dy="-4" font-size="8" class="math-rm">err</tspan><tspan dy="2.5">)</tspan></text>
  <text x="622" y="265.5" class="lbl" font-size="11" text-anchor="middle">exit ≠ 0 · 404</text>

  <rect x="556" y="280" width="132" height="38" rx="5" fill="{GOLD}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="622" y="296" class="lbl-b" font-size="12" text-anchor="middle">Loop (<tspan class="math" font-size="12.5">e</tspan><tspan dy="1.5" font-size="8" class="math-rm">t</tspan><tspan dy="-4" font-size="8" class="math-rm">loop</tspan><tspan dy="2.5">)</tspan></text>
  <text x="622" y="311.5" class="lbl" font-size="11" text-anchor="middle">repeated (a, o)</text>

  <rect x="556" y="326" width="132" height="38" rx="5" fill="{WHITE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="622" y="342" class="lbl-b" font-size="12" text-anchor="middle">Syntax (<tspan class="math" font-size="12.5">κ</tspan><tspan dy="1.5" font-size="8" class="math-rm">t</tspan><tspan dy="-1.5">)</tspan></text>
  <text x="622" y="357.5" class="lbl" font-size="11" text-anchor="middle">bad JSON / args</text>

  <!-- Arrow LEFT: Public Feedback -> Pale-Blue Controller Zone -->
  <line x1="556" y1="298" x2="532" y2="298" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- =================================================================== -->
  <!-- BOTTOM LEFT-CENTER: COMPACT PALE-BLUE HIGHLIGHT ZONE (like ref!)    -->
  <!-- =================================================================== -->
  <rect x="14" y="206" width="514" height="176" rx="12" fill="{ICE_BLUE}"/>

  <!-- LEFT inside pale-blue zone: Pale-Cream Inner Card (Channel Routing) -->
  <rect x="28" y="220" width="302" height="148" rx="8" fill="{CREAM}"/>
  <text x="179" y="242" class="lbl-b" font-size="13.5" text-anchor="middle">Phase-Separated Routing</text>
  <line x1="42" y1="252" x2="316" y2="252" stroke="#D1BA78" stroke-width="0.85"/>

  <!-- Row 1: Exploratory -->
  <rect x="38" y="264" width="76" height="32" rx="4" fill="{CORAL_BG}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="76" y="284.5" class="lbl-b" font-size="12" text-anchor="middle">Explore</text>
  <text x="122" y="278" class="lbl" font-size="12"><tspan class="lbl-b">Thought:</tspan> <tspan class="math" font-size="13">T</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">z</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4" class="math-rm">+Δ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">T</tspan><tspan dy="-1.8" class="math" font-size="13">u</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan><tspan dy="-1.8" class="math-rm">, </tspan><tspan class="math" font-size="13">ρ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">z</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4" class="math-rm">+Δ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">ρ</tspan><tspan dy="-1.8" class="math" font-size="13">u</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan></text>
  <text x="122" y="294" class="lbl" font-size="11.2">Action fixed at anchor <tspan class="math" font-size="12.2">p</tspan><tspan dy="1.5" font-size="8" class="math-rm">0</tspan></text>

  <!-- Row 2: Precision -->
  <rect x="38" y="308" width="76" height="32" rx="4" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="76" y="328.5" class="lbl-b" font-size="12" text-anchor="middle">Precision</text>
  <text x="122" y="322" class="lbl" font-size="12"><tspan class="lbl-b">Action:</tspan> (<tspan class="math" font-size="13">T</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">a</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">prec</tspan><tspan dy="2.4" class="math-rm">, </tspan><tspan class="math" font-size="13">ρ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">a</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">prec</tspan><tspan dy="2.4">)</tspan></text>
  <text x="122" y="338" class="lbl" font-size="11.2">Thought fixed at anchor <tspan class="math" font-size="12.2">p</tspan><tspan dy="1.5" font-size="8" class="math-rm">0</tspan></text>

  <text x="179" y="359" class="lbl" font-size="11.2" text-anchor="middle">Clean (<tspan class="math" font-size="12.2">r</tspan><tspan dy="1.5" font-size="8" class="math-rm">t</tspan><tspan dy="-1.5">=0): both at anchor </tspan><tspan class="math" font-size="12.2">p</tspan><tspan dy="1.5" font-size="8" class="math-rm">0</tspan></text>

  <!-- Arrow LEFT inside pale-blue zone: Sparkline -> Routing -->
  <line x1="354" y1="298" x2="334" y2="298" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- RIGHT inside pale-blue zone: Bounded State Sparkline DIRECTLY on pale-blue (no nested box!) -->
  <text x="438" y="232" class="lbl-b" font-size="13" text-anchor="middle">Bounded State (<tspan class="math" font-size="13.8">r</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan><tspan dy="-2">, </tspan><tspan class="math" font-size="13.8">u</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan><tspan dy="-2">)</tspan></text>

  <line x1="364" y1="330" x2="512" y2="330" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr-sm)"/>
  <line x1="364" y1="330" x2="364" y2="254" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr-sm)"/>
  <text x="358" y="262" class="math" font-size="12.5" text-anchor="end">u<tspan dy="2" font-size="8.5" class="math-rm">t</tspan></text>
  <text x="515" y="334" class="math" font-size="12">t</text>

  <path d="{spark_fill}" fill="{WHITE}" opacity="0.72"/>
  <path d="{spark_d}" fill="none" stroke="#245399" stroke-width="2.0" stroke-linejoin="round"/>
  <circle cx="382" cy="306" r="3.2" fill="#D9534F"/>
  <circle cx="400" cy="282" r="3.2" fill="#D9534F"/>
  <circle cx="458" cy="330" r="3.2" fill="#2E8B57"/>

  <text x="408" y="271" class="lbl-b" font-size="11.5" style="fill:{RED_TXT}" text-anchor="middle">+η (W)</text>
  <text x="466" y="302" class="lbl" font-size="11.5" text-anchor="middle">×γ</text>
  <text x="486" y="322" class="lbl-b" font-size="11.5" style="fill:{GREEN_TXT}" text-anchor="middle">p<tspan dy="1.5" font-size="8">0</tspan></text>

  <text x="438" y="355" class="math-rm" font-size="12" text-anchor="middle"><tspan class="math">u</tspan><tspan dy="1.5" font-size="8.5">t</tspan><tspan dy="-1.5"> ∈ [0, 1],  </tspan><tspan class="math">r</tspan><tspan dy="1.5" font-size="8.5">t</tspan><tspan dy="-1.5"> ∈ {{0,…,W}}</tspan></text>

  <!-- Straight UP arrow: Routing -> Reweight circle (rendered ON TOP) -->
  <line x1="257" y1="220" x2="257" y2="139" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>
  <text x="247" y="185" class="lbl" font-size="12" text-anchor="end">(<tspan class="math" font-size="13">T</tspan>,<tspan class="math" font-size="13">ρ</tspan>)→(<tspan class="math" font-size="13">α</tspan>,<tspan class="math" font-size="13">λ</tspan>)</text>

  <!-- =================================================================== -->
  <!-- PANEL (b): Distribution Shaping & Legend                            -->
  <!-- =================================================================== -->
  <text x="718" y="24" class="hdr" font-size="16.5">(b) Distribution Shaping</text>

  <!-- Graph 1: Exploratory Recovery -->
  <text x="720" y="49" class="lbl-b" font-size="12.8">Exploratory (Thought, <tspan class="math" font-size="13.8">α</tspan>&lt;1, <tspan class="math" font-size="13.8">λ</tspan>&gt;0)</text>
  <line x1="726" y1="126" x2="968" y2="126" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>
  <line x1="726" y1="126" x2="726" y2="56" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>

  <path d="{p0_e_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_e_f}" fill="{GAUSS_RED}" opacity="0.42"/>
  <path d="{p0_e_s}" fill="none" stroke="#2E6FD1" stroke-width="1.5"/>
  <path d="{fq_e_s}" fill="none" stroke="#D9534F" stroke-width="1.8"/>
  <path d="{st_e_s}" fill="none" stroke="{DARK}" stroke-width="1.25" stroke-dasharray="3.5,2.5"/>

  <line x1="794" y1="62" x2="794" y2="126" stroke="{BLK}" stroke-width="0.95" stroke-dasharray="3,2.5"/>
  <line x1="900" y1="80" x2="900" y2="126" stroke="{BLK}" stroke-width="0.95" stroke-dasharray="3,2.5"/>
  <line x1="900" y1="113" x2="900" y2="91" stroke="{RED_TXT}" stroke-width="1.7" marker-end="url(#arr-red)"/>

  <text x="846" y="71" class="lbl" font-size="11.5" text-anchor="middle">Static <tspan class="math" font-size="12.5">α</tspan>&gt;1</text>
  <line x1="814" y1="68" x2="800" y2="72" stroke="{DARK}" stroke-width="0.95"/>
  <text x="932" y="80" class="lbl-b" font-size="11.5" style="fill:{RED_TXT}" text-anchor="middle">lifts fix</text>

  <text x="794" y="142" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">z</tspan><tspan dy="2" font-size="8.5" class="math-rm">repeat</tspan><tspan dy="-2"> (old)</tspan></text>
  <text x="900" y="142" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">z</tspan><tspan dy="2" font-size="8.5" class="math-rm">repair</tspan><tspan dy="-2"> (new)</tspan></text>

  <!-- Graph 2: Precision Repair -->
  <text x="720" y="168" class="lbl-b" font-size="12.8">Precision (Action, <tspan class="math" font-size="13.8">α</tspan>&gt;1)</text>
  <line x1="726" y1="238" x2="968" y2="238" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>
  <line x1="726" y1="238" x2="726" y2="176" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>

  <path d="{p0_p_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_p_f}" fill="{GAUSS_GREEN}" opacity="0.45"/>
  <path d="{p0_p_s}" fill="none" stroke="#2E6FD1" stroke-width="1.5"/>
  <path d="{fq_p_s}" fill="none" stroke="#2E8B57" stroke-width="1.8"/>
  <line x1="799" y1="180" x2="799" y2="238" stroke="{BLK}" stroke-width="0.95" stroke-dasharray="3,2.5"/>

  <text x="890" y="196" class="lbl-b" font-size="11.5" style="fill:{GREEN_TXT}" text-anchor="middle">valid tool syntax</text>
  <line x1="840" y1="193" x2="810" y2="196" stroke="#2E8B57" stroke-width="1.1"/>

  <text x="799" y="254" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="8.5" class="math-rm">valid</tspan></text>
  <text x="890" y="254" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="8.5" class="math-rm">malformed</tspan></text>

  <!-- Bottom-Right Dashed Legend Box -->
  <rect x="718" y="268" width="250" height="114" rx="6" fill="{WHITE}" stroke="{DASH_GRAY}" stroke-width="1.05" stroke-dasharray="4,3"/>

  {snowflake_svg(735, 286, 5.8)}
  <text x="750" y="290.5" class="lbl" font-size="11.8">Frozen LLM</text>

  <rect x="727" y="304" width="15" height="13" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="750" y="315" class="lbl" font-size="11.8">Thought <tspan class="math" font-size="12.8">z</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan></text>

  <rect x="727" y="328" width="15" height="13" fill="{MINT}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="750" y="339" class="lbl" font-size="11.8">Action <tspan class="math" font-size="12.8">a</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan></text>

  <rect x="727" y="352" width="15" height="13" fill="{GOLD}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="750" y="363" class="lbl" font-size="11.8">Public obs <tspan class="math" font-size="12.8">o</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan></text>

  <circle cx="852" cy="286" r="7" fill="{WHITE}" stroke="{BLK}" stroke-width="1.05"/>
  <line x1="847.5" y1="281.5" x2="856.5" y2="290.5" stroke="{BLK}" stroke-width="0.95"/>
  <line x1="856.5" y1="281.5" x2="847.5" y2="290.5" stroke="{BLK}" stroke-width="0.95"/>
  <text x="865" y="290.5" class="lbl" font-size="11.8">Reweight <tspan class="math" font-size="12.8">q</tspan><tspan dy="1.8" font-size="8.2" class="math">φ</tspan></text>

  <rect x="845" y="305" width="15" height="11" fill="{GAUSS_BLUE}" opacity="0.6" stroke="#2E6FD1" stroke-width="0.85"/>
  <text x="865" y="315" class="lbl" font-size="11.8">Anchor <tspan class="math" font-size="12.8">p</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">0</tspan></text>

  <rect x="845" y="329" width="15" height="11" fill="{GAUSS_RED}" opacity="0.6" stroke="#D9534F" stroke-width="0.85"/>
  <text x="865" y="339" class="lbl" font-size="11.8">Explore <tspan class="math" font-size="12.8">q</tspan><tspan dy="1.8" font-size="8.2" class="math">φ</tspan></text>

  <rect x="845" y="353" width="15" height="11" fill="{GAUSS_GREEN}" opacity="0.6" stroke="#2E8B57" stroke-width="0.85"/>
  <text x="865" y="363" class="lbl" font-size="11.8">Precision <tspan class="math" font-size="12.8">q</tspan><tspan dy="1.8" font-size="8.2" class="math">φ</tspan></text>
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
