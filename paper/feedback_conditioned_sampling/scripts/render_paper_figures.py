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
    """Render Figure 1 in authentic academic Illustrator style with:
    - Concrete, self-explanatory labels (no cryptic symbol soup)
    - Unified Helvetica Neue (labels) + STIXGeneral (LaTeX-grade math)
    - 100% planar clockwise loop with ZERO crossing lines
    """
    W, H = 990, 442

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
    BLUE_TXT = "#1D4ED8"
    GREEN_TXT = "#15803D"

    # Panel (a) Sparkline in Bounded State (x=384..514, baseline y=354, peak y=312)
    spark_pts = [
        (386, 354), (398, 354),
        (398, 333), (414, 333),
        (414, 312), (434, 312),
        (434, 327), (450, 327),
        (450, 340), (466, 340),
        (466, 354), (510, 354),
    ]
    spark_d = "M " + " L ".join(f"{x},{y}" for x, y in spark_pts)
    spark_fill = "M 386,354 L " + " L ".join(f"{x},{y}" for x, y in spark_pts) + " L 510,354 Z"

    # Panel (b) Top Graph: Exploratory Recovery (x=736..968, w=232, baseline y=134, h=64)
    def p0_exp(u):
        return 0.88 * math.exp(-((u - 0.28) / 0.12) ** 2) + 0.18 * math.exp(-((u - 0.74) / 0.13) ** 2)

    def fcd_exp(u):
        return 0.44 * math.exp(-((u - 0.28) / 0.16) ** 2) + 0.66 * math.exp(-((u - 0.74) / 0.14) ** 2)

    def stat_exp(u):
        return 0.99 * math.exp(-((u - 0.28) / 0.068) ** 2) + 0.03 * math.exp(-((u - 0.74) / 0.09) ** 2)

    p0_e_s, p0_e_f = density_curve_paths(736, 134, 232, 64, p0_exp)
    fq_e_s, fq_e_f = density_curve_paths(736, 134, 232, 64, fcd_exp)
    st_e_s, _ = density_curve_paths(736, 134, 232, 64, stat_exp)

    # Panel (b) Middle Graph: Precision Repair (x=736..968, w=232, baseline y=258, h=62)
    def p0_prc(u):
        return 0.56 * math.exp(-((u - 0.30) / 0.15) ** 2) + 0.30 * math.exp(-((u - 0.68) / 0.17) ** 2)

    def fcd_prc(u):
        return 0.96 * math.exp(-((u - 0.30) / 0.078) ** 2) + 0.05 * math.exp(-((u - 0.68) / 0.13) ** 2)

    p0_p_s, p0_p_f = density_curve_paths(736, 258, 232, 62, p0_prc)
    fq_p_s, fq_p_f = density_curve_paths(736, 258, 232, 62, fcd_prc)

    def snowflake_svg(cx, cy, r=7.0):
        lines = []
        for deg in (0, 60, 120):
            rad = math.radians(deg)
            dx, dy = r * math.cos(rad), r * math.sin(rad)
            lines.append(f'<line x1="{cx-dx:.1f}" y1="{cy-dy:.1f}" x2="{cx+dx:.1f}" y2="{cy+dy:.1f}" stroke="{SNOW_BLUE}" stroke-width="1.35" stroke-linecap="round"/>')
            for sgn in (-1, 1):
                bx, by = cx + sgn * 0.62 * dx, cy + sgn * 0.62 * dy
                for bdeg in (deg + 42, deg - 42):
                    brad = math.radians(bdeg)
                    tx, ty = bx + sgn * 2.5 * math.cos(brad), by + sgn * 2.5 * math.sin(brad)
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
  <line x1="712" y1="8" x2="712" y2="434" stroke="#B0B7C3" stroke-width="1.0"/>

  <!-- =================================================================== -->
  <!-- PANEL (a): Online Feedback-Conditioned Decoding                     -->
  <!-- =================================================================== -->
  <text x="12" y="24" class="hdr" font-size="16.5">(a) Online Feedback-Conditioned Decoding (FCD)</text>

  <!-- Clean top return loop: o_t -> History h_t+1 -->
  <path d="M 622 88 L 622 46 L 68 46 L 68 72" fill="none" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>
  <rect x="262" y="36" width="176" height="20" fill="{WHITE}"/>
  <text x="350" y="50.5" class="lbl" font-size="12.5" text-anchor="middle">Append (<tspan class="math" font-size="13.5">z</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">, </tspan><tspan class="math" font-size="13.5">a</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">, </tspan><tspan class="math" font-size="13.5">o</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">) → </tspan><tspan class="math" font-size="13.5">h</tspan><tspan dy="2" font-size="9.5" class="math-rm">t+1</tspan></text>

  <!-- 1. Input History Strip -->
  <text x="68" y="87" class="lbl-b" font-size="13" text-anchor="middle">History <tspan class="math" font-size="14">h</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan></text>
  <rect x="12" y="95" width="112" height="62" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.05" stroke-dasharray="4,3"/>
  <rect x="18" y="106" width="22" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="29" y="123.5" class="math" font-size="13.5" text-anchor="middle">x</text>
  <rect x="40" y="106" width="26" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="53" y="123.5" class="math" font-size="13" text-anchor="middle">z<tspan dy="2.5" font-size="8.5" class="math-rm">&lt;t</tspan></text>
  <rect x="66" y="106" width="26" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="79" y="123.5" class="math" font-size="13" text-anchor="middle">a<tspan dy="2.5" font-size="8.5" class="math-rm">&lt;t</tspan></text>
  <rect x="92" y="106" width="26" height="26" fill="{GOLD}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="105" y="123.5" class="math" font-size="13" text-anchor="middle">o<tspan dy="2.5" font-size="8.5" class="math-rm">&lt;t</tspan></text>
  <text x="68" y="148.5" class="lbl" font-size="11.5" text-anchor="middle">task-local</text>

  <!-- Arrow History -> Frozen LLM -->
  <line x1="124" y1="126" x2="144" y2="126" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- 2. Frozen LLM Trapezoid -->
  <polygon points="148,82 212,96 212,156 148,170" fill="#EEF4FC" stroke="{DARK}" stroke-width="1.2"/>
  {snowflake_svg(163, 102, 6.5)}
  <text x="181" y="126" class="lbl-b" font-size="13" text-anchor="middle">Frozen</text>
  <text x="181" y="143" class="lbl-b" font-size="13" text-anchor="middle">LLM</text>

  <!-- Arrow LLM -> Reweight circle -->
  <line x1="212" y1="126" x2="241" y2="126" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>
  <text x="227" y="117" class="math" font-size="13.5" text-anchor="middle">p<tspan dy="2" font-size="9.5" class="math-rm">0</tspan></text>

  <!-- 3. Exponential Reweighting Operator Circle (cx=257, cy=126) -->
  <circle cx="257" cy="126" r="13.5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.25"/>
  <line x1="248" y1="117" x2="266" y2="135" stroke="{BLK}" stroke-width="1.15"/>
  <line x1="266" y1="117" x2="248" y2="135" stroke="{BLK}" stroke-width="1.15"/>
  <text x="255" y="96" class="lbl-b" font-size="12.5" text-anchor="middle">Reweight <tspan class="math" font-size="13.5">q</tspan><tspan dy="2" font-size="9.5" class="math">φ</tspan></text>

  <!-- Arrow Reweight -> Phase-Separated Generation -->
  <line x1="270.5" y1="126" x2="292" y2="126" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- 4. Phase-Separated Decoding Output (explicit 2-stage split at </think>) -->
  <text x="398" y="87" class="lbl-b" font-size="13" text-anchor="middle">Split at &lt;/think&gt; (Reuse Prefix)</text>
  <rect x="296" y="95" width="204" height="68" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.05" stroke-dasharray="4,3"/>

  <rect x="304" y="107" width="22" height="27" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="315" y="125" class="math" font-size="13" text-anchor="middle">z<tspan dy="2" font-size="9" class="math-rm">1</tspan></text>
  <text x="335" y="124" class="lbl" font-size="13" text-anchor="middle">…</text>
  <rect x="344" y="107" width="24" height="27" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="356" y="125" class="math" font-size="13" text-anchor="middle">z<tspan dy="2" font-size="9" class="math-rm">m</tspan></text>
  <text x="336" y="152" class="lbl" font-size="12" text-anchor="middle">Thought <tspan class="math" font-size="13">z</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan></text>

  <line x1="398" y1="99" x2="398" y2="159" stroke="{BLK}" stroke-width="1.15" stroke-dasharray="3,2.5"/>
  <rect x="372" y="111" width="52" height="19" rx="3" fill="{WHITE}" stroke="{BLK}" stroke-width="0.95"/>
  <text x="398" y="124" class="mono" font-size="9.5" font-weight="700" text-anchor="middle">&lt;/think&gt;</text>

  <rect x="428" y="107" width="22" height="27" fill="{MINT}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="439" y="125" class="math" font-size="13" text-anchor="middle">a<tspan dy="2" font-size="9" class="math-rm">1</tspan></text>
  <text x="459" y="124" class="lbl" font-size="13" text-anchor="middle">…</text>
  <rect x="468" y="107" width="24" height="27" fill="{MINT}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="480" y="125" class="math" font-size="13" text-anchor="middle">a<tspan dy="2" font-size="9" class="math-rm">k</tspan></text>
  <text x="460" y="152" class="lbl" font-size="12" text-anchor="middle">Action <tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan></text>

  <!-- Arrow Generation -> Sandbox -->
  <line x1="500" y1="126" x2="517" y2="126" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- 5. Sandbox + Stacked Observation Cards (aligned at x=622 directly over Public Feedback!) -->
  <rect x="521" y="104" width="66" height="44" rx="5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.2"/>
  <text x="554" y="123" class="lbl-b" font-size="12.5" text-anchor="middle">Sandbox</text>
  <text x="554" y="140" class="lbl" font-size="12" text-anchor="middle">Exec <tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="9" class="math-rm">t</tspan></text>

  <line x1="587" y1="126" x2="601" y2="126" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <rect x="611" y="96" width="38" height="44" rx="4" fill="{WHITE}" stroke="{DARK}" stroke-width="0.95"/>
  <rect x="607" y="100" width="38" height="44" rx="4" fill="#FFF8DC" stroke="{DARK}" stroke-width="0.95"/>
  <rect x="603" y="104" width="38" height="44" rx="4" fill="{GOLD}" stroke="{DARK}" stroke-width="1.05"/>
  <text x="622" y="131" class="math" font-size="15.5" font-weight="700" text-anchor="middle">o<tspan dy="2" font-size="10.5" class="math-rm">t</tspan></text>
  <text x="622" y="164" class="lbl" font-size="12" text-anchor="middle">Public Obs</text>

  <!-- Formula strip nestled cleanly in open pocket between x=272..602 -->
  <rect x="272" y="176" width="330" height="28" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="437" y="194.5" class="math-rm" font-size="13" text-anchor="middle">
    <tspan class="math">q</tspan><tspan dy="2" font-size="9" class="math">φ</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>) ∝ <tspan class="math">p</tspan><tspan dy="2" font-size="9">0</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>)<tspan dy="-4.5" font-size="9.5" class="math">α</tspan><tspan dy="4.5"> exp[−</tspan><tspan class="math">λc</tspan>(<tspan class="math">v</tspan>,<tspan class="math">h</tspan>)],  <tspan class="math">α</tspan>=<tspan class="math">T</tspan><tspan dy="2" font-size="9">0</tspan><tspan dy="-2">/</tspan><tspan class="math">T</tspan>, <tspan class="math">λ</tspan>=(<tspan class="math">ρ</tspan>−<tspan class="math">ρ</tspan><tspan dy="2" font-size="9">0</tspan><tspan dy="-2">)/</tspan><tspan class="math">T</tspan>
  </text>

  <!-- =================================================================== -->
  <!-- BOTTOM PALE-BLUE HIGHLIGHT ZONE (Right -> Left Clockwise Flow!)     -->
  <!-- =================================================================== -->
  <rect x="12" y="216" width="688" height="214" rx="12" fill="{ICE_BLUE}"/>

  <!-- LEFT inside blue zone: Pale Cream Phase-Separated Channel Routing (clear + exact formulas!) -->
  <rect x="24" y="228" width="320" height="190" rx="8" fill="{CREAM}" stroke="#DFC883" stroke-width="0.95"/>
  <text x="184" y="250" class="lbl-b" font-size="13.5" text-anchor="middle">Phase-Separated Channel Routing</text>
  <line x1="36" y1="260" x2="332" y2="260" stroke="#BFA96A" stroke-width="0.85"/>

  <!-- Case 1: Exploratory Recovery -->
  <rect x="34" y="270" width="84" height="48" rx="4" fill="{CORAL_BG}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="76" y="290" class="lbl-b" font-size="12" text-anchor="middle">Exploratory</text>
  <text x="76" y="307" class="lbl" font-size="10.8" text-anchor="middle">Error / Loop</text>

  <text x="125" y="289" class="lbl" font-size="11.8"><tspan class="lbl-b">Thought:</tspan> <tspan class="math" font-size="12.6">T</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">z</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4" class="math-rm">+Δ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">T</tspan><tspan dy="-1.8" class="math" font-size="12.6">u</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan><tspan dy="-1.8" class="math-rm">, </tspan><tspan class="math" font-size="12.6">ρ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">z</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4" class="math-rm">+Δ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">ρ</tspan><tspan dy="-1.8" class="math" font-size="12.6">u</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan></text>
  <text x="125" y="310" class="lbl" font-size="11.8"><tspan class="lbl-b">Action:</tspan> Anchor (<tspan class="math" font-size="12.6">T</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">a</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4" class="math-rm">, </tspan><tspan class="math" font-size="12.6">ρ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">a</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4">)</tspan></text>

  <!-- Case 2: Precision Repair -->
  <rect x="34" y="328" width="84" height="48" rx="4" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="76" y="348" class="lbl-b" font-size="12" text-anchor="middle">Precision</text>
  <text x="76" y="365" class="lbl" font-size="10.8" text-anchor="middle">Syntax <tspan class="math" font-size="12">κ</tspan><tspan dy="1.8" font-size="8" class="math-rm">t</tspan></text>

  <text x="125" y="347" class="lbl" font-size="11.8"><tspan class="lbl-b">Thought:</tspan> Anchor (<tspan class="math" font-size="12.6">T</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">z</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4" class="math-rm">, </tspan><tspan class="math" font-size="12.6">ρ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">z</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">0</tspan><tspan dy="2.4">)</tspan></text>
  <text x="125" y="368" class="lbl" font-size="11.8"><tspan class="lbl-b">Action:</tspan> Sharpen (<tspan class="math" font-size="12.6">T</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">a</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">prec</tspan><tspan dy="2.4" class="math-rm">, </tspan><tspan class="math" font-size="12.6">ρ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">a</tspan><tspan dy="-4.2" font-size="8.2" class="math-rm">prec</tspan><tspan dy="2.4">)</tspan></text>

  <!-- Case 3: Clean Turn -->
  <rect x="34" y="384" width="300" height="24" rx="4" fill="{WHITE}" stroke="#DFC883" stroke-width="0.85"/>
  <text x="184" y="400.5" class="lbl" font-size="11.8" text-anchor="middle"><tspan class="lbl-b">Clean (</tspan><tspan class="math" font-size="12.8">r</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">t</tspan><tspan dy="-1.8" class="lbl-b">=0):</tspan> Both channels at anchor (<tspan class="math" font-size="12.8">T</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">0</tspan><tspan dy="-1.8">, </tspan><tspan class="math" font-size="12.8">ρ</tspan><tspan dy="1.8" font-size="8.2" class="math-rm">0</tspan><tspan dy="-1.8">)</tspan></text>

  <!-- Arrow LEFT: Bounded State -> Adjustment Rules -->
  <line x1="366" y1="322" x2="348" y2="322" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- CENTER inside blue zone: Bounded State (r_t, u_t) — Plain self-explanatory sparkline! -->
  <rect x="366" y="228" width="166" height="190" rx="8" fill="{WHITE}" stroke="#9BB5D6" stroke-width="0.95"/>
  <text x="449" y="250" class="lbl-b" font-size="13.5" text-anchor="middle">Controller (<tspan class="math" font-size="14">r</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">, </tspan><tspan class="math" font-size="14">u</tspan><tspan dy="2" font-size="9.5" class="math-rm">t</tspan><tspan dy="-2">)</tspan></text>

  <line x1="382" y1="354" x2="520" y2="354" stroke="{BLK}" stroke-width="1.1" marker-end="url(#arr-sm)"/>
  <line x1="382" y1="354" x2="382" y2="282" stroke="{BLK}" stroke-width="1.1" marker-end="url(#arr-sm)"/>
  <text x="377" y="290" class="math" font-size="12.5" text-anchor="end">u<tspan dy="2" font-size="8.5" class="math-rm">t</tspan></text>
  <text x="522" y="358" class="math" font-size="12">t</text>

  <rect x="398" y="304" width="68" height="50" fill="{ICE_BLUE}" opacity="0.65"/>
  <path d="{spark_fill}" fill="{GAUSS_BLUE}" opacity="0.35"/>
  <path d="{spark_d}" fill="none" stroke="#2C5AA0" stroke-width="1.9" stroke-linejoin="round"/>
  <circle cx="398" cy="333" r="3.0" fill="#D9534F"/>
  <circle cx="414" cy="312" r="3.0" fill="#D9534F"/>
  <circle cx="466" cy="354" r="3.0" fill="#2E8B57"/>

  <!-- Direct plain-English annotations on the curve -->
  <text x="424" y="299" class="lbl-b" font-size="11" style="fill:{RED_TXT}" text-anchor="middle">error: +η</text>
  <text x="488" y="324" class="lbl" font-size="11" text-anchor="middle">clean: ×γ</text>
  <text x="493" y="346" class="lbl-b" font-size="10.8" style="fill:{GREEN_TXT}" text-anchor="middle">reset p<tspan dy="1.5" font-size="8">0</tspan></text>

  <!-- Formal bounded-state update equations -->
  <text x="449" y="379" class="math-rm" font-size="11.6" text-anchor="middle"><tspan class="math">e</tspan><tspan dy="1.8" font-size="8.2">t</tspan><tspan dy="-1.8">=1: </tspan><tspan class="math">r</tspan><tspan dy="1.8" font-size="8.2">t</tspan><tspan dy="-1.8">←</tspan><tspan class="math">W</tspan>, <tspan class="math">u</tspan><tspan dy="1.8" font-size="8.2">t</tspan><tspan dy="-1.8">←min(1,</tspan><tspan class="math">u</tspan><tspan dy="1.8" font-size="8.2">t−1</tspan><tspan dy="-1.8">+</tspan><tspan class="math">η</tspan>)</text>
  <text x="449" y="400" class="math-rm" font-size="11.6" text-anchor="middle"><tspan class="math">e</tspan><tspan dy="1.8" font-size="8.2">t</tspan><tspan dy="-1.8">=0: </tspan><tspan class="math">r</tspan><tspan dy="1.8" font-size="8.2">t</tspan><tspan dy="-1.8">←max(0,</tspan><tspan class="math">r</tspan><tspan dy="1.8" font-size="8.2">t−1</tspan><tspan dy="-1.8">−1), </tspan><tspan class="math">γu</tspan><tspan dy="1.8" font-size="8.2">t−1</tspan></text>

  <!-- Arrow LEFT: Public Feedback -> Controller -->
  <line x1="554" y1="322" x2="536" y2="322" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- RIGHT inside blue zone: Public Feedback (concrete examples!) -->
  <text x="622" y="248" class="lbl-b" font-size="13.5" text-anchor="middle">Public Feedback</text>

  <rect x="556" y="260" width="132" height="38" rx="4" fill="{CORAL_BG}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="622" y="276" class="lbl-b" font-size="12" text-anchor="middle">Tool Error (<tspan class="math" font-size="12.5">e</tspan><tspan dy="1.5" font-size="8" class="math-rm">t</tspan><tspan dy="-4" font-size="8" class="math-rm">err</tspan><tspan dy="2.5">)</tspan></text>
  <text x="622" y="292" class="lbl" font-size="11" text-anchor="middle">exit ≠ 0 · 404 · fail</text>

  <rect x="556" y="306" width="132" height="38" rx="4" fill="{GOLD}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="622" y="322" class="lbl-b" font-size="12" text-anchor="middle">Stuck Loop (<tspan class="math" font-size="12.5">e</tspan><tspan dy="1.5" font-size="8" class="math-rm">t</tspan><tspan dy="-4" font-size="8" class="math-rm">loop</tspan><tspan dy="2.5">)</tspan></text>
  <text x="622" y="338" class="lbl" font-size="11" text-anchor="middle">repeated (a, o) pair</text>

  <rect x="556" y="352" width="132" height="38" rx="4" fill="{WHITE}" stroke="{DARK}" stroke-width="0.95"/>
  <text x="622" y="368" class="lbl-b" font-size="12" text-anchor="middle">Syntax Type (<tspan class="math" font-size="12.5">κ</tspan><tspan dy="1.5" font-size="8" class="math-rm">t</tspan><tspan dy="-1.5">)</tspan></text>
  <text x="622" y="384" class="lbl" font-size="11" text-anchor="middle">bad JSON / args</text>

  <text x="622" y="411" class="math-rm" font-size="12.2" text-anchor="middle"><tspan class="math">e</tspan><tspan dy="1.8" font-size="8.5">t</tspan><tspan dy="-1.8"> = </tspan><tspan class="math">e</tspan><tspan dy="1.8" font-size="8.5">t</tspan><tspan dy="-4.2" font-size="8.5">err</tspan><tspan dy="2.4"> ∨ </tspan><tspan class="math">e</tspan><tspan dy="1.8" font-size="8.5">t</tspan><tspan dy="-4.2" font-size="8.5">loop</tspan></text>

  <!-- Vertical control/feedback arrows rendered ON TOP of pale-blue box -->
  <line x1="257" y1="228" x2="257" y2="143" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>
  <text x="247" y="191" class="lbl" font-size="12" text-anchor="end">(<tspan class="math" font-size="13">T</tspan>,<tspan class="math" font-size="13">ρ</tspan>)→(<tspan class="math" font-size="13">α</tspan>,<tspan class="math" font-size="13">λ</tspan>)</text>
  <line x1="622" y1="169" x2="622" y2="230" stroke="{BLK}" stroke-width="1.35" marker-end="url(#arr)"/>

  <!-- =================================================================== -->
  <!-- PANEL (b): Distribution Shaping & Legend                            -->
  <!-- =================================================================== -->
  <text x="724" y="24" class="hdr" font-size="16.5">(b) Distribution Shaping</text>

  <!-- Graph 1: Exploratory Recovery -->
  <text x="726" y="51" class="lbl-b" font-size="12.8">Exploratory (Thought, <tspan class="math" font-size="13.8">α</tspan>&lt;1, <tspan class="math" font-size="13.8">λ</tspan>&gt;0)</text>
  <line x1="732" y1="134" x2="976" y2="134" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>
  <line x1="732" y1="134" x2="732" y2="60" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>

  <path d="{p0_e_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_e_f}" fill="{GAUSS_RED}" opacity="0.42"/>
  <path d="{p0_e_s}" fill="none" stroke="#2E6FD1" stroke-width="1.5"/>
  <path d="{fq_e_s}" fill="none" stroke="#D9534F" stroke-width="1.8"/>
  <path d="{st_e_s}" fill="none" stroke="{DARK}" stroke-width="1.25" stroke-dasharray="3.5,2.5"/>

  <line x1="801" y1="66" x2="801" y2="134" stroke="{BLK}" stroke-width="0.95" stroke-dasharray="3,2.5"/>
  <line x1="908" y1="86" x2="908" y2="134" stroke="{BLK}" stroke-width="0.95" stroke-dasharray="3,2.5"/>
  <line x1="908" y1="120" x2="908" y2="97" stroke="{RED_TXT}" stroke-width="1.7" marker-end="url(#arr-red)"/>

  <text x="854" y="75" class="lbl" font-size="11.5" text-anchor="middle">Static <tspan class="math" font-size="12.5">α</tspan>&gt;1</text>
  <line x1="818" y1="72" x2="806" y2="76" stroke="{DARK}" stroke-width="0.95"/>
  <text x="942" y="84" class="lbl-b" font-size="11.5" style="fill:{RED_TXT}" text-anchor="middle">lifts fix</text>

  <text x="801" y="151" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">z</tspan><tspan dy="2" font-size="8.5" class="math-rm">repeat</tspan><tspan dy="-2"> (old)</tspan></text>
  <text x="908" y="151" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">z</tspan><tspan dy="2" font-size="8.5" class="math-rm">repair</tspan><tspan dy="-2"> (new)</tspan></text>

  <!-- Graph 2: Precision Repair -->
  <text x="726" y="182" class="lbl-b" font-size="12.8">Precision (Action, <tspan class="math" font-size="13.8">α</tspan>&gt;1)</text>
  <line x1="732" y1="258" x2="976" y2="258" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>
  <line x1="732" y1="258" x2="732" y2="192" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr-sm)"/>

  <path d="{p0_p_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_p_f}" fill="{GAUSS_GREEN}" opacity="0.45"/>
  <path d="{p0_p_s}" fill="none" stroke="#2E6FD1" stroke-width="1.5"/>
  <path d="{fq_p_s}" fill="none" stroke="#2E8B57" stroke-width="1.8"/>
  <line x1="806" y1="196" x2="806" y2="258" stroke="{BLK}" stroke-width="0.95" stroke-dasharray="3,2.5"/>

  <text x="898" y="213" class="lbl-b" font-size="11.5" style="fill:{GREEN_TXT}" text-anchor="middle">valid tool syntax</text>
  <line x1="846" y1="210" x2="817" y2="213" stroke="#2E8B57" stroke-width="1.1"/>

  <text x="806" y="275" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="8.5" class="math-rm">valid</tspan></text>
  <text x="898" y="275" class="lbl" font-size="12" text-anchor="middle"><tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="8.5" class="math-rm">malformed</tspan></text>

  <!-- Bottom-Right Dashed Legend Box -->
  <rect x="724" y="294" width="254" height="136" rx="6" fill="{WHITE}" stroke="{DASH_GRAY}" stroke-width="1.05" stroke-dasharray="4,3"/>

  {snowflake_svg(741, 316, 6.2)}
  <text x="756" y="320.5" class="lbl" font-size="12">Frozen LLM</text>

  <rect x="733" y="336" width="16" height="14" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="756" y="347.5" class="lbl" font-size="12">Thought <tspan class="math" font-size="13">z</tspan><tspan dy="2" font-size="8.5" class="math-rm">t</tspan></text>

  <rect x="733" y="363" width="16" height="14" fill="{MINT}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="756" y="374.5" class="lbl" font-size="12">Action <tspan class="math" font-size="13">a</tspan><tspan dy="2" font-size="8.5" class="math-rm">t</tspan></text>

  <rect x="733" y="390" width="16" height="14" fill="{GOLD}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="756" y="401.5" class="lbl" font-size="12">Public obs <tspan class="math" font-size="13">o</tspan><tspan dy="2" font-size="8.5" class="math-rm">t</tspan></text>

  <circle cx="862" cy="316" r="7.5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.05"/>
  <line x1="857" y1="311" x2="867" y2="321" stroke="{BLK}" stroke-width="0.95"/>
  <line x1="867" y1="311" x2="857" y2="321" stroke="{BLK}" stroke-width="0.95"/>
  <text x="876" y="320.5" class="lbl" font-size="12">Reweight <tspan class="math" font-size="13">q</tspan><tspan dy="2" font-size="8.5" class="math">φ</tspan></text>

  <rect x="854" y="337" width="16" height="12" fill="{GAUSS_BLUE}" opacity="0.6" stroke="#2E6FD1" stroke-width="0.85"/>
  <text x="876" y="347.5" class="lbl" font-size="12">Anchor <tspan class="math" font-size="13">p</tspan><tspan dy="2" font-size="8.5" class="math-rm">0</tspan></text>

  <rect x="854" y="364" width="16" height="12" fill="{GAUSS_RED}" opacity="0.6" stroke="#D9534F" stroke-width="0.85"/>
  <text x="876" y="374.5" class="lbl" font-size="12">Explore <tspan class="math" font-size="13">q</tspan><tspan dy="2" font-size="8.5" class="math">φ</tspan></text>

  <rect x="854" y="391" width="16" height="12" fill="{GAUSS_GREEN}" opacity="0.6" stroke="#2E8B57" stroke-width="0.85"/>
  <text x="876" y="401.5" class="lbl" font-size="12">Precision <tspan class="math" font-size="13">q</tspan><tspan dy="2" font-size="8.5" class="math">φ</tspan></text>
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
