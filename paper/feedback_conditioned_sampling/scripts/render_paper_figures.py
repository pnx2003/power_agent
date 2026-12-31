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
    """Render Figure 1 in authentic CVPR/ACL Adobe Illustrator style:
    - Panel headers in Arial/Helvetica Bold; ALL diagram labels & math in STIXGeneral serif (matching reference!)
    - Pure black ink (#1A1A1A) for crisp academic restraint (no loud red/green web text)
    - Zero chunky UI buttons: Feedback Parser outputs compact segmented indicator tokens [e^err | e^loop | κ]
    - Visual 2x2 routing matrix inside pale-cream card (mirroring 'Sample rescoring' in reference)
    - Delicate sparkline directly on pale-blue zone, 100% planar clockwise loop (0 crossings)
    """
    W, H = 980, 392

    BLK = "#1A1A1A"
    DARK = "#333333"
    DASH_GRAY = "#555555"
    ICE_BLUE = "#DCE8F7"
    CREAM = "#FDF0C8"
    MINT = "#D9EFE0"
    GOLD = "#FDE073"
    CORAL_BG = "#FADBD8"
    GAUSS_BLUE = "#7AB8E8"
    GAUSS_RED = "#F27970"
    GAUSS_GREEN = "#62B88B"
    SNOW_BLUE = "#3B7DD8"

    # Sparkline directly on pale-blue zone (x=376..504, baseline y=324, peak y=276)
    spark_pts = [
        (378, 324), (392, 324),
        (392, 300), (410, 300),
        (410, 276), (430, 276),
        (430, 292), (446, 292),
        (446, 308), (462, 308),
        (462, 324), (500, 324),
    ]
    spark_d = "M " + " L ".join(f"{x},{y}" for x, y in spark_pts)
    spark_fill = "M 378,324 L " + " L ".join(f"{x},{y}" for x, y in spark_pts) + " L 500,324 Z"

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

    # Panel (b) Middle Graph: Precision Repair (x=730..960, w=230, baseline y=236, h=58)
    def p0_prc(u):
        return 0.56 * math.exp(-((u - 0.30) / 0.15) ** 2) + 0.30 * math.exp(-((u - 0.68) / 0.17) ** 2)

    def fcd_prc(u):
        return 0.96 * math.exp(-((u - 0.30) / 0.078) ** 2) + 0.05 * math.exp(-((u - 0.68) / 0.13) ** 2)

    p0_p_s, p0_p_f = density_curve_paths(730, 236, 230, 58, p0_prc)
    fq_p_s, fq_p_f = density_curve_paths(730, 236, 230, 58, fcd_prc)

    def snowflake_svg(cx, cy, r=6.8):
        lines = []
        for deg in (0, 60, 120):
            rad = math.radians(deg)
            dx, dy = r * math.cos(rad), r * math.sin(rad)
            lines.append(f'<line x1="{cx-dx:.1f}" y1="{cy-dy:.1f}" x2="{cx+dx:.1f}" y2="{cy+dy:.1f}" stroke="{SNOW_BLUE}" stroke-width="1.3" stroke-linecap="round"/>')
            for sgn in (-1, 1):
                bx, by = cx + sgn * 0.62 * dx, cy + sgn * 0.62 * dy
                for bdeg in (deg + 42, deg - 42):
                    brad = math.radians(bdeg)
                    tx, ty = bx + sgn * 2.4 * math.cos(brad), by + sgn * 2.4 * math.sin(brad)
                    lines.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{SNOW_BLUE}" stroke-width="1.0" stroke-linecap="round"/>')
        return "\n    ".join(lines)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .hdr {{ font-family: Arial, "Helvetica Neue", Helvetica, sans-serif; font-weight: 700; fill: {BLK}; }}
      .ser {{ font-family: "STIXGeneral", "Times New Roman", Times, serif; font-weight: 400; fill: {BLK}; }}
      .ser-b {{ font-family: "STIXGeneral", "Times New Roman", Times, serif; font-weight: 700; fill: {BLK}; }}
      .math {{ font-family: "STIXGeneral", "Times New Roman", Times, serif; font-style: italic; fill: {BLK}; }}
      .math-b {{ font-family: "STIXGeneral", "Times New Roman", Times, serif; font-style: italic; font-weight: 700; fill: {BLK}; }}
      .mono {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; fill: {BLK}; }}
    </style>

    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.6 L 9 5 L 0 8.4 z" fill="{BLK}"/>
    </marker>
    <marker id="arr-sm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 1.6 L 8.5 5 L 0 8.4 z" fill="{BLK}"/>
    </marker>
  </defs>

  <!-- Pure white academic canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}"/>

  <!-- Vertical panel divider -->
  <line x1="706" y1="8" x2="706" y2="384" stroke="#B0B7C3" stroke-width="1.0"/>

  <!-- =================================================================== -->
  <!-- PANEL (a): Online Feedback-Conditioned Decoding                     -->
  <!-- =================================================================== -->
  <text x="12" y="24" class="hdr" font-size="16">(a) Online Feedback-Conditioned Decoding (FCD)</text>

  <!-- Clean top return loop: o_t -> History h_t+1 -->
  <path d="M 624 88 L 624 44 L 68 44 L 68 70" fill="none" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>
  <rect x="272" y="34" width="160" height="20" fill="{WHITE}"/>
  <text x="352" y="48.5" class="ser" font-size="13" text-anchor="middle">Append (<tspan class="math">z</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">, </tspan><tspan class="math">a</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">, </tspan><tspan class="math">o</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">) → </tspan><tspan class="math">h</tspan><tspan dy="2" font-size="9">t+1</tspan></text>

  <!-- 1. History Strip -->
  <text x="68" y="85" class="ser-b" font-size="13.5" text-anchor="middle">History <tspan class="math">h</tspan><tspan dy="2" font-size="9.5">t</tspan></text>
  <rect x="12" y="93" width="112" height="58" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.0" stroke-dasharray="4,3"/>
  <rect x="18" y="109" width="22" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="29" y="126.5" class="math" font-size="13.5" text-anchor="middle">x</text>
  <rect x="40" y="109" width="26" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="53" y="126.5" class="math" font-size="13" text-anchor="middle">z<tspan dy="2.5" font-size="8.5" font-style="normal">&lt;t</tspan></text>
  <rect x="66" y="109" width="26" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="79" y="126.5" class="math" font-size="13" text-anchor="middle">a<tspan dy="2.5" font-size="8.5" font-style="normal">&lt;t</tspan></text>
  <rect x="92" y="109" width="26" height="26" fill="{GOLD}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="105" y="126.5" class="math" font-size="13" text-anchor="middle">o<tspan dy="2.5" font-size="8.5" font-style="normal">&lt;t</tspan></text>

  <!-- Arrow History -> Frozen LLM -->
  <line x1="124" y1="122" x2="144" y2="122" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- 2. Frozen LLM Trapezoid -->
  <polygon points="148,78 212,92 212,152 148,166" fill="#EEF4FC" stroke="{DARK}" stroke-width="1.1"/>
  {snowflake_svg(163, 98, 6.5)}
  <text x="181" y="122" class="ser-b" font-size="13.5" text-anchor="middle">Frozen</text>
  <text x="181" y="139" class="ser-b" font-size="13.5" text-anchor="middle">LLM</text>

  <!-- Arrow LLM -> Reweight circle -->
  <line x1="212" y1="122" x2="241" y2="122" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>
  <text x="227" y="113" class="math" font-size="13.5" text-anchor="middle">p<tspan dy="2" font-size="9.5" font-style="normal">0</tspan></text>

  <!-- 3. Exponential Reweighting Operator Circle (cx=257, cy=122) -->
  <circle cx="257" cy="122" r="13" fill="{WHITE}" stroke="{BLK}" stroke-width="1.15"/>
  <line x1="248" y1="113" x2="266" y2="131" stroke="{BLK}" stroke-width="1.05"/>
  <line x1="266" y1="113" x2="248" y2="131" stroke="{BLK}" stroke-width="1.05"/>
  <text x="257" y="96" class="math-b" font-size="14" text-anchor="middle">q<tspan dy="2" font-size="9.5">φ</tspan></text>

  <!-- Arrow Reweight -> Phase-Separated Generation -->
  <line x1="270" y1="122" x2="292" y2="122" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- 4. Phase-Separated Decoding Output -->
  <text x="398" y="85" class="ser-b" font-size="13.5" text-anchor="middle">Phase-Separated Generation (Prefix Reuse)</text>
  <rect x="296" y="93" width="204" height="66" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.0" stroke-dasharray="4,3"/>

  <rect x="304" y="104" width="22" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="315" y="121.5" class="math" font-size="13" text-anchor="middle">z<tspan dy="2" font-size="9" font-style="normal">1</tspan></text>
  <text x="335" y="121" class="ser" font-size="13" text-anchor="middle">…</text>
  <rect x="344" y="104" width="24" height="26" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="356" y="121.5" class="math" font-size="13" text-anchor="middle">z<tspan dy="2" font-size="9" font-style="normal">m</tspan></text>
  <text x="336" y="148" class="ser" font-size="12.5" text-anchor="middle">Thought <tspan class="math">z</tspan><tspan dy="2" font-size="9">t</tspan></text>

  <line x1="398" y1="97" x2="398" y2="155" stroke="{BLK}" stroke-width="1.05" stroke-dasharray="3,2.5"/>
  <rect x="372" y="108" width="52" height="19" rx="3" fill="{WHITE}" stroke="{BLK}" stroke-width="0.9"/>
  <text x="398" y="121" class="mono" font-size="9.5" font-weight="700" text-anchor="middle">&lt;/think&gt;</text>

  <rect x="428" y="104" width="22" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="439" y="121.5" class="math" font-size="13" text-anchor="middle">a<tspan dy="2" font-size="9" font-style="normal">1</tspan></text>
  <text x="459" y="121" class="ser" font-size="13" text-anchor="middle">…</text>
  <rect x="468" y="104" width="24" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="480" y="121.5" class="math" font-size="13" text-anchor="middle">a<tspan dy="2" font-size="9" font-style="normal">k</tspan></text>
  <text x="460" y="148" class="ser" font-size="12.5" text-anchor="middle">Action <tspan class="math">a</tspan><tspan dy="2" font-size="9">t</tspan></text>

  <!-- Arrow Generation -> Sandbox -->
  <line x1="500" y1="122" x2="517" y2="122" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- 5. Sandbox + Stacked Observation Cards -->
  <rect x="521" y="100" width="66" height="44" rx="5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.1"/>
  <text x="554" y="119" class="ser-b" font-size="13" text-anchor="middle">Sandbox</text>
  <text x="554" y="136" class="ser" font-size="12.5" text-anchor="middle">Exec <tspan class="math">a</tspan><tspan dy="2" font-size="9">t</tspan></text>

  <line x1="587" y1="122" x2="603" y2="122" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <rect x="613" y="92" width="38" height="44" rx="4" fill="{WHITE}" stroke="{DARK}" stroke-width="0.9"/>
  <rect x="609" y="96" width="38" height="44" rx="4" fill="#FFF8DC" stroke="{DARK}" stroke-width="0.9"/>
  <rect x="605" y="100" width="38" height="44" rx="4" fill="{GOLD}" stroke="{DARK}" stroke-width="1.0"/>
  <text x="624" y="127" class="math-b" font-size="15.5" text-anchor="middle">o<tspan dy="2" font-size="10.5" font-style="normal">t</tspan></text>
  <text x="624" y="160" class="ser" font-size="12.5" text-anchor="middle">Public Obs</text>

  <!-- Bare, clean equation in open whitespace -->
  <text x="438" y="186" class="ser" font-size="13.5" text-anchor="middle">
    <tspan class="math">q</tspan><tspan dy="2" font-size="9.5" class="math">φ</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>) ∝ <tspan class="math">p</tspan><tspan dy="2" font-size="9.5">0</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>)<tspan dy="-4.5" font-size="10" class="math">α</tspan><tspan dy="4.5"> exp[−</tspan><tspan class="math">λc</tspan>(<tspan class="math">v</tspan>,<tspan class="math">h</tspan>)],   <tspan class="math">α</tspan>=<tspan class="math">T</tspan><tspan dy="2" font-size="9.5">0</tspan><tspan dy="-2">/</tspan><tspan class="math">T</tspan>,  <tspan class="math">λ</tspan>=(<tspan class="math">ρ</tspan>−<tspan class="math">ρ</tspan><tspan dy="2" font-size="9.5">0</tspan><tspan dy="-2">)/</tspan><tspan class="math">T</tspan>
  </text>

  <!-- =================================================================== -->
  <!-- BOTTOM RIGHT (OPEN WHITE CANVAS!): Compact Academic Feedback Parser -->
  <!-- (ZERO chunky UI buttons — uses exact same token-strip grammar!)     -->
  <!-- =================================================================== -->
  <line x1="624" y1="166" x2="624" y2="222" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- Clean white module box matching 'Detector' / 'Sandbox' -->
  <rect x="572" y="226" width="104" height="36" rx="5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.1"/>
  <text x="624" y="242" class="ser-b" font-size="12.8" text-anchor="middle">Feedback</text>
  <text x="624" y="256" class="ser" font-size="12" text-anchor="middle">Parser</text>

  <!-- Short downward arrow to segmented indicator strip -->
  <line x1="624" y1="262" x2="624" y2="282" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr-sm)"/>

  <!-- Compact dashed grouping box with 3 segmented indicator blocks (exact twin of History strip!) -->
  <rect x="556" y="286" width="134" height="58" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.0" stroke-dasharray="4,3"/>
  <rect x="564" y="295" width="38" height="26" fill="{CORAL_BG}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="583" y="312" class="math" font-size="12.5" text-anchor="middle">e<tspan dy="2" font-size="8.5" font-style="normal">t</tspan><tspan dy="-5" font-size="8.5" font-style="normal">err</tspan></text>
  <rect x="604" y="295" width="40" height="26" fill="{GOLD}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="624" y="312" class="math" font-size="12.5" text-anchor="middle">e<tspan dy="2" font-size="8.5" font-style="normal">t</tspan><tspan dy="-5" font-size="8.5" font-style="normal">loop</tspan></text>
  <rect x="646" y="295" width="36" height="26" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="664" y="312" class="math" font-size="12.5" text-anchor="middle">κ<tspan dy="2" font-size="8.5" font-style="normal">t</tspan></text>

  <text x="583" y="335" class="ser" font-size="10.8" text-anchor="middle">error</text>
  <text x="624" y="335" class="ser" font-size="10.8" text-anchor="middle">loop</text>
  <text x="664" y="335" class="ser" font-size="10.8" text-anchor="middle">syntax</text>
  <text x="623" y="360" class="ser" font-size="11.5" text-anchor="middle">Public outputs only</text>

  <!-- Arrow LEFT: Feedback indicators -> Pale-Blue Controller Zone -->
  <line x1="556" y1="312" x2="532" y2="312" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- =================================================================== -->
  <!-- BOTTOM LEFT-CENTER: COMPACT PALE-BLUE HIGHLIGHT ZONE (like ref!)    -->
  <!-- =================================================================== -->
  <rect x="14" y="206" width="514" height="172" rx="12" fill="{ICE_BLUE}"/>

  <!-- LEFT inside pale-blue zone: Pale-Cream Visual 2x2 Routing Matrix (like 'Sample rescoring'!) -->
  <rect x="26" y="218" width="310" height="148" rx="8" fill="{CREAM}"/>
  <text x="181" y="238" class="ser-b" font-size="13.5" text-anchor="middle">Phase-Separated Routing</text>

  <!-- Clean LaTeX-booktabs-style 2x2 matrix (ZERO prose sentences!) -->
  <!-- Column headers -->
  <text x="160" y="259" class="ser-b" font-size="12" text-anchor="middle">Thought <tspan class="math">z</tspan><tspan dy="1.8" font-size="8.5">t</tspan></text>
  <text x="278" y="259" class="ser-b" font-size="12" text-anchor="middle">Action <tspan class="math">a</tspan><tspan dy="1.8" font-size="8.5">t</tspan></text>
  <line x1="38" y1="266" x2="324" y2="266" stroke="#BFA96A" stroke-width="0.9"/>
  <!-- Vertical column separator -->
  <line x1="226" y1="248" x2="226" y2="338" stroke="#BFA96A" stroke-width="0.85" stroke-dasharray="3,2.5"/>

  <!-- Row 1: Explore (e^err, e^loop) -->
  <text x="64" y="286" class="ser-b" font-size="12" text-anchor="middle">Explore</text>
  <text x="64" y="300" class="ser" font-size="10.8" text-anchor="middle">(<tspan class="math">e</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-3.5" font-size="7.5">err</tspan><tspan dy="2">, </tspan><tspan class="math">e</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-3.5" font-size="7.5">loop</tspan><tspan dy="2">)</tspan></text>

  <rect x="102" y="274" width="116" height="28" rx="4" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="160" y="292" class="ser" font-size="12" text-anchor="middle"><tspan class="math">T</tspan><tspan dy="1.5" font-size="8">z</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">+Δ</tspan><tspan dy="1.5" font-size="8">T</tspan><tspan dy="-1.5" class="math">u</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">, </tspan><tspan class="math">ρ</tspan><tspan dy="1.5" font-size="8">z</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">+Δ</tspan><tspan dy="1.5" font-size="8">ρ</tspan><tspan dy="-1.5" class="math">u</tspan><tspan dy="1.5" font-size="8">t</tspan></text>

  <text x="278" y="292" class="ser" font-size="12.5" text-anchor="middle">Anchor <tspan class="math">p</tspan><tspan dy="1.8" font-size="8.5">0</tspan></text>

  <!-- Row 2: Precision (κ_t) -->
  <text x="64" y="321" class="ser-b" font-size="12" text-anchor="middle">Precision</text>
  <text x="64" y="335" class="ser" font-size="10.8" text-anchor="middle">(syntax <tspan class="math">κ</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">)</tspan></text>

  <text x="160" y="327" class="ser" font-size="12.5" text-anchor="middle">Anchor <tspan class="math">p</tspan><tspan dy="1.8" font-size="8.5">0</tspan></text>

  <rect x="236" y="309" width="84" height="28" rx="4" fill="{MINT}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="278" y="327" class="ser" font-size="12" text-anchor="middle">(<tspan class="math">T</tspan><tspan dy="1.5" font-size="8">a</tspan><tspan dy="-4" font-size="8">prec</tspan><tspan dy="2.5">, </tspan><tspan class="math">ρ</tspan><tspan dy="1.5" font-size="8">a</tspan><tspan dy="-4" font-size="8">prec</tspan><tspan dy="2.5">)</tspan></text>

  <line x1="38" y1="342" x2="324" y2="342" stroke="#BFA96A" stroke-width="0.8"/>
  <text x="181" y="357" class="ser" font-size="11.8" text-anchor="middle"><tspan class="math">r</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5"> = 0 :  both channels decode at reference anchor </tspan><tspan class="math">p</tspan><tspan dy="1.5" font-size="8">0</tspan></text>

  <!-- Arrow LEFT inside pale-blue zone: Sparkline -> Routing -->
  <line x1="360" y1="296" x2="340" y2="296" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- RIGHT inside pale-blue zone: Delicate Bounded State Sparkline DIRECTLY on pale-blue -->
  <text x="442" y="232" class="ser-b" font-size="13.2" text-anchor="middle">Bounded State (<tspan class="math">r</tspan><tspan dy="1.8" font-size="9">t</tspan><tspan dy="-1.8">, </tspan><tspan class="math">u</tspan><tspan dy="1.8" font-size="9">t</tspan><tspan dy="-1.8">)</tspan></text>

  <line x1="374" y1="324" x2="512" y2="324" stroke="{BLK}" stroke-width="1.05" marker-end="url(#arr-sm)"/>
  <line x1="374" y1="324" x2="374" y2="250" stroke="{BLK}" stroke-width="1.05" marker-end="url(#arr-sm)"/>
  <text x="369" y="258" class="math" font-size="12.5" text-anchor="end">u<tspan dy="2" font-size="8.5" font-style="normal">t</tspan></text>
  <text x="515" y="328" class="math" font-size="12">t</text>

  <path d="{spark_fill}" fill="{WHITE}" opacity="0.72"/>
  <path d="{spark_d}" fill="none" stroke="#2C5AA0" stroke-width="1.75" stroke-linejoin="round"/>
  <line x1="462" y1="264" x2="462" y2="324" stroke="{DARK}" stroke-width="0.8" stroke-dasharray="3,2.5"/>
  <circle cx="392" cy="300" r="2.8" fill="#C0504D"/>
  <circle cx="410" cy="276" r="2.8" fill="#C0504D"/>
  <circle cx="462" cy="324" r="2.8" fill="#3A7D5C"/>

  <!-- Delicate black STIX math labels (NO loud red/green comic text!) -->
  <text x="415" y="266" class="ser" font-size="12" text-anchor="middle">+<tspan class="math">η</tspan></text>
  <text x="448" y="284" class="ser" font-size="11.5" text-anchor="middle">×<tspan class="math">γ</tspan></text>
  <text x="486" y="316" class="ser" font-size="11.5" text-anchor="middle"><tspan class="math">r</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">=0</tspan></text>

  <text x="442" y="346" class="ser" font-size="12" text-anchor="middle"><tspan class="math">u</tspan><tspan dy="1.5" font-size="8.5">t</tspan><tspan dy="-1.5"> ∈ [0, 1],  </tspan><tspan class="math">r</tspan><tspan dy="1.5" font-size="8.5">t</tspan><tspan dy="-1.5"> ∈ {{0,…,W}}</tspan></text>
  <text x="442" y="364" class="ser" font-size="11.2" text-anchor="middle">escalate on <tspan class="math">e</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">=1 · decay to </tspan><tspan class="math">p</tspan><tspan dy="1.5" font-size="8">0</tspan></text>

  <!-- Straight UP arrow: Routing -> Reweight circle (rendered ON TOP) -->
  <line x1="257" y1="218" x2="257" y2="139" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>
  <text x="247" y="185" class="ser" font-size="12.5" text-anchor="end">(<tspan class="math">T</tspan>, <tspan class="math">ρ</tspan>) → (<tspan class="math">α</tspan>, <tspan class="math">λ</tspan>)</text>

  <!-- =================================================================== -->
  <!-- PANEL (b): Distribution Shaping & Legend                            -->
  <!-- =================================================================== -->
  <text x="718" y="24" class="hdr" font-size="16">(b) Distribution Shaping</text>

  <!-- Graph 1: Exploratory Recovery -->
  <text x="720" y="49" class="ser-b" font-size="13">Exploratory Recovery (Thought, <tspan class="math">α</tspan>&lt;1, <tspan class="math">λ</tspan>&gt;0)</text>
  <line x1="726" y1="126" x2="968" y2="126" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr-sm)"/>
  <line x1="726" y1="126" x2="726" y2="56" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr-sm)"/>

  <path d="{p0_e_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_e_f}" fill="{GAUSS_RED}" opacity="0.42"/>
  <path d="{p0_e_s}" fill="none" stroke="#3B7DD8" stroke-width="1.45"/>
  <path d="{fq_e_s}" fill="none" stroke="#D9534F" stroke-width="1.65"/>
  <path d="{st_e_s}" fill="none" stroke="{DARK}" stroke-width="1.2" stroke-dasharray="3.5,2.5"/>

  <line x1="794" y1="62" x2="794" y2="126" stroke="{BLK}" stroke-width="0.9" stroke-dasharray="3,2.5"/>
  <line x1="900" y1="80" x2="900" y2="126" stroke="{BLK}" stroke-width="0.9" stroke-dasharray="3,2.5"/>
  <line x1="900" y1="113" x2="900" y2="91" stroke="{BLK}" stroke-width="1.4" marker-end="url(#arr-sm)"/>

  <text x="846" y="71" class="ser" font-size="12" text-anchor="middle">Static <tspan class="math">α</tspan>&gt;1</text>
  <line x1="816" y1="68" x2="800" y2="72" stroke="{DARK}" stroke-width="0.9"/>
  <text x="932" y="80" class="ser" font-size="12" text-anchor="middle">lift mass</text>

  <text x="794" y="142" class="ser" font-size="12.5" text-anchor="middle"><tspan class="math">z</tspan><tspan dy="2" font-size="8.5">repeat</tspan></text>
  <text x="900" y="142" class="ser" font-size="12.5" text-anchor="middle"><tspan class="math">z</tspan><tspan dy="2" font-size="8.5">repair</tspan></text>

  <!-- Graph 2: Precision Repair -->
  <text x="720" y="168" class="ser-b" font-size="13">Precision Repair (Action, <tspan class="math">α</tspan>&gt;1)</text>
  <line x1="726" y1="236" x2="968" y2="236" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr-sm)"/>
  <line x1="726" y1="236" x2="726" y2="176" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr-sm)"/>

  <path d="{p0_p_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_p_f}" fill="{GAUSS_GREEN}" opacity="0.45"/>
  <path d="{p0_p_s}" fill="none" stroke="#3B7DD8" stroke-width="1.45"/>
  <path d="{fq_p_s}" fill="none" stroke="#2E8B57" stroke-width="1.65"/>
  <line x1="799" y1="180" x2="799" y2="236" stroke="{BLK}" stroke-width="0.9" stroke-dasharray="3,2.5"/>

  <text x="892" y="196" class="ser" font-size="12" text-anchor="middle">concentrates mass</text>
  <line x1="842" y1="193" x2="810" y2="196" stroke="{DARK}" stroke-width="0.95"/>

  <text x="799" y="252" class="ser" font-size="12.5" text-anchor="middle"><tspan class="math">a</tspan><tspan dy="2" font-size="8.5">valid</tspan></text>
  <text x="890" y="252" class="ser" font-size="12.5" text-anchor="middle"><tspan class="math">a</tspan><tspan dy="2" font-size="8.5">malformed</tspan></text>

  <!-- Bottom-Right Dashed Legend Box (exact twin of reference legend!) -->
  <rect x="718" y="266" width="250" height="112" rx="6" fill="{WHITE}" stroke="{DASH_GRAY}" stroke-width="1.0" stroke-dasharray="4,3"/>

  {snowflake_svg(735, 284, 5.8)}
  <text x="750" y="288.5" class="ser" font-size="12">Frozen LLM</text>

  <rect x="727" y="302" width="15" height="13" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="750" y="313" class="ser" font-size="12">Thought <tspan class="math">z</tspan><tspan dy="1.8" font-size="8.2">t</tspan></text>

  <rect x="727" y="326" width="15" height="13" fill="{MINT}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="750" y="337" class="ser" font-size="12">Action <tspan class="math">a</tspan><tspan dy="1.8" font-size="8.2">t</tspan></text>

  <rect x="727" y="350" width="15" height="13" fill="{GOLD}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="750" y="361" class="ser" font-size="12">Public obs <tspan class="math">o</tspan><tspan dy="1.8" font-size="8.2">t</tspan></text>

  <circle cx="852" cy="284" r="7" fill="{WHITE}" stroke="{BLK}" stroke-width="1.0"/>
  <line x1="847.5" y1="279.5" x2="856.5" y2="288.5" stroke="{BLK}" stroke-width="0.9"/>
  <line x1="856.5" y1="279.5" x2="847.5" y2="288.5" stroke="{BLK}" stroke-width="0.9"/>
  <text x="865" y="288.5" class="ser" font-size="12">Reweight <tspan class="math">q</tspan><tspan dy="1.8" font-size="8.2" class="math">φ</tspan></text>

  <rect x="845" y="303" width="15" height="11" fill="{GAUSS_BLUE}" opacity="0.6" stroke="#3B7DD8" stroke-width="0.8"/>
  <text x="865" y="313" class="ser" font-size="12">Anchor <tspan class="math">p</tspan><tspan dy="1.8" font-size="8.2">0</tspan></text>

  <rect x="845" y="327" width="15" height="11" fill="{GAUSS_RED}" opacity="0.6" stroke="#D9534F" stroke-width="0.8"/>
  <text x="865" y="337" class="ser" font-size="12">Explore <tspan class="math">q</tspan><tspan dy="1.8" font-size="8.2" class="math">φ</tspan></text>

  <rect x="845" y="351" width="15" height="11" fill="{GAUSS_GREEN}" opacity="0.6" stroke="#2E8B57" stroke-width="0.8"/>
  <text x="865" y="361" class="ser" font-size="12">Precision <tspan class="math">q</tspan><tspan dy="1.8" font-size="8.2" class="math">φ</tspan></text>
</svg>"""
    svg_to_pdf_and_png(svg, "method_overview", W, H)


def build_audio_results():
    W, H = 560, 292
    models = ["Qwen3.5", "Qwen3.6", "GLM-5.3"]
    import json
    cells = json.loads((OUT_DIR.parent / "data/results_snapshot.json").read_text())["cells"]
    def audio_scores(method):
        return [round(100 * cells[f"{model}|ClawAudio|{method}"]["mean"], 2)
                for model in ("qwen35", "qwen36", "glm")]
    base_vals = audio_scores("Base")
    fcd_vals = audio_scores("FCD")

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
