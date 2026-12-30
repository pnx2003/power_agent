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
    """Render Figure 1 in authentic CVPR/ACL academic Illustrator style:
    - Pure white canvas, crisp thin dark outlines (#222222), zero SaaS cards/shadows
    - Trapezoid Frozen LLM with snowflake icon, segmented token strips in dashed boxes
    - Stacked observation cards, operator circle, pale-blue & pale-cream highlight zones
    - Real arrowed x-y axes with translucent sky-blue & coral-red Gaussian curves
    - Bottom-right dashed legend box, Arial/Helvetica bold headers + Times New Roman math
    """
    W, H = 1040, 420

    # Authentic academic paper palette matching the user's reference figure
    BLK = "#1A1A1A"
    DARK = "#333333"
    DASH_GRAY = "#555555"
    ICE_BLUE = "#DCE8F7"      # Pale blue highlight zone & thought blocks
    CREAM = "#FDF0C8"         # Pale cream inner highlight (Channel Routing)
    MINT = "#D9EFE0"          # Action token blocks
    GOLD = "#FDE073"          # Loop / observation highlight
    CORAL_BG = "#FADBD8"      # Error highlight
    GAUSS_BLUE = "#7AB8E8"    # Translucent sky-blue Gaussian (reference p0)
    GAUSS_RED = "#F27970"     # Translucent coral-red Gaussian (FCD / shifted)
    GAUSS_GREEN = "#62B88B"   # Translucent green Gaussian (precision action)
    SNOW_BLUE = "#3B7DD8"     # Snowflake icon color

    # Panel (a) Sparkline in Bounded Controller (x=218..342, baseline y=342, peak y=300)
    spark_pts = [
        (220, 342), (232, 342),
        (232, 322), (248, 322),
        (248, 302), (268, 302),
        (268, 316), (284, 316),
        (284, 329), (300, 329),
        (300, 342), (338, 342),
    ]
    spark_d = "M " + " L ".join(f"{x},{y}" for x, y in spark_pts)
    spark_fill = "M 220,342 L " + " L ".join(f"{x},{y}" for x, y in spark_pts) + " L 338,342 Z"

    # Panel (b) Top Graph: Exploratory Recovery (x=768..1014, w=246, baseline y=134, h=66)
    def p0_exp(u):
        return 0.88 * math.exp(-((u - 0.28) / 0.12) ** 2) + 0.18 * math.exp(-((u - 0.74) / 0.13) ** 2)

    def fcd_exp(u):
        return 0.44 * math.exp(-((u - 0.28) / 0.16) ** 2) + 0.66 * math.exp(-((u - 0.74) / 0.14) ** 2)

    def stat_exp(u):
        return 0.99 * math.exp(-((u - 0.28) / 0.068) ** 2) + 0.03 * math.exp(-((u - 0.74) / 0.09) ** 2)

    p0_e_s, p0_e_f = density_curve_paths(768, 134, 246, 66, p0_exp)
    fq_e_s, fq_e_f = density_curve_paths(768, 134, 246, 66, fcd_exp)
    st_e_s, _ = density_curve_paths(768, 134, 246, 66, stat_exp)

    # Panel (b) Middle Graph: Precision Repair (x=768..1014, w=246, baseline y=252, h=64)
    def p0_prc(u):
        return 0.56 * math.exp(-((u - 0.30) / 0.15) ** 2) + 0.30 * math.exp(-((u - 0.68) / 0.17) ** 2)

    def fcd_prc(u):
        return 0.96 * math.exp(-((u - 0.30) / 0.078) ** 2) + 0.05 * math.exp(-((u - 0.68) / 0.13) ** 2)

    p0_p_s, p0_p_f = density_curve_paths(768, 252, 246, 64, p0_prc)
    fq_p_s, fq_p_f = density_curve_paths(768, 252, 246, 64, fcd_prc)

    def snowflake_svg(cx, cy, r=7.5):
        """Crisp academic frozen-parameter snowflake icon."""
        lines = []
        for deg in (0, 60, 120):
            rad = math.radians(deg)
            dx, dy = r * math.cos(rad), r * math.sin(rad)
            lines.append(f'<line x1="{cx-dx:.1f}" y1="{cy-dy:.1f}" x2="{cx+dx:.1f}" y2="{cy+dy:.1f}" stroke="{SNOW_BLUE}" stroke-width="1.3" stroke-linecap="round"/>')
            for sgn in (-1, 1):
                bx, by = cx + sgn * 0.62 * dx, cy + sgn * 0.62 * dy
                for bdeg in (deg + 42, deg - 42):
                    brad = math.radians(bdeg)
                    tx, ty = bx + sgn * 2.6 * math.cos(brad), by + sgn * 2.6 * math.sin(brad)
                    lines.append(f'<line x1="{bx:.1f}" y1="{by:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{SNOW_BLUE}" stroke-width="1.0" stroke-linecap="round"/>')
        return "\n    ".join(lines)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .hdr {{ font-family: Arial, "Helvetica Neue", Helvetica, sans-serif; font-weight: 700; fill: {BLK}; }}
      .lbl {{ font-family: "Times New Roman", Times, Georgia, serif; fill: {BLK}; }}
      .lbl-b {{ font-family: "Times New Roman", Times, Georgia, serif; font-weight: 700; fill: {BLK}; }}
      .math {{ font-family: "Times New Roman", Times, Georgia, serif; font-style: italic; fill: {BLK}; }}
      .mono {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; }}
    </style>

    <marker id="arr" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{BLK}"/>
    </marker>
    <marker id="arr-sm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{BLK}"/>
    </marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#C0392B"/>
    </marker>
  </defs>

  <!-- Pure white academic canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}"/>

  <!-- Vertical panel divider -->
  <line x1="736" y1="8" x2="736" y2="412" stroke="#B0B7C3" stroke-width="1.0"/>

  <!-- =================================================================== -->
  <!-- PANEL (a): Online Feedback-Conditioned Decoding                     -->
  <!-- =================================================================== -->
  <text x="14" y="24" class="hdr" font-size="16">(a) Online Feedback-Conditioned Decoding (FCD)</text>

  <!-- 1. Input History Strip (segmented academic blocks) -->
  <rect x="14" y="96" width="120" height="58" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.0" stroke-dasharray="4,3"/>
  <text x="74" y="88" class="lbl-b" font-size="13" text-anchor="middle">History <tspan class="math">h</tspan><tspan dy="2" font-size="9.5">t</tspan></text>
  <rect x="20" y="106" width="24" height="24" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="32" y="122" class="math" font-size="12.5" text-anchor="middle">x</text>
  <rect x="44" y="106" width="28" height="24" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="58" y="122" class="math" font-size="12" text-anchor="middle">z<tspan dy="2" font-size="8.5" font-style="normal">&lt;t</tspan></text>
  <rect x="72" y="106" width="28" height="24" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="86" y="122" class="math" font-size="12" text-anchor="middle">a<tspan dy="2" font-size="8.5" font-style="normal">&lt;t</tspan></text>
  <rect x="100" y="106" width="28" height="24" fill="{GOLD}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="114" y="122" class="math" font-size="12" text-anchor="middle">o<tspan dy="2" font-size="8.5" font-style="normal">&lt;t</tspan></text>
  <text x="74" y="146" class="lbl" font-size="11.5" text-anchor="middle">resets per episode</text>

  <!-- Arrow History -> Frozen LLM -->
  <line x1="134" y1="125" x2="158" y2="125" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- 2. Frozen LLM Trapezoid (matching Text/Image Encoder style) -->
  <polygon points="162,82 228,96 228,154 162,168" fill="#EEF4FC" stroke="{DARK}" stroke-width="1.15"/>
  {snowflake_svg(177, 102, 6.8)}
  <text x="196" y="125" class="lbl-b" font-size="13" text-anchor="middle">Frozen</text>
  <text x="196" y="141" class="lbl-b" font-size="13" text-anchor="middle">LLM</text>

  <!-- Arrow LLM -> Reweighting operator circle -->
  <line x1="228" y1="125" x2="262" y2="125" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>
  <text x="245" y="116" class="math" font-size="12.5" text-anchor="middle">p<tspan dy="2" font-size="9" font-style="normal">0</tspan></text>

  <!-- 3. Exponential Reweighting Operator Circle -->
  <circle cx="277" cy="125" r="13" fill="{WHITE}" stroke="{BLK}" stroke-width="1.2"/>
  <line x1="268" y1="116" x2="286" y2="134" stroke="{BLK}" stroke-width="1.1"/>
  <line x1="286" y1="116" x2="268" y2="134" stroke="{BLK}" stroke-width="1.1"/>
  <text x="277" y="102" class="lbl-b" font-size="12" text-anchor="middle">Reweight <tspan class="math">q</tspan><tspan dy="2" font-size="9" class="math">φ</tspan></text>

  <!-- Formula annotation above reweighting -->
  <rect x="174" y="42" width="328" height="28" rx="5" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="0.9"/>
  <text x="338" y="60.5" class="lbl" font-size="13" text-anchor="middle">
    <tspan class="math">q</tspan><tspan dy="2" font-size="9" class="math">φ</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>) ∝ <tspan class="math">p</tspan><tspan dy="2" font-size="9">0</tspan><tspan dy="-2">(</tspan><tspan class="math">v</tspan>|<tspan class="math">h</tspan>)<tspan dy="-4.5" font-size="9.5" class="math">α</tspan><tspan dy="4.5"> exp[−</tspan><tspan class="math">λc</tspan>(<tspan class="math">v</tspan>,<tspan class="math">h</tspan>)],  <tspan class="math">α</tspan>=<tspan class="math">T</tspan><tspan dy="2" font-size="9">0</tspan><tspan dy="-2">/</tspan><tspan class="math">T</tspan>, <tspan class="math">λ</tspan>=(<tspan class="math">ρ</tspan>−<tspan class="math">ρ</tspan><tspan dy="2" font-size="9">0</tspan><tspan dy="-2">)/</tspan><tspan class="math">T</tspan>
  </text>

  <!-- Arrow Reweight -> Phase-Separated Token Stream -->
  <line x1="290" y1="125" x2="314" y2="125" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- 4. Phase-Separated Decoding Output (dashed grouping box, segmented token blocks!) -->
  <rect x="318" y="88" width="218" height="74" rx="6" fill="none" stroke="{DASH_GRAY}" stroke-width="1.0" stroke-dasharray="4,3"/>
  <text x="427" y="81" class="lbl-b" font-size="12.5" text-anchor="middle">Single-Turn Generation (Prefix Reuse)</text>

  <rect x="326" y="103" width="22" height="28" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="337" y="121" class="math" font-size="12" text-anchor="middle">z<tspan dy="2" font-size="8.5" font-style="normal">1</tspan></text>
  <text x="359" y="121" class="lbl" font-size="13" text-anchor="middle">…</text>
  <rect x="370" y="103" width="24" height="28" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="382" y="121" class="math" font-size="12" text-anchor="middle">z<tspan dy="2" font-size="8.5" font-style="normal">m</tspan></text>
  <text x="360" y="148" class="lbl" font-size="11.5" text-anchor="middle">Thought <tspan class="math">z</tspan><tspan dy="2" font-size="8.5">t</tspan></text>

  <line x1="427" y1="94" x2="427" y2="156" stroke="{BLK}" stroke-width="1.1" stroke-dasharray="3,2.5"/>
  <rect x="401" y="108" width="52" height="18" rx="3" fill="{WHITE}" stroke="{BLK}" stroke-width="0.9"/>
  <text x="427" y="120.5" class="mono" font-size="8.8" font-weight="700" fill="{BLK}" text-anchor="middle">&lt;/think&gt;</text>

  <rect x="460" y="103" width="22" height="28" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="471" y="121" class="math" font-size="12" text-anchor="middle">a<tspan dy="2" font-size="8.5" font-style="normal">1</tspan></text>
  <text x="493" y="121" class="lbl" font-size="13" text-anchor="middle">…</text>
  <rect x="504" y="103" width="24" height="28" fill="{MINT}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="516" y="121" class="math" font-size="12" text-anchor="middle">a<tspan dy="2" font-size="8.5" font-style="normal">k</tspan></text>
  <text x="494" y="148" class="lbl" font-size="11.5" text-anchor="middle">Action <tspan class="math">a</tspan><tspan dy="2" font-size="8.5">t</tspan></text>

  <!-- Arrow Token Stream -> Environment -->
  <line x1="536" y1="125" x2="558" y2="125" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- 5. Environment Box + Stacked Public Observation Cards -->
  <rect x="562" y="104" width="76" height="42" rx="5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.15"/>
  <text x="600" y="123" class="lbl-b" font-size="12.5" text-anchor="middle">Sandbox</text>
  <text x="600" y="138" class="lbl" font-size="11.5" text-anchor="middle">Execute <tspan class="math">a</tspan><tspan dy="2" font-size="8.5">t</tspan></text>

  <line x1="638" y1="125" x2="658" y2="125" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- Stacked observation cards -->
  <rect x="670" y="99" width="38" height="42" rx="4" fill="{WHITE}" stroke="{DARK}" stroke-width="0.9"/>
  <rect x="666" y="103" width="38" height="42" rx="4" fill="#FFF8DC" stroke="{DARK}" stroke-width="0.9"/>
  <rect x="662" y="107" width="38" height="42" rx="4" fill="{GOLD}" stroke="{DARK}" stroke-width="1.0"/>
  <text x="681" y="132" class="math" font-size="14" font-weight="700" text-anchor="middle">o<tspan dy="2" font-size="10" font-style="normal">t</tspan></text>
  <text x="683" y="164" class="lbl" font-size="11.5" text-anchor="middle">Public Obs</text>

  <!-- Return arrow from o_t up-and-left back to History h_t+1 -->
  <path d="M 681 99 L 681 36 L 74 36 L 74 73" fill="none" stroke="{BLK}" stroke-width="1.15" marker-end="url(#arr)"/>
  <rect x="524" y="27" width="134" height="17" fill="{WHITE}"/>
  <text x="591" y="39.5" class="lbl" font-size="11.5" text-anchor="middle">Append (<tspan class="math">z</tspan><tspan dy="1.5" font-size="8.5">t</tspan><tspan dy="-1.5">,</tspan><tspan class="math">a</tspan><tspan dy="1.5" font-size="8.5">t</tspan><tspan dy="-1.5">,</tspan><tspan class="math">o</tspan><tspan dy="1.5" font-size="8.5">t</tspan><tspan dy="-1.5">) → </tspan><tspan class="math">h</tspan><tspan dy="1.5" font-size="8.5">t+1</tspan></text>

  <!-- Downward arrow from Public Obs o_t into Bottom Highlight Zone -->
  <path d="M 681 171 L 681 196 L 96 196 L 96 226" fill="none" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- =================================================================== -->
  <!-- BOTTOM PALE-BLUE HIGHLIGHT ZONE (mirrors reference's bottom box!)   -->
  <!-- =================================================================== -->
  <rect x="14" y="208" width="706" height="198" rx="12" fill="{ICE_BLUE}"/>

  <!-- Sub-block 1: Public Feedback Extraction -->
  <text x="96" y="242" class="lbl-b" font-size="13" text-anchor="middle">Public Feedback</text>

  <rect x="28" y="252" width="136" height="32" rx="4" fill="{CORAL_BG}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="96" y="272" class="lbl" font-size="12" text-anchor="middle">Explicit Error <tspan class="math">e</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-5" font-size="8.5">err</tspan></text>

  <rect x="28" y="292" width="136" height="32" rx="4" fill="{GOLD}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="96" y="312" class="lbl" font-size="12" text-anchor="middle">Recurrence <tspan class="math">e</tspan><tspan dy="2" font-size="8.5">t</tspan><tspan dy="-5" font-size="8.5">loop</tspan></text>

  <rect x="28" y="332" width="136" height="30" rx="4" fill="{WHITE}" stroke="{DARK}" stroke-width="0.9"/>
  <text x="96" y="351" class="lbl" font-size="12" text-anchor="middle">Error Type <tspan class="math">κ</tspan><tspan dy="2" font-size="8.5">t</tspan></text>

  <text x="96" y="384" class="lbl" font-size="11" text-anchor="middle"><tspan class="math">e</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5"> = </tspan><tspan class="math">e</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-4" font-size="8">err</tspan><tspan dy="2.5"> ∨ </tspan><tspan class="math">e</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-4" font-size="8">loop</tspan></text>

  <!-- Arrow Feedback -> Bounded Controller -->
  <line x1="164" y1="308" x2="190" y2="308" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- Sub-block 2: Bounded Controller State with real x-y axis sparkline -->
  <rect x="194" y="224" width="176" height="168" rx="8" fill="{WHITE}" stroke="#9BB5D6" stroke-width="0.9"/>
  <text x="282" y="244" class="lbl-b" font-size="13" text-anchor="middle">Bounded State (<tspan class="math">r</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">, </tspan><tspan class="math">u</tspan><tspan dy="2" font-size="9">t</tspan><tspan dy="-2">)</tspan></text>

  <line x1="216" y1="342" x2="352" y2="342" stroke="{BLK}" stroke-width="1.0" marker-end="url(#arr-sm)"/>
  <line x1="216" y1="342" x2="216" y2="274" stroke="{BLK}" stroke-width="1.0" marker-end="url(#arr-sm)"/>
  <text x="208" y="282" class="math" font-size="11.5" text-anchor="end">u<tspan dy="2" font-size="8" font-style="normal">t</tspan></text>
  <text x="354" y="346" class="math" font-size="11">t</text>

  <rect x="232" y="294" width="68" height="48" fill="{ICE_BLUE}" opacity="0.65"/>
  <path d="{spark_fill}" fill="{GAUSS_BLUE}" opacity="0.35"/>
  <path d="{spark_d}" fill="none" stroke="#2C5AA0" stroke-width="1.8" stroke-linejoin="round"/>
  <circle cx="232" cy="322" r="2.8" fill="#D9534F"/>
  <circle cx="248" cy="302" r="2.8" fill="#D9534F"/>
  <circle cx="300" cy="342" r="2.8" fill="#2E8B57"/>
  <text x="266" y="291" class="lbl" font-size="10.5" text-anchor="middle">window <tspan class="math">r</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">&gt;0</tspan></text>
  <text x="326" y="335" class="lbl" font-size="10" text-anchor="middle">anchor <tspan class="math">p</tspan><tspan dy="1.5" font-size="7.5">0</tspan></text>

  <text x="282" y="363" class="lbl" font-size="11" text-anchor="middle"><tspan class="math">e</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">=1: </tspan><tspan class="math">r</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">←</tspan><tspan class="math">W</tspan>, <tspan class="math">u</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">←min(1,</tspan><tspan class="math">u</tspan><tspan dy="1.5" font-size="8">t−1</tspan><tspan dy="-1.5">+</tspan><tspan class="math">η</tspan>)</text>
  <text x="282" y="381" class="lbl" font-size="11" text-anchor="middle"><tspan class="math">e</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">=0: </tspan><tspan class="math">r</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">←max(0,</tspan><tspan class="math">r</tspan><tspan dy="1.5" font-size="8">t−1</tspan><tspan dy="-1.5">−1), </tspan><tspan class="math">γu</tspan><tspan dy="1.5" font-size="8">t−1</tspan></text>

  <!-- Arrow Controller -> Channel Routing -->
  <line x1="370" y1="308" x2="394" y2="308" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>

  <!-- Sub-block 3: Pale Cream Inner Box -->
  <rect x="398" y="224" width="308" height="168" rx="8" fill="{CREAM}" stroke="#DFC883" stroke-width="0.9"/>
  <text x="552" y="244" class="lbl-b" font-size="13" text-anchor="middle">Phase-Separated Channel Routing</text>
  <line x1="412" y1="254" x2="692" y2="254" stroke="#BFA96A" stroke-width="0.8"/>

  <!-- Row 1: Exploratory -->
  <rect x="412" y="264" width="84" height="46" rx="4" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="454" y="284" class="lbl-b" font-size="11.5" text-anchor="middle">Exploratory</text>
  <text x="454" y="300" class="lbl" font-size="10.5" text-anchor="middle">(<tspan class="math">e</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-3.5" font-size="7.5">err</tspan><tspan dy="2"> / </tspan><tspan class="math">e</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-3.5" font-size="7.5">loop</tspan><tspan dy="2">)</tspan></text>

  <text x="506" y="282" class="lbl" font-size="11.8"><tspan class="lbl-b">Thought:</tspan> <tspan class="math">T</tspan><tspan dy="1.5" font-size="8">z</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">+Δ</tspan><tspan dy="1.5" font-size="8">T</tspan><tspan dy="-1.5" class="math">u</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">,  </tspan><tspan class="math">ρ</tspan><tspan dy="1.5" font-size="8">z</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">+Δ</tspan><tspan dy="1.5" font-size="8">ρ</tspan><tspan dy="-1.5" class="math">u</tspan><tspan dy="1.5" font-size="8">t</tspan></text>
  <text x="506" y="301" class="lbl" font-size="11.8"><tspan class="lbl-b">Action:</tspan> Anchor (<tspan class="math">T</tspan><tspan dy="1.5" font-size="8">a</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">, </tspan><tspan class="math">ρ</tspan><tspan dy="1.5" font-size="8">a</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">)</tspan></text>

  <!-- Row 2: Precision -->
  <rect x="412" y="320" width="84" height="46" rx="4" fill="{MINT}" stroke="{DARK}" stroke-width="0.85"/>
  <text x="454" y="340" class="lbl-b" font-size="11.5" text-anchor="middle">Precision</text>
  <text x="454" y="356" class="lbl" font-size="10.5" text-anchor="middle">(syntax <tspan class="math">κ</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">)</tspan></text>

  <text x="506" y="338" class="lbl" font-size="11.8"><tspan class="lbl-b">Thought:</tspan> Anchor (<tspan class="math">T</tspan><tspan dy="1.5" font-size="8">z</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">, </tspan><tspan class="math">ρ</tspan><tspan dy="1.5" font-size="8">z</tspan><tspan dy="-4" font-size="8">0</tspan><tspan dy="2.5">)</tspan></text>
  <text x="506" y="357" class="lbl" font-size="11.8"><tspan class="lbl-b">Action:</tspan> Sharpen (<tspan class="math">T</tspan><tspan dy="1.5" font-size="8">a</tspan><tspan dy="-4" font-size="8">prec</tspan><tspan dy="2.5">, </tspan><tspan class="math">ρ</tspan><tspan dy="1.5" font-size="8">a</tspan><tspan dy="-4" font-size="8">prec</tspan><tspan dy="2.5">)</tspan></text>

  <text x="552" y="384" class="lbl" font-size="11" text-anchor="middle">When <tspan class="math">r</tspan><tspan dy="1.5" font-size="8">t</tspan><tspan dy="-1.5">=0: both channels decode at reference anchor </tspan><tspan class="math">p</tspan><tspan dy="1.5" font-size="8">0</tspan></text>

  <!-- Upward control arrow from Channel Routing -> Reweight operator circle! -->
  <path d="M 552 224 L 552 178 L 277 178 L 277 142" fill="none" stroke="{BLK}" stroke-width="1.2" marker-end="url(#arr)"/>
  <rect x="336" y="169" width="146" height="16" fill="{WHITE}"/>
  <text x="409" y="181" class="lbl" font-size="11.5" text-anchor="middle">Select (<tspan class="math">T</tspan>, <tspan class="math">ρ</tspan>) → (<tspan class="math">α</tspan>, <tspan class="math">λ</tspan>)</text>

  <!-- =================================================================== -->
  <!-- PANEL (b): Distribution Shaping & Legend                            -->
  <!-- =================================================================== -->
  <text x="748" y="24" class="hdr" font-size="16">(b) Distribution Shaping</text>

  <!-- Graph 1: Exploratory Recovery -->
  <text x="752" y="50" class="lbl-b" font-size="12.5">Exploratory Recovery (Thought, <tspan class="math">α</tspan>&lt;1, <tspan class="math">λ</tspan>&gt;0)</text>
  <line x1="764" y1="134" x2="1024" y2="134" stroke="{BLK}" stroke-width="1.1" marker-end="url(#arr-sm)"/>
  <line x1="764" y1="134" x2="764" y2="58" stroke="{BLK}" stroke-width="1.1" marker-end="url(#arr-sm)"/>

  <path d="{p0_e_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_e_f}" fill="{GAUSS_RED}" opacity="0.42"/>
  <path d="{p0_e_s}" fill="none" stroke="#3B7DD8" stroke-width="1.4"/>
  <path d="{fq_e_s}" fill="none" stroke="#D9534F" stroke-width="1.7"/>
  <path d="{st_e_s}" fill="none" stroke="{DARK}" stroke-width="1.2" stroke-dasharray="3,2.5"/>

  <line x1="837" y1="64" x2="837" y2="134" stroke="{BLK}" stroke-width="0.9" stroke-dasharray="3,2.5"/>
  <line x1="950" y1="84" x2="950" y2="134" stroke="{BLK}" stroke-width="0.9" stroke-dasharray="3,2.5"/>
  <line x1="950" y1="120" x2="950" y2="96" stroke="#C0392B" stroke-width="1.6" marker-end="url(#arr-red)"/>

  <text x="886" y="74" class="lbl" font-size="11" text-anchor="middle">Static <tspan class="math">α</tspan>&gt;1</text>
  <line x1="860" y1="71" x2="843" y2="75" stroke="{DARK}" stroke-width="0.9"/>
  <text x="976" y="84" class="lbl-b" font-size="11" style="fill:#C0392B" text-anchor="middle">lift</text>

  <text x="837" y="149" class="lbl" font-size="12" text-anchor="middle"><tspan class="math">z</tspan><tspan dy="2" font-size="8.5">repeat</tspan></text>
  <text x="950" y="149" class="lbl" font-size="12" text-anchor="middle"><tspan class="math">z</tspan><tspan dy="2" font-size="8.5">repair</tspan></text>

  <!-- Graph 2: Precision Repair -->
  <text x="752" y="176" class="lbl-b" font-size="12.5">Precision Repair (Action, <tspan class="math">α</tspan>&gt;1)</text>
  <line x1="764" y1="252" x2="1024" y2="252" stroke="{BLK}" stroke-width="1.1" marker-end="url(#arr-sm)"/>
  <line x1="764" y1="252" x2="764" y2="184" stroke="{BLK}" stroke-width="1.1" marker-end="url(#arr-sm)"/>

  <path d="{p0_p_f}" fill="{GAUSS_BLUE}" opacity="0.45"/>
  <path d="{fq_p_f}" fill="{GAUSS_GREEN}" opacity="0.45"/>
  <path d="{p0_p_s}" fill="none" stroke="#3B7DD8" stroke-width="1.4"/>
  <path d="{fq_p_s}" fill="none" stroke="#2E8B57" stroke-width="1.7"/>
  <line x1="842" y1="188" x2="842" y2="252" stroke="{BLK}" stroke-width="0.9" stroke-dasharray="3,2.5"/>

  <text x="920" y="205" class="lbl" font-size="11" text-anchor="middle">concentrates mass</text>
  <line x1="876" y1="202" x2="852" y2="205" stroke="#2E8B57" stroke-width="1.0"/>

  <text x="842" y="267" class="lbl" font-size="12" text-anchor="middle"><tspan class="math">a</tspan><tspan dy="2" font-size="8.5">valid</tspan></text>
  <text x="940" y="267" class="lbl" font-size="12" text-anchor="middle"><tspan class="math">a</tspan><tspan dy="2" font-size="8.5">malformed</tspan></text>

  <!-- Bottom-Right Dashed Legend Box -->
  <rect x="750" y="284" width="276" height="122" rx="6" fill="{WHITE}" stroke="{DASH_GRAY}" stroke-width="1.0" stroke-dasharray="4,3"/>

  {snowflake_svg(768, 304, 6.2)}
  <text x="784" y="308" class="lbl" font-size="11.5">Frozen LLM weights</text>

  <rect x="760" y="322" width="16" height="14" fill="{ICE_BLUE}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="784" y="333" class="lbl" font-size="11.5">Thought tokens <tspan class="math">z</tspan><tspan dy="1.5" font-size="8">t</tspan></text>

  <rect x="760" y="346" width="16" height="14" fill="{MINT}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="784" y="357" class="lbl" font-size="11.5">Action tokens <tspan class="math">a</tspan><tspan dy="1.5" font-size="8">t</tspan></text>

  <rect x="760" y="370" width="16" height="14" fill="{GOLD}" stroke="{DARK}" stroke-width="0.8"/>
  <text x="784" y="381" class="lbl" font-size="11.5">Public observation <tspan class="math">o</tspan><tspan dy="1.5" font-size="8">t</tspan></text>

  <circle cx="904" cy="304" r="7.5" fill="{WHITE}" stroke="{BLK}" stroke-width="1.0"/>
  <line x1="899" y1="299" x2="909" y2="309" stroke="{BLK}" stroke-width="0.9"/>
  <line x1="909" y1="299" x2="899" y2="309" stroke="{BLK}" stroke-width="0.9"/>
  <text x="918" y="308" class="lbl" font-size="11.5">Exp. reweighting</text>

  <rect x="896" y="323" width="16" height="12" fill="{GAUSS_BLUE}" opacity="0.6" stroke="#3B7DD8" stroke-width="0.8"/>
  <text x="918" y="333" class="lbl" font-size="11.5">Reference <tspan class="math">p</tspan><tspan dy="1.5" font-size="8">0</tspan></text>

  <rect x="896" y="347" width="16" height="12" fill="{GAUSS_RED}" opacity="0.6" stroke="#D9534F" stroke-width="0.8"/>
  <text x="918" y="357" class="lbl" font-size="11.5">FCD explore <tspan class="math">q</tspan><tspan dy="1.5" font-size="8" class="math">φ</tspan></text>

  <rect x="896" y="371" width="16" height="12" fill="{GAUSS_GREEN}" opacity="0.6" stroke="#2E8B57" stroke-width="0.8"/>
  <text x="918" y="381" class="lbl" font-size="11.5">FCD precision <tspan class="math">q</tspan><tspan dy="1.5" font-size="8" class="math">φ</tspan></text>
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
