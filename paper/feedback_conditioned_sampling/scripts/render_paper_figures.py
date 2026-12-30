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
    """Render Figure 1 in clean DPO/ACL Best Paper style:
    - Exact 2:1 scale for ACL double-column (W=900px -> ~445pt at 0.98\\textwidth, so 20px = 10pt)
    - Zero faded grey micro-text; minimum font size 15px (~7.5pt printed)
    - Unified Helvetica Neue sans-serif + Times italic math symbols
    - Borderless flat pastel zones (inspired by DPO Fig. 1), zero nested box clutter
    """
    W, H = 900, 396

    # Clean, high-contrast academic palette (inspired by DPO & ACL Best Papers)
    INK_DARK = "#111827"      # Crisp near-black for all primary text
    INK_SUB = "#334155"       # Dark slate (never faded grey)
    ROSE_ZONE = "#FBF1EF"     # Left panel soft warm tint (Static failure)
    BLUE_ZONE = "#EEF4F9"     # Right panel soft cool tint (FCD)
    CRIMSON = "#B91C1C"       # Static failure / error accent
    CRIMSON_SOFT = "#FEE2E2"
    INDIGO = "#4338CA"        # Thought broadening accent
    INDIGO_SOFT = "#E0E7FF"
    TEAL = "#0F766E"          # Action sharpening accent
    TEAL_SOFT = "#CCFBF1"
    AMBER_DARK = "#B45309"    # Loop accent
    AMBER_SOFT = "#FEF3C7"
    SLATE_REF = "#475569"     # Reference p0 dashed curve

    # Left panel: Static decoding distribution (x=36..286, w=250, baseline y=246, h=106)
    def p0_left(u):
        return 0.78 * math.exp(-((u - 0.27) / 0.12) ** 2) + 0.18 * math.exp(-((u - 0.75) / 0.13) ** 2)

    def static_left(u):
        return 0.98 * math.exp(-((u - 0.27) / 0.072) ** 2) + 0.03 * math.exp(-((u - 0.75) / 0.09) ** 2)

    p0_l_s, _ = density_curve_paths(36, 246, 250, 106, p0_left)
    st_l_s, st_l_f = density_curve_paths(36, 246, 250, 106, static_left)

    # Right panel: Mini Thought broadening curve (x=366..576, w=210, baseline y=282, h=45)
    def fcd_thought(u):
        return 0.44 * math.exp(-((u - 0.27) / 0.16) ** 2) + 0.62 * math.exp(-((u - 0.75) / 0.15) ** 2)

    p0_t_s, _ = density_curve_paths(366, 282, 210, 45, p0_left)
    fq_t_s, fq_t_f = density_curve_paths(366, 282, 210, 45, fcd_thought)

    # Right panel: Mini Action sharpening curve (x=654..864, w=210, baseline y=282, h=45)
    def p0_act(u):
        return 0.56 * math.exp(-((u - 0.28) / 0.15) ** 2) + 0.30 * math.exp(-((u - 0.68) / 0.17) ** 2)

    def fcd_act(u):
        return 0.96 * math.exp(-((u - 0.28) / 0.078) ** 2) + 0.05 * math.exp(-((u - 0.68) / 0.13) ** 2)

    p0_a_s, _ = density_curve_paths(654, 282, 210, 45, p0_act)
    fq_a_s, fq_a_f = density_curve_paths(654, 282, 210, 45, fcd_act)

    # Right panel: Bounded controller sparkline (x=572..724, baseline y=144, peak y=111)
    spark_pts = [
        (572, 144), (586, 144),
        (586, 127), (608, 127),
        (608, 111), (634, 111),
        (634, 123), (656, 123),
        (656, 134), (678, 134),
        (678, 144), (724, 144),
    ]
    spark_d = "M " + " L ".join(f"{x},{y}" for x, y in spark_pts)
    spark_fill = "M 572,144 L " + " L ".join(f"{x},{y}" for x, y in spark_pts) + " L 724,144 Z"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .sans {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
      .math {{ font-family: "Times New Roman", Times, Georgia, serif; font-style: italic; }}
      .math-rm {{ font-family: "Times New Roman", Times, Georgia, serif; font-style: normal; }}
      .mono {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; }}
    </style>

    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{INK_DARK}"/>
    </marker>
    <marker id="arr-indigo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{INDIGO}"/>
    </marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{TEAL}"/>
    </marker>
    <marker id="arr-indigo-sm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{INDIGO}"/>
    </marker>
  </defs>

  <!-- Pure white canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}"/>

  <!-- =================================================================== -->
  <!-- LEFT ZONE: Static Decoding (DPO-style flat pastel zone)             -->
  <!-- =================================================================== -->
  <rect x="6" y="6" width="310" height="384" rx="16" fill="{ROSE_ZONE}"/>

  <text x="161" y="36" class="sans" font-size="20" font-weight="700" fill="{INK_DARK}" text-anchor="middle">Static Decoding</text>
  <text x="161" y="58" class="sans" font-size="15.5" font-weight="600" fill="{CRIMSON}" text-anchor="middle">Fixed sampler stalls after failure</text>

  <!-- Concrete error pill -->
  <rect x="34" y="74" width="254" height="36" rx="8" fill="{WHITE}"/>
  <circle cx="54" cy="92" r="6" fill="{CRIMSON}"/>
  <text x="54" y="96.5" class="sans" font-size="11" font-weight="700" fill="{WHITE}" text-anchor="middle">!</text>
  <text x="68" y="97.5" class="sans" font-size="15.5" font-weight="600" fill="{INK_DARK}">Tool fails / repeats error</text>

  <!-- Down arrow to distribution -->
  <line x1="161" y1="110" x2="161" y2="128" stroke="{INK_DARK}" stroke-width="1.8" marker-end="url(#arr-dark)"/>

  <!-- Distribution plot (direct on clean white rounded surface, no border) -->
  <rect x="22" y="132" width="278" height="170" rx="12" fill="{WHITE}"/>

  <line x1="34" y1="246" x2="288" y2="246" stroke="{INK_SUB}" stroke-width="1.2"/>
  <path d="{st_l_f}" fill="{CRIMSON}" opacity="0.16"/>
  <path d="{p0_l_s}" fill="none" stroke="{SLATE_REF}" stroke-width="1.8" stroke-dasharray="5,3.5"/>
  <path d="{st_l_s}" fill="none" stroke="{CRIMSON}" stroke-width="2.6"/>

  <!-- Callouts -->
  <text x="210" y="160" class="sans" font-size="15" font-weight="700" fill="{CRIMSON}" text-anchor="middle">Static <tspan class="math">α</tspan><tspan class="math-rm">&gt;1</tspan></text>
  <text x="210" y="179" class="sans" font-size="15" font-weight="600" fill="{CRIMSON}" text-anchor="middle">trapped in loop</text>
  <line x1="152" y1="156" x2="118" y2="161" stroke="{CRIMSON}" stroke-width="1.4"/>

  <!-- Mode labels -->
  <text x="104" y="269" class="sans" font-size="15.5" font-weight="700" fill="{INK_DARK}" text-anchor="middle"><tspan class="math" font-size="17">z</tspan><tspan dy="3" font-size="11.5">repeat</tspan></text>
  <text x="224" y="269" class="sans" font-size="15.5" font-weight="600" fill="{INK_SUB}" text-anchor="middle"><tspan class="math" font-size="17">z</tspan><tspan dy="3" font-size="11.5">repair</tspan></text>

  <!-- Compact legend inside left plot -->
  <line x1="42" y1="289" x2="66" y2="289" stroke="{SLATE_REF}" stroke-width="1.8" stroke-dasharray="5,3"/>
  <text x="72" y="294" class="sans" font-size="14.5" fill="{INK_DARK}">Anchor <tspan class="math" font-size="16">p</tspan><tspan dy="2.5" font-size="11">0</tspan></text>
  <line x1="164" y1="289" x2="188" y2="289" stroke="{CRIMSON}" stroke-width="2.5"/>
  <text x="194" y="294" class="sans" font-size="14.5" font-weight="600" fill="{CRIMSON}">Static</text>

  <!-- Bottom takeaway -->
  <text x="161" y="335" class="sans" font-size="15.5" font-weight="700" fill="{CRIMSON}" text-anchor="middle">High likelihood ≠ task progress</text>
  <text x="161" y="359" class="sans" font-size="15" fill="{INK_DARK}" text-anchor="middle">Sharpening entrenches failure;</text>
  <text x="161" y="378" class="sans" font-size="15" fill="{INK_DARK}" text-anchor="middle">broadening harms action syntax.</text>

  <!-- =================================================================== -->
  <!-- RIGHT ZONE: Feedback-Conditioned Decoding (FCD)                     -->
  <!-- =================================================================== -->
  <rect x="330" y="6" width="564" height="384" rx="16" fill="{BLUE_ZONE}"/>

  <text x="612" y="34" class="sans" font-size="20" font-weight="700" fill="{INK_DARK}" text-anchor="middle">Feedback-Conditioned Decoding (FCD)</text>
  <text x="612" y="55" class="sans" font-size="15.5" font-weight="600" fill="{TEAL}" text-anchor="middle">Frozen weights · Single rollout · Zero auxiliary models</text>

  <!-- Clean top return loop: Observe o_t -> Public Feedback (planar, zero crossings) -->
  <path d="M 818 82 L 818 70 Q 818 66 812 66 L 446 66 Q 440 66 440 70 L 440 79" fill="none" stroke="{INK_DARK}" stroke-width="1.7" marker-end="url(#arr-dark)"/>

  <!-- TOP ROW: 1. Public Feedback -> 2. Bounded Controller | 3. Observe / Execute -->
  <rect x="348" y="83" width="184" height="84" rx="11" fill="{WHITE}"/>
  <text x="440" y="105" class="sans" font-size="16" font-weight="700" fill="{INK_DARK}" text-anchor="middle">Public Feedback</text>
  <rect x="357" y="114" width="80" height="25" rx="6" fill="{CRIMSON_SOFT}"/>
  <text x="397" y="131.5" class="sans" font-size="14.5" font-weight="700" fill="{CRIMSON}" text-anchor="middle">Error</text>
  <rect x="443" y="114" width="80" height="25" rx="6" fill="{AMBER_SOFT}"/>
  <text x="483" y="131.5" class="sans" font-size="14.5" font-weight="700" fill="{AMBER_DARK}" text-anchor="middle">Loop</text>
  <text x="440" y="158" class="sans" font-size="14" fill="{INK_SUB}" text-anchor="middle">+ error type <tspan class="math" font-size="15.5">κ</tspan><tspan dy="2" font-size="10.5">t</tspan></text>

  <!-- Arrow Feedback -> Controller -->
  <line x1="532" y1="125" x2="554" y2="125" stroke="{INK_DARK}" stroke-width="1.8" marker-end="url(#arr-dark)"/>

  <!-- 2. Bounded Controller (with clean open sparkline, generous spacing) -->
  <rect x="558" y="83" width="180" height="84" rx="11" fill="{WHITE}"/>
  <text x="648" y="102" class="sans" font-size="15.5" font-weight="700" fill="{INDIGO}" text-anchor="middle">Controller (<tspan class="math">r</tspan><tspan dy="2" font-size="10.5">t</tspan><tspan dy="-2">, </tspan><tspan class="math">u</tspan><tspan dy="2" font-size="10.5">t</tspan><tspan dy="-2">)</tspan></text>
  <rect x="586" y="111" width="92" height="33" fill="{INDIGO_SOFT}" opacity="0.5"/>
  <line x1="572" y1="144" x2="724" y2="144" stroke="{INK_SUB}" stroke-width="1.1"/>
  <path d="{spark_fill}" fill="{INDIGO}" opacity="0.18"/>
  <path d="{spark_d}" fill="none" stroke="{INDIGO}" stroke-width="2.2" stroke-linejoin="round"/>
  <circle cx="586" cy="127" r="3.1" fill="{CRIMSON}"/>
  <circle cx="608" cy="111" r="3.1" fill="{CRIMSON}"/>
  <circle cx="678" cy="144" r="3.1" fill="{TEAL}"/>
  <text x="648" y="160" class="sans" font-size="13.8" font-weight="600" fill="{INK_DARK}" text-anchor="middle">Escalate → Decay → <tspan class="math" font-size="15">p</tspan><tspan dy="2" font-size="10">0</tspan></text>

  <!-- 3. Execute -> Observe (top-right, bottom-to-top flow closes loop cleanly!) -->
  <rect x="758" y="83" width="120" height="84" rx="11" fill="{WHITE}"/>
  <text x="818" y="106" class="sans" font-size="15.5" font-weight="700" fill="{INK_SUB}" text-anchor="middle">Observe <tspan class="math" font-size="17">o</tspan><tspan dy="2" font-size="11">t</tspan></text>
  <line x1="818" y1="136" x2="818" y2="117" stroke="{INK_DARK}" stroke-width="1.7" marker-end="url(#arr-dark)"/>
  <text x="818" y="156" class="sans" font-size="16" font-weight="700" fill="{INK_DARK}" text-anchor="middle">Execute <tspan class="math" font-size="17.5">a</tspan><tspan dy="2" font-size="11">t</tspan></text>

  <!-- Routing arrows from Controller down to Thought & Action -->
  <path d="M 616 167 L 616 181 L 470 181 L 470 197" fill="none" stroke="{INDIGO}" stroke-width="2.0" marker-end="url(#arr-indigo)"/>
  <path d="M 680 167 L 680 181 L 732 181 L 732 197" fill="none" stroke="{TEAL}" stroke-width="2.0" marker-end="url(#arr-teal)"/>

  <!-- Straight upward arrow from Action -> Execute a_t -->
  <line x1="818" y1="201" x2="818" y2="171" stroke="{INK_DARK}" stroke-width="1.8" marker-end="url(#arr-dark)"/>

  <!-- MIDDLE HERO: Phase-Separated Decoding (Thought | </think> | Action) -->
  <!-- Thought block -->
  <rect x="348" y="201" width="244" height="129" rx="12" fill="{WHITE}"/>
  <rect x="348" y="201" width="244" height="30" rx="12" fill="{INDIGO_SOFT}"/>
  <rect x="348" y="219" width="244" height="12" fill="{INDIGO_SOFT}"/>
  <text x="470" y="222" class="sans" font-size="16" font-weight="700" fill="{INDIGO}" text-anchor="middle">Thought <tspan class="math" font-size="17.5">z</tspan><tspan dy="2" font-size="11">t</tspan><tspan dy="-2"> (Broaden </tspan><tspan class="math" font-size="17">α</tspan><tspan>&lt;1, </tspan><tspan class="math" font-size="17">λ</tspan><tspan>&gt;0)</tspan></text>

  <!-- Thought density curve -->
  <line x1="364" y1="282" x2="578" y2="282" stroke="{INK_SUB}" stroke-width="1.1"/>
  <path d="{fq_t_f}" fill="{INDIGO}" opacity="0.18"/>
  <path d="{p0_t_s}" fill="none" stroke="{SLATE_REF}" stroke-width="1.6" stroke-dasharray="4.5,3"/>
  <path d="{fq_t_s}" fill="none" stroke="{INDIGO}" stroke-width="2.4"/>
  <line x1="523" y1="272" x2="523" y2="257" stroke="{INDIGO}" stroke-width="1.8" marker-end="url(#arr-indigo-sm)"/>
  <text x="523" y="247" class="sans" font-size="14" font-weight="700" fill="{INDIGO}" text-anchor="middle">lifts <tspan class="math" font-size="15.5">z</tspan><tspan dy="2" font-size="10">repair</tspan></text>
  <text x="470" y="303" class="sans" font-size="14.5" font-weight="600" fill="{INK_DARK}" text-anchor="middle">Error / Loop: <tspan class="math" font-size="16">T</tspan><tspan dy="2" font-size="10.5">z</tspan><tspan dy="-2">↑, </tspan><tspan class="math" font-size="16">ρ</tspan><tspan dy="2" font-size="10.5">z</tspan><tspan dy="-2">↑</tspan></text>
  <text x="470" y="322" class="sans" font-size="14" fill="{INK_SUB}" text-anchor="middle">Clean / Syntax: Anchor <tspan class="math" font-size="15.5">p</tspan><tspan dy="2" font-size="10">0</tspan></text>

  <!-- Action block -->
  <rect x="636" y="201" width="242" height="129" rx="12" fill="{WHITE}"/>
  <rect x="636" y="201" width="242" height="30" rx="12" fill="{TEAL_SOFT}"/>
  <rect x="636" y="219" width="242" height="12" fill="{TEAL_SOFT}"/>
  <text x="757" y="222" class="sans" font-size="16" font-weight="700" fill="{TEAL}" text-anchor="middle">Action <tspan class="math" font-size="17.5">a</tspan><tspan dy="2" font-size="11">t</tspan><tspan dy="-2"> (Sharpen </tspan><tspan class="math" font-size="17">α</tspan><tspan>&gt;1)</tspan></text>

  <!-- Action density curve -->
  <line x1="652" y1="282" x2="866" y2="282" stroke="{INK_SUB}" stroke-width="1.1"/>
  <path d="{fq_a_f}" fill="{TEAL}" opacity="0.18"/>
  <path d="{p0_a_s}" fill="none" stroke="{SLATE_REF}" stroke-width="1.6" stroke-dasharray="4.5,3"/>
  <path d="{fq_a_s}" fill="none" stroke="{TEAL}" stroke-width="2.4"/>
  <text x="805" y="253" class="sans" font-size="14" font-weight="700" fill="{TEAL}" text-anchor="middle">valid syntax</text>
  <line x1="762" y1="249" x2="725" y2="249" stroke="{TEAL}" stroke-width="1.4"/>
  <text x="757" y="303" class="sans" font-size="14.5" font-weight="600" fill="{INK_DARK}" text-anchor="middle">Syntax error: <tspan class="math" font-size="16">T</tspan><tspan dy="2" font-size="10.5">a</tspan><tspan dy="-2">↓</tspan></text>
  <text x="757" y="322" class="sans" font-size="14" fill="{INK_SUB}" text-anchor="middle">Clean / Explore: Anchor <tspan class="math" font-size="15.5">p</tspan><tspan dy="2" font-size="10">0</tspan></text>

  <!-- Center delimiter split (rendered ON TOP in clean 44px gap x=592..636) -->
  <line x1="614" y1="201" x2="614" y2="330" stroke="{INK_DARK}" stroke-width="1.4" stroke-dasharray="4,3"/>
  <rect x="577" y="254" width="74" height="24" rx="12" fill="{INK_DARK}"/>
  <text x="614" y="270.5" class="mono" font-size="12.5" font-weight="700" fill="{WHITE}" text-anchor="middle">&lt;/think&gt;</text>

  <!-- Action -> Execute arrow (right side up into Execute a_t) -->


  <!-- Feedback return arrow: Observe o_t -> Public Feedback (clean top-right or bottom loop) -->
  <!-- Wait: route cleanly from Execute/Observe bottom-right or top-around? Let's route from Action -> Execute -> bottom return to Public Feedback! -->
  <path d="M 818 156 L 818 189" fill="none" stroke="none"/>

  <!-- Bottom formula bar (clean, unified, large readable math!) -->
  <rect x="348" y="340" width="530" height="38" rx="10" fill="{WHITE}"/>
  <text x="613" y="364" class="sans" font-size="15.5" font-weight="600" fill="{INK_DARK}" text-anchor="middle">
    <tspan class="math" font-size="17">q</tspan><tspan dy="2.5" font-size="11.5" class="math">φ</tspan><tspan dy="-2.5" class="math-rm" font-size="17">(</tspan><tspan class="math" font-size="17">v</tspan><tspan class="math-rm" font-size="17">|</tspan><tspan class="math" font-size="17">h</tspan><tspan class="math-rm" font-size="17">) ∝ </tspan><tspan class="math" font-size="17">p</tspan><tspan dy="2.5" font-size="11.5" class="math-rm">0</tspan><tspan dy="-2.5" class="math-rm" font-size="17">(</tspan><tspan class="math" font-size="17">v</tspan><tspan class="math-rm" font-size="17">|</tspan><tspan class="math" font-size="17">h</tspan><tspan class="math-rm" font-size="17">)</tspan><tspan dy="-6" font-size="12" class="math">α</tspan><tspan dy="6" class="math-rm" font-size="17"> exp[−</tspan><tspan class="math" font-size="17">λ</tspan><tspan class="math" font-size="17">c</tspan><tspan class="math-rm" font-size="17">(</tspan><tspan class="math" font-size="17">v</tspan><tspan class="math-rm" font-size="17">,</tspan><tspan class="math" font-size="17">h</tspan><tspan class="math-rm" font-size="17">)]</tspan>
    <tspan dx="16" fill="{INDIGO}" class="math" font-size="16.5">α</tspan><tspan fill="{INDIGO}" class="math-rm" font-size="16">=</tspan><tspan fill="{INDIGO}" class="math" font-size="16.5">T</tspan><tspan dy="2.5" font-size="11" fill="{INDIGO}" class="math-rm">0</tspan><tspan dy="-2.5" fill="{INDIGO}" class="math-rm" font-size="16">/</tspan><tspan fill="{INDIGO}" class="math" font-size="16.5">T</tspan><tspan fill="{INDIGO}" class="math-rm" font-size="16">,  </tspan><tspan fill="{INDIGO}" class="math" font-size="16.5">λ</tspan><tspan fill="{INDIGO}" class="math-rm" font-size="16">=(</tspan><tspan fill="{INDIGO}" class="math" font-size="16.5">ρ</tspan><tspan fill="{INDIGO}" class="math-rm" font-size="16">−</tspan><tspan fill="{INDIGO}" class="math" font-size="16.5">ρ</tspan><tspan dy="2.5" font-size="11" fill="{INDIGO}" class="math-rm">0</tspan><tspan dy="-2.5" fill="{INDIGO}" class="math-rm" font-size="16">)/</tspan><tspan fill="{INDIGO}" class="math" font-size="16.5">T</tspan>
  </text>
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
