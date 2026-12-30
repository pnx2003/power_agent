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
    W, H = 1120, 448

    # Panel (a) Plot 1: Exploratory Recovery (bimodal: z_repeat vs z_repair)
    # Reflects Section 2.1: p0 = (0.90, 0.10), static alpha=2 -> (0.99, 0.01), FCD -> lifts z_repair
    def p0_explore(u):
        return 0.86 * math.exp(-((u - 0.26) / 0.115) ** 2) + 0.18 * math.exp(-((u - 0.74) / 0.125) ** 2)

    def static_sharp(u):
        return 0.99 * math.exp(-((u - 0.26) / 0.068) ** 2) + 0.035 * math.exp(-((u - 0.74) / 0.09) ** 2)

    def fcd_explore(u):
        return 0.46 * math.exp(-((u - 0.26) / 0.165) ** 2) + 0.56 * math.exp(-((u - 0.74) / 0.155) ** 2)

    p0_e_s, _ = density_curve_paths(30, 224, 336, 82, p0_explore)
    st_e_s, _ = density_curve_paths(30, 224, 336, 82, static_sharp)
    fq_e_s, fq_e_f = density_curve_paths(30, 224, 336, 82, fcd_explore)

    # Panel (a) Plot 2: Precision Repair (valid tool call vs malformed tail)
    def p0_prec(u):
        return 0.58 * math.exp(-((u - 0.28) / 0.145) ** 2) + 0.30 * math.exp(-((u - 0.66) / 0.17) ** 2)

    def fcd_prec(u):
        return 0.94 * math.exp(-((u - 0.28) / 0.078) ** 2) + 0.05 * math.exp(-((u - 0.66) / 0.13) ** 2)

    p0_p_s, _ = density_curve_paths(30, 374, 336, 70, p0_prec)
    fq_p_s, fq_p_f = density_curve_paths(30, 374, 336, 70, fcd_prec)

    # Panel (b) Controller sparkline: bounded pressure u_t over turns (trigger -> escalate -> decay -> anchor)
    # Box: x=620..758 (w=138), y=90..170 (h=80), baseline y=156, top y=114
    spark_pts = [
        (620, 156), (632, 156),            # clean start (anchor)
        (632, 134), (650, 134),            # trigger 1: u += eta
        (650, 114), (674, 114),            # trigger 2: escalate
        (674, 127), (692, 127),            # clean cycle: gamma * u
        (692, 140), (710, 140),            # clean cycle: gamma^2 * u
        (710, 156), (758, 156),            # r_t = 0: revert to anchor p0
    ]
    spark_d = "M " + " L ".join(f"{x},{y}" for x, y in spark_pts)
    spark_fill_d = "M 620,156 L " + " L ".join(f"{x},{y}" for x, y in spark_pts) + " L 758,156 Z"

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">
  <defs>
    <style>
      .serif {{ font-family: Georgia, "Times New Roman", serif; }}
      .sans {{ font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; }}
      .mono {{ font-family: "SFMono-Regular", Menlo, Consolas, monospace; }}
      .italic {{ font-style: italic; }}
    </style>

    <!-- Subtle editorial drop shadow -->
    <filter id="card-shadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="1.5" stdDeviation="2.5" flood-color="#1E293B" flood-opacity="0.06"/>
    </filter>

    <!-- Soft density fills -->
    <linearGradient id="grad-violet" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{VIOLET}" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="{VIOLET}" stop-opacity="0.03"/>
    </linearGradient>
    <linearGradient id="grad-emerald" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{EMERALD}" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="{EMERALD}" stop-opacity="0.03"/>
    </linearGradient>
    <linearGradient id="grad-spark" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="{VIOLET}" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="{VIOLET}" stop-opacity="0.02"/>
    </linearGradient>

    <!-- Crisp arrowheads -->
    <marker id="arr-navy" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{NAVY}"/>
    </marker>
    <marker id="arr-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{VIOLET}"/>
    </marker>
    <marker id="arr-emerald" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{EMERALD}"/>
    </marker>
    <marker id="arr-violet-sm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="{VIOLET}"/>
    </marker>
  </defs>

  <!-- Pure white publication canvas -->
  <rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}"/>

  <!-- Subtle panel divider -->
  <line x1="398" y1="14" x2="398" y2="434" stroke="#E2E8F0" stroke-width="1.2"/>

  <!-- ===================================================================== -->
  <!-- PANEL (a): Feedback-Driven Distribution Shaping Intuition             -->
  <!-- ===================================================================== -->
  <rect x="14" y="12" width="20" height="20" rx="5" fill="{NAVY}"/>
  <text x="24" y="26.5" class="sans" font-size="12" font-weight="700" fill="{WHITE}" text-anchor="middle">a</text>
  <text x="42" y="27" class="serif" font-size="14.5" font-weight="700" fill="{INK}">Feedback-Driven Distribution Shaping</text>

  <!-- Formula pill -->
  <rect x="14" y="42" width="368" height="48" rx="8" fill="#F8FAFC" stroke="#DCE4EE" stroke-width="1"/>
  <text x="198" y="61.5" class="serif" font-size="13.5" fill="{INK}" text-anchor="middle">
    <tspan class="italic">q</tspan><tspan dy="2.5" font-size="9.5" class="italic">φ</tspan><tspan dy="-2.5">(</tspan><tspan class="italic">v</tspan> | <tspan class="italic">h</tspan>) ∝ <tspan class="italic">p</tspan><tspan dy="2.5" font-size="9.5">0</tspan><tspan dy="-2.5">(</tspan><tspan class="italic">v</tspan> | <tspan class="italic">h</tspan>)<tspan dy="-5" font-size="9.5"><tspan class="italic">α</tspan>(<tspan class="italic">h</tspan>)</tspan><tspan dy="5"> exp[−</tspan><tspan class="italic">λ</tspan>(<tspan class="italic">h</tspan>)<tspan class="italic">c</tspan>(<tspan class="italic">v</tspan>, <tspan class="italic">h</tspan>)]
  </text>
  <text x="198" y="81" class="serif" font-size="11.2" fill="{VIOLET}" text-anchor="middle">
    <tspan class="italic">α</tspan>(<tspan class="italic">h</tspan>) = <tspan class="italic">T</tspan><tspan dy="2" font-size="8.5">0</tspan><tspan dy="-2">/</tspan><tspan class="italic">T</tspan>,     <tspan class="italic">λ</tspan>(<tspan class="italic">h</tspan>) = (<tspan class="italic">ρ</tspan> − <tspan class="italic">ρ</tspan><tspan dy="2" font-size="8.5">0</tspan><tspan dy="-2">)/</tspan><tspan class="italic">T</tspan>
  </text>

  <!-- Plot 1: Exploratory Recovery -->
  <rect x="14" y="102" width="368" height="154" rx="10" fill="{WHITE}" stroke="{VIOLET_BD}" stroke-width="1" filter="url(#card-shadow)"/>
  <text x="26" y="121" class="sans" font-size="11.5" font-weight="700" fill="{VIOLET}">Exploratory Recovery (Thought)</text>
  <rect x="292" y="109" width="80" height="18" rx="9" fill="{VIOLET_BG}" stroke="{VIOLET_BD}" stroke-width="0.7"/>
  <text x="332" y="121.5" class="serif" font-size="10.2" font-weight="700" fill="{VIOLET}" text-anchor="middle"><tspan class="italic">α</tspan> &lt; 1, <tspan class="italic">λ</tspan> &gt; 0</text>

  <!-- Density curves: Plot 1 -->
  <line x1="28" y1="224" x2="368" y2="224" stroke="#CBD5E1" stroke-width="1"/>
  <path d="{fq_e_f}" fill="url(#grad-violet)"/>
  <path d="{st_e_s}" fill="none" stroke="{TERRA}" stroke-width="1.35" stroke-dasharray="2.5,2.5"/>
  <path d="{p0_e_s}" fill="none" stroke="#8595A8" stroke-width="1.45" stroke-dasharray="4.5,3"/>
  <path d="{fq_e_s}" fill="none" stroke="{VIOLET}" stroke-width="2.2"/>

  <!-- Annotations: Plot 1 -->
  <text x="150" y="148" class="sans" font-size="9.5" font-weight="600" fill="{TERRA}">Static α&gt;1: trapped</text>
  <line x1="147" y1="145" x2="124" y2="149" stroke="{TERRA}" stroke-width="0.9"/>

  <!-- Upward lift arrow at z_repair -->
  <line x1="278" y1="207" x2="278" y2="181" stroke="{VIOLET}" stroke-width="1.5" marker-end="url(#arr-violet-sm)"/>
  <text x="278" y="168" class="sans" font-size="9.8" font-weight="700" fill="{VIOLET}" text-anchor="middle">Lifts repair path</text>

  <!-- X-axis mode labels: Plot 1 -->
  <text x="117" y="239" class="sans" font-size="10" fill="{MUTED}" text-anchor="middle"><tspan class="serif italic" font-weight="700" fill="{INK}">z</tspan><tspan dy="2" font-size="7.8">repeat</tspan><tspan dy="-2"> (failed loop)</tspan></text>
  <text x="278" y="239" class="sans" font-size="10" font-weight="600" fill="{VIOLET}" text-anchor="middle"><tspan class="serif italic" font-weight="700">z</tspan><tspan dy="2" font-size="7.8">repair</tspan><tspan dy="-2"> (valid fix)</tspan></text>

  <!-- Plot 2: Precision Repair -->
  <rect x="14" y="268" width="368" height="136" rx="10" fill="{WHITE}" stroke="{EMERALD_BD}" stroke-width="1" filter="url(#card-shadow)"/>
  <text x="26" y="287" class="sans" font-size="11.5" font-weight="700" fill="{EMERALD}">Precision Repair (Action)</text>
  <rect x="318" y="275" width="54" height="18" rx="9" fill="{EMERALD_BG}" stroke="{EMERALD_BD}" stroke-width="0.7"/>
  <text x="345" y="287.5" class="serif" font-size="10.2" font-weight="700" fill="{EMERALD}" text-anchor="middle"><tspan class="italic">α</tspan> &gt; 1</text>

  <!-- Density curves: Plot 2 -->
  <line x1="28" y1="374" x2="368" y2="374" stroke="#CBD5E1" stroke-width="1"/>
  <path d="{fq_p_f}" fill="url(#grad-emerald)"/>
  <path d="{p0_p_s}" fill="none" stroke="#8595A8" stroke-width="1.45" stroke-dasharray="4.5,3"/>
  <path d="{fq_p_s}" fill="none" stroke="{EMERALD}" stroke-width="2.2"/>

  <!-- Annotations: Plot 2 -->
  <text x="165" y="317" class="sans" font-size="9.8" font-weight="700" fill="{EMERALD}">Concentrates valid syntax</text>
  <line x1="162" y1="314" x2="136" y2="318" stroke="{EMERALD}" stroke-width="0.9"/>

  <!-- X-axis mode labels: Plot 2 -->
  <text x="124" y="390" class="sans" font-size="10" font-weight="600" fill="{EMERALD}" text-anchor="middle"><tspan class="serif italic" font-weight="700">a</tspan><tspan dy="2" font-size="7.8">valid</tspan><tspan dy="-2"> (executable call)</tspan></text>
  <text x="258" y="390" class="sans" font-size="10" fill="{MUTED}" text-anchor="middle"><tspan class="serif italic" font-weight="700" fill="{INK}">a</tspan><tspan dy="2" font-size="7.8">malformed</tspan><tspan dy="-2"> (arg noise)</tspan></text>

  <!-- Legend for Panel (a) -->
  <line x1="20" y1="424" x2="38" y2="424" stroke="#8595A8" stroke-width="1.5" stroke-dasharray="4,2.5"/>
  <text x="43" y="427.5" class="sans" font-size="9.8" fill="{MUTED}">Reference <tspan class="serif italic">p</tspan><tspan dy="1.5" font-size="7.5">0</tspan></text>

  <line x1="126" y1="424" x2="144" y2="424" stroke="{TERRA}" stroke-width="1.4" stroke-dasharray="2.5,2.5"/>
  <text x="149" y="427.5" class="sans" font-size="9.8" fill="{TERRA}">Static sharpen</text>

  <line x1="234" y1="424" x2="248" y2="424" stroke="{VIOLET}" stroke-width="2.2"/>
  <line x1="251" y1="424" x2="265" y2="424" stroke="{EMERALD}" stroke-width="2.2"/>
  <text x="270" y="427.5" class="sans" font-size="9.8" font-weight="600" fill="{INK}">FCD <tspan class="serif italic">q</tspan><tspan dy="1.5" font-size="7.5" class="serif italic">φ</tspan><tspan dy="-1.5"> (thought / action)</tspan></text>

  <!-- ===================================================================== -->
  <!-- PANEL (b): Online Feedback-Conditioned Decoding Loop                  -->
  <!-- ===================================================================== -->
  <rect x="414" y="12" width="20" height="20" rx="5" fill="{NAVY}"/>
  <text x="424" y="26.5" class="sans" font-size="12" font-weight="700" fill="{WHITE}" text-anchor="middle">b</text>
  <text x="442" y="27" class="serif" font-size="14.5" font-weight="700" fill="{INK}">Online Controller &amp; Phase-Separated Decoding</text>

  <!-- Top-right property badges -->
  <rect x="814" y="12" width="94" height="20" rx="10" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.8"/>
  <text x="861" y="25.5" class="sans" font-size="9.5" font-weight="600" fill="{NAVY}" text-anchor="middle">Frozen weights</text>

  <rect x="914" y="12" width="84" height="20" rx="10" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.8"/>
  <text x="956" y="25.5" class="sans" font-size="9.5" font-weight="600" fill="{NAVY}" text-anchor="middle">Single rollout</text>

  <rect x="1004" y="12" width="102" height="20" rx="10" fill="#F1F5F9" stroke="#CBD5E1" stroke-width="0.8"/>
  <text x="1055" y="25.5" class="sans" font-size="9.5" font-weight="600" fill="{NAVY}" text-anchor="middle">Zero aux models</text>

  <!-- 1. PUBLIC FEEDBACK (Left Column) -->
  <rect x="414" y="52" width="162" height="296" rx="10" fill="{WHITE}" stroke="{NAVY_BD}" stroke-width="1.1" filter="url(#card-shadow)"/>
  <path d="M 414 62 Q 414 52 424 52 L 566 52 Q 576 52 576 62 L 576 82 L 414 82 Z" fill="{NAVY_BG}" stroke="{NAVY_BD}" stroke-width="0.9"/>
  <text x="495" y="71.5" class="serif" font-size="12" font-weight="700" fill="{NAVY}" text-anchor="middle">1. Public Feedback</text>

  <!-- Explicit Error chip -->
  <rect x="424" y="96" width="142" height="62" rx="7" fill="{TERRA_BG}" stroke="{TERRA_BD}" stroke-width="0.9"/>
  <!-- Alert triangle icon -->
  <path d="M 439 109 L 445 120 L 433 120 Z" fill="none" stroke="{TERRA}" stroke-width="1.3" stroke-linejoin="round"/>
  <line x1="439" y1="113" x2="439" y2="116.5" stroke="{TERRA}" stroke-width="1.2"/>
  <circle cx="439" cy="118.4" r="0.7" fill="{TERRA}"/>
  <text x="451" y="119" class="sans" font-size="11.2" font-weight="700" fill="{TERRA}">Explicit Error</text>
  <text x="495" y="136" class="serif italic" font-size="11" fill="{INK}" text-anchor="middle">e<tspan dy="2" font-size="8">t</tspan><tspan dy="-5" font-size="8" font-style="normal">err</tspan><tspan dy="3" class="sans" font-size="9.5" fill="{MUTED}" font-style="normal"> · exit ≠ 0 · fail</tspan></text>
  <text x="495" y="150" class="sans" font-size="9.2" fill="{SUBTLE}" text-anchor="middle">tool exception / syntax</text>

  <!-- Recurrence chip -->
  <rect x="424" y="170" width="142" height="62" rx="7" fill="{AMBER_BG}" stroke="{AMBER_BD}" stroke-width="0.9"/>
  <!-- Loop icon -->
  <path d="M 434 190 A 5.5 5.5 0 1 1 443 194" fill="none" stroke="{AMBER}" stroke-width="1.3" stroke-linecap="round"/>
  <path d="M 443 190.5 L 443 194.5 L 439 194.5" fill="none" stroke="{AMBER}" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>
  <text x="451" y="193" class="sans" font-size="11.2" font-weight="700" fill="{AMBER}">Recurrence</text>
  <text x="495" y="210" class="serif italic" font-size="11" fill="{INK}" text-anchor="middle">e<tspan dy="2" font-size="8">t</tspan><tspan dy="-5" font-size="8" font-style="normal">loop</tspan><tspan dy="3" class="sans" font-size="9.5" fill="{MUTED}" font-style="normal"> · stalled loop</tspan></text>
  <text x="495" y="224" class="sans" font-size="9.2" fill="{SUBTLE}" text-anchor="middle">repeated (a, o) pair</text>

  <!-- Error Type chip -->
  <rect x="424" y="244" width="142" height="48" rx="7" fill="#F8FAFC" stroke="{BORDER}" stroke-width="0.85"/>
  <text x="495" y="264" class="sans" font-size="10.8" font-weight="600" fill="{INK}" text-anchor="middle">Error Type <tspan class="serif italic" font-weight="700">κ</tspan><tspan dy="2" font-size="8">t</tspan></text>
  <text x="495" y="281" class="sans" font-size="9.4" fill="{MUTED}" text-anchor="middle">syntax / arg vs. general</text>

  <text x="495" y="317" class="sans italic" font-size="9.6" fill="{SUBTLE}" text-anchor="middle">Public observations only</text>
  <text x="495" y="332" class="sans italic" font-size="9.6" fill="{SUBTLE}" text-anchor="middle">No hidden verifier access</text>

  <!-- 2. BOUNDED INTERVENTION STATE (Center-Top) -->
  <rect x="602" y="52" width="352" height="128" rx="10" fill="#FAF8FE" stroke="{VIOLET_BD}" stroke-width="1.1" filter="url(#card-shadow)"/>
  <path d="M 602 62 Q 602 52 612 52 L 944 52 Q 954 52 954 62 L 954 81 L 602 81 Z" fill="#EEE9F9" stroke="{VIOLET_BD}" stroke-width="0.9"/>
  <text x="614" y="71" class="serif" font-size="12" font-weight="700" fill="{VIOLET}">2. Bounded Controller</text>
  <text x="942" y="71" class="sans" font-size="10.2" font-weight="600" fill="{INK}" text-anchor="end">Trigger: <tspan class="serif italic">e</tspan><tspan dy="1.5" font-size="7.8">t</tspan><tspan dy="-1.5"> = </tspan><tspan class="serif italic">e</tspan><tspan dy="1.5" font-size="7.8">t</tspan><tspan dy="-4" font-size="7.5">err</tspan><tspan dy="2.5"> ∨ </tspan><tspan class="serif italic">e</tspan><tspan dy="1.5" font-size="7.8">t</tspan><tspan dy="-4" font-size="7.5">loop</tspan></text>

  <!-- Mini sparkline card inside Controller -->
  <rect x="612" y="90" width="154" height="80" rx="7" fill="{WHITE}" stroke="#DDD5EE" stroke-width="0.9"/>
  <!-- Active window shading -->
  <rect x="632" y="103" width="78" height="53" fill="#F2EFF9"/>
  <text x="671" y="100.5" class="sans" font-size="8.0" font-weight="600" fill="{VIOLET}" text-anchor="middle">active window (r<tspan dy="1.2" font-size="6.5">t</tspan><tspan dy="-1.2">&gt;0)</tspan></text>
  <!-- Baseline -->
  <line x1="620" y1="156" x2="758" y2="156" stroke="#CBD5E1" stroke-width="0.9"/>
  <path d="{spark_fill_d}" fill="url(#grad-spark)"/>
  <path d="{spark_d}" fill="none" stroke="{VIOLET}" stroke-width="1.8" stroke-linejoin="round"/>
  <!-- Event dots -->
  <circle cx="632" cy="134" r="2.7" fill="{TERRA}"/>
  <circle cx="650" cy="114" r="2.7" fill="{TERRA}"/>
  <circle cx="710" cy="156" r="2.7" fill="{EMERALD}"/>
  <text x="619" y="103" class="serif italic" font-size="9.2" fill="{MUTED}">u<tspan dy="1.5" font-size="6.8">t</tspan></text>
  <text x="735" y="149" class="sans" font-size="8.2" font-weight="600" fill="{EMERALD}" text-anchor="middle">anchor p<tspan dy="1.2" font-size="6.5">0</tspan></text>
  <text x="689" y="166.5" class="sans" font-size="8.0" fill="{SUBTLE}" text-anchor="middle">episode turns t (bounded, reversible)</text>

  <!-- Compact state update rules on right of Controller -->
  <circle cx="779" cy="105" r="3.1" fill="{TERRA}"/>
  <text x="788" y="108.5" class="sans" font-size="10.1" font-weight="700" fill="{INK}">Trigger (<tspan class="serif italic">e</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">=1):</tspan></text>
  <text x="788" y="122" class="sans" font-size="9.6" fill="{MUTED}"><tspan class="serif italic">r</tspan><tspan dy="1.5" font-size="7.3">t</tspan><tspan dy="-1.5"> ← </tspan><tspan class="serif italic">W</tspan>,  <tspan class="serif italic">u</tspan><tspan dy="1.5" font-size="7.3">t</tspan><tspan dy="-1.5"> ← min(1, </tspan><tspan class="serif italic">u</tspan><tspan dy="1.5" font-size="7.3">t−1</tspan><tspan dy="-1.5">+</tspan><tspan class="serif italic">η</tspan>)</text>

  <circle cx="779" cy="138" r="3.1" fill="#94A3B8"/>
  <text x="788" y="141.5" class="sans" font-size="10.1" font-weight="700" fill="{INK}">Clean (<tspan class="serif italic">e</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">=0):</tspan></text>
  <text x="788" y="155" class="sans" font-size="9.6" fill="{MUTED}"><tspan class="serif italic">r</tspan><tspan dy="1.5" font-size="7.3">t</tspan><tspan dy="-1.5"> ← max(0, </tspan><tspan class="serif italic">r</tspan><tspan dy="1.5" font-size="7.3">t−1</tspan><tspan dy="-1.5">−1),  </tspan><tspan class="serif italic">u</tspan><tspan dy="1.5" font-size="7.3">t</tspan><tspan dy="-1.5"> ← </tspan><tspan class="serif italic">γu</tspan><tspan dy="1.5" font-size="7.3">t−1</tspan></text>

  <circle cx="779" cy="168" r="3.1" fill="{EMERALD}"/>
  <text x="788" y="171.5" class="sans" font-size="9.7" font-weight="600" fill="{EMERALD}">Reset (<tspan class="serif italic">r</tspan><tspan dy="1.5" font-size="7.3">t</tspan><tspan dy="-1.5">=0): revert to anchor </tspan><tspan class="serif italic">p</tspan><tspan dy="1.5" font-size="7.3">0</tspan></text>

  <!-- Routing arrows between Controller (y=180) and Phase-Separated Decoding (y=218) -->
  <line x1="686" y1="180" x2="686" y2="214" stroke="{VIOLET}" stroke-width="1.6" marker-end="url(#arr-violet)"/>
  <rect x="611" y="188" width="146" height="19" rx="9.5" fill="{VIOLET_BG}" stroke="{VIOLET_BD}" stroke-width="0.8"/>
  <text x="684" y="200.5" class="sans" font-size="9.3" font-weight="700" fill="{VIOLET}" text-anchor="middle">Exploratory (general / loop)</text>

  <line x1="870" y1="180" x2="870" y2="214" stroke="{EMERALD}" stroke-width="1.6" marker-end="url(#arr-emerald)"/>
  <rect x="798" y="188" width="146" height="19" rx="9.5" fill="{EMERALD_BG}" stroke="{EMERALD_BD}" stroke-width="0.8"/>
  <text x="871" y="200.5" class="sans" font-size="9.3" font-weight="700" fill="{EMERALD}" text-anchor="middle">Precision (typed syntax κ<tspan dy="1.5" font-size="7">t</tspan><tspan dy="-1.5">)</tspan></text>

  <!-- 3. PHASE-SEPARATED DECODING (Center-Bottom) -->
  <rect x="602" y="218" width="352" height="130" rx="10" fill="{WHITE}" stroke="{NAVY_BD}" stroke-width="1.1" filter="url(#card-shadow)"/>
  <path d="M 602 228 Q 602 218 612 218 L 944 218 Q 954 218 954 228 L 954 247 L 602 247 Z" fill="{NAVY_BG}" stroke="{NAVY_BD}" stroke-width="0.9"/>
  <text x="614" y="237" class="serif" font-size="12" font-weight="700" fill="{NAVY}">3. Phase-Separated Decoding</text>
  <text x="942" y="237" class="sans" font-size="9.8" font-weight="600" fill="{MUTED}" text-anchor="end">Frozen LLM · Prefix reuse</text>

  <!-- Thought phase card (x=612..750, w=138) -->
  <rect x="612" y="256" width="138" height="82" rx="8" fill="{VIOLET_BG}" stroke="{VIOLET_BD}" stroke-width="1"/>
  <text x="681" y="273" class="sans" font-size="10.5" font-weight="700" fill="{VIOLET}" text-anchor="middle">Thought  <tspan class="serif italic">z</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5"> ~ </tspan><tspan class="serif italic">q</tspan><tspan dy="1.5" font-size="7.5">z</tspan><tspan dy="-1.5">(·|</tspan><tspan class="serif italic">h</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">)</tspan></text>
  <rect x="619" y="281" width="124" height="24" rx="5" fill="{WHITE}" stroke="{VIOLET_BD}" stroke-width="0.7"/>
  <text x="681" y="296.5" class="serif" font-size="9.4" font-weight="700" fill="{VIOLET}" text-anchor="middle"><tspan class="italic">T</tspan><tspan dy="1.5" font-size="6.8">z</tspan><tspan dy="-1.5">+Δ</tspan><tspan dy="1.5" font-size="6.8">T</tspan><tspan dy="-1.5" class="italic">u</tspan><tspan dy="1.5" font-size="6.8">t</tspan><tspan dy="-1.5">,  </tspan><tspan class="italic">ρ</tspan><tspan dy="1.5" font-size="6.8">z</tspan><tspan dy="-1.5">+Δ</tspan><tspan dy="1.5" font-size="6.8">ρ</tspan><tspan dy="-1.5" class="italic">u</tspan><tspan dy="1.5" font-size="6.8">t</tspan></text>
  <text x="681" y="320" class="sans" font-size="9.0" fill="{MUTED}" text-anchor="middle">Precision / Clean → Anchor</text>
  <text x="681" y="332" class="sans italic" font-size="8.5" fill="{SUBTLE}" text-anchor="middle">broaden to escape loops</text>

  <!-- Action phase card (x=806..944, w=138) -->
  <rect x="806" y="256" width="138" height="82" rx="8" fill="{EMERALD_BG}" stroke="{EMERALD_BD}" stroke-width="1"/>
  <text x="875" y="273" class="sans" font-size="10.5" font-weight="700" fill="{EMERALD}" text-anchor="middle">Action  <tspan class="serif italic">a</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5"> ~ </tspan><tspan class="serif italic">q</tspan><tspan dy="1.5" font-size="7.5">a</tspan><tspan dy="-1.5">(·|</tspan><tspan class="serif italic">h</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">,</tspan><tspan class="serif italic">z</tspan><tspan dy="1.5" font-size="7.5">t</tspan><tspan dy="-1.5">)</tspan></text>
  <rect x="813" y="281" width="124" height="24" rx="5" fill="{WHITE}" stroke="{EMERALD_BD}" stroke-width="0.7"/>
  <text x="875" y="296.5" class="sans" font-size="9.2" font-weight="700" fill="{EMERALD}" text-anchor="middle">Sharpen: (<tspan class="serif italic">T</tspan><tspan dy="1.5" font-size="6.8">a</tspan><tspan dy="-3.8" font-size="6.8">prec</tspan><tspan dy="2.3">, </tspan><tspan class="serif italic">ρ</tspan><tspan dy="1.5" font-size="6.8">a</tspan><tspan dy="-3.8" font-size="6.8">prec</tspan><tspan dy="2.3">)</tspan></text>
  <text x="875" y="320" class="sans" font-size="9.0" fill="{MUTED}" text-anchor="middle">Explore / Clean → Anchor</text>
  <text x="875" y="332" class="sans italic" font-size="8.5" fill="{SUBTLE}" text-anchor="middle">preserves tool syntax</text>

  <!-- Delimiter split bar (rendered ON TOP in clean 56px gap x=750..806, center x=778) -->
  <line x1="778" y1="252" x2="778" y2="342" stroke="{NAVY}" stroke-width="1.2" stroke-dasharray="3,2.5"/>
  <rect x="753" y="284" width="50" height="18" rx="9" fill="{NAVY}"/>
  <text x="778" y="296" class="mono" font-size="7.9" font-weight="700" fill="{WHITE}" text-anchor="middle">&lt;/think&gt;</text>

  <!-- 4. ENVIRONMENT EXECUTION (Right Column) -->
  <rect x="980" y="52" width="126" height="296" rx="10" fill="{WHITE}" stroke="{NAVY_BD}" stroke-width="1.1" filter="url(#card-shadow)"/>
  <path d="M 980 62 Q 980 52 990 52 L 1096 52 Q 1106 52 1106 62 L 1106 82 L 980 82 Z" fill="{NAVY_BG}" stroke="{NAVY_BD}" stroke-width="0.9"/>
  <text x="1043" y="71.5" class="serif" font-size="12" font-weight="700" fill="{NAVY}" text-anchor="middle">4. Environment</text>

  <!-- Sandboxed interface header box -->
  <rect x="990" y="96" width="106" height="58" rx="7" fill="#F8FAFC" stroke="{BORDER}" stroke-width="0.85"/>
  <!-- Minimalist terminal prompt icon -->
  <rect x="1028" y="103" width="30" height="18" rx="3.5" fill="{NAVY_BG}" stroke="{NAVY_BD}" stroke-width="0.8"/>
  <path d="M 1034 109 L 1038 112 L 1034 115" fill="none" stroke="{NAVY}" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>
  <line x1="1041" y1="115" x2="1049" y2="115" stroke="{NAVY}" stroke-width="1.2" stroke-linecap="round"/>
  <text x="1043" y="135" class="sans" font-size="9.8" font-weight="700" fill="{INK}" text-anchor="middle">Tool / Shell / API</text>
  <text x="1043" y="147.5" class="sans" font-size="8.6" fill="{SUBTLE}" text-anchor="middle">same prompts &amp; budget</text>

  <!-- Execute Action box -->
  <rect x="990" y="180" width="106" height="66" rx="7" fill="{NAVY_BG}" stroke="{NAVY_BD}" stroke-width="0.95"/>
  <text x="1043" y="204" class="sans" font-size="11.2" font-weight="700" fill="{NAVY}" text-anchor="middle">Execute <tspan class="serif italic">a</tspan><tspan dy="2" font-size="8">t</tspan></text>
  <text x="1043" y="222" class="sans" font-size="9.5" fill="{MUTED}" text-anchor="middle">Single trajectory</text>
  <text x="1043" y="236" class="sans" font-size="9.0" fill="{SUBTLE}" text-anchor="middle">task-local state</text>

  <!-- Down arrow -->
  <line x1="1043" y1="246" x2="1043" y2="271" stroke="{NAVY}" stroke-width="1.4" marker-end="url(#arr-navy)"/>

  <!-- Observe box -->
  <rect x="990" y="275" width="106" height="58" rx="7" fill="#F8FAFC" stroke="{BORDER}" stroke-width="0.85"/>
  <text x="1043" y="297" class="sans" font-size="10.8" font-weight="700" fill="{INK}" text-anchor="middle">Observe <tspan class="serif italic">o</tspan><tspan dy="2" font-size="8">t</tspan></text>
  <text x="1043" y="314" class="sans" font-size="9.3" fill="{MUTED}" text-anchor="middle">public stdout /</text>
  <text x="1043" y="326" class="sans" font-size="9.3" fill="{MUTED}" text-anchor="middle">tool response</text>

  <!-- Horizontal connectors between stages -->
  <!-- 1 -> 2 -->
  <path d="M 576 116 L 599 116" fill="none" stroke="{NAVY}" stroke-width="1.6" marker-end="url(#arr-navy)"/>
  <!-- 3 -> 4 -->
  <path d="M 954 283 L 967 283 L 967 215 L 986 215" fill="none" stroke="{NAVY}" stroke-width="1.6" marker-end="url(#arr-navy)"/>

  <!-- Bottom closed feedback loop -->
  <path d="M 1043 348 L 1043 394 Q 1043 402 1035 402 L 503 402 Q 495 402 495 394 L 495 352" fill="none" stroke="{NAVY}" stroke-width="1.6" marker-end="url(#arr-navy)"/>
  <rect x="596" y="390" width="352" height="23" rx="11.5" fill="{WHITE}" stroke="{NAVY_BD}" stroke-width="0.9"/>
  <text x="772" y="405" class="sans" font-size="10.5" font-weight="600" fill="{NAVY}" text-anchor="middle">
    Append (<tspan class="serif italic">z</tspan><tspan dy="1.5" font-size="7.8">t</tspan><tspan dy="-1.5">, </tspan><tspan class="serif italic">a</tspan><tspan dy="1.5" font-size="7.8">t</tspan><tspan dy="-1.5">, </tspan><tspan class="serif italic">o</tspan><tspan dy="1.5" font-size="7.8">t</tspan><tspan dy="-1.5">) to </tspan><tspan class="serif italic">h</tspan><tspan dy="1.5" font-size="7.8">t+1</tspan><tspan dy="-1.5">  ·  pass completed cycle to controller</tspan>
  </text>

  <!-- Subtle footnote for Panel (b) -->
  <text x="1104" y="430" class="sans italic" font-size="9.4" fill="{SUBTLE}" text-anchor="end">Coupled deployments share shifted (T, ρ) across thought and action without delimiter splitting.</text>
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
