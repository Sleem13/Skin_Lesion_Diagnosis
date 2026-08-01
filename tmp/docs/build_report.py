from __future__ import annotations

# ruff: noqa: E402, E501
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
SKILL = Path(
    r"C:\Users\Admin\.codex\plugins\cache\openai-primary-runtime\documents\26.731.11130\skills\documents"
)
sys.path.insert(0, str(SKILL / "scripts"))
from table_geometry import apply_table_geometry, column_widths_from_weights

OUT = ROOT / "reports" / "final" / "ISIC2019_Skin_Lesion_Classification_Report.docx"
ASSETS = ROOT / "tmp" / "docs" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
OUT.parent.mkdir(parents=True, exist_ok=True)

BLUE = "2E74B5"
DARK_BLUE = "1F4D78"
NAVY = "17324D"
MUTED = "64748B"
LIGHT = "F2F4F7"
PALE_BLUE = "E8EEF5"
RED = "9B1C1C"


def load_metrics(folder: str):
    path = ROOT / "artifacts" / folder / "test_metrics.json"
    return json.loads(path.read_text(encoding="utf-8"))


baseline = load_metrics("resnet50-baseline")
focal = load_metrics("phase2-focal")
sampler = load_metrics("phase2-weighted-sampler")
efficient = load_metrics("phase3-efficientnet-b0")
audit = json.loads((ROOT / "data" / "processed" / "audit_summary.json").read_text())


def create_charts():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    counts = audit["class_counts"]
    labels = list(counts)
    values = [counts[label] for label in labels]
    colors = ["#2D6A8A"] * 8 + ["#EF8354"] * 6
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    order = np.argsort(values)
    ax.barh(
        [labels[i] for i in order], [values[i] for i in order], color=[colors[i] for i in order]
    )
    ax.set_xlabel("Images")
    ax.set_title("Audited class distribution (n = 36,656)", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ASSETS / "class_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    run_names = ["Weighted CE", "Focal", "Weighted sampler", "EfficientNet-B0"]
    datasets = [baseline, focal, sampler, efficient]
    scopes = ["overall", "isic", "clinical"]
    x = np.arange(len(run_names))
    width = 0.23
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    for offset, scope, color in zip(
        (-width, 0, width), scopes, ("#17324D", "#2D6A8A", "#EF8354"), strict=True
    ):
        vals = [data[scope]["aggregate"]["macro_f1"] for data in datasets]
        ax.bar(x + offset, vals, width, label=scope.title(), color=color)
    ax.set_xticks(x, run_names)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("Macro F1")
    ax.set_title("Controlled experiment comparison", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="lower left")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ASSETS / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    matrix = np.array(sampler["overall"]["confusion_matrix"])
    short = [
        "AK",
        "BCC",
        "BKL",
        "DF",
        "NV",
        "MEL",
        "SCC",
        "VASC",
        "CHP",
        "CWP",
        "HLT",
        "HFMD",
        "MSL",
        "MKP",
    ]
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(6.7, 5.8))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(14), short, rotation=45, ha="right")
    ax.set_yticks(range(14), short)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(
        "Selected-model test confusion matrix (row normalized)", loc="left", fontweight="bold"
    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ASSETS / "confusion_matrix.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


create_charts()


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_repeat_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    tr_pr.append(element)


def set_picture_alt_text(inline_shape, text):
    """Set accessible title and description on an inline picture."""
    doc_pr = inline_shape._inline.docPr
    doc_pr.set("title", text)
    doc_pr.set("descr", text)


def set_run(run, size=None, bold=None, color=None, italic=None, font="Calibri"):
    run.font.name = font
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), font)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), font)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    set_run(run, 9, color=MUTED)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    paragraph._p.append(fld)


def configure_styles(doc):
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.right_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.10

    specs = {
        "Heading 1": (16, BLUE, 16, 8),
        "Heading 2": (13, BLUE, 12, 6),
        "Heading 3": (12, DARK_BLUE, 8, 4),
    }
    for name, (size, color, before, after) in specs.items():
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(11)
        style.paragraph_format.left_indent = Inches(0.5)
        style.paragraph_format.first_line_indent = Inches(-0.25)
        style.paragraph_format.space_after = Pt(8)
        style.paragraph_format.line_spacing = 1.167

    caption = doc.styles["Caption"]
    caption.font.name = "Calibri"
    caption.font.size = Pt(9)
    caption.font.italic = True
    caption.font.color.rgb = RGBColor.from_string(MUTED)
    caption.paragraph_format.space_before = Pt(4)
    caption.paragraph_format.space_after = Pt(8)

    if "Callout" not in doc.styles:
        callout = doc.styles.add_style("Callout", WD_STYLE_TYPE.PARAGRAPH)
    else:
        callout = doc.styles["Callout"]
    callout.font.name = "Calibri"
    callout.font.size = Pt(11)
    callout.font.bold = True
    callout.font.color.rgb = RGBColor.from_string(NAVY)
    callout.paragraph_format.space_before = Pt(8)
    callout.paragraph_format.space_after = Pt(10)
    callout.paragraph_format.left_indent = Inches(0.18)


def add_table(doc, headers, rows, weights, font_size=9):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = False
    header = table.rows[0]
    set_repeat_header(header)
    for i, text in enumerate(headers):
        cell = header.cells[i]
        set_cell_shading(cell, LIGHT)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(str(text))
        set_run(run, font_size, bold=True, color=NAVY)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
            set_run(p.add_run(str(value)), font_size)
    apply_table_geometry(table, column_widths_from_weights(weights, 9360), indent_dxa=120)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def add_figure(doc, path, caption, width=6.2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    picture = p.add_run().add_picture(str(path), width=Inches(width))
    set_picture_alt_text(picture, caption)
    cp = doc.add_paragraph(caption, style="Caption")
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER


doc = Document()
configure_styles(doc)
section = doc.sections[0]
header = section.header.paragraphs[0]
header.text = "Composite ISIC 2019 Classification | Research Report"
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
for run in header.runs:
    set_run(run, 8.5, color=MUTED)
add_page_number(section.footer.paragraphs[0])

# Editorial cover override.
for _ in range(5):
    doc.add_paragraph()
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(p.add_run("DEEP LEARNING RESEARCH REPORT"), 11, bold=True, color=BLUE)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(8)
set_run(
    p.add_run("Multi-Class Skin Lesion and Viral Skin Disease Classification"),
    27,
    bold=True,
    color=NAVY,
)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(30)
set_run(
    p.add_run("Composite ISIC 2019 Dataset | Transfer Learning with PyTorch"), 15, color=DARK_BLUE
)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(p.add_run("Muhammad"), 12, bold=True, color=NAVY)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(p.add_run("August 1, 2026"), 11, color=MUTED)
for _ in range(4):
    doc.add_paragraph()
p = doc.add_paragraph(style="Callout")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(
    p.add_run("Research and education only - not a diagnostic device"), 11, bold=True, color=RED
)
doc.add_page_break()

doc.add_heading("Abstract", level=1)
doc.add_paragraph(
    "This study develops and evaluates a reproducible transfer-learning pipeline for a composite "
    "36,656-image dataset containing eight dermoscopic lesion classes and six clinical-photo "
    "infectious or healthy classes. A pre-split vendor layout was rejected after 319 exact-duplicate "
    "groups were found across its train, validation, and test folders. A duplicate-aware 70/15/15 "
    "split, domain-aware augmentation, mixed-precision training, and macro-focused evaluation were "
    "implemented. Weighted sampling with ordinary cross-entropy improved ResNet50 test macro F1 "
    "from 0.800 to 0.831 and ISIC macro F1 from 0.666 to 0.714. EfficientNet-B0 reached 0.729 macro "
    "F1 and was rejected. The selected model achieved 0.986 clinical-domain macro F1 but only 0.714 "
    "on dermoscopic images, demonstrating a major domain-performance gap. Grad-CAM and error analysis "
    "show high-confidence failures and emphasize that the model is an educational research artifact, "
    "not a clinical diagnostic system."
)

doc.add_heading("1. Introduction", level=1)
doc.add_paragraph(
    "Visual skin-condition classification combines two difficult but clinically distinct tasks: "
    "dermoscopic lesion differentiation and infectious-rash recognition. The delivered dataset "
    "places both tasks in one 14-class label space. That construction is technically interesting, "
    "but it creates a risk that a model learns acquisition-domain cues rather than disease morphology."
)
doc.add_paragraph(
    "The project objective was to build a reproducible PyTorch transfer-learning system, report "
    "macro and per-class metrics, compare at least two backbones, address imbalance, and provide "
    "interpretability. Clinical deployment, regulatory claims, and patient-facing use are explicitly "
    "outside scope."
)

doc.add_heading("2. Dataset and Audit", level=1)
doc.add_heading("2.1 Composition", level=2)
doc.add_paragraph(
    "The audited dataset contains 25,331 ISIC-domain images and 11,325 clinical-domain images. "
    "Melanocytic nevi is the largest class (12,875), while Dermatofibroma is the smallest (239), "
    "a 53.9-to-1 imbalance. All 36,656 JPEG images were readable."
)
add_figure(
    doc,
    ASSETS / "class_distribution.png",
    "Figure 1. Audited image counts by class and capture domain.",
)

doc.add_heading("2.2 Leakage and provenance", level=2)
doc.add_paragraph(
    "The supplied train, validation, and test folders contained 319 exact-duplicate groups spanning "
    "multiple splits (641 images). Consequently, the original split assignments were discarded. "
    "SHA-256 and perceptual dHash grouping were performed before deterministic stratified assignment, "
    "with each candidate duplicate cluster kept in a single split."
)
doc.add_paragraph(
    "Two byte-identical cross-class conflicts were found between Melanocytic nevi and Melanoma. The "
    "bundled dataset README also identifies a different Kaggle package and merged-source lineage than "
    "the initial PRD. The clinical subset license remains unresolved; this limits external publication "
    "of source-image derivatives."
)

doc.add_heading("3. Methods", level=1)
doc.add_heading("3.1 Preprocessing and augmentation", level=2)
doc.add_paragraph(
    "All inputs were resized and center-cropped to 224 by 224 pixels for evaluation and normalized "
    "with ImageNet statistics. Dermoscopic training images used random resized crops, horizontal and "
    "vertical flips, rotation, and restrained color jitter. Clinical images used wider crop variation, "
    "horizontal flips, smaller rotation, and stronger lighting/color variation."
)
doc.add_heading("3.2 Transfer learning", level=2)
doc.add_paragraph(
    "ImageNet-pretrained backbones were trained in two stages: two epochs with only the classification "
    "head trainable, followed by eight epochs with the final feature stage unfrozen. Frozen BatchNorm "
    "statistics remained fixed. AdamW, cosine learning-rate scheduling, deterministic seed 42, and "
    "CUDA mixed precision were used. The best validation macro-F1 checkpoint was retained."
)
doc.add_heading("3.3 Architecture decision", level=2)
doc.add_paragraph(
    "A two-stage routing proxy aggregated the selected model's class posteriors into ISIC versus "
    "clinical domains before choosing a class within the selected domain. It achieved the same test "
    "macro F1 as direct unified inference (0.830563) and changed no final decisions. The unified "
    "14-class head was retained because it is simpler and avoids routing-error propagation."
)
doc.add_heading("3.4 Evaluation", level=2)
doc.add_paragraph(
    "Evaluation includes accuracy, balanced accuracy, macro F1, one-vs-rest macro AUROC, per-class "
    "sensitivity and specificity, and confusion matrices. Metrics are reported overall and separately "
    "for the ISIC and clinical domains."
)

doc.add_heading("4. Controlled Experiments", level=1)
rows = [
    ("ResNet50", "Weighted CE", "Shuffle", "0.800", "0.666", "0.981"),
    ("ResNet50", "Weighted focal", "Shuffle", "0.783", "0.642", "0.973"),
    ("ResNet50", "Cross-entropy", "Weighted", "0.831", "0.714", "0.986"),
    ("EfficientNet-B0", "Cross-entropy", "Weighted", "0.729", "0.570", "0.945"),
]
add_table(
    doc,
    ["Backbone", "Loss", "Sampling", "Overall F1", "ISIC F1", "Clinical F1"],
    rows,
    [1.5, 1.45, 1.05, 0.83, 0.83, 0.84],
    8.5,
)
add_figure(
    doc,
    ASSETS / "model_comparison.png",
    "Figure 2. Held-out macro-F1 comparison across controlled experiments.",
)
doc.add_paragraph(
    "Weighted focal loss reduced test macro F1 by 0.017 versus the baseline. Balanced weighted "
    "sampling with ordinary cross-entropy improved overall macro F1 by 0.030 and ISIC macro F1 by "
    "0.049. This strategy was carried into the backbone comparison."
)

doc.add_heading("5. Selected Model Results", level=1)
doc.add_paragraph(
    "The selected ResNet50 weighted-sampler checkpoint is epoch 10. It achieved 0.841 accuracy, "
    "0.842 balanced accuracy, 0.831 macro F1, and 0.983 macro AUROC on 5,496 test images. Only two "
    "images crossed the domain boundary."
)
per_class = sampler["overall"]["per_class"]
class_rows = []
for name, values in per_class.items():
    class_rows.append(
        (
            name,
            values["support"],
            f"{values['sensitivity']:.3f}",
            f"{values['specificity']:.3f}",
            f"{values['f1']:.3f}",
            f"{values['auroc_ovr']:.3f}",
        )
    )
add_table(
    doc,
    ["Class", "n", "Sensitivity", "Specificity", "F1", "AUROC"],
    class_rows,
    [2.35, 0.45, 0.9, 0.9, 0.55, 0.65],
    8,
)
add_figure(
    doc,
    ASSETS / "confusion_matrix.png",
    "Figure 3. Row-normalized confusion matrix for the selected test checkpoint.",
    5.6,
)

doc.add_heading("6. Error Analysis and Interpretability", level=1)
doc.add_paragraph(
    "The largest bidirectional confusion is Melanocytic nevi versus Melanoma: 170 nevi were predicted "
    "as Melanoma and 128 Melanomas as nevi. Actinic keratoses, SCC, and benign keratosis-like lesions "
    "also remain difficult. High specificity does not compensate for limited sensitivity in a "
    "decision-support context."
)
grad_paths = [
    ROOT / "artifacts" / "gradcam-gallery" / "11_correct.jpg",
    ROOT / "artifacts" / "gradcam-gallery" / "12_incorrect.jpg",
    ROOT / "artifacts" / "gradcam-gallery" / "17_correct.jpg",
    ROOT / "artifacts" / "gradcam-gallery" / "18_incorrect.jpg",
]
labels = [
    "Melanoma correct",
    "Melanoma incorrectly predicted as BCC",
    "Chickenpox correct",
    "Chickenpox incorrectly predicted as Monkeypox",
]
table = doc.add_table(rows=2, cols=2)
set_repeat_header(table.rows[0])
for cell, path, label in zip(
    [c for row in table.rows for c in row.cells], grad_paths, labels, strict=True
):
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture = p.add_run().add_picture(str(path), width=Inches(2.55))
    set_picture_alt_text(picture, f"Grad-CAM overlay: {label}")
    cp = cell.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(2)
    set_run(cp.add_run(label), 8.5, italic=True, color=MUTED)
apply_table_geometry(table, [4680, 4680], indent_dxa=120)
doc.add_paragraph(
    "Figure 4. Selected predicted-class Grad-CAM overlays. Warm regions indicate stronger activation.",
    style="Caption",
).alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph(
    "Some incorrect predictions have softmax confidence near 1.0. Therefore, confidence is not "
    "calibrated reliability. Grad-CAM indicates spatial emphasis but cannot prove that the model uses "
    "clinically valid features or exclude acquisition/background shortcuts."
)

doc.add_heading("7. Ethical and Clinical Limitations", level=1)
for text in [
    "The model has not undergone prospective, external, demographic, or regulatory validation.",
    "Skin-tone and demographic metadata are unavailable, preventing subgroup fairness assessment.",
    "The label space mixes malignancy-risk lesions with contagious diseases; cross-category errors have categorically different consequences.",
    "Clinical-photo provenance and redistribution rights require confirmation before publication.",
    "Near-duplicate hashes are candidates, not manual duplicate adjudication, and label conflicts remain.",
    "Very high clinical-domain scores may reflect collection or acquisition shortcuts rather than generalizable morphology.",
]:
    doc.add_paragraph(text, style="List Bullet")

doc.add_heading("8. Conclusion", level=1)
doc.add_paragraph(
    "The project satisfies its research objectives: an end-to-end reproducible pipeline, leakage-aware "
    "splitting, imbalance experiments, two-backbone comparison, domain-separated evaluation, and "
    "Grad-CAM analysis. ResNet50 with weighted sampling is the selected model. Its overall macro F1 "
    "of 0.831 is strong for a coursework benchmark, but ISIC macro F1 of 0.714 and sensitivity gaps "
    "make clinical use inappropriate. Future work should prioritize external validation, label and "
    "duplicate adjudication, calibration, and domain-specific modeling."
)

doc.add_heading("References", level=1)
references = [
    "Ali, S. N., et al. (2023). A Web-based Mpox Skin Lesion Detection System Using State-of-the-art Deep Learning Models Considering Racial Diversity. arXiv:2306.14169.",
    "He, K., Zhang, X., Ren, S., and Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.",
    "Lin, T.-Y., et al. (2017). Focal Loss for Dense Object Detection. ICCV.",
    "Selvaraju, R. R., et al. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV.",
    "Tan, M., and Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML.",
    "Tschandl, P., Rosendahl, C., and Kittler, H. (2018). The HAM10000 dataset. Scientific Data, 5, 180161.",
]
for reference in references:
    p = doc.add_paragraph(reference)
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.25)
    p.paragraph_format.space_after = Pt(6)

doc.add_heading("Appendix A. Reproduction", level=1)
commands = [
    "skin-lesion audit --data-root data/raw/isic2019-composite",
    "skin-lesion train --training-config config/phase2_weighted_sampler.toml --output-dir artifacts/phase2-weighted-sampler",
    "skin-lesion train --training-config config/phase3_efficientnet_b0.toml --output-dir artifacts/phase3-efficientnet-b0",
    "skin-lesion interpret --checkpoint artifacts/phase2-weighted-sampler/best_model.pt",
]
for command in commands:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.space_after = Pt(4)
    set_run(p.add_run(command), 9, font="Consolas", color=NAVY)

doc.core_properties.title = "Composite ISIC 2019 Skin Lesion Classification Report"
doc.core_properties.subject = (
    "PyTorch transfer-learning coursework and hospital analytics R&D study"
)
doc.core_properties.author = "Muhammad"
doc.core_properties.keywords = "ISIC 2019, PyTorch, ResNet50, EfficientNet, Grad-CAM"
doc.save(OUT)
print(OUT)
