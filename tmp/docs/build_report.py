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

SHORT_NAMES = ["AK", "BCC", "BKL", "DF", "NV", "MEL", "SCC", "VASC"]


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


audit = load_json(ROOT / "data" / "processed" / "audit_summary.json")
resnet_validation = load_json(ROOT / "artifacts" / "isic-resnet50" / "validation_metrics.json")
resnet_test = load_json(ROOT / "artifacts" / "isic-resnet50" / "test_metrics.json")
efficient_validation = load_json(
    ROOT / "artifacts" / "isic-efficientnet-b0" / "validation_metrics.json"
)
efficient_test = load_json(ROOT / "artifacts" / "isic-efficientnet-b0" / "test_metrics.json")


def create_charts() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    counts = audit["class_counts"]
    labels = list(counts)
    values = [counts[label] for label in labels]
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    ax.barh(
        [labels[index] for index in order],
        [values[index] for index in order],
        color="#2E74B5",
    )
    ax.set_xlabel("Images")
    ax.set_title("Audited ISIC class distribution (n = 25,331)", loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(ASSETS / "class_distribution.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    validation_scores = [
        resnet_validation["overall"]["aggregate"]["macro_f1"],
        efficient_validation["overall"]["aggregate"]["macro_f1"],
    ]
    test_scores = [
        resnet_test["overall"]["aggregate"]["macro_f1"],
        efficient_test["overall"]["aggregate"]["macro_f1"],
    ]
    x = np.arange(2)
    width = 0.34
    fig, ax = plt.subplots(figsize=(6.8, 3.5))
    ax.bar(x - width / 2, validation_scores, width, label="Validation", color="#17324D")
    ax.bar(x + width / 2, test_scores, width, label="Test", color="#2E74B5")
    ax.set_xticks(x, ["ResNet50", "EfficientNet-B0"])
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Macro F1")
    ax.set_title("Backbone comparison under a shared protocol", loc="left", fontweight="bold")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    for positions, scores in ((x - width / 2, validation_scores), (x + width / 2, test_scores)):
        for position, score in zip(positions, scores, strict=True):
            ax.text(position, score + 0.02, f"{score:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "model_comparison.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    matrix = np.array(resnet_test["overall"]["confusion_matrix"])
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, where=row_sums != 0)
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(8), SHORT_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(8), SHORT_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Selected ResNet50 confusion matrix (row normalized)", loc="left", fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(ASSETS / "confusion_matrix.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    per_class = resnet_test["overall"]["per_class"]
    sensitivities = [per_class[name]["sensitivity"] for name in per_class]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    bars = ax.bar(SHORT_NAMES, sensitivities, color="#2E74B5")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Sensitivity")
    ax.set_title("Held-out sensitivity by class", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    for bar, value in zip(bars, sensitivities, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(ASSETS / "class_sensitivity.png", dpi=190, bbox_inches="tight")
    plt.close(fig)

    history_path = ROOT / "artifacts" / "isic-resnet50" / "history.csv"
    rows = history_path.read_text(encoding="utf-8").strip().splitlines()
    header = rows[0].split(",")
    records = [dict(zip(header, row.split(","), strict=True)) for row in rows[1:]]
    epochs = [int(row["epoch"]) for row in records]
    train_loss = [float(row["train_loss"]) for row in records]
    validation_loss = [float(row["validation_loss"]) for row in records]
    validation_f1 = [float(row["validation_macro_f1"]) for row in records]
    fig, left = plt.subplots(figsize=(7.0, 3.5))
    left.plot(epochs, train_loss, marker="o", label="Training loss", color="#64748B")
    left.plot(epochs, validation_loss, marker="o", label="Validation loss", color="#17324D")
    left.set_xlabel("Epoch")
    left.set_ylabel("Loss")
    right = left.twinx()
    right.plot(epochs, validation_f1, marker="s", label="Validation macro F1", color="#2E74B5")
    right.set_ylabel("Macro F1")
    lines = left.get_lines() + right.get_lines()
    left.legend(lines, [line.get_label() for line in lines], frameon=False, loc="center right")
    left.set_title("ResNet50 training history", loc="left", fontweight="bold")
    left.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(ASSETS / "training_history.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    element = OxmlElement("w:tblHeader")
    element.set(qn("w:val"), "true")
    tr_pr.append(element)


def set_picture_alt_text(inline_shape, text: str) -> None:
    properties = inline_shape._inline.docPr
    properties.set("title", text)
    properties.set("descr", text)


def set_run(run, size=None, bold=None, color=None, italic=None, font="Calibri") -> None:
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


def add_page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Page ")
    set_run(run, 9, color=MUTED)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    paragraph._p.append(field)


def clear_body(document: Document) -> None:
    body = document._element.body
    for child in list(body):
        if child.tag != qn("w:sectPr"):
            body.remove(child)


def configure_styles(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.85)
    section.header_distance = Inches(0.42)
    section.footer_distance = Inches(0.42)

    normal = document.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.08

    for name, size, color, before, after in (
        ("Heading 1", 16, BLUE, 12, 6),
        ("Heading 2", 13, BLUE, 9, 4),
        ("Heading 3", 11.5, DARK_BLUE, 6, 3),
    ):
        style = document.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = document.styles[name]
        style.font.name = "Calibri"
        style.font.size = Pt(10.5)
        style.paragraph_format.left_indent = Inches(0.45)
        style.paragraph_format.first_line_indent = Inches(-0.22)
        style.paragraph_format.space_after = Pt(4)

    caption = document.styles["Caption"]
    caption.font.name = "Calibri"
    caption.font.size = Pt(8.5)
    caption.font.italic = True
    caption.font.color.rgb = RGBColor.from_string(MUTED)
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(6)

    if "Callout" not in document.styles:
        callout = document.styles.add_style("Callout", WD_STYLE_TYPE.PARAGRAPH)
    else:
        callout = document.styles["Callout"]
    callout.font.name = "Calibri"
    callout.font.size = Pt(10.5)
    callout.font.bold = True
    callout.font.color.rgb = RGBColor.from_string(NAVY)
    callout.paragraph_format.space_before = Pt(6)
    callout.paragraph_format.space_after = Pt(8)
    callout.paragraph_format.left_indent = Inches(0.15)


def add_table(document, headers, rows, weights, font_size=8.2):
    table = document.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.autofit = False
    header = table.rows[0]
    set_repeat_header(header)
    for index, text in enumerate(headers):
        cell = header.cells[index]
        set_cell_shading(cell, LIGHT)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(0)
        set_run(paragraph.add_run(str(text)), font_size, bold=True, color=NAVY)
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cells[index].paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if index == 0 else WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(0)
            set_run(paragraph.add_run(str(value)), font_size)
    apply_table_geometry(table, column_widths_from_weights(weights, 9792), indent_dxa=120)
    spacer = document.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    return table


def add_figure(document, path: Path, caption: str, width=6.4) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.keep_with_next = True
    picture = paragraph.add_run().add_picture(str(path), width=Inches(width))
    set_picture_alt_text(picture, caption)
    caption_paragraph = document.add_paragraph(caption, style="Caption")
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_page_title(document, title: str, subtitle: str | None = None) -> None:
    document.add_heading(title, level=1)
    if subtitle:
        paragraph = document.add_paragraph(subtitle)
        paragraph.paragraph_format.space_after = Pt(8)
        for run in paragraph.runs:
            set_run(run, 10, color=MUTED, italic=True)


create_charts()

document = Document(OUT) if OUT.exists() else Document()
clear_body(document)
configure_styles(document)
section = document.sections[0]

header = section.header.paragraphs[0]
header.text = "ISIC 2019 Skin Lesion Classification | Final Research Report"
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
for run in header.runs:
    set_run(run, 8.5, color=MUTED)

footer = section.footer.paragraphs[0]
footer.clear()
add_page_number(footer)

# Cover
for _ in range(4):
    document.add_paragraph()
paragraph = document.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(paragraph.add_run("FINAL DEEP LEARNING RESEARCH REPORT"), 11, bold=True, color=BLUE)
paragraph = document.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
paragraph.paragraph_format.space_after = Pt(8)
set_run(paragraph.add_run("ISIC 2019 Skin Lesion Classification"), 28, bold=True, color=NAVY)
paragraph = document.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
paragraph.paragraph_format.space_after = Pt(24)
set_run(paragraph.add_run("Eight-class dermoscopic transfer learning with PyTorch"), 15, color=DARK_BLUE)
paragraph = document.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(paragraph.add_run("Muhammad"), 12, bold=True, color=NAVY)
paragraph = document.add_paragraph()
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(paragraph.add_run("August 1, 2026"), 10.5, color=MUTED)
for _ in range(4):
    document.add_paragraph()
paragraph = document.add_paragraph(style="Callout")
paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_run(paragraph.add_run("Research and education only - not a diagnostic device"), 11, bold=True, color=RED)
document.add_page_break()

# Page 2
add_page_title(document, "Abstract and final scope")
document.add_paragraph(
    "This project implements an eight-class ISIC 2019 dermoscopic lesion classifier using a manifest-driven PyTorch transfer-learning pipeline. Exact and perceptual duplicate grouping precedes a deterministic, approximately stratified 70/15/15 split. ResNet50 and EfficientNet-B0 were trained under the same weighted-sampling and staged fine-tuning protocol. ResNet50 was selected at epoch 9 using validation macro F1 0.7066 and achieved held-out test macro F1 0.7178 and macro AUROC 0.9554."
)
document.add_heading("Scope correction", level=2)
document.add_paragraph(
    "The initial PRD described a 14-class composite dataset. The final implementation intentionally uses only the eight official ISIC dermoscopic lesion classes. The 11,325 unrelated clinical photographs are preserved locally but excluded from the active pipeline and Git. Historical composite results do not describe the final model."
)
paragraph = document.add_paragraph(style="Callout")
set_run(
    paragraph.add_run(
        "Unsupported: healthy skin, images without a centered lesion, clinical photographs, and unknown conditions. The model must still choose among its eight lesion labels."
    ),
    10.5,
    bold=True,
    color=RED,
)
document.add_heading("Research objective", level=2)
for text in (
    "Audit ISIC images and prevent duplicate leakage across splits.",
    "Train and compare ResNet50 and EfficientNet-B0 using balanced metrics.",
    "Provide reproducible evaluation, error analysis, Grad-CAM research output, and a guarded local interface.",
    "Maintain explicit non-diagnostic framing in every final deliverable.",
):
    document.add_paragraph(text, style="List Bullet")
document.add_page_break()

# Page 3
add_page_title(document, "1. Dataset audit and leakage controls")
document.add_paragraph(
    "The active dataset contains 25,331 readable ISIC images across eight classes. Melanocytic nevi accounts for 50.8% of images, while Dermatofibroma and Vascular lesions each contain fewer than 260 images."
)
add_figure(document, ASSETS / "class_distribution.png", "Figure 1. Audited image count by supported ISIC class.", 6.25)
document.add_heading("Duplicate-aware split", level=2)
add_table(
    document,
    ["Split", "Images", "Purpose"],
    [("Train", "17,733", "Parameter optimization"), ("Validation", "3,800", "Checkpoint selection"), ("Test", "3,798", "Final held-out evaluation")],
    [1.2, 1.0, 3.8],
    9,
)
document.add_paragraph(
    "The audit found 50 exact duplicate groups and 1,303 perceptual near-duplicate candidate groups. Two exact cross-class groups and 633 near-duplicate cross-class candidates remain error-analysis risks. Each group is assigned to one partition only."
)
document.add_page_break()

# Page 4
add_page_title(document, "2. Preprocessing and training protocol")
document.add_heading("Input pipeline", level=2)
document.add_paragraph(
    "Training inputs use random resized crop to 224 x 224, horizontal and vertical flips, rotation within plus or minus 25 degrees, restrained color jitter, tensor conversion, and ImageNet normalization. Validation, test, and Streamlit inference use deterministic resize, center crop, and identical normalization."
)
document.add_heading("Imbalance and transfer learning", level=2)
document.add_paragraph(
    "An inverse-frequency WeightedRandomSampler draws 17,733 samples per epoch with replacement. The objective is ordinary cross-entropy, avoiding double correction. ImageNet-pretrained backbones train for two head-only epochs, then eight final-stage fine-tuning epochs. AdamW, cosine annealing, seed 42, and CUDA mixed precision are used."
)
add_figure(document, ASSETS / "training_history.png", "Figure 2. ResNet50 training and validation history; epoch 9 was selected.", 6.35)
document.add_heading("Environment", level=2)
add_table(
    document,
    ["Component", "Verified value"],
    [("PyTorch", "2.5.1+cu121"), ("torchvision", "0.20.1+cu121"), ("CUDA", "12.1"), ("GPU", "NVIDIA RTX 2000 Ada Generation")],
    [1.6, 4.4],
    9,
)
document.add_page_break()

# Page 5
add_page_title(document, "3. Backbone comparison and selection")
document.add_paragraph(
    "The backbones used the same audited manifest, transforms, sampling strategy, optimizer schedule, epoch budget, and validation checkpoint rule. ResNet50 was selected using validation macro F1 before the test comparison was interpreted."
)
add_table(
    document,
    ["Backbone", "Epoch", "Val F1", "Test acc.", "Bal. acc.", "Test F1", "AUROC"],
    [("ResNet50", "9", "0.7066", "0.7823", "0.7146", "0.7178", "0.9554"), ("EfficientNet-B0", "10", "0.5806", "0.7027", "0.6606", "0.6013", "0.9276")],
    [1.6, 0.55, 0.8, 0.85, 0.85, 0.8, 0.85],
    8.2,
)
add_figure(document, ASSETS / "model_comparison.png", "Figure 3. Validation and held-out test macro F1 by backbone.", 6.15)
paragraph = document.add_paragraph(style="Callout")
set_run(paragraph.add_run("Decision: ResNet50 remains selected because validation macro F1 is higher by 0.1260."), 10.5, bold=True, color=NAVY)
document.add_paragraph(
    "EfficientNet-B0 is approximately 82.7% smaller on disk, but the current objective prioritizes balanced classification quality over checkpoint size."
)
document.add_page_break()

# Page 6
add_page_title(document, "4. Selected ResNet50 held-out results")
overall = resnet_test["overall"]["aggregate"]
add_table(
    document,
    ["Accuracy", "Balanced accuracy", "Macro F1", "Macro AUROC", "Test images"],
    [(f"{overall['accuracy']:.4f}", f"{overall['balanced_accuracy']:.4f}", f"{overall['macro_f1']:.4f}", f"{overall['macro_auroc_ovr']:.4f}", "3,798")],
    [1.2, 1.4, 1.0, 1.2, 1.0],
    8.5,
)
per_class = resnet_test["overall"]["per_class"]
rows = [
    (name, values["support"], f"{values['precision']:.3f}", f"{values['sensitivity']:.3f}", f"{values['specificity']:.3f}", f"{values['f1']:.3f}", f"{values['auroc_ovr']:.3f}")
    for name, values in per_class.items()
]
add_table(
    document,
    ["Class", "n", "Precision", "Sensitivity", "Specificity", "F1", "AUROC"],
    rows,
    [2.1, 0.42, 0.72, 0.8, 0.8, 0.5, 0.58],
    7.7,
)
add_figure(document, ASSETS / "class_sensitivity.png", "Figure 4. Held-out sensitivity by class.", 6.3)
document.add_paragraph(
    "Macro metrics are lower than overall accuracy because the dataset is imbalanced. Melanoma sensitivity is 0.7139; this result does not support clinical deployment."
)
document.add_page_break()

# Page 7
add_page_title(document, "5. Error analysis and interpretability")
add_figure(document, ASSETS / "confusion_matrix.png", "Figure 5. Row-normalized confusion matrix for the selected checkpoint.", 5.35)
document.add_paragraph(
    "The dominant bidirectional confusion is Melanocytic nevi versus Melanoma: 163 nevi were predicted as Melanoma and 120 Melanomas were predicted as nevi. Other frequent errors involve benign keratosis-like lesions and basal cell carcinoma."
)
document.add_paragraph(
    "A deterministic smoke case was an Actinic keratosis labeled Squamous cell carcinoma with softmax 0.9829. This high-confidence error demonstrates that softmax output is not calibrated certainty."
)
document.add_heading("Grad-CAM status", level=2)
document.add_paragraph(
    "Predicted-class Grad-CAM is implemented, unit-tested, and available in Streamlit for both supported backbones. It indicates spatial emphasis but cannot prove clinically valid reasoning. A full final-checkpoint correct/incorrect gallery for every class was not regenerated, so this PRD item remains partial."
)
document.add_page_break()

# Page 8
add_page_title(document, "6. PRD verification, limitations, and conclusion")
add_table(
    document,
    ["Area", "Status", "Evidence"],
    [
        ("Audit and split", "Complete", "Manifest, duplicate grouping, 17,733/3,800/3,798 split"),
        ("Two backbones", "Complete", "ResNet50 and EfficientNet-B0 final checkpoints"),
        ("Evaluation", "Complete", "Aggregate, per-class, AUROC, and confusion artifacts"),
        ("Streamlit safety", "Complete", "Lesion-centered confirmation and unsupported-input warnings"),
        ("Final documents", "Complete", "Markdown, DOCX, PDF, PPTX, README, preprocessing record"),
        ("Per-class Grad-CAM gallery", "Partial", "Runtime implementation verified; full gallery not regenerated"),
        ("Final notebook", "Partial", "Retained notebook describes historical composite experiments"),
    ],
    [1.55, 0.85, 3.6],
    8.2,
)
document.add_heading("Clinical and ethical limitations", level=2)
for text in (
    "No healthy, no-lesion, unknown, or out-of-distribution class is available.",
    "Unsupported inputs can receive confident lesion-class scores.",
    "No prospective, external-hospital, calibration, subgroup, or regulatory validation exists.",
    "Skin-tone, demographic, anatomical-site, and acquisition metadata are unavailable.",
    "Cross-class duplicate candidates and possible label conflicts remain.",
):
    document.add_paragraph(text, style="List Bullet")
document.add_heading("Conclusion", level=2)
document.add_paragraph(
    "The final project is a reproducible, leakage-aware eight-class ISIC research pipeline. ResNet50 with weighted sampling is selected at test macro F1 0.7178 and macro AUROC 0.9554. EfficientNet-B0 is smaller but less accurate. The results are credible for coursework and engineering evaluation, while healthy-skin behavior, sensitivity gaps, missing subgroup data, and absent external validation make clinical use inappropriate."
)

document.add_heading("Reproduction", level=2)
for command in (
    "skin-lesion audit --data-root data/raw/isic2019",
    "skin-lesion train --training-config config/isic_resnet50.toml --output-dir artifacts/isic-resnet50",
    "skin-lesion train --training-config config/isic_efficientnet_b0.toml --output-dir artifacts/isic-efficientnet-b0",
    "python -m streamlit run streamlit_app.py",
):
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.left_indent = Inches(0.2)
    set_run(paragraph.add_run(command), 8.3, font="Consolas", color=NAVY)

document.core_properties.title = "ISIC 2019 Skin Lesion Classification - Final Research Report"
document.core_properties.subject = "Eight-class PyTorch transfer-learning coursework study"
document.core_properties.author = "Muhammad"
document.core_properties.keywords = "ISIC 2019, PyTorch, ResNet50, EfficientNet, Grad-CAM"
document.save(OUT)
print(OUT)
