from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "pdf" / "ISIC2019_Skin_Lesion_Classification_Report.pdf"
ASSETS = ROOT / "tmp" / "docs" / "assets"

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2E74B5")
MUTED = colors.HexColor("#64748B")
LIGHT = colors.HexColor("#F2F4F7")
PALE = colors.HexColor("#E8EEF5")
RED = colors.HexColor("#9B1C1C")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


audit = load(ROOT / "data" / "processed" / "audit_summary.json")
rv = load(ROOT / "artifacts" / "isic-resnet50" / "validation_metrics.json")
rt = load(ROOT / "artifacts" / "isic-resnet50" / "test_metrics.json")
ev = load(ROOT / "artifacts" / "isic-efficientnet-b0" / "validation_metrics.json")
et = load(ROOT / "artifacts" / "isic-efficientnet-b0" / "test_metrics.json")

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold", fontSize=29, leading=34, textColor=NAVY, alignment=TA_LEFT, spaceAfter=16))
styles.add(ParagraphStyle(name="CoverSub", parent=styles["Normal"], fontName="Helvetica", fontSize=13, leading=18, textColor=MUTED, spaceAfter=10))
styles.add(ParagraphStyle(name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=20, leading=24, textColor=NAVY, spaceAfter=10))
styles.add(ParagraphStyle(name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=BLUE, spaceBefore=6, spaceAfter=5))
styles.add(ParagraphStyle(name="Bodyx", parent=styles["BodyText"], fontName="Helvetica", fontSize=9.3, leading=13.2, textColor=NAVY, spaceAfter=7))
styles.add(ParagraphStyle(name="Smallx", parent=styles["BodyText"], fontName="Helvetica", fontSize=7.8, leading=10.3, textColor=MUTED, spaceAfter=4))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=RED, backColor=colors.HexColor("#FCEBEC"), borderColor=colors.HexColor("#E7B8B8"), borderWidth=0.6, borderPadding=9, spaceBefore=4, spaceAfter=10))
styles.add(ParagraphStyle(name="Metric", parent=styles["BodyText"], fontName="Helvetica-Bold", fontSize=17, leading=20, textColor=BLUE, alignment=TA_CENTER))


def header_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D5DEE8"))
    canvas.line(0.75 * inch, 10.35 * inch, 7.75 * inch, 10.35 * inch)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.75 * inch, 10.48 * inch, "ISIC 2019 SKIN LESION CLASSIFICATION")
    canvas.drawRightString(7.75 * inch, 0.43 * inch, f"Page {doc.page}")
    canvas.restoreState()


def title(text):
    return Paragraph(text, styles["H1x"])


def h2(text):
    return Paragraph(text, styles["H2x"])


def body(text):
    return Paragraph(text, styles["Bodyx"])


def small(text):
    return Paragraph(text, styles["Smallx"])


def table(rows, widths, header=True, font=7.8):
    prepared = [[cell if hasattr(cell, "wrap") else Paragraph(str(cell), styles["Smallx"]) for cell in row] for row in rows]
    item = Table(prepared, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font),
        ("TEXTCOLOR", (0, 0), (-1, -1), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#D5DEE8")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    for row in range(1 if header else 0, len(rows)):
        if row % 2 == 0:
            commands.append(("BACKGROUND", (0, row), (-1, row), LIGHT))
    item.setStyle(TableStyle(commands))
    return item


def metrics(items):
    cells = []
    for value, label in items:
        cells.append([Paragraph(value, styles["Metric"]), Paragraph(label, ParagraphStyle(name=f"m{len(cells)}", parent=styles["Smallx"], alignment=TA_CENTER))])
    item = Table(cells, colWidths=[7.0 * inch / len(cells)] * len(cells))
    item.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), PALE), ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#C8D6E5")), ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.white), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return item


story = []
story += [Spacer(1, 1.25 * inch), Paragraph("ISIC 2019 skin lesion classification", styles["CoverTitle"]), Paragraph("Final research report — eight-class, dermoscopic-image-only study", styles["CoverSub"]), Spacer(1, 0.18 * inch), metrics([("25,331", "audited images"), ("8", "ISIC classes"), ("0.7178", "test macro F1")]), Spacer(1, 0.42 * inch), body("Leakage-aware train/validation/test evaluation of ResNet50 and EfficientNet-B0 under a shared PyTorch transfer-learning protocol."), Paragraph("RESEARCH USE ONLY", ParagraphStyle(name="stamp", parent=styles["H2x"], fontSize=11, textColor=RED, spaceBefore=18)), body("This system is not a medical device and must not be used to diagnose, exclude, or reassure about skin cancer."), Spacer(1, 1.35 * inch), small("Final documentation revision: 1 August 2026 · Evidence sourced from saved audit summaries, histories, metrics, and checkpoint metadata. No model training was run to produce this report."), PageBreak()]

story += [title("Executive summary and final scope"), body("The completed project classifies dermoscopic lesion images into the eight diagnostic categories present in the project’s audited ISIC 2019 metadata: actinic keratosis, basal cell carcinoma, benign keratosis-like lesions, dermatofibroma, melanocytic nevi, melanoma, squamous cell carcinoma, and vascular lesions."), Paragraph("Unsupported-input warning", styles["Callout"]), body("The model has no normal/healthy-skin class. A photograph of ordinary skin, a body part, a wound, or any non-dermoscopic image is outside the training distribution. Softmax confidence on such an input is not evidence that a lesion exists and is not a health assessment."), h2("Final outcome"), body("ResNet50 was selected at epoch 9 because its validation macro F1 (0.7066) exceeded EfficientNet-B0 (0.5806) under the same protocol. On the untouched 3,798-image test partition, ResNet50 achieved macro F1 0.7178, balanced accuracy 0.7146, accuracy 0.7823, and macro one-vs-rest AUROC 0.9554."), h2("Scope correction from the original plan"), body("The final implementation intentionally excludes the earlier composite clinical-image concept and uses ISIC dermoscopic data only. This prevents incompatible image domains and label ontologies from being combined. The PRD has been rewritten as version 2.0 to describe the implemented system rather than the abandoned 14-class concept."), PageBreak()]

counts = audit["class_counts"]
count_rows = [["Class", "Images"]] + [[name, f"{value:,}"] for name, value in counts.items()]
story += [title("Dataset audit and split integrity"), metrics([("17,733", "training"), ("3,800", "validation"), ("3,798", "test")]), Spacer(1, 0.12 * inch), table(count_rows, [5.6 * inch, 1.4 * inch]), Spacer(1, 0.08 * inch), Image(str(ASSETS / "class_distribution.png"), width=5.9 * inch, height=3.52 * inch), h2("Duplicate safeguards"), body("The audit found 50 exact duplicate groups and 1,303 near-duplicate candidate pairs. Relationships were grouped before stratified 70/15/15 assignment so linked observations could not cross partitions. Each image was checked for existence, readability, and RGB conversion."), PageBreak()]

story += [title("Preprocessing and training protocol"), h2("Input pipeline"), body("Images are decoded to RGB and resized/cropped to 224 × 224. Training uses controlled augmentation; validation, test, and inference use deterministic ImageNet normalization. A weighted random sampler mitigates class imbalance without altering evaluation prevalence."), h2("Shared experiment controls"), table([["Control", "Final setting"], ["Backbones", "ImageNet-pretrained ResNet50 and EfficientNet-B0"], ["Objective", "Eight-class cross-entropy"], ["Optimizer", "AdamW with staged fine-tuning"], ["Precision", "CUDA automatic mixed precision when available"], ["Selection", "Best validation macro F1; test held untouched"], ["Reproducibility", "Fixed seed, manifests, metrics JSON, histories, checkpoint SHA-256"]], [2.0 * inch, 5.0 * inch]), Spacer(1, 0.2 * inch), Image(str(ASSETS / "training_history.png"), width=6.65 * inch, height=3.33 * inch), small("The training option remains available in Streamlit for a future, explicitly initiated run. This documentation refresh did not invoke it."), PageBreak()]

story += [title("Backbone comparison and selection"), Image(str(ASSETS / "model_comparison.png"), width=6.7 * inch, height=3.45 * inch), table([["Backbone", "Val macro F1", "Test macro F1", "Test balanced acc.", "Test AUROC"], ["ResNet50", f"{rv['overall']['aggregate']['macro_f1']:.4f}", f"{rt['overall']['aggregate']['macro_f1']:.4f}", f"{rt['overall']['aggregate']['balanced_accuracy']:.4f}", f"{rt['overall']['aggregate']['macro_auroc_ovr']:.4f}"], ["EfficientNet-B0", f"{ev['overall']['aggregate']['macro_f1']:.4f}", f"{et['overall']['aggregate']['macro_f1']:.4f}", f"{et['overall']['aggregate']['balanced_accuracy']:.4f}", f"{et['overall']['aggregate']['macro_auroc_ovr']:.4f}"]], [2.0 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch, 1.25 * inch]), h2("Decision"), body("ResNet50 is the final inference model. The selection was made from validation performance, not test performance. EfficientNet-B0 remains an archived comparison checkpoint and demonstrates the efficiency/accuracy trade-off, but it does not meet the selected model’s macro-F1 level."), PageBreak()]

per = rt["overall"]["per_class"]
rows = [["Class", "n", "Precision", "Sensitivity", "Specificity", "F1", "AUROC"]]
for key, label in zip(per, ["AK", "BCC", "BKL", "DF", "NV", "MEL", "SCC", "VASC"]):
    v = per[key]
    rows.append([label, v["support"], f"{v['precision']:.3f}", f"{v['sensitivity']:.3f}", f"{v['specificity']:.3f}", f"{v['f1']:.3f}", f"{v['auroc_ovr']:.3f}"])
story += [title("Held-out ResNet50 results"), metrics([("0.7178", "macro F1"), ("0.7146", "balanced accuracy"), ("0.7823", "accuracy"), ("0.9554", "macro AUROC")]), Spacer(1, 0.15 * inch), table(rows, [1.05 * inch, 0.45 * inch, 0.95 * inch, 1.0 * inch, 1.0 * inch, 0.8 * inch, 0.8 * inch], font=7.1), Spacer(1, 0.12 * inch), Image(str(ASSETS / "class_sensitivity.png"), width=6.65 * inch, height=3.23 * inch), small("Metrics are descriptive performance estimates for this held-out dataset; they are not clinical sensitivity or specificity claims."), PageBreak()]

story += [title("Error analysis, explainability, and safety"), Image(str(ASSETS / "confusion_matrix.png"), width=5.45 * inch, height=4.57 * inch), h2("Largest error flows"), body("The most frequent cross-class errors were nevi predicted as melanoma (163), melanoma predicted as nevi (120), nevi predicted as benign keratosis-like lesions (83), nevi predicted as basal cell carcinoma (51), and benign keratosis-like lesions predicted as melanoma (46). These patterns reinforce the need for specialist review and calibrated uncertainty handling."), h2("Grad-CAM status"), body("Grad-CAM generation is implemented, unit-tested, and exposed in Streamlit for a supplied ISIC image. A complete final-checkpoint gallery of correct and incorrect examples for every class has not yet been curated; the PRD records that evidence item as partial rather than overstating completion."), PageBreak()]

story += [title("PRD verification, limitations, and conclusion"), table([["Area", "Final status", "Evidence"], ["Eight-class ISIC ingestion", "Complete", "Audited metadata and 25,331 readable files"], ["Leakage-aware split", "Complete", "Persisted manifests and duplicate grouping"], ["Two pretrained backbones", "Complete", "Saved checkpoints, histories, and metrics"], ["Held-out evaluation", "Complete", "Validation/test JSON and confusion matrix"], ["Streamlit inference/training option", "Complete", "Runtime choice and guarded training workflow"], ["Unsupported-input safety", "Complete", "No healthy-class claim; explicit warning"], ["Final Grad-CAM gallery", "Partial", "Runtime support exists; curated gallery remains"], ["Final eight-class notebook", "Partial", "Retained notebook describes the historical composite phase"]], [2.3 * inch, 0.95 * inch, 3.75 * inch]), h2("Limitations"), body("This is a closed-set classifier trained on dermoscopic imagery. Dataset imbalance, acquisition shift, calibration, external validation, subgroup performance, and abstention/OOD detection remain unresolved. Metadata suitable for demographic fairness analysis is not available in the final pipeline."), h2("Conclusion"), body("The final work is a reproducible eight-class ISIC research system with an audited split, two documented transfer-learning experiments, a selected ResNet50 checkpoint, held-out metrics, explainability support, and safety-aware Streamlit wording. Its outputs support experimentation and education only; they must not guide care."), h2("Reproducibility identifiers"), small("ResNet50 checkpoint SHA-256: 496e6a0c40832e1f1714bab4537345177632800d72edffcb65f857e1045cd937"), small("EfficientNet-B0 checkpoint SHA-256: 3d1a997243e374a1e2a00c095d7815dd175508a6b1066754b350c57331f9e934"), small("Primary references: ISIC 2019 challenge data; PyTorch/torchvision documentation; He et al. (ResNet); Tan and Le (EfficientNet); Selvaraju et al. (Grad-CAM).")]

OUT.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(OUT), pagesize=letter, rightMargin=0.75 * inch, leftMargin=0.75 * inch, topMargin=0.78 * inch, bottomMargin=0.68 * inch, title="ISIC 2019 Skin Lesion Classification — Final Research Report", author="Muhammad")
doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print(OUT)
