"""Create synthetic test documents for trying OCR intake: a scanned (image-only) police
report PDF and a photographed repair estimate. Both are clearly marked as samples."""

from pathlib import Path

import pymupdf

OUT = Path(__file__).resolve().parents[1] / "data" / "samples"
BANNER = "SAMPLE / TEST DOCUMENT - synthetic, not a real record"


def _picture(lines: list[str], dpi: int = 150) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((60, 60), BANNER, fontsize=10)
    for i, line in enumerate(lines):
        page.insert_text((60, 110 + i * 26), line, fontsize=13)
    png = page.get_pixmap(dpi=dpi, colorspace="gray").tobytes("png")
    doc.close()
    return png


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = ["CRASH REPORT (SAMPLE)", "Date of crash: 02/07/2026   Time: 17:40",
              "Location: parking lot, 1200 Example Ave, Austin TX",
              "Unit 1 (insured): parked, unoccupied. Unit 2: backing out of adjacent space.",
              "Narrative: Unit 2 reversed into the left rear door and quarter panel of Unit 1.",
              "Unit 2 driver admitted fault at the scene. No injuries reported."]
    scan = pymupdf.open()
    page = scan.new_page()
    page.insert_image(page.rect, stream=_picture(report))
    scan.save(OUT / "sample_scanned_crash_report.pdf", garbage=3, deflate=True)
    estimate = ["REPAIR ESTIMATE (SAMPLE)", "Vehicle: 2019 sedan   Estimate date: 02/10/2026",
                "Left rear door - replace and refinish ........ $1,420.00",
                "Left quarter panel - repair and refinish ..... $  980.00",
                "Labor 9.5 h @ $95 ............................. $  902.50",
                "TOTAL .......................................... $3,302.50"]
    (OUT / "sample_repair_estimate_photo.png").write_bytes(_picture(estimate, dpi=130))
    print("wrote", *sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
