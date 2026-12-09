//! Engineering report export (plain text + minimal PDF).

use std::path::Path;

use crate::analysis::{report_text_3d, AnalysisResults3D};
use crate::project_model::Project3D;

pub fn export_report_text_3d(
    path: &Path,
    project: &Project3D,
    results: &AnalysisResults3D,
) -> Result<(), String> {
    std::fs::write(path, report_text_3d(project, results)).map_err(|e| e.to_string())
}

fn pdf_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '(' => out.push_str("\\("),
            ')' => out.push_str("\\)"),
            '\r' => {}
            '\n' => out.push(' '),
            c if c.is_ascii() => out.push(c),
            _ => out.push('?'),
        }
    }
    out
}

/// Write a simple one-page PDF engineering summary.
pub fn export_pdf_report_3d(
    path: &Path,
    project: &Project3D,
    results: &AnalysisResults3D,
) -> Result<(), String> {
    let report = report_text_3d(project, results);
    let mut content = String::new();
    content.push_str("BT\n/F1 9 Tf\n40 805 Td\n11 TL\n");
    for line in report.lines() {
        content.push('(');
        content.push_str(&pdf_escape(line));
        content.push_str(") Tj\nT*\n");
    }
    content.push_str("ET\n");
    let objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>".to_string(),
        format!("<< /Length {} >>\nstream\n{}endstream", content.len(), content),
    ];
    let mut pdf = String::from("%PDF-1.4\n");
    let mut offsets = Vec::new();
    for (i, obj) in objects.iter().enumerate() {
        offsets.push(pdf.len());
        pdf.push_str(&format!("{} 0 obj\n{}\nendobj\n", i + 1, obj));
    }
    let xref_pos = pdf.len();
    pdf.push_str(&format!("xref\n0 {}\n", objects.len() + 1));
    pdf.push_str("0000000000 65535 f \n");
    for off in &offsets {
        pdf.push_str(&format!("{:010} 00000 n \n", off));
    }
    pdf.push_str(&format!(
        "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{}\n%%EOF\n",
        objects.len() + 1,
        xref_pos
    ));
    std::fs::write(path, pdf).map_err(|e| e.to_string())
}
