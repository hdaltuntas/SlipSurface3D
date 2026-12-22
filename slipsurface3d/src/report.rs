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

const LINES_PER_PAGE: usize = 70;
const MAX_LINE_CHARS: usize = 105;

/// The font and byte that print `c`: `/F1` is Helvetica (WinAnsi plus the
/// Turkish letters declared in the font encoding), `/F2` is Symbol.
fn glyph(c: char) -> (u8, u8) {
    let latin = |b: u8| (1, b);
    let symbol = |b: u8| (2, b);
    match c {
        ' '..='~' | '\u{a0}'..='\u{ff}' => latin(c as u8),
        '€' => latin(0x80),
        '…' => latin(0x85),
        '‘' => latin(0x91),
        '’' => latin(0x92),
        '“' => latin(0x93),
        '”' => latin(0x94),
        '•' => latin(0x95),
        '–' => latin(0x96),
        '—' => latin(0x97),
        'ş' => latin(0x7f),
        'Ş' => latin(0x81),
        'ğ' => latin(0x8d),
        'Ğ' => latin(0x8f),
        'ı' => latin(0x90),
        'İ' => latin(0x9d),
        'α' => symbol(b'a'),
        'β' => symbol(b'b'),
        'γ' => symbol(b'g'),
        'δ' => symbol(b'd'),
        'ε' => symbol(b'e'),
        'η' => symbol(b'h'),
        'θ' => symbol(b'q'),
        'λ' => symbol(b'l'),
        'μ' => symbol(b'm'),
        'π' => symbol(b'p'),
        'ρ' => symbol(b'r'),
        'σ' => symbol(b's'),
        'τ' => symbol(b't'),
        'φ' => symbol(b'f'),
        'ψ' => symbol(b'y'),
        'ω' => symbol(b'w'),
        'Δ' => symbol(b'D'),
        'Σ' => symbol(b'S'),
        '≤' => symbol(0xa3),
        '≥' => symbol(0xb3),
        '→' => symbol(0xae),
        _ => latin(b'?'),
    }
}

/// PDF operators that print one line, switching fonts where needed.
fn pdf_line(line: &[char]) -> String {
    let mut out = String::new();
    let mut font = 1;
    let mut run = String::new();
    for &c in line {
        let (next, byte) = glyph(c);
        if next != font {
            if !run.is_empty() {
                out.push_str(&format!("({run}) Tj\n"));
                run.clear();
            }
            out.push_str(&format!("/F{next} 9 Tf\n"));
            font = next;
        }
        match byte {
            b'\\' | b'(' | b')' => {
                run.push('\\');
                run.push(byte as char);
            }
            b' '..=b'~' => run.push(byte as char),
            _ => run.push_str(&format!("\\{byte:03o}")),
        }
    }
    out.push_str(&format!("({run}) Tj\n"));
    if font != 1 {
        out.push_str("/F1 9 Tf\n");
    }
    out.push_str("T*\n");
    out
}

/// An ASCII-only PDF of `report`, flowing over as many A4 pages as needed.
fn pdf_document(report: &str) -> String {
    let lines: Vec<Vec<char>> = report
        .lines()
        .flat_map(|line| {
            let chars: Vec<char> = line.chars().filter(|&c| c != '\r').collect();
            if chars.is_empty() {
                vec![chars]
            } else {
                chars.chunks(MAX_LINE_CHARS).map(<[char]>::to_vec).collect()
            }
        })
        .collect();
    let pages: Vec<&[Vec<char>]> = if lines.is_empty() {
        vec![&[]]
    } else {
        lines.chunks(LINES_PER_PAGE).collect()
    };

    // Objects 1-5 are shared; each page adds a page and a content object.
    const FIRST_PAGE: usize = 6;
    let kids: Vec<String> = (0..pages.len())
        .map(|i| format!("{} 0 R", FIRST_PAGE + 2 * i))
        .collect();
    let mut objects = vec![
        "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} >>",
            kids.join(" "),
            pages.len()
        ),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding 4 0 R >>".to_string(),
        "<< /Type /Encoding /BaseEncoding /WinAnsiEncoding /Differences [127 /scedilla 129 /Scedilla 141 /gbreve 143 /Gbreve 144 /dotlessi 157 /Idotaccent] >>".to_string(),
        "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>".to_string(),
    ];
    for (i, page) in pages.iter().enumerate() {
        let mut content = String::from("BT\n/F1 9 Tf\n40 805 Td\n11 TL\n");
        for line in page.iter() {
            content.push_str(&pdf_line(line));
        }
        content.push_str("ET\n");
        objects.push(format!(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R /F2 5 0 R >> >> /Contents {} 0 R >>",
            FIRST_PAGE + 2 * i + 1
        ));
        objects.push(format!(
            "<< /Length {} >>\nstream\n{}endstream",
            content.len(),
            content
        ));
    }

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
    pdf
}

/// Write the engineering summary as a PDF.
pub fn export_pdf_report_3d(
    path: &Path,
    project: &Project3D,
    results: &AnalysisResults3D,
) -> Result<(), String> {
    let pdf = pdf_document(&report_text_3d(project, results));
    std::fs::write(path, pdf).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_reports_flow_onto_further_pages() {
        let report = "line\n".repeat(2 * LINES_PER_PAGE + 1);
        let pdf = pdf_document(&report);
        assert!(pdf.contains("/Count 3"));
        assert_eq!(pdf.matches("(line) Tj").count(), 2 * LINES_PER_PAGE + 1);
    }

    #[test]
    fn turkish_greek_and_degree_signs_are_encoded() {
        let pdf = pdf_document("Şev γ=1 — 5° (x)");
        assert!(pdf.is_ascii());
        assert!(pdf.contains(r"(\201ev ) Tj"));
        assert!(pdf.contains("/F2 9 Tf\n(g) Tj\n/F1 9 Tf"));
        assert!(pdf.contains(r"(=1 \227 5\260 \(x\)) Tj"));
        assert!(!pdf.contains('?'));
    }
}
