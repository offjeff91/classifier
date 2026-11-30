use std::fmt;
use std::fs;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Label {
    Expense,
    Note,
}

impl Label {
    pub fn sign(self) -> f64 {
        match self {
            Label::Expense => 1.0,
            Label::Note => -1.0,
        }
    }
}

impl fmt::Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.pad(match self {
            Label::Expense => "Expense",
            Label::Note => "Note",
        })
    }
}

#[derive(Debug, Clone)]
pub struct Sample {
    pub value: String,
    pub label: Label,
}

pub fn load_samples(path: &str) -> Vec<Sample> {
    let content =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("cannot read {path}: {error}"));
    let mut samples = Vec::new();
    for (index, line) in content.lines().enumerate().skip(1) {
        let line_number = index + 1;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (value, label) = line
            .rsplit_once(',')
            .unwrap_or_else(|| panic!("{path}:{line_number}: line without comma: {line:?}"));
        let label = match label.trim() {
            "expense" => Label::Expense,
            "note" => Label::Note,
            other => panic!("{path}:{line_number}: unknown label: {other:?}"),
        };
        samples.push(Sample {
            value: value.trim().to_string(),
            label,
        });
    }
    samples
}
