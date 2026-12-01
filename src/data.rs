use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Label {
    Expense,
    Note,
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

pub fn load_samples() -> Vec<Sample> {
    let rows = [
        ("groceries 45.90", Label::Expense),
        ("uber 23", Label::Expense),
        ("lunch 32.50", Label::Expense),
        ("call the dentist", Label::Note),
        ("idea: learn rust", Label::Note),
        ("meeting on the 12th with the project team", Label::Note),
    ];

    let mut samples = Vec::new();
    for (value, label) in rows {
        samples.push(Sample {
            value: value.to_string(),
            label,
        });
    }
    samples
}
