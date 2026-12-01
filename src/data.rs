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

pub struct ExpenseNote {}

impl Default for ExpenseNote {
    fn default() -> Self {
        Self::new()
    }
}
impl ExpenseNote {
    pub fn new() -> Self {
        ExpenseNote {}
    }
    pub fn training(&self) -> (Vec<Vec<f64>>, Vec<bool>) {
        let samples = [
            ("groceries 45.90", Label::Expense),
            ("uber 23", Label::Expense),
            ("lunch 32.50", Label::Expense),
            ("call the dentist", Label::Note),
            ("idea: learn rust", Label::Note),
            ("meeting on the 12th with the project team", Label::Note),
        ];

        let mut features: Vec<Vec<f64>> = Vec::new();
        let mut targets: Vec<bool> = Vec::new();

        for (value, target) in samples {
            let feature = self.to_feature(value);
            features.push(feature);
            targets.push(target == Label::Expense);
        }
        (features, targets)
    }
    pub fn to_feature(&self, value: &str) -> Vec<f64> {
        let digits = value.chars().filter(|c| c.is_ascii_digit()).count() as f64;
        let words = value.split_whitespace().count() as f64;

        vec![digits, words]
    }

    pub fn to_label(&self, result: bool) -> Label {
        if result { Label::Expense } else { Label::Note }
    }

    pub fn number_of_features(&self) -> usize {
        2
    }
}
