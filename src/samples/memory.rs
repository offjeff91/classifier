use crate::expense_note::{Label, Sample};

pub fn load() -> Vec<Sample> {
    let samples = [
        ("groceries 45.90", Label::Expense),
        ("uber 23", Label::Expense),
        ("lunch 32.50", Label::Expense),
        ("call the dentist", Label::Note),
        ("idea: learn rust", Label::Note),
        ("meeting on the 12th with the project team", Label::Note),
    ];

    samples
        .into_iter()
        .map(|(text, label)| Sample {
            text: text.to_string(),
            label,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn has_three_samples_of_each_label() {
        let samples = load();
        let expenses = samples
            .iter()
            .filter(|sample| sample.label == Label::Expense)
            .count();

        assert_eq!(samples.len(), 6);
        assert_eq!(expenses, 3);
    }
}
