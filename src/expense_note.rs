use crate::model::Problem;
use std::fmt;

pub mod csv;
pub mod memory;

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

#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub text: String,
    pub label: Label,
}

pub struct ExpenseNote {
    samples: Vec<Sample>,
}

impl ExpenseNote {
    pub fn new(samples: Vec<Sample>) -> Self {
        ExpenseNote { samples }
    }
}

impl Problem for ExpenseNote {
    type Label = Label;

    fn training(&self) -> (Vec<Vec<f64>>, Vec<bool>) {
        let mut features = Vec::new();
        let mut targets = Vec::new();

        for sample in &self.samples {
            features.push(self.to_features(&sample.text));
            targets.push(sample.label == Label::Expense);
        }
        (features, targets)
    }

    fn to_features(&self, text: &str) -> Vec<f64> {
        let digits = text.chars().filter(|c| c.is_ascii_digit()).count() as f64;
        let words = text.split_whitespace().count() as f64;

        vec![digits, words]
    }

    fn to_label(&self, positive: bool) -> Label {
        if positive {
            Label::Expense
        } else {
            Label::Note
        }
    }

    fn number_of_features(&self) -> usize {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> ExpenseNote {
        ExpenseNote::new(Vec::new())
    }

    #[test]
    fn counts_digits_and_words() {
        assert_eq!(empty().to_features("uber 23"), vec![2.0, 2.0]);
    }

    #[test]
    fn feature_vectors_match_the_declared_size() {
        assert_eq!(
            empty().to_features("anything").len(),
            empty().number_of_features()
        );
    }

    #[test]
    fn expense_is_the_positive_class() {
        assert_eq!(empty().to_label(true), Label::Expense);
        assert_eq!(empty().to_label(false), Label::Note);
    }

    #[test]
    fn trains_on_the_samples_it_was_given() {
        let problem = ExpenseNote::new(vec![
            Sample {
                text: "taxi 40".to_string(),
                label: Label::Expense,
            },
            Sample {
                text: "call mom".to_string(),
                label: Label::Note,
            },
        ]);

        assert_eq!(
            problem.training(),
            (vec![vec![2.0, 2.0], vec![0.0, 2.0]], vec![true, false])
        );
    }
}
