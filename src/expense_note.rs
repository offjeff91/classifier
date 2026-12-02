use std::error::Error;
use std::fmt;
use std::str::FromStr;

use crate::model::Problem;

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

#[derive(Debug, PartialEq)]
pub struct UnknownLabel(pub String);

impl fmt::Display for UnknownLabel {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "unknown label {:?}", self.0)
    }
}

impl Error for UnknownLabel {}

impl FromStr for Label {
    type Err = UnknownLabel;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        match text {
            "expense" => Ok(Label::Expense),
            "note" => Ok(Label::Note),
            other => Err(UnknownLabel(other.to_string())),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub text: String,
    pub label: Label,
}

pub struct ExpenseNote {
    training: Vec<Sample>,
    test: Vec<Sample>,
}

impl ExpenseNote {
    pub fn new(training: Vec<Sample>, test: Vec<Sample>) -> Self {
        ExpenseNote { training, test }
    }

    fn encode(&self, samples: &[Sample]) -> (Vec<Vec<f64>>, Vec<bool>) {
        samples
            .iter()
            .map(|sample| {
                (
                    self.to_features(&sample.text),
                    sample.label == Label::Expense,
                )
            })
            .unzip()
    }
}

impl Problem for ExpenseNote {
    type Label = Label;

    fn training(&self) -> (Vec<Vec<f64>>, Vec<bool>) {
        self.encode(&self.training)
    }

    fn test(&self) -> (Vec<Vec<f64>>, Vec<bool>) {
        self.encode(&self.test)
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
        ExpenseNote::new(Vec::new(), Vec::new())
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
    fn labels_parse_from_their_lowercase_names() {
        assert_eq!("expense".parse(), Ok(Label::Expense));
        assert_eq!("note".parse(), Ok(Label::Note));
        assert_eq!(
            "expnse".parse::<Label>(),
            Err(UnknownLabel("expnse".to_string()))
        );
    }

    fn sample(text: &str, label: Label) -> Sample {
        Sample {
            text: text.to_string(),
            label,
        }
    }

    #[test]
    fn keeps_training_and_test_samples_apart() {
        let problem = ExpenseNote::new(
            vec![
                sample("taxi 40", Label::Expense),
                sample("call mom", Label::Note),
            ],
            vec![sample("idea: learn rust", Label::Note)],
        );

        assert_eq!(
            problem.training(),
            (vec![vec![2.0, 2.0], vec![0.0, 2.0]], vec![true, false])
        );
        assert_eq!(problem.test(), (vec![vec![0.0, 3.0]], vec![false]));
    }
}
