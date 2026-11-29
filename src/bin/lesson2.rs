use std::fmt;
use std::fs;

const MAX_EPOCHS: usize = 20;
const N_FEATURES: usize = 2;

fn extract_features(value: &str) -> Vec<f64> {
    let digits = value.chars().filter(|c| c.is_ascii_digit()).count() as f64;
    let words = value.split_whitespace().count() as f64;

    vec![digits, words]
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Label {
    Expense,
    Note,
}

impl Label {
    fn sign(self) -> f64 {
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
struct Sample {
    value: String,
    label: Label,
}

fn load_samples(path: &str) -> Vec<Sample> {
    let content = fs::read_to_string(path).expect("cannot read file");
    let mut samples = Vec::new();
    for line in content.lines().skip(1) {
        let (value, label) = line.rsplit_once(',').expect("line without comma");
        let label = match label {
            "expense" => Label::Expense,
            "note" => Label::Note,
            other => panic!("unknow label: {other}"),
        };
        samples.push(Sample {
            value: value.to_string(),
            label,
        });
    }
    samples
}

#[derive(Debug, Clone)]
struct Perceptron {
    weights: Vec<f64>,
    bias: f64,
}

impl Perceptron {
    fn new(feature_size: usize) -> Self {
        Perceptron {
            weights: vec![0.0; feature_size],
            bias: 0.0,
        }
    }
    fn train(&mut self, training_dataset: &[Sample], max_epochs: usize) -> Option<usize> {
        for epoch in 1..=max_epochs {
            let mut mistakes = 0;

            for Sample { value, label } in training_dataset {
                let feature_vector = extract_features(value);

                if self.score(&feature_vector) * label.sign() <= 0.0 {
                    self.learn(&feature_vector, *label);
                    mistakes += 1;
                }
            }

            if mistakes == 0 {
                return Some(epoch);
            }
        }
        None
    }
    fn score(&self, feature_vector: &Vec<f64>) -> f64 {
        let dot: f64 = self
            .weights
            .iter()
            .zip(feature_vector)
            .map(|(weight, feature)| weight * feature)
            .sum();
        dot + self.bias
    }

    fn predict(&self, text: &str) -> Label {
        let feature_vector = &extract_features(text);
        let result = self.score(feature_vector);
        if result > 0.0 {
            Label::Expense
        } else {
            Label::Note
        }
    }

    fn learn(&mut self, feature_vector: &Vec<f64>, label: Label) {
        for (weight, feature) in self.weights.iter_mut().zip(feature_vector) {
            *weight += label.sign() * feature;
        }
        self.bias += label.sign();
    }
}

fn main() {
    let model = &mut Perceptron::new(N_FEATURES);
    let training = load_samples("data/training.csv");
    match model.train(&training, MAX_EPOCHS) {
        Some(epoch) => println!("converged in {epoch} epochs"),
        None => println!("did NOT converge in {MAX_EPOCHS}"),
    }

    for text in ["bakery 8.50", "buy a gift for mom"] {
        let label = model.predict(text);
        println!("{label:<8} {text}");
    }
}
