use classifier::data::{Label, Sample, load_samples};
use classifier::features::extract_features;

const MAX_EPOCHS: usize = 20;
const N_FEATURES: usize = 2;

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
    fn accuracy(&self, samples: &[Sample]) -> f64 {
        let correct = samples
            .iter()
            .filter(|sample| self.predict(&sample.value) == sample.label)
            .count();
        correct as f64 / samples.len() as f64
    }

    fn score(&self, feature_vector: &[f64]) -> f64 {
        assert_eq!(
            feature_vector.len(),
            self.weights.len(),
            "feature vector and weights must have the same length"
        );
        let dot: f64 = self
            .weights
            .iter()
            .zip(feature_vector)
            .map(|(weight, feature)| weight * feature)
            .sum();
        dot + self.bias
    }

    fn predict(&self, text: &str) -> Label {
        let feature_vector = extract_features(text);
        let result = self.score(&feature_vector);
        if result > 0.0 {
            Label::Expense
        } else {
            Label::Note
        }
    }

    fn learn(&mut self, feature_vector: &[f64], label: Label) {
        for (weight, feature) in self.weights.iter_mut().zip(feature_vector) {
            *weight += label.sign() * feature;
        }
        self.bias += label.sign();
    }
}

fn main() {
    let mut model = Perceptron::new(N_FEATURES);
    let training = load_samples("data/training.csv");
    match model.train(&training, MAX_EPOCHS) {
        Some(epoch) => println!("converged in {epoch} epochs"),
        None => println!("did NOT converge in {MAX_EPOCHS}"),
    }
    println!(
        "training accuracy: {:.0}%",
        model.accuracy(&training) * 100.0
    );

    for text in ["bakery 8.50", "buy a gift for mom"] {
        let label = model.predict(text);
        println!("{label:<8} {text}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn untrained_model_predicts_note() {
        assert_eq!(Perceptron::new(N_FEATURES).predict("anything"), Label::Note);
    }

    #[test]
    fn learns_a_separate_dataset() {
        let samples = [
            Sample {
                value: "uber 23".to_string(),
                label: Label::Expense,
            },
            Sample {
                value: "call the dentist".to_string(),
                label: Label::Note,
            },
        ];
        let mut model = Perceptron::new(N_FEATURES);

        assert!(model.train(&samples, MAX_EPOCHS).is_some());
        assert_eq!(model.accuracy(&samples), 1.0);
    }

    #[test]
    #[should_panic(expected = "same length")]
    fn score_rejects_wrong_feature_count() {
        Perceptron::new(N_FEATURES).score(&[1.0]);
    }
}
