use classifier::data::{Label, load_samples};
use classifier::features::extract_features;
use classifier::model::Perceptron;

const MAX_EPOCHS: usize = 20;
const N_FEATURES: usize = 2;

fn is_positive(label: Label) -> bool {
    label == Label::Expense
}

fn to_label(positive: bool) -> Label {
    if positive {
        Label::Expense
    } else {
        Label::Note
    }
}

fn main() {
    let samples = load_samples();
    let (features, targets): (Vec<Vec<f64>>, Vec<bool>) = samples
        .iter()
        .map(|sample| (extract_features(&sample.value), is_positive(sample.label)))
        .unzip();

    let mut model = Perceptron::new(N_FEATURES);

    match model.train(&features, &targets, MAX_EPOCHS) {
        Some(epoch) => println!("converged in {epoch} epochs"),
        None => println!("did not converge in {MAX_EPOCHS}"),
    }
    println!(
        "training accuracy: {:.0}%",
        model.accuracy(&features, &targets) * 100.0
    );

    for text in ["bakery 8.50", "buy a gift for mom"] {
        let label = to_label(model.predict(&extract_features(text)));
        println!("{label:<8} {text}");
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn untrained_model_predicts_negative() {
        assert!(!Perceptron::new(N_FEATURES).predict(&[3.0, 1.0]));
    }

    #[test]
    #[should_panic(expected = "weights must have the same length")]
    fn score_rejects_wrong_feature_count() {
        Perceptron::new(N_FEATURES).score(&[1.0]);
    }

    #[test]
    #[should_panic(expected = "targets must have the same length")]
    fn train_rejects_misaligned_targets() {
        let features = [vec![2.0, 2.0], vec![0.0, 3.0]];
        Perceptron::new(N_FEATURES).train(&features, &[true], MAX_EPOCHS);
    }

    #[test]
    fn learns_a_separable_dataset() {
        let features = [vec![2.0, 2.0], vec![0.0, 3.0]];
        let targets = [true, false];
        let mut model = Perceptron::new(N_FEATURES);

        assert!(model.train(&features, &targets, MAX_EPOCHS).is_some());
        assert_eq!(model.accuracy(&features, &targets), 1.0);
    }

    #[test]
    fn label_conversion_round_trips() {
        for label in [Label::Expense, Label::Note] {
            assert_eq!(to_label(is_positive(label)), label);
        }
        assert!(is_positive(Label::Expense));
    }
}
