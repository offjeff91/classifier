use classifier::data::ExpenseNote;
use classifier::model::Perceptron;

const MAX_EPOCHS: usize = 20;

fn main() {
    let problem = ExpenseNote::new();
    let (features, targets) = problem.training();
    let mut model = Perceptron::new(problem.number_of_features());

    match model.train(&features, &targets, MAX_EPOCHS) {
        Some(epoch) => println!("converged in {epoch} epochs"),
        None => println!("did not converge in {MAX_EPOCHS}"),
    }
    println!(
        "training accuracy: {:.0}%",
        model.accuracy(&features, &targets) * 100.0
    );

    for text in ["bakery 8.50", "buy a gift for mom"] {
        let feature = &problem.to_feature(text);
        let result = model.predict(feature);
        let label = problem.to_label(result);
        println!("{label:<8} {text}");
    }
}
// #[cfg(test)]
// mod tests {
//     use super::*;
//
//     #[test]
//     fn untrained_model_predicts_negative() {
//         assert!(!Perceptron::new(N_FEATURES).predict(&[3.0, 1.0]));
//     }
//
//     #[test]
//     #[should_panic(expected = "weights must have the same length")]
//     fn score_rejects_wrong_feature_count() {
//         Perceptron::new(N_FEATURES).score(&[1.0]);
//     }
//
//     #[test]
//     #[should_panic(expected = "targets must have the same length")]
//     fn train_rejects_misaligned_targets() {
//         let features = [vec![2.0, 2.0], vec![0.0, 3.0]];
//         Perceptron::new(N_FEATURES).train(&features, &[true], MAX_EPOCHS);
//     }
//
//     #[test]
//     fn learns_a_separable_dataset() {
//         let features = [vec![2.0, 2.0], vec![0.0, 3.0]];
//         let targets = [true, false];
//         let mut model = Perceptron::new(N_FEATURES);
//
//         assert!(model.train(&features, &targets, MAX_EPOCHS).is_some());
//         assert_eq!(model.accuracy(&features, &targets), 1.0);
//     }
// }
