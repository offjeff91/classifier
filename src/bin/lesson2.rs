use classifier::data::ExpenseNote;
use classifier::model::{Perceptron, Problem};

const MAX_EPOCHS: usize = 20;

fn main() {
    let problem = ExpenseNote;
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
        let feature = &problem.to_features(text);
        let result = model.predict(feature);
        let label = problem.to_label(result);
        println!("{label:<8} {text}");
    }
}
