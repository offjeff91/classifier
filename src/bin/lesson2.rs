use std::fmt::Display;

use classifier::data::ExpenseNote;
use classifier::model::{Perceptron, Problem};

const MAX_EPOCHS: usize = 20;

fn run<P>(problem: &P, texts: &[&str])
where
    P: Problem,
    P::Label: Display,
{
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

    for text in texts {
        let features = problem.to_features(text);
        let label = problem.to_label(model.predict(&features));
        println!("{label:<8} {text}");
    }
}

fn main() {
    run(&ExpenseNote, &["bakery 8.50", "buy a gift for mom"]);
}
