use std::env;
use std::error::Error;
use std::fmt::Display;

use classifier::expense_note::{self, ExpenseNote, Sample};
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
        "training accuracy: {:.0}% ({} samples)",
        model.accuracy(&features, &targets) * 100.0,
        targets.len()
    );

    let (test_features, test_targets) = problem.test();
    if !test_targets.is_empty() {
        println!(
            "test accuracy:     {:.0}% ({} samples)",
            model.accuracy(&test_features, &test_targets) * 100.0,
            test_targets.len()
        );
    }

    for text in texts {
        let features = problem.to_features(text);
        let label = problem.to_label(model.predict(&features));
        println!("{label:<8} {text}");
    }
}

fn load(path: &str) -> Result<Vec<Sample>, String> {
    expense_note::csv::load(path).map_err(|error| format!("{path}: {error}"))
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();

    let problem = match args.as_slice() {
        [] => ExpenseNote::new(expense_note::memory::load(), Vec::new()),
        [training, test] => ExpenseNote::new(load(training)?, load(test)?),
        _ => return Err("usage: lesson2 [TRAINING_CSV TEST_CSV]".into()),
    };

    run(&problem, &["bakery 8.50", "buy a gift for mom"]);
    Ok(())
}
