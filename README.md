# classifier

A text classifier written from scratch in Rust, with no dependencies. It labels short texts as an **expense** or a **note**.

I'm building it to learn Rust and the fundamentals of machine learning at the same time: every part is written by hand, in small steps, so that I understand what each line does.

```
$ cargo run --bin lesson2
converged in 3 epochs
training accuracy: 100%
Expense  bakery 8.50
Note     buy a gift for mom
```

## How it works

Each text becomes a vector of two numbers: how many digits it has and how many words it has. A perceptron learns one weight per feature plus a bias, and classifies by the sign of `w·x + b`. When it gets a training example wrong, it moves the weights toward that example and tries again, until a full pass has no mistakes.

## Layout

| File | What it holds |
|---|---|
| `src/model.rs` | `Perceptron` (train, score, predict, accuracy) and the `Problem` trait. It only knows numbers and booleans. |
| `src/data.rs` | `ExpenseNote`, the one implementation of `Problem`: the labels, the training examples and the feature extraction. |
| `src/bin/lesson2.rs` | A generic `run` function that trains and classifies for any `Problem`. |
| `src/bin/lesson1.rs` | The first step: the same linear model with weights chosen by hand. |

The model does not depend on the problem. `Problem` has an associated `Label` type, so the same training code would work for a different task with different labels.

## Running it

```
cargo run --bin lesson2
cargo test
```

With [just](https://github.com/casey/just) installed, `just check lesson2` runs the formatter check, Clippy with warnings as errors, the tests and the program.

## Status

Done:

- perceptron with hand-made features, trained on six examples
- model separated from the problem behind a trait
- unit tests for the model and for the data

Next:

- a real dataset loaded from a file, split into training and test sets
- bag-of-words features
- logistic regression, then a decision tree and a small neural network

The current training set is tiny and the features are simple, so the 100% above is training accuracy on six examples, not a measure of how well it generalizes. Measuring that properly is the next step.
