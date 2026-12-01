#[derive(Debug, Clone)]
pub struct Perceptron {
    weights: Vec<f64>,
    bias: f64,
}

impl Perceptron {
    pub fn new(feature_size: usize) -> Self {
        Perceptron {
            weights: vec![0.0; feature_size],
            bias: 0.0,
        }
    }
    pub fn train(
        &mut self,
        features: &[Vec<f64>],
        targets: &[bool],
        max_epochs: usize,
    ) -> Option<usize> {
        assert_eq!(
            features.len(),
            targets.len(),
            "features and targets must have the same length"
        );
        for epoch in 1..=max_epochs {
            let mut mistakes = 0;

            for (x, &positive) in features.iter().zip(targets) {
                let y = if positive { 1.0 } else { -1.0 };

                if self.score(x) * y <= 0.0 {
                    self.learn(x, y);
                    mistakes += 1;
                }
            }
            if mistakes == 0 {
                return Some(epoch);
            }
        }
        None
    }

    pub fn accuracy(&self, features: &[Vec<f64>], targets: &[bool]) -> f64 {
        assert_eq!(
            features.len(),
            targets.len(),
            "features and targets must have the same length"
        );
        let correct = features
            .iter()
            .zip(targets)
            .filter(|&(x, &positive)| self.predict(x) == positive)
            .count();

        correct as f64 / targets.len() as f64
    }

    pub fn score(&self, x: &[f64]) -> f64 {
        assert_eq!(
            x.len(),
            self.weights.len(),
            "feature vector and weights must have the same length"
        );
        let dot: f64 = self
            .weights
            .iter()
            .zip(x)
            .map(|(weight, feature)| weight * feature)
            .sum();
        dot + self.bias
    }

    pub fn predict(&self, x: &[f64]) -> bool {
        self.score(x) > 0.0
    }

    pub fn learn(&mut self, x: &[f64], y: f64) {
        for (weight, feature) in self.weights.iter_mut().zip(x) {
            *weight += y * feature;
        }
        self.bias += y;
    }
}
