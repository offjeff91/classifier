pub fn extract_features(value: &str) -> Vec<f64> {
    let digits = value.chars().filter(|c| c.is_ascii_digit()).count() as f64;
    let words = value.split_whitespace().count() as f64;

    vec![digits, words]
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_digits_and_words() {
        assert_eq!(extract_features("uber 23"), vec![2.0, 2.0]);
    }
}
