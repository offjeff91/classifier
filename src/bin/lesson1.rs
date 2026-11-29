const TEXTS: [&str; 5] = [
    "groceries 45.90",
    "call the dentist",
    "uber 23",
    "idea: learn rust",
    "room 204 tomorrow",
];
fn main() {
    for text in TEXTS {
        let x1 = text.chars().filter(|c| c.is_ascii_digit()).count() as f64;
        let x2 = text.split_whitespace().count() as f64;

        let w1 = 1.0;
        let w2 = -2.0;
        let b = 2.5;
        let y = w1 * x1 + w2 * x2 + b;

        let class = if y > 0.0 { "EXPENSE" } else { "NOTE " };
        println!("{y:>5.1}  {class:<8} {text}");
    }
}
