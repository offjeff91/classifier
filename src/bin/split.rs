use std::error::Error;
use std::fs::{self, OpenOptions};
use std::io::Write;

use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;

const SOURCE: &str = "data/samples.csv";
const TRAIN: &str = "data/train.csv";
const TEST: &str = "data/test.csv";
const TEST_SIZE: usize = 100;
const SEED: u64 = 42;

fn write_new(path: &str, header: &str, lines: &[&str]) -> Result<(), Box<dyn Error>> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("{path}: {error}"))?;

    writeln!(file, "{header}")?;
    for line in lines {
        writeln!(file, "{line}")?;
    }
    println!("wrote {} lines to {path}", lines.len());
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let content = fs::read_to_string(SOURCE).map_err(|error| format!("{SOURCE}: {error}"))?;
    let mut lines = content.lines();
    let header = lines.next().ok_or("the source file is empty")?;
    let mut lines: Vec<&str> = lines.filter(|line| !line.trim().is_empty()).collect();

    if lines.len() <= TEST_SIZE {
        return Err(format!("need more than {TEST_SIZE} lines, found {}", lines.len()).into());
    }

    let mut rng = StdRng::seed_from_u64(SEED);
    lines.shuffle(&mut rng);
    let (test, train) = lines.split_at(TEST_SIZE);

    write_new(TEST, header, test)?;
    write_new(TRAIN, header, train)?;
    Ok(())
}
