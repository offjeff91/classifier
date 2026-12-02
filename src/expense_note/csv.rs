use std::error::Error;
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use super::{Label, Sample, UnknownLabel};

#[derive(Debug, PartialEq)]
pub enum ParseError {
    MissingComma { line: usize },
    UnknownLabel { line: usize, label: String },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            ParseError::MissingComma { line } => write!(f, "line {line}: missing comma"),
            ParseError::UnknownLabel { line, label } => {
                write!(f, "line {line}: unknown label {label:?}")
            }
        }
    }
}

impl Error for ParseError {}

#[derive(Debug)]
pub enum LoadError {
    Io(io::Error),
    Parse(ParseError),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            LoadError::Io(error) => write!(f, "{error}"),
            LoadError::Parse(error) => write!(f, "{error}"),
        }
    }
}

impl Error for LoadError {}

impl From<io::Error> for LoadError {
    fn from(error: io::Error) -> Self {
        LoadError::Io(error)
    }
}

impl From<ParseError> for LoadError {
    fn from(error: ParseError) -> Self {
        LoadError::Parse(error)
    }
}

pub fn load(path: impl AsRef<Path>) -> Result<Vec<Sample>, LoadError> {
    let content = fs::read_to_string(path)?;
    let samples = parse(&content)?;
    Ok(samples)
}

pub fn parse(content: &str) -> Result<Vec<Sample>, ParseError> {
    let mut samples = Vec::new();

    for (index, line) in content.lines().enumerate().skip(1) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        samples.push(parse_line(line, index + 1)?);
    }
    Ok(samples)
}

fn parse_line(line: &str, number: usize) -> Result<Sample, ParseError> {
    let (text, label) = line
        .rsplit_once(',')
        .ok_or(ParseError::MissingComma { line: number })?;

    let label = label
        .trim()
        .parse::<Label>()
        .map_err(|UnknownLabel(label)| ParseError::UnknownLabel {
            line: number,
            label,
        })?;
    Ok(Sample {
        text: text.trim().to_string(),
        label,
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    fn sample(text: &str, label: Label) -> Sample {
        Sample {
            text: text.to_string(),
            label,
        }
    }

    #[test]
    fn parses_lines_after_the_header() {
        let content = "text,label\nuber 23,expense\n\n  call mom , note \n";

        assert_eq!(
            parse(content),
            Ok(vec![
                sample("uber 23", Label::Expense),
                sample("call mom", Label::Note),
            ])
        );
    }

    #[test]
    fn keeps_commas_inside_the_text() {
        let content = "text,label\nflowers 95,52,expense\n";

        assert_eq!(
            parse(content),
            Ok(vec![sample("flowers 95,52", Label::Expense)])
        );
    }

    #[test]
    fn reports_the_line_of_an_unknown_label() {
        let content = "text,label\nuber 23,expense\ncoffee 4,expnse\n";

        assert_eq!(
            parse(content),
            Err(ParseError::UnknownLabel {
                line: 3,
                label: "expnse".to_string()
            })
        );
    }

    #[test]
    fn reports_the_line_of_a_missing_comma() {
        let content = "text,label\nno comma here\n";

        assert_eq!(parse(content), Err(ParseError::MissingComma { line: 2 }));
    }

    #[test]
    fn error_messages_name_the_line() {
        let error = ParseError::UnknownLabel {
            line: 3,
            label: "expnse".to_string(),
        };

        assert_eq!(error.to_string(), "line 3: unknown label \"expnse\"");
    }
    #[test]
    fn a_missing_file_is_an_io_error() {
        let result = load("data/this-file-does-not-exist.csv");

        assert!(matches!(result, Err(LoadError::Io(_))));
    }
}
