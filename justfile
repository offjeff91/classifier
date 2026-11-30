check bin:
    cargo fmt --check
    cargo clippy --lib --bin {{bin}} -- -D warnings
    cargo test --lib --bin {{bin}}
    cargo run --bin {{bin}}
