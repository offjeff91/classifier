check bin:
    cargo fmt --check
    cargo clippy --bin {{bin}} -- -D warnings
    cargo test --bin {{bin}}
    cargo run --bin {{bin}}
