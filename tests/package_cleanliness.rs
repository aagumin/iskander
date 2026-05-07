use std::path::Path;

#[test]
fn workspace_does_not_keep_facade_shim_source_files() {
    let shim_files = [
        "crates/iskander-core/src/backend.rs",
        "crates/iskander-core/src/batch.rs",
        "crates/iskander-core/src/config.rs",
        "crates/iskander-core/src/errors.rs",
        "crates/iskander-core/src/metrics.rs",
        "crates/iskander-core/src/model.rs",
        "crates/iskander-core/src/schema.rs",
        "crates/iskander-core/src/security.rs",
        "crates/iskander-server/src/service.rs",
    ];

    for shim in shim_files {
        assert!(
            !Path::new(shim).exists(),
            "expected cleanup to remove shim source file {shim}"
        );
    }
}

#[test]
fn workspace_does_not_keep_placeholder_client_crate() {
    assert!(
        !Path::new("crates/iskander-client").exists(),
        "expected cleanup to remove placeholder crate crates/iskander-client"
    );

    let cargo_toml = std::fs::read_to_string("Cargo.toml").expect("read root Cargo.toml");
    assert!(
        !cargo_toml.contains("\"crates/iskander-client\""),
        "expected workspace members to stop referencing crates/iskander-client"
    );
}
