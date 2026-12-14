fn main() {
    // macOS needs "-undefined dynamic_lookup" for extension modules
    pyo3_build_config::add_extension_module_link_args();
}
