//! Embeds the application icon and version names into the Windows binary.
//! Elsewhere `embed-resource` does nothing.

fn main() {
    println!("cargo:rerun-if-changed=heihachi.rc");
    println!("cargo:rerun-if-changed=../assets/icon/heihachi.ico");
    embed_resource::compile("heihachi.rc", embed_resource::NONE)
        .manifest_optional()
        .expect("could not compile heihachi.rc");
}
