use std::path::PathBuf;

use super::*;

fn cleared(script: &str) -> bool {
    is_read_only(
        script,
        &[PathBuf::from("/workspace/project"), PathBuf::from("/tmp")],
        None,
    )
}

#[test]
fn allows_reads_joined_by_lists_and_pipelines() {
    assert!(cleared("ls -la src"));
    assert!(cleared(
        "cd mirror-agent && grep -rn 'fn main' src 2>/dev/null | head -20"
    ));
    assert!(cleared(
        "git status && git diff --stat; git log --oneline -5"
    ));
    assert!(cleared("git -C project --no-pager show HEAD:README.md"));
    assert!(cleared("find . -name '*.rs' -type f | sort | uniq -c"));
    assert!(cleared("rg -n \"approval_mode\" src 2>&1 | wc -l"));
}

#[test]
fn refuses_programs_outside_the_list() {
    assert!(!cleared("rm -rf build"));
    assert!(!cleared("python3 -c 'print(1)'"));
    assert!(!cleared("awk '{print}' README.md"));
    assert!(!cleared("ls && touch done"));
    assert!(!cleared("./scripts/list.sh"));
    assert!(!cleared("git push origin HEAD"));
    assert!(!cleared("git -c core.pager=less log"));
}

#[test]
fn refuses_options_that_run_or_write() {
    assert!(!cleared("find . -name '*.tmp' -delete"));
    assert!(!cleared("find . -exec cat '{}' ';'"));
    assert!(!cleared("rg --pre ./decode needle"));
    assert!(!cleared("sort -o sorted.txt input.txt"));
    assert!(!cleared("sort --out=sorted.txt input.txt"));
    assert!(!cleared("sort -uo sorted.txt input.txt"));
    assert!(!cleared("uniq input.txt output.txt"));
    assert!(!cleared("git diff --output=patch.diff"));
    assert!(!cleared("git diff --ext-diff"));
    assert!(!cleared("grep -Rn key src"));
    assert!(!cleared("grep --dereference-recursive key src"));
    assert!(!cleared("rg -L key src"));
    assert!(!cleared("rg --follow key src"));
    assert!(!cleared("diff -r before after"));
    assert!(!cleared("find -L . -name notes"));
    assert!(!cleared("git diff --textconv"));
    assert!(!cleared("git grep --textconv needle"));
    assert!(cleared("git diff --no-textconv"));
    assert!(!cleared("git grep -O needle"));
}

#[test]
fn refuses_paths_outside_the_workspace() {
    assert!(!cleared("cat /etc/passwd"));
    assert!(!cleared("cat ../secret"));
    assert!(!cleared("grep -f/etc/patterns src"));
    assert!(!cleared("wc --files0-from=/etc/list"));
    assert!(!cleared("cd .. && cat secret"));
    assert!(!cleared("cd"));
    assert!(!cleared("cd - && ls"));
    assert!(!cleared("git -C /home/user/repo status"));
    assert!(!cleared("cat /workspace/project-other/secret"));
    assert!(!cleared("cat /workspace/project/../../etc/passwd"));
    assert!(!cleared("cat .*/config"));
    assert!(cleared("git log main..HEAD"));
    assert!(cleared("ls missing 2>/dev/null"));
}

#[test]
fn refuses_shell_features_that_hide_what_runs() {
    assert!(!cleared("cat $HOME/.netrc"));
    assert!(!cleared("cat \"$(which python)\""));
    assert!(!cleared("cat `ls`"));
    assert!(!cleared("cat <(ls)"));
    assert!(!cleared("(cat README.md)"));
    assert!(!cleared("cat ~/.ssh/id_ed25519"));
    assert!(!cleared("cat {a,b}.txt"));
    assert!(!cleared("GIT_EXTERNAL_DIFF=./run git diff"));
    assert!(!cleared("export PAGER=./run"));
    assert!(!cleared("for file in a b; do cat $file; done"));
    assert!(!cleared("cat <<EOF\nhello\nEOF"));
}

#[test]
fn refuses_redirects_that_write_files() {
    assert!(!cleared("ls > listing.txt"));
    assert!(!cleared("ls >> listing.txt"));
    assert!(!cleared("ls &> listing.txt"));
    assert!(!cleared("ls >& listing.txt"));
    assert!(!cleared("ls 2> errors.txt"));
    assert!(!cleared("cd src && ls > listing.txt"));
    assert!(!cleared("cat < README.md"));
}

#[test]
fn refuses_scripts_that_do_not_parse() {
    assert!(!cleared("cat 'unterminated"));
    assert!(!cleared(""));
    assert!(!cleared("ls &&"));
}

#[test]
fn allows_absolute_paths_under_a_read_root() {
    assert!(cleared(
        "cd /workspace/project && rg -n needle src/tools | head"
    ));
    assert!(cleared("cat /tmp/pr-packet.json"));
    assert!(cleared("ls /workspace/project/src/*/BUILD.bazel"));
    assert!(cleared("grep -n needle src/*.rs"));
    assert!(!is_read_only("cat /tmp/pr-packet.json", &[], None));
    assert!(!is_read_only("ls /", &[PathBuf::from("/")], None));
}

#[test]
fn allows_only_line_range_sed() {
    assert!(cleared("sed -n '1,80p' src/lib.rs"));
    assert!(cleared("sed -n '120,$p' src/lib.rs"));
    assert!(!cleared("sed -n 120,$p src/lib.rs"));
    assert!(cleared("sed -n 42p src/lib.rs"));
    assert!(!cleared("sed -i 's/a/b/' src/lib.rs"));
    assert!(!cleared("sed -n '1,5w out.txt' src/lib.rs"));
    assert!(!cleared("sed -n '1e ls' src/lib.rs"));
    assert!(!cleared("sed -n 1,5p -i src/lib.rs"));
}

#[cfg(unix)]
#[test]
fn refuses_links_that_leave_the_workspace() {
    let outside = tempfile::tempdir().expect("outside directory");
    std::fs::write(outside.path().join("secret.txt"), "secret").expect("secret");
    let workspace = tempfile::tempdir().expect("workspace");
    let root = std::fs::canonicalize(workspace.path()).expect("canonical workspace");
    std::fs::create_dir_all(root.join("docs/guide")).expect("docs");
    std::fs::write(root.join("docs/guide/readme.md"), "read me").expect("readme");
    std::os::unix::fs::symlink(outside.path(), root.join("link")).expect("directory link");
    std::os::unix::fs::symlink(
        outside.path().join("secret.txt"),
        root.join("docs/notes.txt"),
    )
    .expect("file link");
    std::os::unix::fs::symlink(root.join("docs/guide"), root.join("manual")).expect("inner link");
    let resolved = |script: &str| is_read_only(script, std::slice::from_ref(&root), Some(&root));

    assert!(!resolved("cat link/secret.txt"));
    assert!(!resolved("ls link"));
    assert!(!resolved("cd link && cat secret.txt"));
    assert!(!resolved("cat docs/notes.txt"));
    assert!(!resolved("head -n 5 docs/*.txt"));
    assert!(!resolved("cat l*/secret.txt"));
    assert!(!resolved("grep -f=docs/notes.txt key docs/guide"));

    assert!(resolved("cat docs/guide/readme.md"));
    assert!(resolved("cat manual/readme.md"));
    assert!(resolved("cd docs && cat guide/*.md"));
    assert!(resolved("grep -rn 'read.*me' docs/guide"));
    assert!(resolved("cat docs/missing.txt"));
    assert!(is_read_only(
        "cat link/secret.txt",
        std::slice::from_ref(&root),
        None
    ));
}
