//! forma: Unix-composable headless 3D modeling CLI for AI agents.
//!
//! Usage:
//!   forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--json] [--scene] [--out FILE] [--render PNG] [--draw SVG] [file|-]
//!   forma render [--scene] [--no-fs] [--allow-import-dir DIR] [--size 512] [--view quad|front|back|right|left|top|iso] --out preview.png [file|-]
//!   forma draw [--scene] [--no-fs] [--allow-import-dir DIR] --out blueprint.svg [file|-]
//!   forma spec [--dialect pipe|compact] [--topic TOPIC] [--gbnf]
//!   forma version | --version | -V

use forma_core::{LintOptions, Scene, ScoreOptions, Unit};
use forma_lang::{
    eval_script, is_invariant_violation_err, spec_topic, Dialect, SPEC_COMPACT, SPEC_PIPE,
    SPEC_PIPE_GBNF,
};
use std::io::{self, Read};
use std::path::PathBuf;
use std::process;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn print_help() {
    println!(
        "forma {VERSION} — pure-Rust headless 3D polyhedral modeling engine for AI agents\n\
         \n\
         USAGE:\n\
           forma eval [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--critique] [--raw-box] [--json] [--scene] [--out path.(glb|obj|stl|3mf|step|blend)] [--sockets sockets.json] [--bundle DIR] [--lods 0.5,0.25|none] [--render preview.png] [--size 512] [--view quad|front|back|right|left|top|iso|cam:az,el] [--ref concept.(png|jpg)] [--diff diff.png] [--sweep] [--bg-tol 32] [--center] [--draw blueprint.svg] [file|-]\n\
           forma score --ref concept.(png|jpg) [--view iso|auto|cam:az,el] [--sweep] [--diff diff.png] [--bg-tol 32] [--center] [--part NAME] [--json] [--strict|--no-strict] [file|-]\n\
           forma lint [--dialect pipe|compact] [--unit m|cm|mm|um|in|ft] [--strict|--no-strict] [--no-fs] [--allow-import-dir DIR] [--raw-box] [--json] [file|-]\n\
           forma render [--scene] [--no-fs] [--allow-import-dir DIR] [--size 512] [--view quad|front|back|right|left|top|iso|cam:az,el] --out preview.png [file|-]\n\
           forma draw [--scene] [--no-fs] [--allow-import-dir DIR] --out blueprint.svg [file|-]\n\
           forma spec [--dialect pipe|compact] [--topic TOPIC] [--gbnf]\n\
           forma version | --version | -V\n\
           forma --help\n\
         \n\
         EXIT CODES:\n\
           0  Success\n\
           1  Script, I/O, or export error\n\
           2  Invalid CLI usage or flag\n\
           3  Strict manifold/invariant check failed\n\
         \n\
         Reads modeling commands from file or stdin, runs automatic topological invariant checks,\n\
         emits compact spatial/topological diagnostics to stdout, and exports deterministically."
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_help();
        return;
    }

    match args[0].as_str() {
        "version" | "--version" | "-V" => {
            println!("forma {VERSION}");
            return;
        }
        "spec" => {
            let mut dialect = Dialect::Pipe;
            let mut gbnf = false;
            let mut topic: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--dialect" | "-d" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --dialect requires value (pipe|compact)");
                            process::exit(2);
                        }
                        dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                            eprintln!("ERR: {e}");
                            process::exit(2);
                        });
                        i += 2;
                    }
                    "--topic" | "-t" => {
                        if i + 1 >= args.len() {
                            eprintln!("ERR: --topic requires value (deform|curves|uv|remesh|scene)");
                            process::exit(2);
                        }
                        topic = Some(args[i + 1].clone());
                        i += 2;
                    }
                    "--gbnf" => {
                        gbnf = true;
                        i += 1;
                    }
                    arg if arg.starts_with('-') => {
                        eprintln!("ERR: unknown flag '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                    arg if topic.is_none() => {
                        topic = Some(arg.to_string());
                        i += 1;
                    }
                    arg => {
                        eprintln!("ERR: unexpected argument '{arg}' for `forma spec`. Run `forma --help`.");
                        process::exit(2);
                    }
                }
            }
            if let Some(t) = topic {
                match spec_topic(&t) {
                    Ok(s) => println!("{s}"),
                    Err(e) => {
                        eprintln!("ERR: {e}");
                        process::exit(2);
                    }
                }
            } else if gbnf {
                println!("{SPEC_PIPE_GBNF}");
            } else {
                println!(
                    "{}",
                    match dialect {
                        Dialect::Pipe => SPEC_PIPE,
                        Dialect::Compact => SPEC_COMPACT,
                    }
                );
            }
            return;
        }
        "eval" | "score" | "lint" | "render" | "draw" => {}
        other => {
            eprintln!("ERR: unknown subcommand '{other}'. Run `forma --help`.");
            process::exit(2);
        }
    }

    let is_score_cmd = args[0] == "score";
    let is_lint_cmd = args[0] == "lint";
    let is_render_cmd = args[0] == "render";
    let is_draw_cmd = args[0] == "draw";
    let mut dialect = Dialect::Pipe;
    let mut unit: Option<Unit> = None;
    let mut strict = true;
    let mut allow_fs_import = true;
    let mut fs_import_root: Option<PathBuf> = None;
    let mut critique = is_lint_cmd;
    let mut include_raw_box = false;
    let mut as_json = false;
    let mut export_scene = is_score_cmd;
    let mut out_path: Option<PathBuf> = None;
    let mut sockets_path: Option<PathBuf> = None;
    let mut bundle_dir: Option<PathBuf> = None;
    let mut lod_ratios: Vec<f64> = vec![0.5, 0.25];
    let mut render_path: Option<PathBuf> = None;
    let mut draw_path: Option<PathBuf> = None;
    let mut render_size: usize = 512;
    let mut render_view: String = if is_score_cmd { "iso".into() } else { "quad".into() };
    let mut ref_path: Option<PathBuf> = None;
    let mut diff_path: Option<PathBuf> = None;
    let mut score_sweep = false;
    let mut bg_tol: f32 = 32.0;
    let mut align_bottom = true;
    let mut score_part: Option<String> = None;
    let mut in_file: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dialect" | "-d" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --dialect requires value (pipe|compact)");
                    process::exit(2);
                }
                dialect = Dialect::parse_name(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                });
                i += 2;
            }
            "--unit" | "-u" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --unit requires value (m|cm|mm|um|in|ft)");
                    process::exit(2);
                }
                unit = Some(Unit::parse(&args[i + 1]).unwrap_or_else(|e| {
                    eprintln!("ERR: {e}");
                    process::exit(2);
                }));
                i += 2;
            }
            "--out" | "-o" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --out requires path");
                    process::exit(2);
                }
                if is_render_cmd {
                    render_path = Some(PathBuf::from(&args[i + 1]));
                } else if is_draw_cmd {
                    draw_path = Some(PathBuf::from(&args[i + 1]));
                } else {
                    out_path = Some(PathBuf::from(&args[i + 1]));
                }
                i += 2;
            }
            "--render" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --render requires PNG path");
                    process::exit(2);
                }
                render_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--sockets" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --sockets requires JSON path");
                    process::exit(2);
                }
                sockets_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--bundle" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --bundle requires output directory");
                    process::exit(2);
                }
                bundle_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--lods" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --lods requires comma-separated ratios (e.g. 0.5,0.25) or 'none'");
                    process::exit(2);
                }
                let raw = args[i + 1].trim();
                if raw.eq_ignore_ascii_case("none") || raw.is_empty() {
                    lod_ratios.clear();
                } else {
                    lod_ratios = raw
                        .split(',')
                        .map(|s| {
                            s.trim().parse::<f64>().unwrap_or_else(|_| {
                                eprintln!("ERR: invalid LOD ratio '{s}' in --lods");
                                process::exit(2);
                            })
                        })
                        .collect();
                }
                i += 2;
            }
            "--draw" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --draw requires SVG path");
                    process::exit(2);
                }
                draw_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--size" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --size requires pixel integer");
                    process::exit(2);
                }
                render_size = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --size '{}': expected positive integer", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--view" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --view requires value (quad|front|back|right|left|top|iso|auto|cam:az,el)");
                    process::exit(2);
                }
                render_view = args[i + 1].clone();
                i += 2;
            }
            "--ref" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --ref requires reference PNG or JPEG path");
                    process::exit(2);
                }
                ref_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--diff" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --diff requires output PNG path");
                    process::exit(2);
                }
                diff_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--sweep" => {
                score_sweep = true;
                i += 1;
            }
            "--bg-tol" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --bg-tol requires numeric tolerance");
                    process::exit(2);
                }
                bg_tol = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("ERR: invalid --bg-tol '{}': expected number", args[i + 1]);
                    process::exit(2);
                });
                i += 2;
            }
            "--center" => {
                align_bottom = false;
                i += 1;
            }
            "--part" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: --part requires part name");
                    process::exit(2);
                }
                score_part = Some(args[i + 1].clone());
                export_scene = false;
                i += 2;
            }
            "--strict" => {
                strict = true;
                i += 1;
            }
            "--no-strict" => {
                strict = false;
                i += 1;
            }
            "--no-fs" => {
                allow_fs_import = false;
                i += 1;
            }
            "--allow-import-dir" | "--fs-root" => {
                if i + 1 >= args.len() {
                    eprintln!("ERR: {} requires a directory path", args[i]);
                    process::exit(2);
                }
                fs_import_root = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--critique" => {
                critique = true;
                i += 1;
            }
            "--raw-box" => {
                include_raw_box = true;
                i += 1;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            "--scene" => {
                export_scene = true;
                i += 1;
            }
            arg if arg.starts_with('-') && arg != "-" => {
                eprintln!("ERR: unknown flag '{arg}'. Run `forma --help`.");
                process::exit(2);
            }
            arg => {
                if in_file.is_some() {
                    eprintln!("ERR: unexpected extra input file '{arg}' (only one script file is accepted)");
                    process::exit(2);
                }
                in_file = Some(arg.to_string());
                i += 1;
            }
        }
    }

    if is_render_cmd && render_path.is_none() {
        eprintln!("ERR: `forma render` requires `--out preview.png`");
        process::exit(2);
    }
    if is_draw_cmd && draw_path.is_none() {
        eprintln!("ERR: `forma draw` requires `--out blueprint.svg`");
        process::exit(2);
    }
    if is_score_cmd && ref_path.is_none() {
        eprintln!("ERR: `forma score` requires `--ref concept.(png|jpg)`");
        process::exit(2);
    }

    let src = match in_file.as_deref() {
        None | Some("-") => {
            let mut buf = String::new();
            if let Err(e) = io::stdin().read_to_string(&mut buf) {
                eprintln!("ERR: stdin read failed: {e}");
                process::exit(1);
            }
            buf
        }
        Some(path) => match std::fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("ERR: cannot read '{path}': {e}");
                process::exit(1);
            }
        },
    };

    let mut scene = Scene::new();
    scene.strict_manifold = strict;
    scene.allow_fs_import = allow_fs_import;
    scene.fs_import_root = fs_import_root;
    if let Some(u) = unit {
        scene.unit = u;
    }

    match eval_script(&mut scene, dialect, &src) {
        Ok(obs) => {
            if let Some(ref out) = out_path {
                if export_scene {
                    if let Err(e) = scene.export_scene_path(out) {
                        eprintln!("ERR: scene export failed: {e}");
                        process::exit(1);
                    }
                } else if let Err(e) = scene.export(out, None) {
                    eprintln!("ERR: export failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref spath) = sockets_path {
                if let Err(e) = scene.export_sockets_json(spath) {
                    eprintln!("ERR: sockets export failed: {e}");
                    process::exit(1);
                }
            }
            let bundle_report = if let Some(ref bdir) = bundle_dir {
                match scene.export_bundle(bdir, &lod_ratios, render_size) {
                    Ok(rep) => Some(rep),
                    Err(e) => {
                        eprintln!("ERR: bundle export failed: {e}");
                        process::exit(1);
                    }
                }
            } else {
                None
            };
            if let Some(ref png) = render_path {
                let res = if export_scene {
                    scene.render_preview_scene_view(png, render_size, &render_view)
                } else {
                    scene.render_preview_view(png, None, render_size, &render_view)
                };
                if let Err(e) = res {
                    eprintln!("ERR: render failed: {e}");
                    process::exit(1);
                }
            }
            if let Some(ref svg) = draw_path {
                let res = if export_scene {
                    scene.export_blueprint_svg_scene(svg)
                } else {
                    scene.export_blueprint_svg(svg, None)
                };
                if let Err(e) = res {
                    eprintln!("ERR: draw failed: {e}");
                    process::exit(1);
                }
            }
            let score_report = if let Some(ref rpath) = ref_path {
                let score_view = if render_view.eq_ignore_ascii_case("quad") {
                    "iso".to_string()
                } else {
                    render_view.clone()
                };
                let opts = ScoreOptions {
                    view: score_view,
                    sweep: score_sweep,
                    bg_tolerance: bg_tol,
                    align_bottom,
                    diff_out: diff_path.clone(),
                };
                let res = if let Some(ref p) = score_part {
                    scene.score_against_ref(rpath, Some(p.as_str()), &opts)
                } else if export_scene {
                    scene.score_scene_against_ref(rpath, &opts)
                } else {
                    scene.score_against_ref(rpath, None, &opts)
                };
                match res {
                    Ok(rep) => Some(rep),
                    Err(e) => {
                        eprintln!("ERR: score failed: {e}");
                        process::exit(1);
                    }
                }
            } else {
                None
            };
            let lint_report = if critique {
                let mut opts = LintOptions::default();
                opts.include_raw_box = include_raw_box;
                Some(scene.lint(opts))
            } else {
                None
            };
            if is_score_cmd {
                let rep = score_report.unwrap();
                if as_json {
                    println!("{}", serde_json::to_string(&rep).unwrap());
                } else {
                    println!("{}", rep.text);
                }
            } else if is_lint_cmd {
                let rep = lint_report.unwrap();
                if as_json {
                    println!("{}", serde_json::to_string(&rep).unwrap());
                } else {
                    println!("{}", rep.full_text());
                }
            } else if as_json {
                let mut val = serde_json::to_value(&obs).unwrap();
                if let Some(obj) = val.as_object_mut() {
                    if let Some(rep) = lint_report {
                        obj.insert("lint".into(), serde_json::to_value(&rep).unwrap());
                    }
                    if let Some(srep) = score_report {
                        obj.insert("score".into(), serde_json::to_value(&srep).unwrap());
                    }
                    if let Some(brep) = bundle_report {
                        obj.insert("bundle".into(), serde_json::to_value(&brep).unwrap());
                    }
                }
                println!("{}", val);
            } else {
                println!("{}", obs.text);
                if let Some(rep) = lint_report {
                    if let Some(crit) = rep.critique_text() {
                        println!("{crit}");
                    }
                }
                if let Some(srep) = score_report {
                    println!("{}", srep.text);
                }
                if let Some(brep) = bundle_report {
                    println!("{}", brep.text);
                }
            }
            if strict && !obs.ok {
                process::exit(3);
            }
        }
        Err(e) => {
            if as_json {
                println!("{}", serde_json::json!({ "ok": false, "error": e }));
            } else {
                eprintln!("ERR: {e}");
            }
            if strict && is_invariant_violation_err(&e) {
                process::exit(3);
            }
            process::exit(1);
        }
    }
}
