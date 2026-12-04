//! Transactional multi-part modeling scene with O(1) copy-on-write snapshots,
//! automatic topological invariant checks, and a compact (~100-token) LLM observation channel.

use crate::boolean::{boolean_op, BoolOp, OverlapCheck};
use crate::export::export_mesh_with_unit;
use crate::invariants::MeshInvariants;
use crate::math::Vec3;
use crate::mesh::PolyMesh;
use crate::ops;
use crate::primitives;
use crate::selector::{EdgeSelector, FaceSelector};
use crate::units::Unit;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SceneError {
    #[error("unknown part '{0}' (existing parts: {1})")]
    UnknownPart(String, String),
    #[error("unknown checkpoint '{0}'{1}")]
    UnknownCheckpoint(String, String),
    #[error("nothing to undo")]
    NothingToUndo,
    #[error("scene has no parts to export")]
    EmptyScene,
    #[error("operation failed: {0}")]
    OpFailed(String),
    #[error("invariant violation on '{part}': {reason} (auto-rolled back)")]
    InvariantViolation { part: String, reason: String },
}

#[derive(Debug)]
struct CachedPart {
    mesh: Arc<PolyMesh>,
    inv: MeshInvariants,
    overlap: OnceLock<OverlapCheck>,
    self_ix: OnceLock<OverlapCheck>,
}

impl CachedPart {
    fn new(
        mesh: Arc<PolyMesh>,
        inv: MeshInvariants,
        overlap: Option<OverlapCheck>,
        self_ix: Option<OverlapCheck>,
    ) -> Self {
        let overlap_cell = OnceLock::new();
        if let Some(ov) = overlap {
            let _ = overlap_cell.set(ov);
        }
        let self_ix_cell = OnceLock::new();
        if let Some(si) = self_ix {
            let _ = self_ix_cell.set(si);
        }
        Self {
            mesh,
            inv,
            overlap: overlap_cell,
            self_ix: self_ix_cell,
        }
    }

    fn overlap_check(&self) -> OverlapCheck {
        *self.overlap.get_or_init(|| {
            if self.inv.components > 1 {
                crate::boolean::check_overlapping_components(&self.mesh)
            } else {
                OverlapCheck::Clear
            }
        })
    }

    fn self_ix_check(&self) -> OverlapCheck {
        *self.self_ix.get_or_init(|| {
            crate::boolean::check_self_intersections(
                &self.mesh,
                crate::boolean::SELF_INTERSECTION_BUDGET,
            )
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SocketDef {
    pub name: String,
    pub position: [f64; 3],
    pub rotation_deg: [f64; 3],
}

#[derive(Debug, Clone)]
struct SceneSnapshot {
    parts: BTreeMap<String, Arc<CachedPart>>,
    scalars: BTreeMap<String, f64>,
    sockets: BTreeMap<String, SocketDef>,
    last_modified: Option<String>,
    op_counter: u32,
    unit: Unit,
}

/// Full transactional savepoint for `eval_script`, isolated from `undo_stack` and `snapshots`
/// so in-script `undo()`, `rollback()`, and `checkpoint()` cannot corrupt error recovery.
#[derive(Debug, Clone)]
pub struct SceneTransaction {
    pre_snapshot: SceneSnapshot,
    pre_revision: u64,
    snapshots: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub ok: bool,
    pub elapsed_ms: f64,
    pub parts: BTreeMap<String, MeshInvariants>,
    pub diff: String,
    pub warnings: Vec<String>,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct Scene {
    parts: BTreeMap<String, Arc<CachedPart>>,
    scalars: BTreeMap<String, f64>,
    sockets: BTreeMap<String, SocketDef>,
    last_modified: Option<String>,
    snapshots: BTreeMap<String, SceneSnapshot>,
    undo_stack: Vec<SceneSnapshot>,
    op_counter: u32,
    revision: u64,
    last_rendered_rev: Option<u64>,
    last_exported_rev: Option<u64>,
    /// Length unit of model coordinates (default metre); declared/converted by unit-aware exporters.
    pub unit: Unit,
    pub strict_manifold: bool,
    pub allow_fs_import: bool,
    pub fs_import_root: Option<std::path::PathBuf>,
    pub max_faces_per_part: usize,
    pub max_statements: usize,
    pub assets: BTreeMap<String, Vec<u8>>,
    pub query_notes: Vec<String>,
    pub eval_warnings: Vec<String>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    pub fn new() -> Self {
        Self {
            parts: BTreeMap::new(),
            scalars: BTreeMap::new(),
            sockets: BTreeMap::new(),
            last_modified: None,
            snapshots: BTreeMap::new(),
            undo_stack: Vec::new(),
            op_counter: 0,
            revision: 0,
            last_rendered_rev: None,
            last_exported_rev: None,
            unit: Unit::default(),
            strict_manifold: false,
            allow_fs_import: true,
            fs_import_root: None,
            max_faces_per_part: 200_000,
            max_statements: 4_096,
            assets: BTreeMap::new(),
            query_notes: Vec::new(),
            eval_warnings: Vec::new(),
        }
    }

    /// Monotonic revision counter bumped whenever scene geometry, units, or rollback/undo state mutates.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Record that the current scene revision has been visually rendered (e.g. PNG preview).
    pub fn mark_rendered(&mut self) {
        self.last_rendered_rev = Some(self.revision);
    }

    /// Record that the current scene revision has been exported (e.g. GLB/STEP/3MF/STL/OBJ/SVG/BLEND).
    pub fn mark_exported(&mut self) {
        self.last_exported_rev = Some(self.revision);
    }

    /// Revision number of the most recent recorded render, if any.
    pub fn last_rendered_revision(&self) -> Option<u64> {
        self.last_rendered_rev
    }

    /// Revision number of the most recent recorded export, if any.
    pub fn last_exported_revision(&self) -> Option<u64> {
        self.last_exported_rev
    }

    /// True if a render was previously recorded and the scene has mutated since then.
    pub fn is_stale_since_render(&self) -> bool {
        self.last_rendered_rev.is_some_and(|r| r < self.revision)
    }

    /// True if an export was previously recorded and the scene has mutated since then.
    pub fn is_stale_since_export(&self) -> bool {
        self.last_exported_rev.is_some_and(|r| r < self.revision)
    }

    /// Compact verification/export freshness summary for agents and supervising Watchers.
    /// When `only_if_stale` is true, returns `None` unless the scene mutated after a prior render or export.
    pub fn sync_status(&self, only_if_stale: bool) -> Option<String> {
        let stale_r = self.is_stale_since_render();
        let stale_e = self.is_stale_since_export();
        if only_if_stale && !stale_r && !stale_e {
            return None;
        }
        let fmt_slot = |label: &str, rev: Option<u64>| match rev {
            None => format!("{label}=none"),
            Some(r) if r == self.revision => format!("{label}=r{r}(ok)"),
            Some(r) => format!("{label}=r{r}(stale)"),
        };
        Some(format!(
            "sync: rev=r{} {} {}",
            self.revision,
            fmt_slot("render", self.last_rendered_rev),
            fmt_slot("export", self.last_exported_rev),
        ))
    }

    /// Persist a scalar variable on the scene (participates in transactional checkpoints, rollbacks, and undo).
    pub fn set_scalar(&mut self, name: impl Into<String>, val: f64) {
        self.scalars.insert(name.into(), val);
    }

    /// Look up a persisted scalar variable on the scene.
    pub fn get_scalar(&self, name: &str) -> Option<f64> {
        self.scalars.get(name).copied()
    }

    /// Borrow all persisted scalar variables on the scene.
    pub fn scalars(&self) -> &BTreeMap<String, f64> {
        &self.scalars
    }

    /// Remove all persisted scalar variables from the scene.
    pub fn clear_scalars(&mut self) {
        self.scalars.clear();
    }

    pub fn add_socket(
        &mut self,
        name: impl Into<String>,
        position: Vec3,
        rotation_deg: Vec3,
    ) -> Result<(), SceneError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(SceneError::OpFailed("socket name cannot be empty".into()));
        }
        if !position.x.is_finite()
            || !position.y.is_finite()
            || !position.z.is_finite()
            || !rotation_deg.x.is_finite()
            || !rotation_deg.y.is_finite()
            || !rotation_deg.z.is_finite()
        {
            return Err(SceneError::OpFailed(format!(
                "socket '{name}' requires finite position and rotation"
            )));
        }
        self.sockets.insert(
            name.clone(),
            SocketDef {
                name,
                position: [position.x, position.y, position.z],
                rotation_deg: [rotation_deg.x, rotation_deg.y, rotation_deg.z],
            },
        );
        self.revision += 1;
        Ok(())
    }

    pub fn remove_socket(&mut self, name: &str) -> bool {
        let removed = self.sockets.remove(name).is_some();
        if removed {
            self.revision += 1;
        }
        removed
    }

    pub fn sockets(&self) -> &BTreeMap<String, SocketDef> {
        &self.sockets
    }

    pub(crate) fn part_entries(&self) -> Vec<(&str, &Arc<PolyMesh>, &MeshInvariants)> {
        self.parts
            .iter()
            .map(|(n, e)| (n.as_str(), &e.mesh, &e.inv))
            .collect()
    }

    pub fn sockets_json_string(&self) -> Result<String, SceneError> {
        crate::bundle::sockets_json_string(self).map_err(SceneError::OpFailed)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_sockets_json(&self, path: &Path) -> Result<usize, SceneError> {
        crate::bundle::export_sockets_json(self, path).map_err(SceneError::OpFailed)
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_bundle(
        &self,
        dir: &Path,
        lod_ratios: &[f64],
        render_size: usize,
    ) -> Result<crate::bundle::BundleReport, SceneError> {
        crate::bundle::export_unreal_bundle(self, dir, lod_ratios, render_size)
            .map_err(SceneError::OpFailed)
    }

    /// Attach an in-memory binary asset (e.g. `.glb`, `.obj`, `.stl`) for zero-disk `load("name")` in servers/WASM.
    pub fn insert_asset(&mut self, name: impl Into<String>, bytes: Vec<u8>) {
        let key = name.into();
        if !self.assets.contains_key(&key) && self.assets.len() >= 32 {
            if let Some(first) = self.assets.keys().next().cloned() {
                self.assets.remove(&first);
            }
        }
        self.assets.insert(key, bytes);
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk,
    /// with an optional explicit `yup` override for `.glb` imports.
    pub fn load_asset_mesh_with_opts(&self, path_or_key: &str, yup: Option<bool>) -> Result<PolyMesh, String> {
        let ext = Path::new(path_or_key).extension().and_then(|s| s.to_str());
        let mut mesh = if let Some(bytes) = self.assets.get(path_or_key) {
            crate::import::import_mesh_bytes_with_opts(bytes, ext.unwrap_or("glb"), yup)?
        } else if !self.allow_fs_import {
            return Err(format!(
                "filesystem import disabled in sandboxed mode; upload '{path_or_key}' in request assets"
            ));
        } else {
            let target_path = Path::new(path_or_key);
            if let Some(ref root) = self.fs_import_root {
                let canon_root = std::fs::canonicalize(root).map_err(|e| {
                    format!(
                        "invalid filesystem import root '{}': {e}",
                        root.display()
                    )
                })?;
                let canon_file = std::fs::canonicalize(target_path)
                    .map_err(|e| format!("cannot resolve import path '{path_or_key}': {e}"))?;
                if !canon_file.starts_with(&canon_root) {
                    return Err(format!(
                        "filesystem import path '{path_or_key}' escapes allowed directory '{}'",
                        root.display()
                    ));
                }
                crate::import::import_mesh_with_opts(&canon_file, yup)?
            } else {
                crate::import::import_mesh_with_opts(target_path, yup)?
            }
        };
        // glTF positions are always metres (and `.glb` export scales to
        // metres), so convert them back to the scene unit. `.obj`/`.stl`
        // carry no unit and are read as model units, matching their export.
        let is_glb = ext.map_or(self.assets.contains_key(path_or_key), |e| e.eq_ignore_ascii_case("glb"));
        let k = self.unit.meters_per_unit();
        if is_glb && k != 1.0 {
            let s = 1.0 / k;
            mesh.scale(Vec3::new(s, s, s));
        }
        Ok(mesh)
    }

    /// Load a mesh from attached in-memory assets or (if `allow_fs_import`) from disk.
    pub fn load_asset_mesh(&self, path_or_key: &str) -> Result<PolyMesh, String> {
        self.load_asset_mesh_with_opts(path_or_key, None)
    }

    pub fn push_note(&mut self, note: impl Into<String>) {
        self.query_notes.push(note.into());
    }

    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.query_notes)
    }

    pub fn push_warning(&mut self, warn: impl Into<String>) {
        self.eval_warnings.push(warn.into());
    }

    pub fn take_warnings(&mut self) -> Vec<String> {
        std::mem::take(&mut self.eval_warnings)
    }

    pub fn clearance(&self, a: &str, b: &str) -> Result<crate::spatial::ClearanceReport, SceneError> {
        let ma = self.get_part(a)?;
        let mb = self.get_part(b)?;
        Ok(crate::spatial::clearance(ma, mb))
    }

    pub fn section_z(&self, part: &str, z: f64) -> Result<crate::spatial::SectionReport, SceneError> {
        let m = self.get_part(part)?;
        Ok(crate::spatial::section_z(m, z))
    }

    pub fn render_preview(&self, path: &Path, part_opt: Option<&str>, size: usize) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_quad_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    pub fn render_preview_view(
        &self,
        path: &Path,
        part_opt: Option<&str>,
        size: usize,
        view: &str,
    ) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a 2x2 studio quad preview PNG of ALL named parts in the scene combined.
    pub fn render_preview_scene(&self, path: &Path, size: usize) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_quad_png(&mesh, path, size).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of ALL named parts in the scene combined.
    pub fn render_preview_scene_view(&self, path: &Path, size: usize, view: &str) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_view_png(&mesh, path, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of a single part (or last modified part) to PNG bytes.
    pub fn render_preview_view_bytes(
        &self,
        part_opt: Option<&str>,
        size: usize,
        view: &str,
    ) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::render::render_view_png_bytes(&mesh, size, view).map_err(SceneError::OpFailed)
    }

    /// Render a 2x2 studio quad preview PNG of ALL named parts in the scene directly to in-memory bytes.
    pub fn render_preview_scene_bytes(&self, size: usize) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_quad_png_bytes(&mesh, size).map_err(SceneError::OpFailed)
    }

    /// Render a named view (`quad|front|back|right|left|top|iso`) of ALL named parts in the scene to PNG bytes.
    pub fn render_preview_scene_view_bytes(&self, size: usize, view: &str) -> Result<Vec<u8>, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_view_png_bytes(&mesh, size, view).map_err(SceneError::OpFailed)
    }

    #[cfg(feature = "ref-images")]
    pub fn score_against_ref(
        &self,
        ref_path: &Path,
        part_opt: Option<&str>,
        opts: &crate::score::ScoreOptions,
    ) -> Result<crate::score::ScoreReport, SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        crate::score::score_mesh_against_ref(&mesh, ref_path, opts).map_err(SceneError::OpFailed)
    }

    #[cfg(feature = "ref-images")]
    pub fn score_scene_against_ref(
        &self,
        ref_path: &Path,
        opts: &crate::score::ScoreOptions,
    ) -> Result<crate::score::ScoreReport, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::score::score_mesh_against_ref(&mesh, ref_path, opts).map_err(SceneError::OpFailed)
    }

    pub fn export_blueprint_svg(&self, path: &Path, part_opt: Option<&str>) -> Result<(), SceneError> {
        let mesh = self.merged_mesh(part_opt)?;
        let title = part_opt.or_else(|| self.last_part_name()).unwrap_or("forma_part");
        crate::render::write_blueprint_svg_with_unit(&mesh, title, path, self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Export a 1200x900 engineering SVG blueprint of ALL named parts in the scene combined.
    pub fn export_blueprint_svg_scene(&self, path: &Path) -> Result<(), SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::write_blueprint_svg_with_unit(&mesh, "forma_scene", path, self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Render a 1200x900 engineering SVG blueprint of ALL named parts in the scene as a String.
    pub fn export_blueprint_svg_scene_string(&self) -> Result<String, SceneError> {
        let mesh = self.merged_scene_mesh()?;
        crate::render::render_blueprint_svg_string_with_unit(&mesh, "forma_scene", self.unit)
            .map_err(SceneError::OpFailed)
    }

    /// Export `mesh` (typically from [`Scene::merged_mesh`]) to in-memory bytes by extension,
    /// using this scene's model unit.
    pub fn export_mesh_bytes(&self, mesh: &PolyMesh, ext: &str) -> Result<Vec<u8>, String> {
        crate::export::export_mesh_bytes_with_unit(mesh, ext, self.unit)
    }

    /// Export ALL named scene parts as separate glTF 2.0 nodes (with shared `Arc<PolyMesh>` instancing).
    pub fn export_scene_glb_bytes(&self, yup: bool) -> Result<Vec<u8>, SceneError> {
        let nodes: Vec<(&str, &Arc<PolyMesh>, [f64; 3])> = self
            .parts
            .iter()
            .map(|(name, entry)| (name.as_str(), &entry.mesh, [0.0, 0.0, 0.0]))
            .collect();
        crate::export::write_scene_glb_bytes_with_unit(&nodes, yup, self.unit).map_err(SceneError::OpFailed)
    }

    /// Export all named scene parts as a multi-node `.glb` or `.blend` scene file.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn export_scene_path(&self, path: &Path) -> Result<usize, SceneError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        let bytes = self.export_scene_glb_bytes(true)?;
        match ext.as_str() {
            "glb" => {
                std::fs::write(path, &bytes).map_err(|e| SceneError::OpFailed(e.to_string()))?;
                Ok(bytes.len())
            }
            "blend" => {
                crate::export::write_blend_from_glb_bytes(&bytes, path)
                    .map_err(SceneError::OpFailed)?;
                let len = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
                Ok(len)
            }
            _ => Err(SceneError::OpFailed(format!(
                "multi-node scene export requires .glb or .blend (got '.{ext}')"
            ))),
        }
    }

    pub fn part_names(&self) -> Vec<String> {
        self.parts.keys().cloned().collect()
    }

    fn part_list_str(&self) -> String {
        if self.parts.is_empty() {
            "none".into()
        } else {
            self.part_names().join(", ")
        }
    }

    pub fn get_part(&self, name: &str) -> Result<&Arc<PolyMesh>, SceneError> {
        self.parts
            .get(name)
            .map(|entry| &entry.mesh)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    /// Return cached `MeshInvariants` for a named part without recomputing.
    pub fn get_invariants(&self, name: &str) -> Result<&MeshInvariants, SceneError> {
        self.parts
            .get(name)
            .map(|entry| &entry.inv)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    /// Snapshot cached `MeshInvariants` for all named parts without recomputing.
    pub fn invariants_map(&self) -> BTreeMap<String, MeshInvariants> {
        self.parts
            .iter()
            .map(|(name, entry)| (name.clone(), entry.inv.clone()))
            .collect()
    }

    fn capture_snapshot(&self) -> SceneSnapshot {
        SceneSnapshot {
            parts: self.parts.clone(),
            scalars: self.scalars.clone(),
            sockets: self.sockets.clone(),
            last_modified: self.last_modified.clone(),
            op_counter: self.op_counter,
            unit: self.unit,
        }
    }

    pub fn begin_transaction(&self) -> SceneTransaction {
        SceneTransaction {
            pre_snapshot: self.capture_snapshot(),
            pre_revision: self.revision,
            snapshots: self.snapshots.clone(),
            undo_stack: self.undo_stack.clone(),
        }
    }

    pub fn commit_transaction(&mut self, tx: SceneTransaction) {
        if self.revision > tx.pre_revision || self.unit != tx.pre_snapshot.unit {
            self.revision = tx.pre_revision + 1;
        }
        // Push the pre-eval snapshot onto undo_stack unless the script already shrank undo_stack
        // (e.g. standalone `eval("undo()")`), in which case preserve the user's explicit undo.
        if self.undo_stack.len() >= tx.undo_stack.len() {
            self.undo_stack.push(tx.pre_snapshot);
            if self.undo_stack.len() > 64 {
                self.undo_stack.remove(0);
            }
        }
    }

    pub fn abort_transaction(&mut self, tx: SceneTransaction) {
        self.parts = tx.pre_snapshot.parts;
        self.scalars = tx.pre_snapshot.scalars;
        self.sockets = tx.pre_snapshot.sockets;
        self.last_modified = tx.pre_snapshot.last_modified;
        self.op_counter = tx.pre_snapshot.op_counter;
        self.revision = tx.pre_revision;
        self.unit = tx.pre_snapshot.unit;
        self.snapshots = tx.snapshots;
        self.undo_stack = tx.undo_stack;
        self.query_notes.clear();
        self.eval_warnings.clear();
    }

    pub fn push_undo(&mut self) {
        let snap = self.capture_snapshot();
        self.undo_stack.push(snap);
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
    }

    pub fn checkpoint(&mut self, name: &str) {
        if !self.snapshots.contains_key(name) && self.snapshots.len() >= 64 {
            if let Some(oldest) = self.snapshots.keys().next().cloned() {
                self.snapshots.remove(&oldest);
            }
        }
        let snap = self.capture_snapshot();
        self.snapshots.insert(name.to_string(), snap);
    }

    pub fn rollback(&mut self, name: &str) -> Result<(), SceneError> {
        let snap = self.snapshots.get(name).cloned().ok_or_else(|| {
            let avail = if self.snapshots.is_empty() {
                String::new()
            } else {
                let names: Vec<&str> = self.snapshots.keys().map(String::as_str).collect();
                format!(" (existing checkpoints: {})", names.join(", "))
            };
            SceneError::UnknownCheckpoint(name.to_string(), avail)
        })?;
        self.push_undo();
        self.parts = snap.parts;
        self.scalars = snap.scalars;
        self.sockets = snap.sockets;
        self.last_modified = snap.last_modified;
        self.op_counter = snap.op_counter;
        self.revision += 1;
        self.unit = snap.unit;
        self.query_notes.clear();
        self.eval_warnings.clear();
        Ok(())
    }

    pub fn undo(&mut self) -> Result<(), SceneError> {
        let snap = self.undo_stack.pop().ok_or(SceneError::NothingToUndo)?;
        self.parts = snap.parts;
        self.scalars = snap.scalars;
        self.sockets = snap.sockets;
        self.last_modified = snap.last_modified;
        self.op_counter = snap.op_counter;
        self.revision += 1;
        self.unit = snap.unit;
        self.query_notes.clear();
        self.eval_warnings.clear();
        Ok(())
    }

    pub fn next_op(&mut self) -> u32 {
        self.op_counter += 1;
        self.op_counter
    }

    pub fn set_part(&mut self, name: impl Into<String>, mut mesh: PolyMesh) -> Result<MeshInvariants, SceneError> {
        let name = name.into();
        if self.max_faces_per_part > 0 && mesh.faces.len() > self.max_faces_per_part {
            return Err(SceneError::OpFailed(format!(
                "part '{name}' has {} faces, exceeding safety budget ({})",
                mesh.faces.len(),
                self.max_faces_per_part
            )));
        }
        let mut inv = MeshInvariants::compute(&mesh);
        if inv.boundary_edges == 0 && inv.signed_volume < 0.0 {
            mesh.flip_winding();
            inv = MeshInvariants::compute(&mesh);
        }
        let mut cached_overlap = if inv.components <= 1 {
            Some(OverlapCheck::Clear)
        } else {
            None
        };
        let mut cached_self_ix = None;
        if self.strict_manifold {
            if mesh.faces.is_empty() {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: "empty result: no geometry is left (for cut/intersect the tool contains the part, the operands do not overlap, or what remains is thinner than the boolean tolerance)".into(),
                });
            }
            if !inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.nan_verts > 0 {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "non-manifold result (WT={}, CW={}, NM={}, B={}, NaN={})",
                        inv.watertight,
                        inv.consistent_winding,
                        inv.non_manifold_edges,
                        inv.boundary_edges,
                        inv.nan_verts
                    ),
                });
            }
            if inv.has_negligible_volume() {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "zero or negligible volume solid (vol={:.3e}, vol/area^1.5={:.1e}, minimum {:.0e})",
                        inv.signed_volume,
                        inv.compactness(),
                        crate::invariants::MIN_COMPACTNESS
                    ),
                });
            }
            let overlap = if inv.components > 1 {
                crate::boolean::check_overlapping_components(&mesh)
            } else {
                OverlapCheck::Clear
            };
            if overlap == OverlapCheck::Overlap {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "overlapping/self-intersecting multi-shell mesh ({} components overlap; use union=true or separate instances)",
                        inv.components
                    ),
                });
            }
            if overlap == OverlapCheck::Unverified {
                return Err(SceneError::InvariantViolation {
                    part: name,
                    reason: format!(
                        "shell overlap check exceeded its work budget ({} shells too densely interleaved to verify; union or split the part, or run without --strict)",
                        inv.components
                    ),
                });
            }
            cached_overlap = Some(overlap);
            match crate::boolean::check_self_intersections(&mesh, crate::boolean::SELF_INTERSECTION_BUDGET) {
                OverlapCheck::Clear => {
                    cached_self_ix = Some(OverlapCheck::Clear);
                }
                OverlapCheck::Overlap => {
                    return Err(SceneError::InvariantViolation {
                        part: name,
                        reason: "self-intersecting surface (faces of one shell pass through each other)".into(),
                    });
                }
                OverlapCheck::Unverified => {
                    return Err(SceneError::InvariantViolation {
                        part: name,
                        reason: "self-intersection check exceeded its work budget (mesh too dense to verify; simplify or run without --strict)".into(),
                    });
                }
            }
        }
        self.last_modified = Some(name.clone());
        self.scalars.remove(&name);
        let entry = Arc::new(CachedPart::new(
            Arc::new(mesh),
            inv.clone(),
            cached_overlap,
            cached_self_ix,
        ));
        self.parts.insert(name, entry);
        self.revision += 1;
        Ok(inv)
    }

    pub fn last_part_name(&self) -> Option<&str> {
        self.last_modified.as_deref().filter(|n| self.parts.contains_key(*n))
    }

    pub fn remove_part(&mut self, name: &str) -> Result<(), SceneError> {
        self.parts
            .remove(name)
            .map(|_| {
                if self.last_modified.as_deref() == Some(name) {
                    self.last_modified = self.parts.keys().next_back().cloned();
                }
                self.revision += 1;
            })
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))
    }

    // --- High-level modeling commands ---

    pub fn add_box(&mut self, name: &str, sx: f64, sy: f64, sz: f64, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !sx.is_finite() || !sy.is_finite() || !sz.is_finite() || sx <= 1e-9 || sy <= 1e-9 || sz <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "box requires positive dimensions (sx={sx}, sy={sy}, sz={sz})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_box(sx, sy, sz, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cyl(&mut self, name: &str, r: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "cyl requires positive radius and height (r={r}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cylinder(r, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_cone(&mut self, name: &str, r_bot: f64, r_top: f64, h: f64, segs: usize, at: Vec3, axis: char) -> Result<MeshInvariants, SceneError> {
        if !h.is_finite() || h <= 1e-9 || !r_bot.is_finite() || !r_top.is_finite() || r_bot < 0.0 || r_top < 0.0 || r_bot.max(r_top) <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "cone requires positive height and at least one positive radius (r0={r_bot}, r1={r_top}, h={h})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_cone(r_bot, r_top, h, segs, op);
        match axis.to_ascii_lowercase() {
            'x' => m.rotate_deg(0.0, 90.0, 0.0),
            'y' => m.rotate_deg(90.0, 0.0, 0.0),
            _ => {}
        }
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_sphere(&mut self, name: &str, r: f64, u: usize, v: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !r.is_finite() || r <= 1e-9 {
            return Err(SceneError::OpFailed(format!("sphere requires positive radius (r={r})")));
        }
        let op = self.next_op();
        let mut m = primitives::make_sphere(r, u, v, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_torus(&mut self, name: &str, major: f64, minor: f64, maj_s: usize, min_s: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        if !major.is_finite() || !minor.is_finite() || major <= 1e-9 || minor <= 1e-9 {
            return Err(SceneError::OpFailed(format!(
                "torus requires positive major and minor radii (R={major}, r={minor})"
            )));
        }
        let op = self.next_op();
        let mut m = primitives::make_torus(major, minor, maj_s, min_s, op);
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_revolve(&mut self, name: &str, profile: &[(f64, f64)], segs: usize, at: Vec3) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let mut m = primitives::make_revolve(profile, segs, op).map_err(SceneError::OpFailed)?;
        m.translate(at);
        self.set_part(name, m)
    }

    pub fn add_arc_tube(
        &mut self,
        name: &str,
        center: Vec3,
        rx: f64,
        rz: f64,
        start_deg: f64,
        end_deg: f64,
        tube_r: f64,
        arc_segs: usize,
        ring_segs: usize,
    ) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_arc_tube(center, rx, rz, start_deg, end_deg, tube_r, arc_segs, ring_segs, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_tube(&mut self, name: &str, pts: &[Vec3], r: f64, ring_segs: usize, closed: bool) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_tube(pts, r, ring_segs, closed, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn add_extrude_2d(&mut self, name: &str, pts: &[(f64, f64)], z0: f64, z1: f64) -> Result<MeshInvariants, SceneError> {
        let op = self.next_op();
        let m = primitives::make_extrude_2d(pts, z0, z1, op).map_err(SceneError::OpFailed)?;
        self.set_part(name, m)
    }

    pub fn boolean_parts(&mut self, target: &str, other: &str, op_kind: BoolOp, keep_other: bool) -> Result<MeshInvariants, SceneError> {
        let a = Arc::clone(self.get_part(target)?);
        let b = Arc::clone(self.get_part(other)?);
        let op = self.next_op();
        let res = boolean_op(&a, &b, op_kind, Some(other), op).map_err(SceneError::OpFailed)?;
        let inv = self.set_part(target, res)?;
        if !keep_other && target != other {
            self.parts.remove(other);
        }
        Ok(inv)
    }

    pub fn extrude(&mut self, target: &str, sel: &FaceSelector, dist: f64, dir: Option<Vec3>) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::extrude_faces(&m, sel, dist, dir, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn inset(&mut self, target: &str, sel: &FaceSelector, amount: f64, depth: f64) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::inset_faces(&m, sel, amount, depth, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn bevel(&mut self, target: &str, sel: &EdgeSelector, width: f64, segments: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let (res, warn) = ops::bevel_edges_with_warning(&m, sel, width, segments, op).map_err(SceneError::OpFailed)?;
        if let Some(msg) = warn {
            self.push_warning(msg);
        }
        self.set_part(target, res)
    }

    pub fn subsurf(&mut self, target: &str, levels: usize) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        if levels > 4 {
            self.push_warning(format!(
                "subsurf: levels={levels} clamped to 4 (supported range 0..=4)"
            ));
        }
        let res = ops::subsurf_catmull_clark(&m, levels, op);
        self.set_part(target, res)
    }

    pub fn shell(&mut self, target: &str, thickness: f64, open_top: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::shell_solid(&m, thickness, open_top, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn transform(&mut self, target: &str, translate: Vec3, rotate_deg: Vec3, scale: Vec3) -> Result<MeshInvariants, SceneError> {
        if !scale.x.is_finite() || !scale.y.is_finite() || !scale.z.is_finite()
            || scale.x.abs() <= 1e-9 || scale.y.abs() <= 1e-9 || scale.z.abs() <= 1e-9
        {
            return Err(SceneError::OpFailed(format!(
                "scale requires non-zero finite axes (sx={}, sy={}, sz={})",
                scale.x, scale.y, scale.z
            )));
        }
        let mut m = (**self.get_part(target)?).clone();
        if (scale.x - 1.0).abs() > 1e-12 || (scale.y - 1.0).abs() > 1e-12 || (scale.z - 1.0).abs() > 1e-12 {
            m.scale(scale);
        }
        if rotate_deg.len_sq() > 1e-12 {
            m.rotate_deg(rotate_deg.x, rotate_deg.y, rotate_deg.z);
        }
        if translate.len_sq() > 1e-12 {
            m.translate(translate);
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` resting on `z = z_val` (min_z aligned).
    pub fn align_bottom_z(&mut self, target: &str, z_val: f64) -> Result<MeshInvariants, SceneError> {
        let mut m = (**self.get_part(target)?).clone();
        let bb = m.aabb();
        if bb.is_valid() {
            m.translate(Vec3::new(0.0, 0.0, z_val - bb.min.z));
        }
        self.set_part(target, m)
    }

    /// Relational placement: place `target` directly on top of `base` (flush in Z).
    pub fn place_on(&mut self, target: &str, base: &str) -> Result<MeshInvariants, SceneError> {
        let base_bb = self.get_part(base)?.aabb();
        self.align_bottom_z(target, base_bb.max.z)
    }

    pub fn mirror(&mut self, target: &str, axis: char, union_with_orig: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::mirror_mesh(&m, axis, union_with_orig, op).map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn array_linear(&mut self, target: &str, count: usize, step: Vec3, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_linear_bounded(&m, count, step, union_all, self.max_faces_per_part, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    pub fn array_radial(&mut self, target: &str, count: usize, union_all: bool) -> Result<MeshInvariants, SceneError> {
        let m = Arc::clone(self.get_part(target)?);
        let op = self.next_op();
        let res = ops::array_radial_ex_bounded(&m, count, 0.0, 'z', union_all, self.max_faces_per_part, op)
            .map_err(SceneError::OpFailed)?;
        self.set_part(target, res)
    }

    /// Combine ALL named scene parts into a single `PolyMesh`, preserving every part's materials and colors.
    pub fn merged_scene_mesh(&self) -> Result<PolyMesh, SceneError> {
        if self.parts.is_empty() {
            return Err(SceneError::EmptyScene);
        }
        let mut iter = self.parts.values();
        let mut out = (*iter.next().unwrap().mesh).clone();
        for p in iter {
            out.append_mesh(&p.mesh);
        }
        Ok(out)
    }

    /// Return the requested part, or the last modified part (avoiding exporting leaked temp operands).
    pub fn merged_mesh(&self, part_opt: Option<&str>) -> Result<PolyMesh, SceneError> {
        if let Some(p) = part_opt {
            return Ok((**self.get_part(p)?).clone());
        }
        if let Some(last) = self.last_part_name() {
            return Ok((*self.parts.get(last).unwrap().mesh).clone());
        }
        self.merged_scene_mesh()
    }

    pub fn export(&self, path: &Path, part_opt: Option<&str>) -> Result<MeshInvariants, SceneError> {
        if let Some(p) = part_opt {
            let entry = self
                .parts
                .get(p)
                .ok_or_else(|| SceneError::UnknownPart(p.to_string(), self.part_list_str()))?;
            export_mesh_with_unit(&entry.mesh, path, self.unit).map_err(SceneError::OpFailed)?;
            return Ok(entry.inv.clone());
        }
        if let Some(last) = self.last_part_name() {
            let entry = self.parts.get(last).unwrap();
            export_mesh_with_unit(&entry.mesh, path, self.unit).map_err(SceneError::OpFailed)?;
            return Ok(entry.inv.clone());
        }
        let mesh = self.merged_scene_mesh()?;
        export_mesh_with_unit(&mesh, path, self.unit).map_err(SceneError::OpFailed)?;
        Ok(MeshInvariants::compute(&mesh))
    }

    /// Build a compact (~80-150 token) spatial & topological observation of the scene.
    pub fn observe(&self, elapsed_ms: f64, prev: Option<&BTreeMap<String, MeshInvariants>>) -> Observation {
        let mut invs = BTreeMap::new();
        let mut warnings = self.eval_warnings.clone();
        let mut lines = vec![String::new()];

        let mut all_manifold = true;
        let collapse_unchanged = prev.is_some() && self.parts.len() > 2;
        let mut unchanged_names: Vec<&str> = Vec::new();
        for (name, entry) in &self.parts {
            let inv = &entry.inv;
            let mut part_has_issue = false;
            if !inv.watertight || !inv.consistent_winding || inv.non_manifold_edges > 0 || inv.nan_verts > 0 || inv.has_negligible_volume() {
                all_manifold = false;
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}' invalid solid (WT={} CW={} NM={} B={} vol={:.3e})",
                    inv.watertight, inv.consistent_winding, inv.non_manifold_edges, inv.boundary_edges, inv.volume
                ));
            }
            let overlap = entry.overlap_check();
            if overlap == OverlapCheck::Overlap {
                all_manifold = false;
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}' has overlapping/self-intersecting shells ({} components; use union=true)",
                    inv.components
                ));
            }
            if overlap == OverlapCheck::Unverified {
                part_has_issue = true;
                warnings.push(format!(
                    "part '{name}': shell overlap check unverified (work budget exceeded; {} shells too densely interleaved to verify)",
                    inv.components
                ));
            }
            if overlap != OverlapCheck::Overlap {
                match entry.self_ix_check() {
                    OverlapCheck::Clear => {}
                    OverlapCheck::Overlap => {
                        all_manifold = false;
                        part_has_issue = true;
                        warnings.push(format!("part '{name}' has a self-intersecting surface (faces pass through each other)"));
                    }
                    OverlapCheck::Unverified => {
                        part_has_issue = true;
                        warnings.push(format!("part '{name}': self-intersection check unverified (work budget exceeded)"));
                    }
                }
            }
            if inv.degenerate_faces > 0 {
                part_has_issue = true;
                warnings.push(format!("part '{name}' has {} micro-sliver faces", inv.degenerate_faces));
            }
            let part_changed = match prev.and_then(|pm| pm.get(name)) {
                None => true,
                Some(old) => {
                    (inv.volume - old.volume).abs() > 1e-4
                        || inv.faces != old.faces
                        || inv.verts != old.verts
                        || inv.components != old.components
                        || (0..3).any(|k| {
                            (inv.bbox_min[k] - old.bbox_min[k]).abs() > 1e-5
                                || (inv.bbox_max[k] - old.bbox_max[k]).abs() > 1e-5
                        })
                }
            };
            if collapse_unchanged && !part_changed && !part_has_issue {
                unchanged_names.push(name.as_str());
            } else {
                lines.push(inv.summary_line(name));
            }
            invs.insert(name.clone(), inv.clone());
        }
        if !unchanged_names.is_empty() {
            const MAX_LISTED: usize = 12;
            let preview = if unchanged_names.len() <= MAX_LISTED {
                unchanged_names.join(", ")
            } else {
                format!(
                    "{}, +{} more",
                    unchanged_names[..MAX_LISTED].join(", "),
                    unchanged_names.len() - MAX_LISTED
                )
            };
            lines.push(format!("unchanged({}): {} (all WT=ok)", unchanged_names.len(), preview));
        }

        let status = if all_manifold { "OK" } else { "ERR" };
        lines[0] = if self.unit == Unit::default() {
            format!("{status} [{elapsed_ms:.2}ms] parts={}", self.parts.len())
        } else {
            format!("{status} [{elapsed_ms:.2}ms] parts={} unit={}", self.parts.len(), self.unit)
        };

        let mut diff_parts = Vec::new();
        if let Some(prev_map) = prev {
            for (name, cur) in &invs {
                if let Some(old) = prev_map.get(name) {
                    let dv = cur.volume - old.volume;
                    let df = cur.faces as i64 - old.faces as i64;
                    if dv.abs() > 1e-4 || df != 0 {
                        diff_parts.push(format!("{name}: vol {dv:+.3} -> {:.3} | F {df:+}", cur.volume));
                    }
                } else {
                    diff_parts.push(format!("+{name} (vol={:.3})", cur.volume));
                }
            }
            for old_name in prev_map.keys() {
                if !invs.contains_key(old_name) {
                    diff_parts.push(format!("-{old_name}"));
                }
            }
        }
        let diff = diff_parts.join("; ");
        if !diff.is_empty() {
            lines.push(format!("diff: {diff}"));
        }
        if !warnings.is_empty() {
            lines.push(format!("WARN: {}", warnings.join(" | ")));
        }
        for note in &self.query_notes {
            lines.push(format!("query: {note}"));
        }
        if !self.sockets.is_empty() {
            let names: Vec<&str> = self.sockets.keys().map(String::as_str).collect();
            lines.push(format!("sockets({}): {}", names.len(), names.join(", ")));
        }
        if let Some(sync) = self.sync_status(true) {
            lines.push(sync);
        }

        Observation {
            ok: all_manifold,
            elapsed_ms,
            parts: invs,
            diff,
            warnings,
            text: lines.join("\n"),
        }
    }

    /// Return a compact invariant & tag report for a single named part (on-demand drill-down).
    pub fn observe_part(&self, name: &str) -> Result<String, SceneError> {
        let entry = self
            .parts
            .get(name)
            .ok_or_else(|| SceneError::UnknownPart(name.to_string(), self.part_list_str()))?;
        let mut lines = vec![entry.inv.summary_line(name)];
        if self.unit != Unit::default() {
            lines.push(format!("unit={}", self.unit));
        }
        if let Some(sync) = self.sync_status(false) {
            lines.push(sync);
        }
        Ok(lines.join("\n"))
    }

    /// Run deterministic Layer A geometric craftsmanship lint & pairwise assembly contact graph.
    pub fn lint(&self, opts: crate::invariants::LintOptions) -> crate::invariants::LintReport {
        use crate::invariants::{lint_part_invariants, LintFinding, LintReport, LintSeverity};
        use crate::spatial::{classify_contact, ContactKind, PartContact};

        let mut findings: Vec<LintFinding> = Vec::new();
        let total_parts = self.parts.len();
        for (name, entry) in &self.parts {
            lint_part_invariants(name, &entry.inv, total_parts, opts, &mut findings);
        }

        // Pairwise assembly contact graph (bounded to <= 64 parts to keep lint < 5 ms).
        let mut contacts: Vec<PartContact> = Vec::new();
        if total_parts >= 2 && total_parts <= 64 {
            let entries: Vec<(&String, &Arc<CachedPart>)> = self.parts.iter().collect();
            for i in 0..entries.len() {
                for j in (i + 1)..entries.len() {
                    let (na, ea) = entries[i];
                    let (nb, eb) = entries[j];
                    let (kind, dist) = classify_contact(&ea.mesh, &eb.mesh, opts.grazing_ratio);
                    if kind != ContactKind::Disjoint {
                        contacts.push(PartContact {
                            a: na.clone(),
                            b: nb.clone(),
                            kind,
                            min_distance: dist,
                        });
                    }
                    match kind {
                        ContactKind::Intersecting => findings.push(LintFinding {
                            severity: LintSeverity::Warn,
                            code: "PART_INTERSECTION".into(),
                            part: format!("{na}<->{nb}"),
                            message: "parts volumetrically interpenetrate (add clearance or boolean-union)".into(),
                        }),
                        ContactKind::NearGap => findings.push(LintFinding {
                            severity: LintSeverity::Warn,
                            code: "GRAZING_GAP".into(),
                            part: format!("{na}<->{nb}"),
                            message: format!(
                                "unintended micro-gap (min_dist={dist:.5}); seat flush with on()/align() or widen clearance"
                            ),
                        }),
                        ContactKind::FlushContact | ContactKind::Disjoint => {}
                    }
                }
            }
        }

        LintReport {
            clean: findings.is_empty(),
            findings,
            contacts,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_part_persists_across_snapshots_and_unverified_still_checks_self_ix() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_box("a", 2.0, 2.0, 2.0, Vec3::ZERO).unwrap();
        let entry_ptr = Arc::clone(s.parts.get("a").unwrap());
        assert_eq!(entry_ptr.overlap.get(), Some(&OverlapCheck::Clear));
        assert_eq!(entry_ptr.self_ix.get(), Some(&OverlapCheck::Clear));

        s.checkpoint("v1");
        s.add_box("a", 4.0, 4.0, 4.0, Vec3::ZERO).unwrap();
        assert!(!Arc::ptr_eq(&entry_ptr, s.parts.get("a").unwrap()));
        s.rollback("v1").unwrap();
        assert!(Arc::ptr_eq(&entry_ptr, s.parts.get("a").unwrap()));

        // Simulate an Unverified multi-shell overlap alongside a self-intersecting single shell:
        // observe() must NOT skip self_ix_check() when overlap is Unverified.
        let mut m = primitives::make_box(2.0, 2.0, 2.0, 1);
        let corner = m
            .verts
            .iter()
            .position(|v| v.x > 0.0 && v.y > 0.0 && v.z > 0.0)
            .unwrap();
        m.verts[corner] = Vec3::new(-3.0, -3.0, -0.2);
        let inv = MeshInvariants::compute(&m);
        let entry = Arc::new(CachedPart::new(
            Arc::new(m),
            inv,
            Some(OverlapCheck::Unverified),
            None,
        ));
        let mut s2 = Scene::new();
        s2.parts.insert("bad".into(), entry);
        let obs = s2.observe(1.0, None);
        assert!(!obs.ok, "self-intersection must mark ok=false even when overlap is Unverified");
        assert!(obs.text.starts_with("ERR [1.00ms]"), "obs.text={}", obs.text);
        assert!(obs.warnings.iter().any(|w| w.contains("unverified")), "{:?}", obs.warnings);
        assert!(obs.warnings.iter().any(|w| w.contains("self-intersecting")), "{:?}", obs.warnings);
        assert_eq!(
            s2.parts.get("bad").unwrap().self_ix.get(),
            Some(&OverlapCheck::Overlap),
            "self_ix result should be cached after observe()"
        );
    }
}
