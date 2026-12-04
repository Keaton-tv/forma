use crate::export::write_scene_glb_bytes_with_unit;
use crate::invariants::MeshInvariants;
use crate::mesh::PolyMesh;
use crate::ops::decimate_mesh;
use crate::render::render_view_png_bytes;
use crate::scene::Scene;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportedSocket {
    pub name: String,
    pub location_m: [f64; 3],
    pub location_cm: [f64; 3],
    pub rotation_deg: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SocketsFile {
    pub unit: String,
    pub sockets: Vec<ExportedSocket>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoundsManifest {
    pub min: [f64; 3],
    pub max: [f64; 3],
    pub size: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LodManifestEntry {
    pub level: usize,
    pub file: String,
    pub ratio: f64,
    pub verts: usize,
    pub faces: usize,
    pub triangles: usize,
    pub bytes: usize,
    pub watertight: bool,
    pub non_manifold_edges: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleManifest {
    pub unit: String,
    pub parts: usize,
    pub materials: usize,
    pub bounds_m: BoundsManifest,
    pub bounds_cm: BoundsManifest,
    pub lods: Vec<LodManifestEntry>,
    pub sockets: Vec<ExportedSocket>,
    pub previews: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BundleReport {
    pub dir: String,
    pub manifest: BundleManifest,
    pub elapsed_ms: f64,
    pub text: String,
}

fn round4(v: f64) -> f64 {
    (v * 10000.0).round() / 10000.0
}

fn build_exported_sockets(scene: &Scene) -> Vec<ExportedSocket> {
    let m_per_u = scene.unit.meters_per_unit();
    scene
        .sockets()
        .values()
        .map(|s| {
            let lm = [
                round4(s.position[0] * m_per_u),
                round4(s.position[1] * m_per_u),
                round4(s.position[2] * m_per_u),
            ];
            let lcm = [
                round4(lm[0] * 100.0),
                round4(lm[1] * 100.0),
                round4(lm[2] * 100.0),
            ];
            ExportedSocket {
                name: s.name.clone(),
                location_m: lm,
                location_cm: lcm,
                rotation_deg: [
                    round4(s.rotation_deg[0]),
                    round4(s.rotation_deg[1]),
                    round4(s.rotation_deg[2]),
                ],
            }
        })
        .collect()
}

pub fn sockets_json_string(scene: &Scene) -> Result<String, String> {
    let payload = SocketsFile {
        unit: scene.unit.to_string(),
        sockets: build_exported_sockets(scene),
    };
    serde_json::to_string_pretty(&payload).map_err(|e| format!("serialize sockets.json: {e}"))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn export_sockets_json(scene: &Scene, path: &Path) -> Result<usize, String> {
    let json = sockets_json_string(scene)?;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("create dir '{}': {e}", parent.display()))?;
    }
    std::fs::write(path, json.as_bytes())
        .map_err(|e| format!("write '{}': {e}", path.display()))?;
    Ok(json.len())
}

fn mesh_tri_count(mesh: &PolyMesh) -> usize {
    mesh.faces
        .iter()
        .map(|f| f.verts.len().saturating_sub(2))
        .sum()
}

#[cfg(not(target_arch = "wasm32"))]
pub fn export_unreal_bundle(
    scene: &Scene,
    dir: &Path,
    lod_ratios: &[f64],
    render_size: usize,
) -> Result<BundleReport, String> {
    let t0 = std::time::Instant::now();
    let entries = scene.part_entries();
    if entries.is_empty() {
        return Err("scene has no parts to bundle".into());
    }

    std::fs::create_dir_all(dir)
        .map_err(|e| format!("create bundle dir '{}': {e}", dir.display()))?;

    let m_per_u = scene.unit.meters_per_unit();
    let mut min_m = [f64::INFINITY; 3];
    let mut max_m = [f64::NEG_INFINITY; 3];
    let mut mat_names: BTreeSet<String> = BTreeSet::new();

    let mut lod0_verts = 0usize;
    let mut lod0_faces = 0usize;
    let mut lod0_tris = 0usize;
    let mut lod0_wt = true;
    let mut lod0_nm = 0usize;

    for (_, mesh, inv) in &entries {
        lod0_verts += inv.verts;
        lod0_faces += inv.faces;
        lod0_tris += mesh_tri_count(mesh);
        lod0_wt &= inv.watertight;
        lod0_nm += inv.non_manifold_edges;
        for k in 0..3 {
            min_m[k] = min_m[k].min(inv.bbox_min[k] * m_per_u);
            max_m[k] = max_m[k].max(inv.bbox_max[k] * m_per_u);
        }
        if mesh.materials.is_empty() {
            mat_names.insert("default".into());
        } else {
            for m in &mesh.materials {
                mat_names.insert(m.name.clone());
            }
        }
    }

    let bounds_m = BoundsManifest {
        min: [round4(min_m[0]), round4(min_m[1]), round4(min_m[2])],
        max: [round4(max_m[0]), round4(max_m[1]), round4(max_m[2])],
        size: [
            round4(max_m[0] - min_m[0]),
            round4(max_m[1] - min_m[1]),
            round4(max_m[2] - min_m[2]),
        ],
    };
    let bounds_cm = BoundsManifest {
        min: [
            round4(bounds_m.min[0] * 100.0),
            round4(bounds_m.min[1] * 100.0),
            round4(bounds_m.min[2] * 100.0),
        ],
        max: [
            round4(bounds_m.max[0] * 100.0),
            round4(bounds_m.max[1] * 100.0),
            round4(bounds_m.max[2] * 100.0),
        ],
        size: [
            round4(bounds_m.size[0] * 100.0),
            round4(bounds_m.size[1] * 100.0),
            round4(bounds_m.size[2] * 100.0),
        ],
    };

    let mut lods = Vec::with_capacity(1 + lod_ratios.len());
    let lod0_bytes = scene
        .export_scene_glb_bytes(true)
        .map_err(|e| format!("export LOD0.glb: {e}"))?;
    std::fs::write(dir.join("LOD0.glb"), &lod0_bytes)
        .map_err(|e| format!("write LOD0.glb: {e}"))?;
    lods.push(LodManifestEntry {
        level: 0,
        file: "LOD0.glb".into(),
        ratio: 1.0,
        verts: lod0_verts,
        faces: lod0_faces,
        triangles: lod0_tris,
        bytes: lod0_bytes.len(),
        watertight: lod0_wt,
        non_manifold_edges: lod0_nm,
    });

    for (idx, &raw_ratio) in lod_ratios.iter().enumerate() {
        let ratio = raw_ratio.clamp(0.05, 0.98);
        let level = idx + 1;
        let mut owned_parts: Vec<(String, Arc<PolyMesh>)> = Vec::with_capacity(entries.len());
        let mut l_verts = 0usize;
        let mut l_faces = 0usize;
        let mut l_tris = 0usize;
        let mut l_wt = true;
        let mut l_nm = 0usize;

        for (p_idx, &(name, mesh, inv)) in entries.iter().enumerate() {
            let lod_mesh = if mesh.faces.len() >= 16 {
                match decimate_mesh(mesh, ratio, None, (level * 10_000 + p_idx) as u32) {
                    Ok(dec) => {
                        let d_inv = MeshInvariants::compute(&dec);
                        if d_inv.watertight && d_inv.non_manifold_edges == 0 && !dec.faces.is_empty()
                        {
                            Arc::new(dec)
                        } else {
                            Arc::clone(mesh)
                        }
                    }
                    Err(_) => Arc::clone(mesh),
                }
            } else {
                Arc::clone(mesh)
            };
            let cur_inv = if Arc::ptr_eq(&lod_mesh, mesh) {
                inv.clone()
            } else {
                MeshInvariants::compute(&lod_mesh)
            };
            l_verts += cur_inv.verts;
            l_faces += cur_inv.faces;
            l_tris += mesh_tri_count(&lod_mesh);
            l_wt &= cur_inv.watertight;
            l_nm += cur_inv.non_manifold_edges;
            owned_parts.push((name.to_string(), lod_mesh));
        }

        let nodes: Vec<(&str, &Arc<PolyMesh>, [f64; 3])> = owned_parts
            .iter()
            .map(|(n, m)| (n.as_str(), m, [0.0, 0.0, 0.0]))
            .collect();
        let file_name = format!("LOD{level}.glb");
        let bytes = write_scene_glb_bytes_with_unit(&nodes, true, scene.unit)
            .map_err(|e| format!("export {file_name}: {e}"))?;
        std::fs::write(dir.join(&file_name), &bytes)
            .map_err(|e| format!("write {file_name}: {e}"))?;
        lods.push(LodManifestEntry {
            level,
            file: file_name,
            ratio,
            verts: l_verts,
            faces: l_faces,
            triangles: l_tris,
            bytes: bytes.len(),
            watertight: l_wt,
            non_manifold_edges: l_nm,
        });
    }

    export_sockets_json(scene, &dir.join("sockets.json"))?;

    let merged = scene
        .merged_scene_mesh()
        .map_err(|e| format!("merge preview mesh: {e}"))?;
    let p_size = render_size.clamp(128, 2048);
    let quad_bytes = render_view_png_bytes(&merged, p_size, "quad")?;
    std::fs::write(dir.join("preview_quad.png"), &quad_bytes)
        .map_err(|e| format!("write preview_quad.png: {e}"))?;
    let iso_bytes = render_view_png_bytes(&merged, p_size, "iso")?;
    std::fs::write(dir.join("preview_iso.png"), &iso_bytes)
        .map_err(|e| format!("write preview_iso.png: {e}"))?;

    let sockets = build_exported_sockets(scene);
    let manifest = BundleManifest {
        unit: scene.unit.to_string(),
        parts: entries.len(),
        materials: mat_names.len(),
        bounds_m,
        bounds_cm,
        lods,
        sockets,
        previews: vec!["preview_quad.png".into(), "preview_iso.png".into()],
    };
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("serialize manifest.json: {e}"))?;
    std::fs::write(dir.join("manifest.json"), manifest_json.as_bytes())
        .map_err(|e| format!("write manifest.json: {e}"))?;

    let elapsed_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let lod_summary: Vec<String> = manifest
        .lods
        .iter()
        .map(|l| format!("LOD{}: {}T ({:.1}KB)", l.level, l.triangles, l.bytes as f64 / 1024.0))
        .collect();
    let text = format!(
        "OK bundled '{}' [{elapsed_ms:.1}ms] parts={} mats={} sockets={} size_m=({:.2}x{:.2}x{:.2}) | {}",
        dir.display(),
        manifest.parts,
        manifest.materials,
        manifest.sockets.len(),
        manifest.bounds_m.size[0],
        manifest.bounds_m.size[1],
        manifest.bounds_m.size[2],
        lod_summary.join(", ")
    );

    Ok(BundleReport {
        dir: dir.display().to_string(),
        manifest,
        elapsed_ms,
        text,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    #[test]
    fn bundle_exports_lods_sockets_previews_and_manifest() {
        let mut s = Scene::new();
        s.strict_manifold = true;
        s.add_cyl("body", 1.5, 2.0, 32, Vec3::new(0.0, 0.0, 1.0), 'z')
            .unwrap();
        s.add_sphere("dome", 1.0, 24, 16, Vec3::new(0.0, 0.0, 2.5))
            .unwrap();
        s.add_socket("Port_IN", Vec3::new(0.0, -1.5, 0.4), Vec3::new(0.0, 0.0, 180.0))
            .unwrap();
        s.add_socket("Muzzle", Vec3::new(0.0, 1.2, 2.8), Vec3::ZERO)
            .unwrap();

        let dir = std::env::temp_dir().join(format!("forma_bundle_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let rep = s.export_bundle(&dir, &[0.5, 0.25], 256).unwrap();

        assert_eq!(rep.manifest.parts, 2);
        assert_eq!(rep.manifest.sockets.len(), 2);
        assert_eq!(rep.manifest.lods.len(), 3);
        assert!(rep.manifest.lods[0].watertight);
        assert!(rep.manifest.lods[1].triangles < rep.manifest.lods[0].triangles);
        assert!(rep.manifest.lods[2].triangles <= rep.manifest.lods[1].triangles);
        assert!(dir.join("LOD0.glb").exists());
        assert!(dir.join("LOD1.glb").exists());
        assert!(dir.join("LOD2.glb").exists());
        assert!(dir.join("sockets.json").exists());
        assert!(dir.join("manifest.json").exists());
        assert!(dir.join("preview_quad.png").exists());
        assert!(dir.join("preview_iso.png").exists());

        let sock_txt = std::fs::read_to_string(dir.join("sockets.json")).unwrap();
        let sock_val: serde_json::Value = serde_json::from_str(&sock_txt).unwrap();
        assert_eq!(sock_val["sockets"][1]["name"], "Port_IN");
        assert_eq!(sock_val["sockets"][1]["location_cm"], serde_json::json!([0.0, -150.0, 40.0]));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
