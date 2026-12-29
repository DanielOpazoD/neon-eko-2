import * as THREE from 'three';
import type { NavCutMode } from '@/app/store';
import type { HeartFrame } from '@/simulator/anatomy/heartFrame';
import type { BeamFrame } from '@/simulator/probe/pose';
import type { MeshGroup } from '@/simulator/anatomy/heartMesh';
import { Structure } from '@/simulator/anatomy/tissue';
import type { MeshReply } from '@/workers/heartMesh.worker';
import { ACCENT_RGB } from '../cutMap';
import { SEGMENT_RGB, segmentIdOf, type SegmentModelChoice } from '../segmentMap';
import { MIN_BEATING_PHASES, nearestFilledSlot, phaseSlot } from './navigatorBudget';

/**
 * The heart surfaces of the 3D navigator: meshes extracted from the same implicit model the beam samples,
 * one geometry per cardiac phase, rendered as solid organic tissue using an unparametrized 3D procedural
 * per-pixel muscle-fiber normal & roughness shader (Mikkelsen screen-space bump perturbation — zero UV
 * seams, zero plastic clearcoat/sheen film, zero semi-transparent double-wall ghosts).
 */

export interface HeartFrameState {
  beam: BeamFrame;
  layers: {
    cut: boolean;
    cutMode?: NavCutMode;
    heart: boolean;
    chambers: boolean;
    valves: boolean;
    vessels: boolean;
  };
  /** Whether the anatomy may be seen at all (never in the exam, decision 256). */
  anatomy: boolean;
  /** Cardiac phase on screen, 0–1. */
  phase: number;
  /** When available use only the exact mesh of this frozen acquisition. */
  frozenFrameId?: number;
  /** The imaging sector drawn as the fan: depth (cm) and full angle (°), for the plane's trace on the intact heart. */
  fan: { depthCm: number; sectorDeg: number };
  segments: {
    on: boolean;
    model: SegmentModelChoice;
    selected: number | null;
    hovered: number | null;
  };
  /** The structure pointed at on the image or the cut map (`useStructureHover`), lit on its outer 3D surface. */
  structure: number | null;
  /** Direct 3D mesh group hovered by the pointer in the 3D viewport (optional; overrides `structureHoverTarget`). */
  hoveredGroup?: string | null;
}

export interface HeartMeshes {
  /** Surface of each group (`lv-myocardium`, `left-atrium`, …), once its first phase has arrived. */
  readonly meshByGroup: ReadonlyMap<string, THREE.Mesh>;
  /** Per-vertex LV segment codes of each phase's myocardium geometry. */
  readonly lvSegmentsByGeom: ReadonlyMap<THREE.BufferGeometry, Uint8Array>;
  /** Phase slots filled so far (the phases arrive coarse to fine, in any order). */
  phasesReady: () => number;
  /** The phase slot shown at cycle phase `phase` (0–1): the nearest filled one once the heart beats, else -1. */
  slotFor: (phase: number, frozenFrameId?: number) => number;
  /** Adds the surfaces of one phase, placed in the torso with the heart frame. */
  addPhase: (reply: MeshReply, frame: HeartFrame) => void;
  /** Moves already-loaded heart meshes and cut stencils smoothly into a new torso heart frame (posture/respiration). */
  setFrame: (frame: HeartFrame) => void;
  /** Visibility, clipping, caps, the phase shown and the segment colours, for the frame about to be drawn. */
  update: (s: HeartFrameState) => void;
}

const LV_BASE = new THREE.Color(0x8b2329);
/** Subtle cool plum-terracotta nuance on the RV free-wall sector so RV vs LV read naturally in 3D without seams. */
const RV_MYO_TINT = new THREE.Color(0x642e48);
const FADED = new THREE.Color().setRGB(58 / 255, 63 / 255, 74 / 255, THREE.SRGBColorSpace);
const HOVER_LIFT = new THREE.Color(1, 1, 1);

/** Half-thickness (cm) of the 3D thin-section slab straddling the ultrasound plane (±0.95 cm = 1.9 cm total). */
export const SLAB_HALF_THICKNESS_CM = 0.95;

export interface HeartGroupHoverInfo {
  structure: Structure;
  label: string;
  detail: string;
  color: string;
}

/** Maps an AHA-17 LV segment id (1..17) to its corresponding anatomical wall structure & label. */
function lvWallFromAha17(ahaId: number): HeartGroupHoverInfo {
  if (ahaId === 17) {
    return { structure: Structure.LvApex, label: 'Ápex del VI', detail: 'Casquete apical (seg. 17)', color: '#a4353c' };
  }
  if (ahaId === 2 || ahaId === 3 || ahaId === 8 || ahaId === 9 || ahaId === 14) {
    return { structure: Structure.LvWallSeptal, label: 'Septo interventricular', detail: 'Pared septal del VI', color: '#a4353c' };
  }
  if (ahaId === 1 || ahaId === 7 || ahaId === 13) {
    return { structure: Structure.LvWallAnterior, label: 'Pared anterior VI', detail: 'Miocardio anterior del VI', color: '#a4353c' };
  }
  if (ahaId === 4 || ahaId === 10 || ahaId === 15) {
    return { structure: Structure.LvWallInferior, label: 'Pared inferior VI', detail: 'Miocardio inferior del VI', color: '#a4353c' };
  }
  return { structure: Structure.LvWallLateral, label: 'Pared lateral VI', detail: 'Miocardio lateral del VI', color: '#a4353c' };
}

/**
 * Maps a picked 3D heart mesh group (plus optional heart-local hit coordinates and myocardium vertex segment code)
 * to its anatomical identity. Using `segCode > 0` guarantees the interventricular septum reads as LV wall in cut/slab mode.
 */
export function groupHoverInfo(
  groupId: string,
  localPoint?: { x: number; y: number; z: number } | null,
  segCode = 0,
): HeartGroupHoverInfo | null {
  switch (groupId) {
    case 'left-atrium':
    case 'la-cavity':
      return { structure: Structure.LaCavity, label: 'Aurícula izquierda', detail: 'Cavidad auricular izq.', color: '#b4485a' };
    case 'right-atrium':
    case 'ra-cavity':
      return { structure: Structure.RaCavity, label: 'Aurícula derecha', detail: 'Cavidad auricular der.', color: '#5c6fa6' };
    case 'aortic-root':
      return { structure: Structure.AorticRoot, label: 'Raíz aórtica', detail: 'Senos de Valsalva y anillo', color: '#c4464d' };
    case 'thoracic-aorta':
      return { structure: Structure.DescendingAorta, label: 'Aorta torácica', detail: 'Arco y aorta descendente', color: '#c4464d' };
    case 'pulmonary-artery':
      return { structure: Structure.PulmonaryArtery, label: 'Arteria pulmonar', detail: 'Tronco pulmonar y TSVD', color: '#5678b0' };
    case 'pulmonary-veins':
      return { structure: Structure.PulmonaryVein, label: 'Venas pulmonares', detail: 'Retorno venoso hacia AI', color: '#b04d58' };
    case 'venae-cavae':
      return { structure: Structure.Svc, label: 'Venas cavas', detail: 'VCS, VCI y seno coronario', color: '#46679c' };
    case 'valves':
      return { structure: Structure.MitralAnterior, label: 'Válvulas cardíacas', detail: 'Aparato valvular y cuerdas', color: '#e3d4a3' };
    case 'lv-cavity':
      return { structure: Structure.LvCavity, label: 'Ventrículo izquierdo', detail: 'Cavidad ventricular izq.', color: '#a83440' };
    case 'rv-cavity':
      return { structure: Structure.RvCavity, label: 'Ventrículo derecho', detail: 'Cavidad ventricular der.', color: '#3f62ab' };
    case 'lv-myocardium': {
      if (segCode > 0) {
        const ahaId = segmentIdOf(segCode, 'LV_AHA17');
        if (ahaId > 0) return lvWallFromAha17(ahaId);
      }
      if (localPoint) {
        const az = Math.atan2(localPoint.y, localPoint.x);
        const azPos = az < 0 ? az + Math.PI * 2 : az;
        if (azPos >= 1.35 && azPos <= 3.95 && localPoint.z < 5.2) {
          return { structure: Structure.RvWall, label: 'Ventrículo derecho', detail: 'Pared libre del VD', color: '#7b435c' };
        }
      }
      return { structure: Structure.LvWallSeptal, label: 'Ventrículo izquierdo', detail: 'Miocardio ventricular izq.', color: '#a4353c' };
    }
    default:
      return null;
  }
}

/** The part of the 3D heart a structure pointed at on the image or the cut map lights: a mesh group, or the LV or RV
 * vertices of the fused myocardium. */
export type StructureHoverTarget =
  | 'lv'
  | 'rv'
  | 'left-atrium'
  | 'right-atrium'
  | 'aortic-root'
  | 'thoracic-aorta'
  | 'pulmonary-artery'
  | 'pulmonary-veins';

/**
 * Only structures whose outer surface is their own. The ventricles are left out: the LV and RV share one fused
 * myocardium mesh, and its segment codes do not split it by side on the epicardium (about 60 % of the LV epicardial
 * vertices carry code 0, the RV's), so lighting «VI» would light part of the RV. The coronary sinus and both cavae share `venae-cavae`, so pointing at
 * «SC» would light the cavae; the valves are hidden on the intact heart; the rest (pericardium, liver, TIA…) have no
 * mesh. The outflow tracts lie inside the ventricles and light the vessel they lead to. «Ao asc» lights the root: the
 * ascending aorta proper is one mesh with the arch and the descending aorta, which «Ao desc» lights, and the two are
 * the pair learners confuse. Posterior targets (LA body, pulmonary veins, descending aorta) need an orbit to be seen.
 */
const STRUCTURE_HOVER_TARGET: Partial<Record<Structure, StructureHoverTarget>> = {
  [Structure.LaCavity]: 'left-atrium',
  [Structure.LaWall]: 'left-atrium',
  [Structure.LaAppendage]: 'left-atrium',
  [Structure.RaCavity]: 'right-atrium',
  [Structure.RaWall]: 'right-atrium',
  [Structure.RaAppendage]: 'right-atrium',
  [Structure.AorticRoot]: 'aortic-root',
  [Structure.AscendingAorta]: 'aortic-root',
  [Structure.Lvot]: 'aortic-root',
  [Structure.DescendingAorta]: 'thoracic-aorta',
  [Structure.AorticArch]: 'thoracic-aorta',
  [Structure.PulmonaryArtery]: 'pulmonary-artery',
  [Structure.Rvot]: 'pulmonary-artery',
  [Structure.PulmonaryVein]: 'pulmonary-veins',
};

/** What the structure `id` lights on the 3D heart, null for nothing. */
export function structureHoverTarget(id: number | null): StructureHoverTarget | null {
  return id === null ? null : (STRUCTURE_HOVER_TARGET[id as Structure] ?? null);
}

/** The emissive lift of a lit group: the accent the cut map outlines the structure with, at 0.35. */
const STRUCTURE_LIFT = new THREE.Color()
  .setRGB(ACCENT_RGB[0] / 255, ACCENT_RGB[1] / 255, ACCENT_RGB[2] / 255, THREE.SRGBColorSpace)
  .multiplyScalar(0.35);
const NO_LIFT = new THREE.Color(0, 0, 0);

/**
 * The imaging plane's trace on the intact heart: the fan is translucent and depth-tested, so the part of it inside the
 * opaque heart is hidden, and that is the part the image shows: 51 % of the sector area in PLAX (43-63), 59 % in A4C,
 * 42 % in A2C, 28-43 % in the short axes (10 cases, canonical views). Every outer surface (myocardium, atria, vessels,
 * coronaries) draws, in the fan's cyan, the band where it crosses the plane inside the sector. One uniform set shared
 * by every material, so `update` writes it once per frame.
 */
interface TraceUniforms {
  uTraceOn: { value: number };
  uTraceOrigin: { value: THREE.Vector3 };
  uTraceNormal: { value: THREE.Vector3 };
  uTraceForward: { value: THREE.Vector3 };
  uTraceLateral: { value: THREE.Vector3 };
  uTraceTanHalf: { value: number };
  uTraceDepth: { value: number };
}

function createTraceUniforms(): TraceUniforms {
  return {
    uTraceOn: { value: 0 },
    uTraceOrigin: { value: new THREE.Vector3() },
    uTraceNormal: { value: new THREE.Vector3(0, 1, 0) },
    uTraceForward: { value: new THREE.Vector3(0, 0, -1) },
    uTraceLateral: { value: new THREE.Vector3(1, 0, 0) },
    uTraceTanHalf: { value: 1 },
    uTraceDepth: { value: 0 },
  };
}

const TRACE_GLSL = /* glsl */ `
varying vec3 vTraceWorld;
uniform float uTraceOn;
uniform vec3 uTraceOrigin;
uniform vec3 uTraceNormal;
uniform vec3 uTraceForward;
uniform vec3 uTraceLateral;
uniform float uTraceTanHalf;
uniform float uTraceDepth;
`;

/**
 * Mixes a crisp cyan imaging-plane trace framed by a dark contrast rim halo into the 3D surface where it intersects
 * the ultrasound plane inside the sector. Screen-space `fwidth` keeps the rim & core sharp at overview and close up.
 */
const TRACE_FRAGMENT = /* glsl */ `
        if (uTraceOn > 0.5) {
          vec3 traceQ = vTraceWorld - uTraceOrigin;
          float traceD = dot(traceQ, uTraceNormal);
          float tracePx = max(fwidth(traceD), 0.015);
          float traceCoreW = tracePx * 1.15 + 0.028;
          float traceHaloW = traceCoreW + tracePx * 1.45 + 0.026;
          float traceF = dot(traceQ, uTraceForward);
          float traceL = dot(traceQ, uTraceLateral);
          float traceAbsD = abs(traceD);
          if (traceAbsD < traceHaloW && traceF > 0.0 && abs(traceL) <= traceF * uTraceTanHalf &&
              traceF * traceF + traceL * traceL <= uTraceDepth * uTraceDepth) {
            float traceHaloA = 1.0 - smoothstep(traceCoreW * 0.7, traceHaloW, traceAbsD);
            float traceCoreA = 1.0 - smoothstep(traceCoreW * 0.45, traceCoreW, traceAbsD);
            outgoingLight = mix(outgoingLight, vec3(0.025, 0.16, 0.18), traceHaloA * 0.72);
            outgoingLight = mix(outgoingLight, vec3(0.49, 1.0, 0.90), traceCoreA * 0.94);
          }
        }`;

function smoothstep01(e0: number, e1: number, v: number): number {
  const t = Math.max(0, Math.min(1, (v - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
}

/**
 * Computes natural per-vertex linear RGB colors modulated by geometric & sulcus ambient occlusion, plus a subtle
 * venous-plum nuance across the RV free-wall sector of the fused biventricular myocardium so RV and LV read apart.
 */
function buildNaturalVertexColors(g: MeshGroup): Float32Array {
  const n = g.positions.length / 3;
  const out = new Float32Array(n * 3);
  const base = new THREE.Color(g.color);
  const tmp = new THREE.Color();
  const aoArr = g.ao;
  const segArr = g.segments;
  const tintRv = g.id === 'lv-myocardium' && n >= 10;
  for (let v = 0; v < n; v++) {
    const ao = aoArr ? aoArr[v]! : 1;
    tmp.copy(base);
    // Keep LV-segmented vertices (incl. interventricular septum) pure warm LV crimson; tint only RV free wall.
    if (tintRv && !(segArr && (segArr[v] ?? 0) > 0)) {
      const x = g.positions[v * 3]!;
      const y = g.positions[v * 3 + 1]!;
      const z = g.positions[v * 3 + 2]!;
      const azRaw = Math.atan2(y, x);
      const azPos = azRaw < 0 ? azRaw + Math.PI * 2 : azRaw;
      const rvMask =
        smoothstep01(1.3, 1.9, azPos) *
        (1 - smoothstep01(3.4, 4.0, azPos)) *
        (1 - smoothstep01(3.8, 6.2, z));
      if (rvMask > 0.001) tmp.lerp(RV_MYO_TINT, rvMask * 0.42);
    }
    tmp.multiplyScalar(ao);
    out[v * 3] = tmp.r;
    out[v * 3 + 1] = tmp.g;
    out[v * 3 + 2] = tmp.b;
  }
  return out;
}

const ORGANIC_NOISE_GLSL = /* glsl */ `
varying vec3 vTissuePos;
uniform float uTissueBump;
uniform float uTissueFiber;
uniform float uTissueMode;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

float vnoise3(vec3 p) {
  vec3 i = floor(p);
  vec3 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float n000 = hash31(i);
  float n100 = hash31(i + vec3(1.0, 0.0, 0.0));
  float n010 = hash31(i + vec3(0.0, 1.0, 0.0));
  float n110 = hash31(i + vec3(1.0, 1.0, 0.0));
  float n001 = hash31(i + vec3(0.0, 0.0, 1.0));
  float n101 = hash31(i + vec3(1.0, 0.0, 1.0));
  float n011 = hash31(i + vec3(0.0, 1.0, 1.0));
  float n111 = hash31(i + vec3(1.0, 1.0, 1.0));
  float nx00 = mix(n000, n100, f.x);
  float nx10 = mix(n010, n110, f.x);
  float nx01 = mix(n001, n101, f.x);
  float nx11 = mix(n011, n111, f.x);
  return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float organicTissueField(vec3 p, float mode) {
  float macro = vnoise3(p * 1.1);
  float fine = vnoise3(p * 3.4 + vec3(macro * 1.4));
  if (mode < 0.5) {
    // Singularity-free 3D anisotropic helical myocardial fiber grain (no polar pinch at the apex)
    vec3 w = p + vec3(macro * 0.45, fine * 0.28, -macro * 0.35);
    float f1 = vnoise3(vec3(w.x * 2.8 + w.z * 1.9, w.y * 2.8 - w.z * 1.6, w.z * 1.1));
    float f2 = vnoise3(vec3(w.x * 5.2 - w.y * 2.4, w.y * 5.2 + w.z * 3.2, w.z * 2.1));
    return f1 * 0.45 + f2 * 0.25 + fine * 0.20 + macro * 0.10;
  }
  if (mode < 1.5) {
    // Atria: finer irregular pectinate/muscular grain
    return fine * 0.55 + macro * 0.45;
  }
  // Great vessels & coronaries: subtle smooth elastic-wall variation
  float ring = vnoise3(vec3(p.x * 2.0, p.y * 2.0, p.z * 4.5 + macro * 1.2));
  return fine * 0.45 + macro * 0.35 + ring * 0.20;
}
`;

/**
 * Injects seam-free 3D procedural myocardial/vascular texture, micro-roughness, and Mikkelsen
 * screen-space normal perturbation into a standard PBR material — giving genuine living tissue
 * relief without any glossy plastic clearcoat or milky sheen overlay.
 */
function applyOrganicTissueShader(
  mat: THREE.MeshStandardMaterial,
  mode: 0 | 1 | 2,
  bumpScale: number,
  fiberColorStrength: number,
  trace: TraceUniforms,
): void {
  mat.customProgramCacheKey = () => `organic-tissue-${mode}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms['uTissueBump'] = { value: bumpScale };
    shader.uniforms['uTissueFiber'] = { value: fiberColorStrength };
    shader.uniforms['uTissueMode'] = { value: mode };
    // the same objects for every material: `update` moves the trace once for all of them
    Object.assign(shader.uniforms, trace);
    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>\nvarying vec3 vTissuePos;\nvarying vec3 vTraceWorld;`,
      )
      .replace(
        '#include <begin_vertex>',
        // vTissuePos is the object-space position; the plane lives in torso (world) space
        `#include <begin_vertex>\nvTissuePos = position;\nvTraceWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;`,
      );
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', `#include <common>\n${ORGANIC_NOISE_GLSL}\n${TRACE_GLSL}`)
      .replace(
        '#include <color_fragment>',
        `#include <color_fragment>
        float tissueH = organicTissueField(vTissuePos, uTissueMode);
        float tissueTint = mix(1.0 - uTissueFiber, 1.0 + uTissueFiber * 0.65, tissueH);
        diffuseColor.rgb *= tissueTint;`,
      )
      .replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor + (0.5 - tissueH) * 0.24, 0.36, 0.88);`,
      )
      .replace(
        '#include <normal_fragment_maps>',
        `#include <normal_fragment_maps>
        if (uTissueBump > 0.001) {
          vec3 dPosX = dFdx(vViewPosition);
          vec3 dPosY = dFdy(vViewPosition);
          float dHx = dFdx(tissueH);
          float dHy = dFdy(tissueH);
          vec3 r1 = cross(dPosY, normal);
          vec3 r2 = cross(normal, dPosX);
          float det = dot(dPosX, r1);
          vec3 surfGrad = sign(det) * (dHx * r1 + dHy * r2);
          normal = normalize(abs(det) * normal - uTissueBump * surfGrad);
        }`,
      )
      .replace(
        '#include <opaque_fragment>',
        `// Analytical Fresnel epicardial sheen & warm subsurface blood-scatter rim (works identically without PMREM)
        float tissueNdv = clamp(dot(normalize(normal), normalize(vViewPosition)), 0.0, 1.0);
        float tissueFresnel = pow(1.0 - tissueNdv, 2.7);
        float epicardialRim = pow(1.0 - tissueNdv, 4.4) * (0.65 + 0.35 * tissueH);
        vec3 sssTint = uTissueMode < 1.5 ? vec3(0.46, 0.14, 0.11) : vec3(0.24, 0.18, 0.22);
        outgoingLight += diffuseColor.rgb * sssTint * tissueFresnel * 0.42;
        outgoingLight += vec3(0.90, 0.94, 1.0) * epicardialRim * 0.10;
        ${TRACE_FRAGMENT}
        #include <opaque_fragment>`,
      );
  };
}

/** Natural anatomical PBR materials: solid opaque tissue with zero milky clearcoat/sheen film. */
function createGroupMaterial(g: MeshGroup, trace: TraceUniforms): THREE.MeshStandardMaterial {
  const isMyo = g.id === 'lv-myocardium' || g.id === 'rv-myocardium';
  const isVessel =
    g.id === 'aortic-root' ||
    g.id === 'thoracic-aorta' ||
    g.id === 'pulmonary-artery' ||
    g.id === 'venae-cavae' ||
    g.id === 'pulmonary-veins' ||
    g.id === 'great-vessels';
  const isCoronary = g.id === 'coronary-arteries' || g.id === 'coronary-veins';
  const isValve = g.id === 'valves';
  const isAtria = g.id === 'left-atrium' || g.id === 'right-atrium' || g.id === 'atria';

  if (isMyo) {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.56,
      metalness: 0.0,
      envMapIntensity: 0.35,
      side: THREE.DoubleSide,
    });
    applyOrganicTissueShader(mat, 0, 0.19, 0.12, trace);
    return mat;
  }
  if (isCoronary) {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.5,
      metalness: 0.0,
      envMapIntensity: 0.35,
      side: THREE.FrontSide,
    });
    applyOrganicTissueShader(mat, 2, 0.06, 0.07, trace);
    return mat;
  }
  if (isVessel) {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.52,
      metalness: 0.0,
      envMapIntensity: 0.4,
      side: THREE.DoubleSide,
    });
    applyOrganicTissueShader(mat, 2, 0.1, 0.09, trace);
    return mat;
  }
  if (isAtria) {
    const mat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.6,
      metalness: 0.0,
      envMapIntensity: 0.32,
      side: THREE.DoubleSide,
    });
    applyOrganicTissueShader(mat, 1, 0.16, 0.11, trace);
    return mat;
  }
  if (isValve) {
    return new THREE.MeshStandardMaterial({
      color: 0xffffff,
      vertexColors: true,
      roughness: 0.44,
      metalness: 0.0,
      envMapIntensity: 0.45,
      side: THREE.DoubleSide,
    });
  }
  // Translucent blood cavities (only visible when sliced or when myocardium is hidden)
  return new THREE.MeshStandardMaterial({
    color: 0xffffff,
    vertexColors: true,
    roughness: 0.48,
    metalness: 0.0,
    transparent: g.opacity < 1,
    opacity: g.opacity,
    depthWrite: g.opacity >= 1,
    side: THREE.DoubleSide,
  });
}

/** LV segments on the 3D heart (decision 152), modulated by AO so segments keep sculptural depth. */
function paintSegments(
  geom: THREE.BufferGeometry,
  codes: Uint8Array,
  ao: Float32Array | undefined,
  model: SegmentModelChoice,
  selected: number | null,
  hovered: number | null,
): void {
  const table = Array.from({ length: 21 }, (_, c) => {
    const id = segmentIdOf(c, model);
    if (id === 0) return LV_BASE;
    const rgb = SEGMENT_RGB[id]!;
    const col = new THREE.Color().setRGB(
      rgb[0] / 255,
      rgb[1] / 255,
      rgb[2] / 255,
      THREE.SRGBColorSpace,
    );
    if (id === hovered) return col.lerp(HOVER_LIFT, 0.35);
    return selected !== null && id !== selected ? col.lerp(FADED, 0.55) : col;
  });
  let attr = geom.getAttribute('color') as THREE.BufferAttribute | undefined;
  if (!attr || attr.count !== codes.length) {
    attr = new THREE.BufferAttribute(new Float32Array(codes.length * 3), 3);
    geom.setAttribute('color', attr);
  }
  const a = attr.array as Float32Array;
  for (let v = 0; v < codes.length; v++) {
    const col = table[codes[v]!] ?? LV_BASE;
    const occ = ao ? ao[v]! : 1;
    a[v * 3] = col.r * occ;
    a[v * 3 + 1] = col.g * occ;
    a[v * 3 + 2] = col.b * occ;
  }
  attr.needsUpdate = true;
}

/** Restores natural sculpted vertex colors on the LV myocardium when AHA segments are turned off. */
function restoreNaturalColors(geom: THREE.BufferGeometry, natural: Float32Array): void {
  let attr = geom.getAttribute('color') as THREE.BufferAttribute | undefined;
  if (!attr || attr.count * 3 !== natural.length) {
    attr = new THREE.BufferAttribute(new Float32Array(natural), 3);
    geom.setAttribute('color', attr);
  } else {
    (attr.array as Float32Array).set(natural);
    attr.needsUpdate = true;
  }
}

/**
 * Points `plane` so the cut takes away the half of the heart on the camera's side: three.js keeps the side where
 * `plane.distanceToPoint >= 0`. Kept on the +normal side as before, the kept half stood between the camera and the cut
 * face whenever the camera was on that side, so the depth-tested caps were hidden: from the overview in the three
 * short axes (30 of 30 case-views), and from «Mirar plano de frente», which looks from +normal, in every view (0 of 90
 * showed the face; 90 of 90 now). The stencil caps and the pointer's hit tests share this plane.
 */
export function orientCutPlane(
  plane: THREE.Plane,
  beam: Pick<BeamFrame, 'origin' | 'normal'>,
  eye: { x: number; y: number; z: number },
): void {
  const n = beam.normal;
  const o = beam.origin;
  const side = n.x * (eye.x - o.x) + n.y * (eye.y - o.y) + n.z * (eye.z - o.z) >= 0 ? 1 : -1;
  plane.normal.set(-side * n.x, -side * n.y, -side * n.z);
  plane.constant = side * (n.x * o.x + n.y * o.y + n.z * o.z);
}

/**
 * Derives the parallel front and back clipping planes of a beating 3D thin-section slab straddling `cutPlane`
 * (`|cutPlane.distanceToPoint(p)| <= halfThicknessCm`). Keeps `front.distance >= 0 && back.distance >= 0`.
 */
export function orientSlabPlanes(
  frontPlane: THREE.Plane,
  backPlane: THREE.Plane,
  cutPlane: THREE.Plane,
  halfThicknessCm = SLAB_HALF_THICKNESS_CM,
): void {
  frontPlane.normal.copy(cutPlane.normal);
  frontPlane.constant = cutPlane.constant + halfThicknessCm;
  backPlane.normal.copy(cutPlane.normal).negate();
  backPlane.constant = halfThicknessCm - cutPlane.constant;
}

/**
 * The heart surfaces in `scene`, clipped by `cutPlane` (half cutaway) or `slabPlanes` (thin-section slab).
 * `phaseCount` is the number of evenly spaced phase slots the worker was asked for: each reply fills the slot of its
 * phase, and the heart beats once `MIN_BEATING_PHASES` are filled, showing the nearest filled slot until the rest arrive.
 */
export function createHeartMeshes(
  scene: THREE.Scene,
  cutPlane: THREE.Plane,
  phaseCount: number,
  slabPlanes: { front: THREE.Plane; back: THREE.Plane } = {
    front: new THREE.Plane(),
    back: new THREE.Plane(),
  },
): HeartMeshes {
  const heartMeshes = new THREE.Group();
  scene.add(heartMeshes);
  const meshMaterials: THREE.MeshStandardMaterial[] = [];
  const trace = createTraceUniforms();
  const meshByGroup = new Map<string, THREE.Mesh>();
  const capByGroup = new Map<string, { stencil: THREE.Group; cap: THREE.Mesh }>();
  let capOrder = 0;
  const geomByGroup = new Map<string, THREE.BufferGeometry[]>();
  const lvSegmentsByGeom = new Map<THREE.BufferGeometry, Uint8Array>();
  const lvAoByGeom = new Map<THREE.BufferGeometry, Float32Array>();
  const lvNaturalColorsByGeom = new Map<THREE.BufferGeometry, Float32Array>();
  let segmentKeyShown = '';
  /** The group lit for the structure hover; undefined forces a repaint (a group's mesh just arrived). */
  let litShown: string | null | undefined;
  let phasesReady = 0;
  const filled: boolean[] = [];
  // A single extra slot belongs to the selected cine frame. It never enters nearestFilledSlot.
  let exactFrameId: number | undefined;
  const slotFor = (phase: number, frozenFrameId?: number): number => {
    if (frozenFrameId !== undefined && frozenFrameId === exactFrameId) return phaseCount;
    return phasesReady >= Math.min(phaseCount, MIN_BEATING_PHASES)
      ? nearestFilledSlot(phaseSlot(phase, phaseCount), filled, phaseCount)
      : -1;
  };

  const placementMatrix = new THREE.Matrix4();
  const framePlacement = ({ ex, ey, ez, origin }: HeartFrame): THREE.Matrix4 =>
    placementMatrix.set(
      ex.x, ey.x, ez.x, origin.x,
      ex.y, ey.y, ez.y, origin.y,
      ex.z, ey.z, ez.z, origin.z,
      0, 0, 0, 1,
    );

  const applyFramePlacement = (obj: THREE.Object3D, placement: THREE.Matrix4): void => {
    placement.decompose(obj.position, obj.quaternion, obj.scale);
    obj.updateMatrixWorld(true);
  };

  let lastFrame: HeartFrame | undefined;
  const setFrame = (f: HeartFrame) => {
    // Between posture changes only the origin moves. The renderer updates the world matrices
    // on the ensuing draw, so there is no per-mesh matrix decomposition during a breath.
    if (lastFrame && f.ex === lastFrame.ex && f.ey === lastFrame.ey && f.ez === lastFrame.ez) {
      for (const mesh of meshByGroup.values()) mesh.position.copy(f.origin);
      for (const c of capByGroup.values()) c.stencil.position.copy(f.origin);
      return;
    }
    lastFrame = f;
    const placement = framePlacement(f);
    for (const mesh of meshByGroup.values()) applyFramePlacement(mesh, placement);
    for (const c of capByGroup.values()) applyFramePlacement(c.stencil, placement);
  };

  const addPhase = (reply: MeshReply, f: HeartFrame) => {
    const placement = framePlacement(f);
    const frozen = reply.frozenFrameId !== undefined;
    const slot = frozen ? phaseCount : phaseSlot(reply.phase, phaseCount);
    if (frozen) {
      exactFrameId = reply.frozenFrameId;
      for (const list of geomByGroup.values()) {
        const old = list[slot];
        if (!old) continue;
        lvSegmentsByGeom.delete(old);
        lvAoByGeom.delete(old);
        lvNaturalColorsByGeom.delete(old);
        old.dispose();
        list.length = phaseCount;
      }
    }
    for (const g of reply.groups) {
      if (!g.indices.length) continue;
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(g.positions, 3));
      geom.setIndex(new THREE.BufferAttribute(g.indices, 1));
      geom.setAttribute('normal', new THREE.BufferAttribute(g.normals, 3));
      const naturalColors = buildNaturalVertexColors(g);
      geom.setAttribute('color', new THREE.BufferAttribute(new Float32Array(naturalColors), 3));
      if (g.segments && g.segments.length * 3 === g.positions.length) {
        lvSegmentsByGeom.set(geom, g.segments);
        lvNaturalColorsByGeom.set(geom, naturalColors);
        if (g.ao) lvAoByGeom.set(geom, g.ao);
        segmentKeyShown = '';
      }
      let perPhase = geomByGroup.get(g.id);
      if (!perPhase) {
        perPhase = [];
        geomByGroup.set(g.id, perPhase);
      }
      perPhase[slot] = geom;
      if (!meshByGroup.has(g.id)) {
        const mat = createGroupMaterial(g, trace);
        meshMaterials.push(mat);
        const mesh = new THREE.Mesh(geom, mat);
        mesh.visible = false; // wait for the current mode's layer policy
        applyFramePlacement(mesh, placement);
        meshByGroup.set(g.id, mesh);
        heartMeshes.add(mesh);
        litShown = undefined;

        if (g.id !== 'coronary-arteries' && g.id !== 'coronary-veins') {
          const stencil = createPlaneStencilGroup(geom, cutPlane, 10 + capOrder * 2);
          applyFramePlacement(stencil, placement);
          const capMat = new THREE.MeshStandardMaterial({
            color: new THREE.Color(g.color).multiplyScalar(0.55),
            roughness: 0.72,
            metalness: 0.0,
            side: THREE.DoubleSide,
            stencilWrite: true,
            stencilRef: 0,
            stencilFunc: THREE.NotEqualStencilFunc,
            stencilFail: THREE.ReplaceStencilOp,
            stencilZFail: THREE.ReplaceStencilOp,
            stencilZPass: THREE.ReplaceStencilOp,
          });
          const cap = new THREE.Mesh(new THREE.PlaneGeometry(45, 45), capMat);
          cap.name = g.id;
          stencil.name = g.id;
          cap.renderOrder = 11 + capOrder * 2;
          stencil.visible = cap.visible = false;
          scene.add(stencil, cap);
          capByGroup.set(g.id, { stencil, cap });
          capOrder++;
        }
      }
    }
    if (!frozen && !filled[slot]) {
      filled[slot] = true;
      phasesReady++;
    }
  };

  const update = ({ beam, layers, anatomy, phase, frozenFrameId, fan, segments, structure, hoveredGroup }: HeartFrameState) => {
    const cutMode: NavCutMode = layers.cutMode ?? (layers.cut ? 'half' : 'off');
    if (cutMode === 'slab') orientSlabPlanes(slabPlanes.front, slabPlanes.back, cutPlane);
    const clip =
      cutMode === 'slab' ? [slabPlanes.front, slabPlanes.back] : cutMode === 'half' ? [cutPlane] : [];
    for (const m of meshMaterials) m.clippingPlanes = clip;
    // The beam trace highlights the exact imaging plane on the intact heart AND across the middle of the 3D slab;
    // in half-cut mode the stencil caps already show the flat cut face.
    trace.uTraceOn.value = anatomy && cutMode !== 'half' ? 1 : 0;
    trace.uTraceOrigin.value.set(beam.origin.x, beam.origin.y, beam.origin.z);
    trace.uTraceNormal.value.set(beam.normal.x, beam.normal.y, beam.normal.z);
    trace.uTraceForward.value.set(beam.forward.x, beam.forward.y, beam.forward.z);
    trace.uTraceLateral.value.set(beam.lateral.x, beam.lateral.y, beam.lateral.z);
    trace.uTraceTanHalf.value = Math.tan((fan.sectorDeg * Math.PI) / 360);
    trace.uTraceDepth.value = fan.depthCm;
    // Internal blood cavities show in half-cut or when myocardium is hidden; in slab mode cavities stay open and hollow
    // so the beating myocardial ring, septum, and valves are clearly legible without translucent blood haze.
    const showInnerBlood = layers.chambers && (cutMode === 'half' || !layers.heart);
    const vis: Record<string, boolean> = {
      'lv-myocardium': layers.heart,
      'rv-myocardium': layers.heart,
      'coronary-arteries': layers.heart && !segments.on && cutMode !== 'slab',
      'coronary-veins': layers.heart && !segments.on && cutMode !== 'slab',
      'lv-cavity': showInnerBlood,
      'rv-cavity': showInnerBlood,
      'la-cavity': showInnerBlood,
      'ra-cavity': showInnerBlood,
      'left-atrium': layers.chambers,
      'right-atrium': layers.chambers,
      atria: layers.chambers,
      valves: layers.valves && (cutMode !== 'off' || !layers.heart),
      'aortic-root': layers.vessels,
      'pulmonary-artery': layers.vessels,
      'venae-cavae': layers.vessels,
      'pulmonary-veins': layers.vessels,
      'great-vessels': layers.vessels,
      'thoracic-aorta': layers.vessels,
    };
    const idx = slotFor(phase, frozenFrameId);
    for (const [id, mesh] of meshByGroup) {
      const list = geomByGroup.get(id)!;
      // Live thoracic aorta is built with phase 0. Restore the first live geometry even
      // when leaving a frozen review before enough slots have arrived to start beating.
      const geom = idx === phaseCount ? list[idx] : list[idx] ?? list[0];
      mesh.visible = anatomy && (vis[id] ?? true) && !!geom;
      if (geom && mesh.geometry !== geom) {
        mesh.geometry = geom;
        const c = capByGroup.get(id);
        if (c) for (const sm of c.stencil.children) (sm as THREE.Mesh).geometry = geom;
      }
    }
    for (const [id, c] of capByGroup) {
      const v = meshByGroup.get(id)!.visible && cutMode === 'half';
      c.stencil.visible = v;
      c.cap.visible = v;
      c.cap.position.set(beam.origin.x, beam.origin.y, beam.origin.z);
      c.cap.lookAt(
        beam.origin.x + beam.normal.x,
        beam.origin.y + beam.normal.y,
        beam.origin.z + beam.normal.z,
      );
    }
    // never in the exam; with the segment layer on the map sends no structure hover and the myocardium shows segments
    const directGroup = hoveredGroup && hoveredGroup !== 'lv-myocardium' ? hoveredGroup : null;
    const lit = anatomy && !segments.on ? (directGroup ?? structureHoverTarget(structure)) : null;
    if (lit !== litShown) {
      for (const [id, mesh] of meshByGroup)
        (mesh.material as THREE.MeshStandardMaterial).emissive.copy(id === lit ? STRUCTURE_LIFT : NO_LIFT);
      litShown = lit;
    }
    const segKey = `${segments.on ? 1 : 0}|${segments.model}|${segments.selected ?? '-'}|${segments.hovered ?? '-'}`;
    if (segKey !== segmentKeyShown) {
      const lvMesh = meshByGroup.get('lv-myocardium');
      if (lvMesh) {
        if (segments.on) {
          for (const [geom, codes] of lvSegmentsByGeom)
            paintSegments(
              geom,
              codes,
              lvAoByGeom.get(geom),
              segments.model,
              segments.selected,
              segments.hovered,
            );
        } else {
          for (const [geom, natural] of lvNaturalColorsByGeom) restoreNaturalColors(geom, natural);
        }
        segmentKeyShown = segKey;
      }
    }
  };

  return {
    meshByGroup,
    lvSegmentsByGeom,
    phasesReady: () => phasesReady,
    slotFor,
    addPhase,
    setFrame,
    update,
  };
}

function createPlaneStencilGroup(
  geometry: THREE.BufferGeometry,
  plane: THREE.Plane,
  renderOrder: number,
): THREE.Group {
  const group = new THREE.Group();
  const baseMat = new THREE.MeshBasicMaterial({
    depthWrite: false,
    depthTest: false,
    colorWrite: false,
    stencilWrite: true,
    stencilFunc: THREE.AlwaysStencilFunc,
    clippingPlanes: [plane],
  });
  const backMat = baseMat.clone();
  // Material.clone() copies each Plane. Both stencil passes must follow the live
  // transducer plane, including after a fan, while the cap is positioned on that plane.
  backMat.clippingPlanes = baseMat.clippingPlanes;
  backMat.side = THREE.BackSide;
  backMat.stencilFail = backMat.stencilZFail = backMat.stencilZPass = THREE.IncrementWrapStencilOp;
  const backMesh = new THREE.Mesh(geometry, backMat);
  backMesh.renderOrder = renderOrder;
  const frontMat = baseMat.clone();
  frontMat.clippingPlanes = baseMat.clippingPlanes;
  frontMat.side = THREE.FrontSide;
  frontMat.stencilFail =
    frontMat.stencilZFail =
    frontMat.stencilZPass =
      THREE.DecrementWrapStencilOp;
  const frontMesh = new THREE.Mesh(geometry, frontMat);
  frontMesh.renderOrder = renderOrder;
  group.add(backMesh, frontMesh);
  return group;
}
