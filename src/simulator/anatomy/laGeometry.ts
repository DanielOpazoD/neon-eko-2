import { sdEllipsoid, smax } from './sdf';

export const LA_POSTERIOR_RATIO = 0.72;

export const LA_WALL_CM = 0.25;
/** Physiological adult left atrial free wall thickness (cm) for analytic hearts (1.6 mm; Rodero CT keeps LA_WALL_CM). */
export const LA_WALL_ANALYTIC_CM = 0.16;
export const RA_WALL_CM = 0.22;
/** Physiological adult right atrial free wall thickness (cm) for analytic hearts (1.6 mm; Rodero CT keeps RA_WALL_CM). */
export const RA_WALL_ANALYTIC_CM = 0.16;
export const LAA_WALL_CM = 0.18;


/** Thickness (cm) of the muscular interatrial septum; the fossa thins it, shared with GLSL. */
export const IAS_MUSCULAR_CM = 0.55;
/** Physiological muscular IAS thickness (cm) for analytic hearts (2.8 mm muscular rim → 1.6 mm fossa ovalis). */
export const IAS_MUSCULAR_ANALYTIC_CM = 0.28;
/**
 * The septum's thickness (cm) at `fo`, the distance from the fossa's centre in units of its half-axes (decision 369): the
 * fossa's membrane, IAS_FOSSA_CM, out to IAS_FOSSA_EDGE_FROM, rising smoothly to the muscular septum by
 * IAS_FOSSA_EDGE_TO. A limbus of 0.7 cm stood as a step between the two (0.12 inside 1, 0.7 to 1.3, 0.55 beyond), and the
 * great-vessel short axis cut 1.2 mm of membrane and 7.3 mm of limbus 5 mm apart. Over one half-axis, about 6.5 mm, the
 * right atrium's face turns without most of the corners it had over 4 mm (decision 384); by 2.2 the septum thins out of range.
 */
export function iasThickness(fo: number, fossaCm: number): number {
  const t = Math.min(
    1,
    Math.max(0, (fo - IAS_FOSSA_EDGE_FROM) / (IAS_FOSSA_EDGE_TO - IAS_FOSSA_EDGE_FROM)),
  );
  return fossaCm + (IAS_MUSCULAR_CM - fossaCm) * t * t * (3 - 2 * t);
}
/** Smooth IAS thickness profile with explicit muscular rim thickness (cm). Shared with GLSL. */
export function iasThicknessFor(fo: number, fossaCm: number, muscularCm: number): number {
  const t = Math.min(
    1,
    Math.max(0, (fo - IAS_FOSSA_EDGE_FROM) / (IAS_FOSSA_EDGE_TO - IAS_FOSSA_EDGE_FROM)),
  );
  return fossaCm + (muscularCm - fossaCm) * t * t * (3 - 2 * t);
}
/** Slope of the right face's extra relief around the fossa, per unit elliptical radius. */
export function iasThicknessSlope(fo: number, fossaCm: number, muscularCm: number): number {
  const span = IAS_FOSSA_EDGE_TO - IAS_FOSSA_EDGE_FROM;
  const t = Math.min(1, Math.max(0, (fo - IAS_FOSSA_EDGE_FROM) / span));
  return (muscularCm - fossaCm) * 6 * t * (1 - t) / span;
}
export const IAS_FOSSA_CM = 0.16;
/** Legacy thin fossa membrane preserved exclusively for `atrialVolumeReference` (Rodero CT fit). */
export const IAS_FOSSA_REF_CM = 0.12;
export const IAS_FOSSA_EDGE_FROM = 0.8;
export const IAS_FOSSA_EDGE_TO = 1.8;
/**
 * How far (cm) the septum bows toward the right atrium at the fossa's centre (decision 369): with the ventricular
 * contraction, as the left atrium fills and its pressure rises over the right's (the v wave), plus a signed
 * hemodynamic baseline bias (`biasCm`: positive bows persistently into RA in elevated LAP/MS/MR/HFpEF; negative bows
 * leftward into LA in pulmonary hypertension / elevated RAP > LAP), fading to nothing by IAS_BOW_REACH.
 */
export const IAS_BOW_CM = 0.25;
export const IAS_BOW_REACH = 1.8;
export function iasBow(fo: number, contraction: number, biasCm: number): number {
  const reach = biasCm < 0 ? IAS_BOW_REACH * 2.35 : IAS_BOW_REACH;
  const t = Math.min(1, fo / reach);
  const swing = biasCm < 0 ? IAS_BOW_CM * 0.35 : IAS_BOW_CM;
  return (swing * contraction + biasCm) * (1 - t * t * (3 - 2 * t));
}
/** Radial derivative d(iasBow)/d(fo) for the analytical interatrial septal surface normal. Shared with GLSL. */
export function iasBowSlope(fo: number, contraction: number, biasCm: number): number {
  const reach = biasCm < 0 ? IAS_BOW_REACH * 2.35 : IAS_BOW_REACH;
  if (fo <= 0 || fo >= reach) return 0;
  const t = fo / reach;
  const swing = biasCm < 0 ? IAS_BOW_CM * 0.35 : IAS_BOW_CM;
  return (-6 * (swing * contraction + biasCm) * t * (1 - t)) / reach;
}
/**
 * Signed interatrial septal bowing baseline (cm, positive toward RA, negative leftward into LA) derived from
 * resting chamber volumes, right atrial pressure, and mitral valve hemodynamics.
 */
export function iasBowBiasFromCase(
  anatomy: { la: { volumeMl: number }; ra: { volumeMl: number }; pericardium: { tamponade: number } },
  hemodynamics: {
    rapMmHg: number;
    mvEffectiveAreaCm2?: number;
    regurgitation: { mr?: { eroaCm2: number } };
  },
): number {
  const laVol = anatomy.la.volumeMl;
  const raVol = anatomy.ra.volumeMl;
  const rap = hemodynamics.rapMmHg;
  // Right atrial pressure/volume overload (e.g. severe pulmonary hypertension): IAS bows leftward into LA.
  if (rap >= 10 && raVol > laVol + 10) {
    const excess = Math.min(1, (raVol - laVol - 10) / 30);
    return -(0.125 + 0.035 * excess);
  }
  // Tamponade diastolic pressure equalization: mild neutral-to-leftward shift.
  if (anatomy.pericardium.tamponade > 0.3 && rap >= 12) return -0.05;
  // Left atrial pressure/volume overload (MS, severe MR, HFrEF, HFpEF, AS, HOCM): sustained rightward bowing into RA.
  const volTerm = Math.max(0, (laVol - 56) / 44) * 0.11;
  const msTerm = hemodynamics.mvEffectiveAreaCm2 !== undefined && hemodynamics.mvEffectiveAreaCm2 < 1.6 ? 0.06 : 0;
  const mrEroa = hemodynamics.regurgitation.mr?.eroaCm2 ?? 0;
  const mrTerm = mrEroa >= 0.25 ? 0.03 : 0;
  const rapCounter = Math.max(0, (rap - 8) / 10) * 0.04;
  return Math.max(0, Math.min(0.15, volTerm + msTerm + mrTerm - rapCounter));
}
/** Share of the mitral annulus's descent the fossa follows (decision 369), as the right atrial roof does (decision 149). */
export const IAS_FOSSA_DESCENT_SHARE = 0.5;
/**
 * The left face of the septum, cm to the left of the septal plane (decision 327): fixed, wherever the septum thins or
 * thickens. The slab was centred on the plane, so on the left the fossa's membrane sat 2.2 mm deeper than the muscular
 * septum and the limbus 0.8 mm prouder, and the left atrial blood stepped 3.4 mm toward the right atrium over the fossa in
 * the four-chamber view. Seen from the left atrium the septum is flat; the fossa ovalis is a depression of the right atrial
 * side, with its limbus around it.
 */
export const IAS_LEFT_FACE_CM = IAS_MUSCULAR_CM / 2;
/**
 * Where the left atrium's body comes within LA_SEPTAL_FLAT_CM of the septal plane its medial wall is the septum, and
 * over the next LA_SEPTAL_TAPER_CM the wall eases back to the body's own shape (decision 327). The ellipsoid met the plane
 * only around its equator, so over the rest of the septal area its own wall, fat and a thicker septum stacked between the
 * atria: 7-11 mm from blood to blood, 2-3.4 cm below the annulus, and a 4.5 mm step of the atrium's septal border where
 * the wall began. Beyond the taper the interatrial groove, with its fat, is anatomy. Published value: none found for the
 * extent of the flat septal face; the two lengths are declared as an assumption.
 */
export const LA_SEPTAL_FLAT_CM = 0.7;
export const LA_SEPTAL_TAPER_CM = 0.5;
/**
 * In the septal corner above the annulus (decision 318) the gap closed is wider, LA_CORNER_FLAT_CM: the ellipsoid tapers
 * toward the annulus and lies 1.2-1.35 cm from the plane where the four-chamber view cuts the crux. The corner used to be
 * a prism of the atrium's whole central section, which reached the plane also in front of the atrium, behind the aortic
 * root, where the right atrium meets the outflow tract across the membranous septum (decision 222); bounded by the
 * ellipsoid's own chord it stops short of the root.
 */
export const LA_CORNER_FLAT_CM = 1.5;
/**
 * In front, the septal corner ends this (cm) past the straight anterior edge of the mitral annulus, the aortomitral
 * curtain, measured along the valve's own anterior axis (decision 327): the atrium's base sits on the annulus and its
 * anterior wall there is the curtain, behind the aortic root, where the right atrium reaches the outflow tract across the
 * membranous septum (decision 222). A corner that ran on to the atrium's whole section reached in front of the curtain
 * and met that right atrium. The edge runs 22° obliquely to the heart's y, and the four-chamber plane cuts the septal
 * corner 2.9-3.5 mm in front of it: bounded along y at 0.1 cm the corner kept that cut but reached 8-11 mm in front of
 * the edge beside the septum, over the membranous septum and the central fibrous body, and stood 3-5 mm proud of the
 * atrium's anterior wall (a tooth a basal short axis would show); the curtain's own filler, drawn in front of the edge,
 * met the four-chamber cut as a bright tooth under the septal hinge. Bounded along the edge's normal, read at the septal
 * face, 0.5 cm keeps the four-chamber corner and stops the reach; in front of it, basal of the hinge, the curtain is drawn.
 */
export const LA_CORNER_ANTERIOR_MARGIN_CM = 0.5;
/**
 * Where a fill leaves the atrium within this (cm) of the septal plane the septum is drawn and the right atrium meets its
 * face (decision 327); farther, over the taper, the groove with its fat is anatomy. The bare ellipsoid keeps the 0.45 cm
 * of decision 222 for the same decision; the fills touch the plane exactly, so a tolerance that wide drew septum in front
 * of the atrium, between the outflow tract and the right atrium at the membranous septum.
 */
export const LA_TOUCH_CM = 0.3;
/**
 * Least tissue (cm) between the right atrial blood and the left atrial blood anywhere (decision 327): where the septum
 * stands the right atrium stops at its face; in front of the left atrium, where the right atrium passes the plane toward
 * the membranous septum (decision 222), it keeps this much, the thin anterosuperior septum behind the aortic root. The
 * release of decision 222 reads the bare ellipsoid, and where a fill brought the left atrium to the plane it let the right
 * atrium through the slab: blood against blood over 0.1-0.34 cm² in five cases and a septum thinned to 0.5-2 mm over
 * 0.4-1.6 cm² in all. Published: the septum is 2-6 mm thick by TEE and thinnest, 1-2 mm, at the fossa; the thickness of
 * its anterosuperior part behind the root was not found, so 0.3 cm is declared as an assumption.
 */
export const RA_LA_MIN_CM = 0.3;
/**
 * Height (cm) above the annulus of the base the atrium keeps down to the hinge (decision 318): in the septal corner it
 * reaches the septum there wherever its own section does at its centre, and all around (decision 328) its wall flares
 * from the annulus up to that section.
 */
export const LA_CORNER_HEIGHT_CM = 1.2;
/**
 * The atrium's base sits on the whole annulus (decision 328): from the hinge up its wall flares LA_BASE_FLARE cm per cm
 * of height until, LA_CORNER_HEIGHT_CM above the hinge, the body's own section takes over. The ellipsoid tapered to a tip
 * above the annulus: inside the ring the orifice column drew the atrium, but 3 mm outside the ring (normal case, 24
 * azimuths) the blood lay more than 2.5 cm above the hinge behind 6-19 mm of fat, and under the anterior hinge of the
 * two-chamber view 10 mm of fat and fibrous filler stood where the atrium is. The atrial walls rise from the annulus
 * (the atrial volume is traced to the annular plane, ASE 2015); no published value for the flare was found, so 0.5
 * (27°, 0.6 cm of widening over the corner's height) is declared as an assumption.
 */
export const LA_BASE_FLARE = 0.5;
/**
 * How far (cm) the flare may stand beyond the body's widest section: the ellipsoid's anterior reach at the lateral end of
 * the straight edge, where the two-chamber view cuts the anterior hinge, is the hinge itself, so bounded by the section
 * exactly the flare left 12 mm of atrial wall along the beam there (a bound tangent to the beam stretches the wall band).
 * The blend with the body rounds the step. Declared as an assumption, like the flare.
 */
export const LA_BASE_SECTION_SLACK_CM = 0.3;
/**
 * Over the lateral arc of the annulus the base is a shelf over the atrioventricular groove (decision 366): nothing up to
 * LA_BASE_SHELF_RISE_CM above the hinge, LA_BASE_SHELF_CM beyond the annulus outline from LA_BASE_SHELF_FULL_CM up, where
 * the lateral wall (`laLateralWallSdf`) rises from it. In the mean CT heart (Rodero et al. 2021) the cavity's lateral edge
 * on the four-chamber plane lies inside the ring 2–4 mm above the hinge and 8–12 mm beyond it at 6–8 mm: the atrial floor
 * reaches out over the top of the ventricular wall. The flare of decision 328 widened 27° from the hinge up to 12 mm and
 * stepped 9–18 mm back to a body 6–13 mm medial of the lateral hinge: a wedge pointing laterally in the four-chamber view.
 * The reach (the lateral wall's stand) is declared as an assumption.
 */
export const LA_BASE_SHELF_CM = 0.5;
/** How far (cm) past the shelf the flare may reach where none of the base takes the shelf (decision 385). */
export const LA_BASE_FLARE_RELEASE_CM = 2;
export const LA_BASE_SHELF_RISE_CM = 0.3;
export const LA_BASE_SHELF_FULL_CM = 0.6;
/** How far (cm) beyond the annulus outline the shelf reaches `dz` cm above the hinge. Shared with GLSL. */
export function laBaseShelf(dz: number): number {
  return (
    LA_BASE_SHELF_CM *
    Math.min(
      1,
      Math.max(0, (dz - LA_BASE_SHELF_RISE_CM) / (LA_BASE_SHELF_FULL_CM - LA_BASE_SHELF_RISE_CM)),
    )
  );
}
/**
 * How much of the shelf a point of the base takes (0–1), from its direction (dx, dy) from the mitral centre in the hinge
 * plane: all of it within LA_SHELF_COS_FULL of the lateral direction, none beyond LA_SHELF_COS_FROM, the flare of
 * decision 328 elsewhere (around the septal corner and the curtain the base keeps its own rules). Shared with GLSL.
 */
export function laBaseLateralShare(dx: number, dy: number): number {
  const c = dx / Math.max(1e-6, Math.sqrt(dx * dx + dy * dy));
  const t = Math.min(
    1,
    Math.max(0, (c - LA_SHELF_COS_FROM) / (LA_SHELF_COS_FULL - LA_SHELF_COS_FROM)),
  );
  return t * t * (3 - 2 * t);
}
export const LA_SHELF_COS_FULL = 0.85;
export const LA_SHELF_COS_FROM = 0.5;
/**
 * The lateral wall of the left atrium (decision 366): it stands LA_LATERAL_HINGE_CM beyond the lateral mitral hinge, over
 * the lateral arc of the annulus (LA_LATERAL_WALL_HALF_AP_CM in front of and behind the hinge's depth), from the shelf up
 * to the body's equator (LA_LATERAL_WALL_HOLD, a fraction of its half length above the centre), and eases back into the
 * body by LA_LATERAL_WALL_TOP, where in the CT heart the wall curves medially toward the roof (26–30 mm above the hinge).
 * Held to a height above the hinge instead, it reached the narrow roof at end-diastole, when the annulus stands high, and
 * the atrial emptying fraction fell 4–7 points. Its corners in front and behind round with LA_LATERAL_WALL_ROUND_CM. The body,
 * sized to its volume and centred on the septum, stands 6–13 mm medial of the lateral hinge; widening its whole lateral
 * half to the hinge cost the volume fit 12–35 % of the body (a shorter atrium and fat between the atria under its roof).
 */
export const LA_LATERAL_HINGE_CM = 0.5;
export const LA_LATERAL_WALL_HALF_AP_CM = 0.8;
/**
 * How much further forward (cm) the left atrium's lateral wall reaches than the right's (decision 385), in full
 * LA_LATERAL_WALL_FRONT_RAMP_CM lateral of the body's centre: its front face, 1 cm in front of the hinge's depth, left
 * 1-2 cm of wall cut obliquely and fat between the atrium and the aortic root in the five-chamber view.
 */
export const LA_LATERAL_WALL_FRONT_CM = 0.4;
/** Additional anterior reach (cm) of the unobstructed lateral LA wall (faded out under pericardial effusion compression). */
export const LA_LATERAL_WALL_FRONT_FREE_CM = 0.2;
export const LA_LATERAL_WALL_FRONT_RAMP_CM = 1;
/** The band's centre lies this far (cm) in front of the lateral hinge's depth, where the four-chamber plane crosses the ring. */
export const LA_LATERAL_WALL_AHEAD_CM = 0.2;
export const LA_LATERAL_WALL_HOLD = 0;
export const LA_LATERAL_WALL_TOP = 0.9;
export const LA_LATERAL_WALL_ROUND_CM = 0.5;
/**
 * The blend of the lateral wall's fill with the body and its prism (cm), from nothing at the shelf's rise to whole
 * LA_LATERAL_WALL_BLEND_CM higher: blended down to the floor, the union bulged the dilated atria 1–2.5 mm over the hinge
 * under the shelf (HFrEF at mid-systole: 7.3 mm beyond the hinge 2 mm above it, 4.8 without the wall). Shared with GLSL.
 */
export const LA_LATERAL_WALL_BLEND_CM = 0.4;
export function laLateralWallBlend(h: number): number {
  // (never quite nothing: smin divides by its blend)
  return Math.max(
    LA_LATERAL_WALL_BLEND_MIN_CM,
    LA_LATERAL_WALL_BLEND_CM *
      Math.min(1, Math.max(0, (h - LA_BASE_SHELF_RISE_CM) / LA_LATERAL_WALL_BLEND_CM)),
  );
}
export const LA_LATERAL_WALL_BLEND_MIN_CM = 0.0001;
/**
 * Transfer width from the lower free wall to the shoulder. The odd polynomial
 * integrates to zero in the material height w, with zero value and slope at
 * both ends. Blend out at the annulus so the insertion never moves.
 * Shared by both atria. Peak excursion is 0.86 mm before clipping.
 */
export function atrialShoulderOffset(w: number, h: number): number {
  const t = Math.min(1, Math.max(-1, w / 0.72));
  const e = 1 - t * t;
  const u = Math.min(1, Math.max(0, (h - 0.16) / 0.6));
  return 0.3 * t * e * e * u * u * (3 - 2 * u);
}

/** Transfer height from the flanks to the main reservoir between the
 * venous insertions. The unsupported span migrates posteriorly as the
 * chamber dilates. The biquadratic has zero slope at both margins. */
export function laReservoirSpan(uy: number, dilation: number): number {
  const u = (uy - 0.39 + 0.5 * dilation) / 0.65;
  const span = Math.max(0, 1 - u * u);
  return (1.0 - dilation) * (span * span - 0.30 + 0.61 * dilation);
}

/** Redistribute dome height from the inner arch to the posterior and septal
 * shoulders. The pole stays fixed and the turn into each wall remains smooth. */
export function laRoofShoulder(ux: number, uy: number): number {
  const r2 = ux * ux + 0.7 * uy * uy;
  return 0.075 * r2 * (r2 - 0.75) / (1 + r2 * r2);
}

/**
 * Signed distance to the lateral wall's fill at (x, y), `h` cm above the hinge at this azimuth and `w` (a fraction of the
 * body's half length) above its centre: `xLat` is the wall's stand, `yArc` the depth of the lateral hinge, `laX` the body's
 * centre. Shared with GLSL.
 */
export function laLateralWallSdf(
  x: number,
  y: number,
  h: number,
  w: number,
  laX: number,
  xLat: number,
  yArc: number,
  hold: number,
  top: number,
  front: number,
): number {
  const t = Math.min(1, Math.max(0, (w - hold) / (top - hold)));
  const xWall = xLat + (laX - xLat) * t * t * (3 - 2 * t);
  // the lateral face and the front and back faces, their corners rounded
  const r = LA_LATERAL_WALL_ROUND_CM;
  // (the front face comes forward with the distance from the centre: at its full reach there it stood as a step in front
  // of the body, 9.8 mm along the four-chamber border of the normal atrium, decision 385)
  const f = Math.min(1, Math.max(0, (x - laX) / LA_LATERAL_WALL_FRONT_RAMP_CM));
  const fy = (front * f * f * (3 - 2 * f)) / 2;
  const qx = x - xWall + r,
    qy = Math.abs(y - yArc - fy) - LA_LATERAL_WALL_HALF_AP_CM - fy + r;
  const dXY =
    Math.sqrt(Math.max(qx, 0) * Math.max(qx, 0) + Math.max(qy, 0) * Math.max(qy, 0)) +
    Math.min(Math.max(qx, qy), 0) -
    r;
  return Math.max(dXY, LA_BASE_SHELF_RISE_CM - h, laX - x);
}
/**
 * The base's signed distance: the septal corner (the medial half of the section at zRef, decisions 318 and 327) united
 * with the flared annulus outline (`outlineSdf` is the D-shaped outline's distance in the hinge plane), a shelf over the
 * lateral arc (`lateralShare`, decision 366). Both lie between
 * the hinge and zRef, behind the curtain (read at the face) and clear of the septal face by the corner's offset; the
 * corner is bounded by the body's section at zRef, the flare by its widest section (`dCrossEq`, at the equator): at zRef
 * the body's rounded posterior edge sits 2-3 mm inside its clip plane, and bounded by that section the flare left
 * 14 mm of atrial wall over the posterior annulus. Shared with GLSL.
 */
export function laBaseSdf(
  x: number,
  laX: number,
  xFace: number,
  cornerOff: number,
  z: number,
  zRef: number,
  zHinge: number,
  dCrossRef: number,
  dCrossEq: number,
  rootClearBase: number,
  outlineSdf: number,
  lateralShare: number,
): number {
  const dz = zHinge - z;
  const shared = Math.max(xFace + cornerOff - x, zRef - z, -dz, rootClearBase);
  // the flare's lateral bound: the widest section with its slack at the hinge, the section at zRef where the body takes
  // over, so no shoulder stands between them
  const t = Math.min(1, Math.max(0, dz / (zHinge - zRef)));
  const bound = (dCrossEq - LA_BASE_SECTION_SLACK_CM) * (1 - t) + dCrossRef * t;
  // over the lateral arc the base is a shelf over the groove that the lateral wall rises from (decision 366)
  // (over the lateral arc the flare stops at the shelf: it went on widening past the lateral wall, up to the section at
  // zRef, where it ended flat, a triangle of 2-5 mm standing out of the wall, decision 385)
  const flare = Math.max(
    Math.min(LA_BASE_FLARE * dz, LA_BASE_SHELF_CM + (1 - lateralShare) * LA_BASE_FLARE_RELEASE_CM),
    laBaseShelf(dz) * lateralShare,
  );
  return Math.min(
    Math.max(shared, dCrossRef, x - laX),
    Math.max(shared, bound, outlineSdf - flare),
  );
}
/**
 * The curtain bound of the base is read this far (cm) medial of the point, and never medial of the septal face: at the
 * face it is the corner's bound of decision 327 (the slab is drawn from it), and away from the face it follows the
 * oblique edge within 0.26 cm (the edge runs 22° to y), where read at the face it stood 1 cm behind the edge at the
 * anterior hinge of the two-chamber view and kept the base from it.
 */
export const LA_BASE_BOUND_READ_CM = 0.7;
/**
 * How far (cm) the atrium's medial face stands off the septal plane where its body's medial chord is `gap` from it: none
 * up to `flat`, the whole gap beyond `flat` + LA_SEPTAL_TAPER_CM.
 */
export function laMedialFaceOffset(gap: number, flatCm: number): number {
  // (`flat` is a reserved word in GLSL, where this function is mirrored)
  const t = Math.min(1, Math.max(0, (gap - flatCm) / LA_SEPTAL_TAPER_CM));
  return gap * t * t * (3 - 2 * t);
}

/**
 * The posterior extension reaches the atrioventricular groove above the coronary sinus (decision 330).
 * Its wall meets the descending aorta near the fixed tangent plane and rounds into the surrounding free wall.
 * The reservoir is expressed mostly by motion of the anterior wall, roof and sides.
 */
export const LA_POSTERIOR_FLOOR_DROP_CM = 0.35;
/**
 * Radial fraction of the atrial body at end-diastole (decision 330; 0.84 before it, decision 149). With the posterior
 * wall and its footprint fixed in the thorax, the same radial scale emptied the atrium less: the normal case's emptying
 * fraction fell from 39 % to 34 % against 35-65, and every case lost 3-5 points. The scale now moves the anterior wall,
 * the roof and the sides of the body and the footprint's edges by half, with the posterior wall, the groove and the
 * base on the annulus fixed, so it is set deeper, 0.70 (the AP span of the normal atrium then changes 0.9 cm over the
 * beat, as the aortic root's 1 cm on M-mode), which gives the normal case 36 %; a dilated atrium still empties less (up
 * to +0.1 at 120 mL). The published total emptying fraction of a normal atrium is higher than the model's (the
 * guideline range's upper half), so this is not a limit; what the model lacks is a broad floor for the annular piston.
 */
export const LA_RESERVOIR_MIN = 0.7;
/**
 * Beside the aortic root the left atrium keeps its end-systolic size through the beat (decision 341): its anterior wall
 * lies on the root's posterior wall, and in M-mode the two move together. Scaled whole with the reservoir and the kick,
 * the atrium's front left the root by 10 mm at end-diastole in the normal case's long axis (2.4 at end-systole), and fat,
 * the pericardium and lung filled the space. Within LA_ROOT_HOLD_NEAR_CM of the root's outer wall the body keeps its full
 * radial size, easing back to the scale of the moment by LA_ROOT_HOLD_FAR_CM; between the annulus and the sinotubular
 * junction (root coordinate t), faded in over its first LA_ROOT_HOLD_T_FADE_CM and out over its last.
 */
export const LA_ROOT_HOLD_NEAR_CM = 0.3;
export const LA_ROOT_HOLD_FAR_CM = 0.8;
export const LA_ROOT_HOLD_T_MAX_CM = 2.0;
export const LA_ROOT_HOLD_T_FADE_CM = 0.4;
/**
 * The hold starts this far lateral of the septum's left face and is whole twice as far: at the septal edge of the root the
 * right atrium meets it across the membranous septum (decisions 222 and 335), and a held atrium drew the interatrial
 * septum there, 0.5 cm in front of the root.
 */
export const LA_ROOT_HOLD_SEPTAL_CM = 0.5;
/**
 * How much of its full size the atrium keeps at a point (0–1) from the root coordinate t, the root's outer wall and how
 * far lateral of the septum's left face the point lies.
 */
export function laRootHold(rootT: number, rootOuter: number, lateralCm: number): number {
  if (rootT < -LA_ROOT_HOLD_T_FADE_CM || rootT > LA_ROOT_HOLD_T_MAX_CM) return 0;
  const sx = Math.min(1, Math.max(0, lateralCm / LA_ROOT_HOLD_SEPTAL_CM - 1));
  const q = Math.min(
    1,
    Math.max(0, (rootOuter - LA_ROOT_HOLD_NEAR_CM) / (LA_ROOT_HOLD_FAR_CM - LA_ROOT_HOLD_NEAR_CM)),
  );
  const a = Math.min(1, Math.max(0, (rootT + LA_ROOT_HOLD_T_FADE_CM) / LA_ROOT_HOLD_T_FADE_CM));
  const b = Math.min(1, Math.max(0, (LA_ROOT_HOLD_T_MAX_CM - rootT) / LA_ROOT_HOLD_T_FADE_CM));
  return (
    (1 - q * q * (3 - 2 * q)) * a * a * (3 - 2 * a) * b * b * (3 - 2 * b) * sx * sx * (3 - 2 * sx)
  );
}
/**
 * Radial scale of the posterior wall's footprint for a radial scale `bo` of the body (decision 330): half the body's
 * change. The posterior wall itself does not move; its lateral edges, where the sides of the atrium meet it, follow the
 * sides by half (2 mm where the body's sides move 4). Shared with GLSL.
 */
export function laFootprintScale(bo: number): number {
  return 0.5 * (1 + bo);
}
/**
 * Where the left atrium's floor behind the annulus lies (decision 330): LA_FLOOR_Y_CM, the atrioventricular groove in
 * the heart frame, whatever the atrium's size. The posterior prism descends to it; the body's own inferoposterior clip
 * (LA_POSTERIOR_RATIO of the AP radius below the centre) lies LA_POSTERIOR_FLOOR_DROP_CM above it, and the declared AP
 * span runs from the groove to the body's anterior pole, so an atrium with a wider span grows forward, toward the root,
 * as the posterior aortic wall is its anterior one and the posterior wall and the groove are the thorax's. −2.97 cm is
 * the normal case's floor before the change (centre y −1.3, AP radius 1.83, drop 0.35). With the centre fixed instead,
 * the heart failure atrium's floor went 0.5 cm lower, into the column, and the long axis showed the aorta 1 cm behind
 * its groove. The centre's other coordinates keep the rules of decision 291 (the septal overlap sets x, the body's own
 * height z); placing the centre at a fixed depth in front of the wall was tried and discarded, because in this heart
 * frame the torso's anterior is medial, toward the root and toward the annulus at once, and the dilated atria then sat
 * so low that the root took up to 1.4 cm of their AP span, or so far into the septal plane that the fit doubled their
 * width. Where the dilated body crosses the wall plane it is clipped flat against the column and the fit gives the
 * volume back across and in height.
 */
export const LA_FLOOR_Y_CM = -2.97;

// Dimensionless shape parameters of the analytic substitute. The roof has a slightly
// steeper transverse than AP arch. The posterior curve is tangent over the descending aorta.
// Upper-body shoulder. The equator, pole and annular half are fixed points of the map.
export const LA_ROOF_SHOULDER = 0.75;
export function laEllipsoidZ(z: number, cz: number, rz: number, shoulder = LA_ROOF_SHOULDER): number {
  const w = Math.max(0, Math.min(1, (cz - z) / rz));
  return z + rz * shoulder * w * w * (1 - w);
}

export const LA_DOME_TRANSVERSE = 0.26;
export const LA_DOME_AP = 0.23;
export const LA_POSTERIOR_GROOVE_CURVATURE = 0.13;
export const LA_POSTERIOR_TRANSVERSE_CURVATURE = 0.20;
export const LA_POSTERIOR_VERTICAL_CURVATURE = 0.32;
export const LA_POSTERIOR_GROOVE_HOLD_CM = 0.65;
export const LA_POSTERIOR_GROOVE_BLEND_CM = 1.0;
/** The vertical curvature starts on the flanks of the contact with the descending aorta. */
export const LA_POSTERIOR_AORTIC_RELEASE_CM = 0.7;
/** Half height of the tangent patch facing the descending aorta, as a share of the atrial half length. */
export const LA_POSTERIOR_CONTACT_HALF_HEIGHT = 0.14;
/**
 * The atrium's AP span is drawn whole in front of the posterior wall (decision 330): the groove's floor at the centre's
 * own x and height keeps at least this (cm) in front of the wall, so the chord from the groove to the anterior pole,
 * where the AP diameter is measured, is not cut by the column. Where it would come closer the centre moves toward the
 * septum and the root (the torso's anterior without its apical part, which would lower the roof): to the right and
 * forward, where a dilated atrium grows, bulging the septum and lifting the root. The heart failure atrium (98 mL),
 * placed by its size alone, had its centre 0.3 cm in front of the wall once the fit had grown it to the left and up
 * (both toward the column here), and its AP diameter read 3.1 cm for 4.7 declared; drawn 1.4 cm forward it reads 5.0.
 * Declared as an assumption.
 */
export const LA_FLOOR_AHEAD_CM = 0.3;
/** The posterior wall plane in the heart frame: unit normal (the torso's posterior) and offset, `dot(p, n) > d` behind it. */
export interface LaPosteriorWall {
  nx: number;
  ny: number;
  nz: number;
  d: number;
}

/** The actual atrial body, including its posterior flattening while keeping an organic rounded roof dome. */
export function leftAtrialFreeSdf(
  x: number,
  y: number,
  z: number,
  cx: number,
  cy: number,
  cz: number,
  rx: number,
  ry: number,
  rz: number,
  zTop: number,
  shoulder = LA_ROOF_SHOULDER,
  flatRoof = true,
): number {
  const d = sdEllipsoid(x, y, laEllipsoidZ(z, cz, rz, shoulder), cx, cy, cz, rx, ry, rz);
  const dPost = smax(d, cy - LA_POSTERIOR_RATIO * ry - y, 0.6);
  return flatRoof ? smax(dPost, zTop + 0.15 * rz - z, 0.5) : dPost;
}

export const IAS_X = -2.35;
/**
 * Centre of the fossa ovalis on the septal plane (heart frame, cm; decision 319): the middle of the septum both atria
 * reach (y −0.93 to −1.05, z −1.15 to −1.55 in five cases). At (−1.6, −2.3) it sat where only the left atrium reached the
 * septum, under the superior vena cava and fat on the right.
 */
export const FOSSA_Y = -0.95;
export const FOSSA_Z = -1.3;

/**
 * Idealized atrial shape: declared AP span plus a volume-constrained transverse/longitudinal scale. The posterior cut
 * retains LA_POSTERIOR_RATIO of the AP radius behind the centre and the anterior side the whole radius; behind the
 * centre the floor lies LA_POSTERIOR_FLOOR_DROP_CM lower (decision 330), so the declared span is the sum.
 */
export function sizedLeftAtrium(k: number, apDiameterCm: number, wall?: LaPosteriorWall) {
  const rx = 2.5 * k,
    ry = (apDiameterCm - LA_POSTERIOR_FLOOR_DROP_CM) / (1 + LA_POSTERIOR_RATIO),
    rz = 2.65 * k;
  // the declared AP span runs from the groove to the anterior pole (decision 330)
  const center = {
    x: IAS_X - 0.35 + rx,
    y: LA_FLOOR_Y_CM + apDiameterCm - ry,
    z: -rz * 0.85,
  };
  if (wall) {
    // and the groove at the centre's x and height keeps in front of the wall, the centre drawn toward the septum and
    // the root where it would not
    const behind =
      center.x * wall.nx +
      LA_FLOOR_Y_CM * wall.ny +
      center.z * wall.nz -
      (wall.d - LA_FLOOR_AHEAD_CM);
    const h = Math.hypot(wall.nx, wall.ny);
    if (behind > 0 && h > 0) {
      center.x -= (behind * wall.nx) / (h * h);
      center.y -= (behind * wall.ny) / (h * h);
    }
  }
  return { center, radii: { x: rx, y: ry, z: rz * 0.88 } };
}

export const ATRIAL_QUADRATURE_POINTS = 8192;
const POINTS = ATRIAL_QUADRATURE_POINTS;
function radicalInverse(i: number, base: number): number {
  let f = 1,
    result = 0;
  while (i > 0) {
    f /= base;
    result += f * (i % base);
    i = Math.floor(i / base);
  }
  return result;
}
export const atrialQuadrature = Float64Array.from(
  { length: POINTS * 3 },
  (_, i) => 2 * radicalInverse(Math.floor(i / 3) + 1, [2, 3, 5][i % 3]!) - 1,
);

/** Numerical volume of the shared clipped atrial body at full nominal annular excursion.
 * Excludes appendage and pulmonary veins (ASE comprehensive TTE 2019, section 4.C.2).
 * This is geometry normalization, not patient calibration or a flow/pressure solver.
 * The corner and the flared base over the annulus (decisions 318 and 328) are not here: `fitOccupiedAtrium` refits the
 * scale by classification afterwards, with them and with what the neighbours take.
 */
export function maximalAtrialBodyVolume(
  k: number,
  excursionCm: number,
  apDiameterCm: number,
): number {
  const { center, radii } = sizedLeftAtrium(k, apDiameterCm);
  const rx = radii.x,
    ry = radii.y,
    cx = center.x,
    cy = center.y;
  const top = center.z - radii.z,
    bottom = excursionCm + 0.25;
  const cz = (top + bottom) / 2,
    rz = (bottom - top) / 2;
  const xFace = IAS_X + IAS_LEFT_FACE_CM;
  let inside = 0;
  for (let i = 0; i < POINTS; i++) {
    const x = cx + rx * atrialQuadrature[3 * i]!,
      y = cy + ry * atrialQuadrature[3 * i + 1]!,
      z = cz + rz * atrialQuadrature[3 * i + 2]!;
    const free = leftAtrialFreeSdf(x, y, z, cx, cy, cz, rx, ry, rz, top);
    // and the body flattened against the septum where it comes close (decision 327), as the classifier draws it
    const u = (y - cy) / ry,
      w = (z - cz) / rz;
    const gap = cx - rx * Math.sqrt(Math.max(0, 1 - u * u - w * w)) - xFace;
    const cross = leftAtrialFreeSdf(cx, y, z, cx, cy, cz, rx, ry, rz, top);
    const flat = Math.max(xFace + laMedialFaceOffset(gap, LA_SEPTAL_FLAT_CM) - x, x - cx, cross);
    if (Math.min(smax(free, xFace - x, 0.3), flat) < 0) inside++;
  }
  return (8 * rx * ry * rz * inside) / POINTS;
}
const cache = new Map<string, number>();
/** Solve the same shape for the declared maximum volume, rather than assuming a universal MAPSE. */
export function atrialScaleForVolume(
  volumeMl: number,
  excursionCm: number,
  apDiameterCm: number,
): number {
  const key = `${volumeMl}|${excursionCm}|${apDiameterCm}`;
  const hit = cache.get(key);
  if (hit !== undefined) return hit;
  let lo = 0.2,
    hi = 3;
  for (let i = 0; i < 20; i++) {
    const mid = (lo + hi) / 2;
    if (maximalAtrialBodyVolume(mid, excursionCm, apDiameterCm) < volumeMl) lo = mid;
    else hi = mid;
  }
  const k = (lo + hi) / 2;
  if (cache.size >= 64) cache.delete(cache.keys().next().value!);
  cache.set(key, k);
  return k;
}
