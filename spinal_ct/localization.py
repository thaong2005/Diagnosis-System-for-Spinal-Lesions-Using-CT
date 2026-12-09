"""CT-only vertebral localization; all coordinates in physical LPS millimetres."""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import SimpleITK as sitk

LEVELS = tuple([f'C{i}' for i in range(1, 8)] +
               [f'T{i}' for i in range(1, 13)] +
               [f'L{i}' for i in range(1, 6)] + ['S1'])

AOSPINE_TARGET_LEVELS = ('T10', 'T11', 'T12', 'L1', 'L2', 'L3', 'L4', 'L5')

UPPER_CERVICAL_LEVELS = ('C1', 'C2')
SUBAXIAL_CERVICAL_LEVELS = ('C3', 'C4', 'C5', 'C6', 'C7')
UPPER_MID_THORACIC_LEVELS = ('T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8', 'T9')
THORACOLUMBAR_CNN_LEVELS = AOSPINE_TARGET_LEVELS
SACRAL_LEVELS = ('S1',)
ANATOMICAL_REFERENCE_LEVELS = UPPER_CERVICAL_LEVELS + SACRAL_LEVELS
AOSPINE_CLASSIFIABLE_LEVELS = (
    SUBAXIAL_CERVICAL_LEVELS + UPPER_MID_THORACIC_LEVELS + THORACOLUMBAR_CNN_LEVELS
)

# Frozen TotalSegmentator 2.18.0 / task total / v2 IDs. These are NOT our IDs:
# backend C1=50, ..., L1=31, ..., S1=26; project C1=1, ..., L1=20, S1=25.
BACKEND_LABEL_IDS = dict(zip(LEVELS, range(50, 25, -1)))


def get_spine_region(level: str) -> str:
    """Return canonical anatomical spine region identifier for a vertebra level."""
    lvl = str(level or '').strip().upper()
    if lvl in UPPER_CERVICAL_LEVELS:
        return 'upper_cervical'
    if lvl in SUBAXIAL_CERVICAL_LEVELS:
        return 'subaxial_cervical'
    if lvl in UPPER_MID_THORACIC_LEVELS:
        return 'upper_mid_thoracic'
    if lvl in THORACOLUMBAR_CNN_LEVELS:
        return 'thoracolumbar'
    if lvl in SACRAL_LEVELS:
        return 'sacral'
    return 'unknown'


def get_region_biomech_config(level: str) -> dict:
    """Return region-calibrated biomechanical, FOV, and AI mode parameters for one level."""
    lvl = str(level or '').strip().upper()
    region = get_spine_region(lvl)

    if region == 'thoracolumbar':
        ai_mode = 'full_3pillar'
        region_label_vi = 'Bản lề ngực–thắt lưng (T10–L5)'
    elif region == 'subaxial_cervical':
        ai_mode = 'regional_2pillar'
        region_label_vi = 'Cột sống cổ dưới (C3–C7)'
    elif region == 'upper_mid_thoracic':
        ai_mode = 'regional_2pillar'
        region_label_vi = 'Cột sống ngực trên–giữa (T1–T9)'
    elif region == 'upper_cervical':
        ai_mode = 'anatomical_reference'
        region_label_vi = 'Cột sống cổ trên (C1–C2)'
    elif region == 'sacral':
        ai_mode = 'anatomical_reference'
        region_label_vi = 'Xương cùng (S1)'
    else:
        ai_mode = 'anatomical_reference'
        region_label_vi = 'Ngoài phân vùng chuẩn'

    if region in ('upper_cervical', 'subaxial_cervical'):
        trans_thresh_mm = 3.8
    elif region == 'upper_mid_thoracic':
        trans_thresh_mm = 3.8
    elif lvl in ('T10', 'T11', 'T12', 'L1', 'L2'):
        trans_thresh_mm = 3.8
    elif lvl == 'L3':
        trans_thresh_mm = 4.5
    elif lvl in ('L4', 'L5'):
        trans_thresh_mm = 5.5
    else:
        trans_thresh_mm = 3.8

    if region in ('upper_cervical', 'subaxial_cervical'):
        disc_angle_thresh_deg, disc_opening_thresh = 20.0, 1.9
    elif region == 'upper_mid_thoracic':
        disc_angle_thresh_deg, disc_opening_thresh = 15.0, 1.7
    elif lvl in ('T10', 'T11', 'T12', 'L1'):
        disc_angle_thresh_deg, disc_opening_thresh = 15.0, 1.6
    else:
        disc_angle_thresh_deg, disc_opening_thresh = 23.0, 2.0

    if region in ('upper_cervical', 'subaxial_cervical'):
        pw_thresh_mm, pw_floor_mm, pw_intact_max_mm, canal_depth_mm = 1.5, 2.2, 0.8, 12.0
    elif region == 'upper_mid_thoracic':
        pw_thresh_mm, pw_floor_mm, pw_intact_max_mm, canal_depth_mm = 1.8, 2.5, 0.9, 13.0
    else:
        pw_thresh_mm, pw_floor_mm, pw_intact_max_mm, canal_depth_mm = 2.0, 2.8, 1.0, 15.0

    if region == 'upper_cervical':
        fov_min_area_mm2, fov_min_height_mm, fov_combo_height_mm, fov_combo_area_mm2 = 60.0, 4.0, 6.0, 90.0
    elif region == 'subaxial_cervical':
        fov_min_area_mm2, fov_min_height_mm, fov_combo_height_mm, fov_combo_area_mm2 = 110.0, 6.0, 8.5, 150.0
    elif region == 'upper_mid_thoracic':
        fov_min_area_mm2, fov_min_height_mm, fov_combo_height_mm, fov_combo_area_mm2 = 180.0, 7.5, 12.0, 275.0
    else:
        fov_min_area_mm2, fov_min_height_mm, fov_combo_height_mm, fov_combo_area_mm2 = 200.0, 8.0, 12.0, 250.0

    if region in ('upper_cervical', 'subaxial_cervical'):
        arch_area_ref_mm2 = 35.0
    elif region == 'upper_mid_thoracic':
        arch_area_ref_mm2 = 55.0
    else:
        arch_area_ref_mm2 = 80.0

    return {
        'level': lvl,
        'region': region,
        'ai_mode': ai_mode,
        'region_label_vi': region_label_vi,
        'trans_thresh_mm': trans_thresh_mm,
        'disc_angle_thresh_deg': disc_angle_thresh_deg,
        'disc_opening_thresh': disc_opening_thresh,
        'pw_thresh_mm': pw_thresh_mm,
        'pw_floor_mm': pw_floor_mm,
        'pw_intact_max_mm': pw_intact_max_mm,
        'canal_depth_mm': canal_depth_mm,
        'fov_min_area_mm2': fov_min_area_mm2,
        'fov_min_height_mm': fov_min_height_mm,
        'fov_combo_height_mm': fov_combo_height_mm,
        'fov_combo_area_mm2': fov_combo_area_mm2,
        'arch_area_ref_mm2': arch_area_ref_mm2,
        'mid_thoracic_border_guard': (lvl in ('T5', 'T6', 'T7', 'T8', 'T9')),
    }


def validate_label_image(image: sitk.Image, labels: sitk.Image) -> None:
    from spinal_ct.review import same_geometry
    if not same_geometry(image, labels):
        raise ValueError('Vertebral label geometry mismatch.')
    values = sitk.GetArrayViewFromImage(labels)
    # Bound validation temporaries for large CT volumes, including float inputs.
    for plane in values:
        if not np.isin(plane, np.arange(len(LEVELS)+1)).all():
            raise ValueError('Invalid vertebral label in label map.')


def load_backend_labels(image: sitk.Image, path: Path) -> sitk.Image:
    """Validate and remap a --ml output without interpolation or changing geometry."""
    from spinal_ct.review import same_geometry
    raw = sitk.ReadImage(str(path))
    if not same_geometry(image, raw):
        raise ValueError('Backend label geometry mismatch.')
    values = sitk.GetArrayViewFromImage(raw)
    lookup = np.zeros(51, dtype=np.uint8)
    for project_id, level in enumerate(LEVELS, 1):
        lookup[BACKEND_LABEL_IDS[level]] = project_id
    combined = np.empty(values.shape, dtype=np.uint8)
    allowed = [0, *BACKEND_LABEL_IDS.values()]
    for z, plane in enumerate(values):
        if not np.isin(plane, allowed).all():
            raise ValueError('Unexpected label in TotalSegmentator 2.18.0 vertebral output.')
        combined[z] = lookup[plane.astype(np.uint8)]
    labels = sitk.GetImageFromArray(combined)
    labels.CopyInformation(image)
    return labels


def label_statistics(labels: sitk.Image, reference: sitk.Image):
    """One label-statistics pass; do not compute unused, expensive surface measures."""
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.SetComputePerimeter(False)
    stats.SetComputeFeretDiameter(False)
    stats.SetComputeOrientedBoundingBox(False)
    measured = sitk.Cast(labels, sitk.sitkUInt8)
    # NIfTI-1 rounds geometry to float32 on disk. Measurements must use the
    # original CT geometry, as the binary-mask implementation does.
    measured.CopyInformation(reference)
    stats.Execute(measured)
    return stats


def summarize_labels(image: sitk.Image, labels: sitk.Image,
                     mask_path: str = 'vertebrae.nii.gz') -> dict:
    """Schema 2: each prediction references a shared label map plus its label_id."""
    validate_label_image(image, labels)
    stats = label_statistics(labels, image)
    predictions, warnings = [], []
    for label_id, level in enumerate(LEVELS, 1):
        if not stats.HasLabel(label_id):
            continue
        box = stats.GetBoundingBox(label_id)
        lower = np.array(box[:3])
        upper = lower+box[3:]
        corners = np.asarray([image.TransformContinuousIndexToPhysicalPoint(tuple(map(float, p)))
                              for p in product(*zip(lower-.5, upper-.5))])
        boundary = bool((lower == 0).any() or (upper == image.GetSize()).any())
        if boundary:
            warnings.append(f'{level}: mask touches image boundary; anatomy may be truncated.')
        predictions.append(dict(level=level, label_id=label_id, mask=mask_path,
            mask_encoding='label_map', confidence=None,
            centroid_lps_mm=list(stats.GetCentroid(label_id)),
            bbox_voxel_xyz=dict(min=lower.tolist(), max_exclusive=upper.tolist()),
            roi_lps_mm=dict(min=corners.min(axis=0).tolist(), max=corners.max(axis=0).tolist()),
            volume_mm3=float(stats.GetNumberOfPixels(label_id)*np.prod(image.GetSpacing())),
            touches_boundary=boundary))
    if any(a['centroid_lps_mm'][2] <= b['centroid_lps_mm'][2]
           for a, b in zip(predictions, predictions[1:])):
        warnings.append('Non-descending superior-to-inferior level order; manual review required.')
    indices = [p['label_id'] for p in predictions]
    if any(b-a > 1 for a, b in zip(indices, indices[1:])):
        warnings.append('Missing levels between detected vertebrae; manual review required.')
    if not predictions:
        warnings.append('No vertebrae detected.')
    return dict(schema_version=2, status='indeterminate' if warnings else 'ok',
        review_required=True, task='vertebral_localization', predictions=predictions,
        warnings=warnings, confidence_note='Backend provides hard masks; confidence is unavailable.',
        geometry=dict(coordinate_system='LPS', size_xyz=list(image.GetSize()),
                      spacing_xyz_mm=list(image.GetSpacing()), origin_lps_mm=list(image.GetOrigin()),
                      direction_lps=list(image.GetDirection())),
        label_map={str(i): level for i, level in enumerate(LEVELS, 1)})


def export_binary_masks(labels: sitk.Image, folder: Path) -> None:
    """Optional compatibility export. Never parallelize full-volume saving on Windows."""
    folder.mkdir()
    for label_id, level in enumerate(LEVELS, 1):
        sitk.WriteImage(labels == label_id, str(folder/f'vertebrae_{level}.nii.gz'))


def summarize_masks(image: sitk.Image, mask_dir: Path) -> tuple[dict, sitk.Image]:
    """Validate complete model outputs, then derive per-level masks and physical boxes."""
    combined = np.zeros(tuple(reversed(image.GetSize())), dtype=np.uint8)
    predictions, warnings = [], []
    for label_id, level in enumerate(LEVELS, 1):
        path = mask_dir / f'vertebrae_{level}.nii.gz'
        if not path.is_file():
            raise ValueError(f'Model output missing for {level}.')
        mask = sitk.ReadImage(str(path))
        if (mask.GetSize() != image.GetSize() or mask.GetNumberOfComponentsPerPixel() != 1
                or not np.allclose(mask.GetSpacing(), image.GetSpacing(), atol=1e-5)
                or not np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=1e-4)
                or not np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-5)):
            raise ValueError(f'Mask geometry mismatch for {level}.')
        values = sitk.GetArrayFromImage(mask)
        if not np.isin(values, [0, 1]).all():
            raise ValueError(f'Expected a binary mask for {level}.')
        foreground = values > 0
        if not foreground.any():
            continue
        if (combined[foreground] != 0).any():
            raise ValueError(f'Overlapping vertebral masks at {level}.')
        combined[foreground] = label_id
        xyz = np.argwhere(foreground)[:, ::-1]
        lower, upper = xyz.min(axis=0), xyz.max(axis=0) + 1
        corners = [image.TransformContinuousIndexToPhysicalPoint(tuple(map(float, p)))
                   for p in product(*zip(lower - 0.5, upper - 0.5))]
        corners = np.asarray(corners)
        centroid = image.TransformContinuousIndexToPhysicalPoint(tuple(map(float, xyz.mean(axis=0))))
        boundary = bool((lower == 0).any() or (upper == image.GetSize()).any())
        if boundary:
            warnings.append(f'{level}: mask touches image boundary; anatomy may be truncated.')
        predictions.append(dict(level=level, label_id=label_id,
            mask=f'masks/vertebrae_{level}.nii.gz', confidence=None,
            centroid_lps_mm=list(centroid),
            bbox_voxel_xyz=dict(min=lower.tolist(), max_exclusive=upper.tolist()),
            roi_lps_mm=dict(min=corners.min(axis=0).tolist(), max=corners.max(axis=0).tolist()),
            volume_mm3=float(foreground.sum() * np.prod(image.GetSpacing())),
            touches_boundary=boundary))
    if any(a['centroid_lps_mm'][2] <= b['centroid_lps_mm'][2]
           for a, b in zip(predictions, predictions[1:])):
        warnings.append('Non-descending superior-to-inferior level order; manual review required.')
    indices = [p['label_id'] for p in predictions]
    if any(b - a > 1 for a, b in zip(indices, indices[1:])):
        warnings.append('Missing levels between detected vertebrae; manual review required.')
    if not predictions:
        warnings.append('No vertebrae detected.')
    result = sitk.GetImageFromArray(combined)
    result.CopyInformation(image)
    report = dict(schema_version=1, status='indeterminate' if warnings else 'ok',
        review_required=True, task='vertebral_localization', predictions=predictions,
        warnings=warnings, confidence_note='Backend provides hard masks; confidence is unavailable.',
        geometry=dict(coordinate_system='LPS', size_xyz=list(image.GetSize()),
                      spacing_xyz_mm=list(image.GetSpacing()), origin_lps_mm=list(image.GetOrigin()),
                      direction_lps=list(image.GetDirection())),
        label_map={str(i): level for i, level in enumerate(LEVELS, 1)})
    return report, result


def render_preview(image: sitk.Image, labels: sitk.Image, path: Path,
                   *, disagreement: sitk.Image | None = None) -> None:
    """Write a sagittal QC image; the 3D masks remain the authoritative output."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from spinal_ct.overlays import draw_vertebral_overlay
    for overlay in (labels, disagreement):
        if overlay is None:
            continue
        if (overlay.GetSize() != image.GetSize()
                or not np.allclose(overlay.GetSpacing(), image.GetSpacing())
                or not np.allclose(overlay.GetOrigin(), image.GetOrigin())
                or not np.allclose(overlay.GetDirection(), image.GetDirection())):
            raise ValueError('Preview overlay geometry mismatch.')
    ct = sitk.DICOMOrient(image, 'LPS')
    mask = sitk.DICOMOrient(labels, 'LPS')
    # Resample oblique images to an axis-aligned physical grid for a true sagittal view.
    corners = np.array([ct.TransformIndexToPhysicalPoint(tuple(map(int, p)))
                        for p in product(*[(0, n-1) for n in ct.GetSize()])])
    origin = corners.min(axis=0)
    spacing = np.asarray(ct.GetSpacing())
    size = np.ceil((corners.max(axis=0)-origin)/spacing).astype(int)+1
    reference = sitk.Image([int(n) for n in size], sitk.sitkFloat32)
    reference.SetOrigin(origin.tolist())
    reference.SetSpacing(spacing.tolist())
    ct = sitk.Resample(ct, reference, sitk.Transform(), sitk.sitkLinear, -1024)
    mask = sitk.Resample(mask, reference, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    data, segmentation = sitk.GetArrayFromImage(ct), sitk.GetArrayFromImage(mask)
    counts = (segmentation > 0).sum(axis=(0, 1))
    x = int(counts.argmax()) if counts.any() else data.shape[2]//2
    plane = segmentation[:, :, x]
    fig = Figure(figsize=(12 if disagreement is not None else 7, 10), facecolor='#101820')
    FigureCanvasAgg(fig)
    axes = np.atleast_1d(fig.subplots(1, 2 if disagreement is not None else 1))
    fig.subplots_adjust(left=.09, right=.94, top=.91, bottom=.11, wspace=.35)
    ax = axes[0]
    height, width = plane.shape
    extent = (-spacing[1]/2, (width-.5)*spacing[1],
              -spacing[2]/2, (height-.5)*spacing[2])
    for panel in axes:
        panel.set_facecolor('#101820')
        panel.imshow(data[:, :, x], cmap='gray', vmin=-200, vmax=1200,
                     origin='lower', extent=extent, interpolation='bilinear')
        panel.set_xlim(extent[:2])
        panel.set_ylim(extent[2:])
        panel.tick_params(colors='#b8c7d4', labelsize=8)
        panel.set_xlabel('Anterior → Posterior (mm)', color='#b8c7d4')
        panel.set_ylabel('Inferior → Superior (mm)', color='#b8c7d4')
        for spine in panel.spines.values():
            spine.set_color('#41515e')
    draw_vertebral_overlay(ax, plane, (spacing[1], spacing[2]), names=True)
    ax.set_title('Consensus boundaries' if disagreement is not None else 'Baseline boundaries',
                 color='white', pad=12)
    if disagreement is not None:
        uncertainty = sitk.Resample(disagreement, reference, sitk.Transform(),
                                    sitk.sitkNearestNeighbor, 0)
        values = sitk.GetArrayViewFromImage(uncertainty)[:, :, x]
        heat = axes[1].imshow(np.ma.masked_less_equal(values, 0), cmap='magma',
                             vmin=0, vmax=1, origin='lower', extent=extent,
                             interpolation='nearest', alpha=.8)
        axes[1].set_title('Monte Carlo disagreement', color='white', pad=12)
        bar = fig.colorbar(heat, ax=axes[1], fraction=.035, pad=.03)
        bar.set_label('1 − highest label frequency', color='#b8c7d4')
        bar.ax.tick_params(colors='#b8c7d4')
    fig.suptitle('Vertebral localization · review required', color='white', fontsize=15)
    fig.text(.5, .025, 'Sagittal view · distances relative to image grid · contours follow stored masks\n'
             'Display only: no mask smoothing · disagreement is not calibrated confidence',
             ha='center', color='#b8c7d4', fontsize=8)
    fig.savefig(path, dpi=180, facecolor=fig.get_facecolor())
    fig.clear()
