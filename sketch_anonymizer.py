import os
import cv2
import numpy as np

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

#region YOLO
def get_yolo_bboxes(model, imgs, conf=0.3, classes=None, max_boxes=1, criteria='area', verbose=False):
    if not isinstance(imgs, list):
        imgs = [imgs]
    # Run YOLO inference
    results = model(imgs, conf=conf, classes=classes, verbose=verbose)
    bboxes_per_img = [None] * len(results)
    for idx, result in enumerate(results):
        if result.boxes.xyxy.shape[0]: # i.e. if there is any bbox
            # If there is any valid mask, get the first N based on criteria and max_boxes
            bboxes = result.boxes.xyxy
            if criteria == 'area':
                # Get the area of each box as the criteria for sorting
                crit_metric = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
                reverse = True
            elif criteria == 'distance':
                # Get the distance of each box center from the image center as the criteria for sorting
                img_center = np.array([imgs[idx].shape[1] / 2, imgs[idx].shape[0] / 2])
                box_centers = np.stack([(bboxes[:, 0] + bboxes[:, 2]) / 2, (bboxes[:, 1] + bboxes[:, 3]) / 2], axis=1)
                crit_metric = np.linalg.norm(box_centers - img_center, axis=1)
                reverse = False
            else:
                raise ValueError(f"Unsupported criteria: {criteria}")
            # Get the top max_boxes boxes based on the specified criteria
            # Ref: https://stackoverflow.com/a/6618543
            bboxes = [x for _, x in sorted(zip(crit_metric, bboxes), key=lambda pair: pair[0], reverse=reverse)][:max_boxes]
        else:
            bboxes = None
        bboxes_per_img[idx] = bboxes

    return bboxes_per_img

def draw_bboxes(img, bboxes):
    img_annotated = img.copy()
    if bboxes is not None:
        for bbox in bboxes:
            x1, y1, x2, y2 = map(int, bbox[:4])
            cv2.rectangle(img_annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img_annotated
#endregion

#region SAM
def get_sam_masks(model, img, bboxes, point_coords=None, point_labels=None, verbose=False):
    # Prepare SAM
    model.set_image(img)
    masks = [None] * len(bboxes)
    for idx, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = map(int, bbox)  # convert to integers
        # Define a box for SAM
        input_box = np.array([[x1, y1, x2, y2]])
        # Get SAM mask
        sam_masks, _, _ = model.predict(
            point_coords=point_coords, 
            point_labels=point_labels,
            box=input_box, 
            multimask_output=False
            )
        masks[idx] = sam_masks[0]
    return masks

def draw_masks(img, masks):
    # Annotate image
    img_annotated = img.copy()
    img_highlight = img.copy()
    img_highlight[:, :, :-1] = 256/4
    for mask in masks:
        img_annotated = np.where(mask[:, :, None], img_highlight, img_annotated)
    return img_annotated
#endregion

#region Blurring
def blur_anonymize(img, bboxes, kernel_size=(51, 51), h_frac=0.25, w_frac=1.0, trans=None, blend_frac=0.15):
    """Blur the upper region of each bbox.
    For each bbox we create a rectangular mask as wide as the bbox and with height h_frac*h.
    A smooth transition between blurred and original regions is created using a blurred alpha mask
    controlled by blend_frac (fraction of the bbox height used for the transition).
    """
    img_anon = img.copy()  # copy the original image
    if bboxes is None:
        return img_anon
    # Define translation for each bbox (if not provided, no translation is applied)
    trans = [[0, 0]] * len(bboxes) if trans is None else trans
    assert len(bboxes) == len(trans), f"Length of `bboxes` and `trans` must match. Got {len(bboxes)} bboxes and {len(trans)} translations."
    img_blur = cv2.GaussianBlur(img, kernel_size, 0)
    h_img, w_img = img.shape[:2]
    for bbox, t in zip(bboxes, trans):
        x1, y1, x2, y2 = map(int, bbox[:4])
        h, w = max(1, y2 - y1), max(1, x2 - x1)
        xt, yt = t
        # Define rectangle region: as wide as bbox (optionally scaled by w_frac), and height = h_frac*h
        rect_w = int(w * w_frac)
        rect_h = int(h * h_frac)
        # Center horizontally within bbox and align to top of bbox
        cx = x1 + w // 2 + xt
        x_start = int(cx - rect_w / 2)
        x_end = x_start + rect_w
        y_start = int(y1 + yt)
        y_end = y_start + rect_h
        # clamp to image
        x_start = max(0, x_start)
        x_end = min(w_img, x_end)
        y_start = max(0, y_start)
        y_end = min(h_img, y_end)

        # Create alpha mask with smooth transition
        mask = np.zeros((h_img, w_img), dtype=np.float32)
        if x_end <= x_start or y_end <= y_start:
            continue
        mask[y_start:y_end, x_start:x_end] = 1.0
        # Apply smoothing to create blend region: kernel size proportional to bbox height
        blend_pixels = max(1, int(blend_frac * h))
        # Kernel must be odd
        k = blend_pixels if blend_pixels % 2 == 1 else blend_pixels + 1
        if k > 1:
            mask = cv2.GaussianBlur(mask, (k, k), 0)

        # Expand to 3 channels and composite
        mask3 = np.repeat(mask[:, :, None], 3, axis=2)
        img_anon = (img_anon * (1 - mask3) + img_blur * mask3).astype(np.uint8)
    return img_anon
#endregion

#region Sketching
def sketch_anonymize(img, masks, h_frac=1.0, blend_frac=0.0, sigma_s=30, sigma_r=0.1, colors_num=5, outline_thickness=2):
    img_out = img.copy()
    for mask in masks:
        # Compute bounding box of the mask (with small padding)
        x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
        pad = 5
        x1 = max(x - pad, 0)
        y1 = max(y - pad, 0)
        x2 = min(x + w + pad, img.shape[1])
        y2 = min(y + h + pad, img.shape[0])
        # Crop the image and mask to the bounding box
        img_crop = img[y1:y2, x1:x2]
        mask_crop = mask[y1:y2, x1:x2]
        # Get the height of the person in the crop
        ys, xs = np.where(mask_crop)
        h_mask, w_mask = mask_crop.shape
        h_pers = ys.max() - ys.min()
        # Get the face region
        roi_end = ys.min() + int(h_frac * h_pers)
        blend_size = int(blend_frac * h_pers)   # transition band
        # Define weights for blending face and body regions
        y_coords = np.arange(h_mask)[:, None]
        blend_weight = np.zeros((h_mask, 1), dtype=np.float32)
        blend_weight[y_coords  <= roi_end] = 1.0
        # Transition region
        blend_start = roi_end
        blend_end = min(roi_end + blend_size, h_mask)
        # Define weights for blending face and body regions
        blend_region = (y_coords > blend_start) & (y_coords < blend_end)
        blend_weight[blend_region] = 1.0 - (
        (y_coords[blend_region] - blend_start) / (blend_end - blend_start + 1e-5)
        )
        mask_weighted = mask_crop.astype(np.float32) * blend_weight
        # Get the area with the masked area only
        img_person = img_crop.copy()
        img_person[~mask_crop] = 0  
        # Smoothing
        img_smooth = cv2.edgePreservingFilter(
            img_person,
            flags=1,
            sigma_s=sigma_s,
            sigma_r=sigma_r
        )
        kernel_size = max(3, int(9 * (img_crop.shape[0] / 540)))
        kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1  # ensure odd
        img_median = cv2.medianBlur(img_smooth, kernel_size)
        # Color quantization
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1.0)
        pixels = img_median[mask_crop].reshape(-1, 3).astype(np.float32)
        _, labels, centers = cv2.kmeans(
            pixels, 
            colors_num,  # number of clusters,, i.e. number of colors
            None,
            criteria,
            10,
            cv2.KMEANS_PP_CENTERS
        )
        centers = centers.astype(np.uint8)
        img_quant = img_median.copy()
        img_quant[mask_crop] = centers[labels.flatten()]
        # Outline along mask border
        contours, _ = cv2.findContours(mask_crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = np.zeros_like(mask_crop, dtype=np.uint8)
        cv2.drawContours(
            outline, contours, -1, color=255, thickness=outline_thickness)
        # Combine quantized image with edges
        img_anon = img_quant.copy()
        img_anon[outline.astype(bool), :] = np.array([0, 0, 0])
        mask_weighted = np.repeat(mask_weighted[:, :, None], 3, axis=2)
        img_anon = (mask_weighted * img_anon + (1 - mask_weighted) * img_out[y1:y2, x1:x2]).astype(np.uint8)
        # Write back only inside the mask region of the crop
        img_out_crop = img_out[y1:y2, x1:x2]
        img_out_crop[mask_crop] = img_anon[mask_crop]
        img_out[y1:y2, x1:x2] = img_out_crop
    return img_out
#endregion
