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
#endregion

#region Blurring
def blur_anonymize(img, bboxes, kernel_size=(51, 51), h_frac=0.25, w_frac=0.5, trans=None):
    img_anon = img.copy() # copy the original image
    # Define translation for each bbox (if not provided, no translation is applied)
    trans = [[0, 0]] * len(bboxes) if trans is None else trans
    assert len(bboxes) == len(trans), f"Length of `bboxes` and `trans` must match. Got {len(bboxes)} bboxes and {len(trans)} translations."
    for bbox, t in zip(bboxes, trans):
        x1, y1, x2, y2 = map(int, bbox[:4])
        h, w = y2 - y1, x2 - x1
        xt, yt = t
        # Get the region of interest (ROI) corresponding to the face, i.e. center half of the upper-third of the bounding box
        blank = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        mask = cv2.ellipse(
            blank, 
            (int(x1+w/2 + xt), int(y1 + h*h_frac/2 + yt)), # center
            (int(w*w_frac/2), int(h*h_frac/2)),     # semi-axes
            0, 0, 360, 
            255, # color
            -1 # border thickness (filled)
            )
        # Fit an ellipse to the ROI and create a mask
        img_blur = cv2.GaussianBlur(img, kernel_size, 0)
        img_anon[mask == 255] = img_blur[mask == 255]
    return img_anon
#endregion

#region Sketching
#endregion