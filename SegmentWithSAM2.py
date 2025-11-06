#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Segmentation using SAM2.

@author: William Amory
@copyright:
@credits: William Amory
@license:
@version: 0.1
@maintainer: William Amory
@email: william.amory@inserm.com
@status: Development
"""
import os
import sys
import gc
import re
import random
import argparse

from PIL import Image
import numpy as np
import skimage as sk

import matplotlib.pyplot as plt
# from matplotlib.widgets import Button
from mpl_point_clicker import clicker
from mpl_interactions import zoom_factory, panhandler

import torch
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

# Global variables:
# -----------------
# Select and load SAM2 model.
# (Change path for other models or other location of sam2 directory).
# CHECKPOINT = "./checkpoints/sam2.1_hiera_large.pt"
CHECKPOINT = "/home/william/Script/sam2/checkpoints/sam2.1_hiera_large.pt"
# MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
PREDICTOR = SAM2ImagePredictor(build_sam2(MODEL_CFG, CHECKPOINT))


def get_args_and_opts():
    """
    Parse and return command-line arguments and options for the segmentation script.

    Returns:
        argparse.Namespace: Parsed command-line arguments and options.

    Command-line Arguments:
        -i, --input_dir (str, required): Input directory of images to segment.
        -o, --output_dir (str, required): Output directory for segmentation results.
        --mask_in_rgb (bool, optional): If specified, segmentation masks will be stored in RGB format.
        --post_process (bool, optional): If specified, post-processing (opening -> closing) will be applied after segmentation prediction.
        --class_seg (list of str, optional): List of classes to segment (default: ["nuc", "cyto"]).
    """
    parser = argparse.ArgumentParser(
        description="Segmentation using SAM2")

    parser.add_argument("-i", "--input_dir", type=str, required=True,
                        help="Input directory of images to segments")
    parser.add_argument("-o", "--output_dir", type=str, required=True,
                        help="Output directory of segmentation")
    parser.add_argument("--mask_in_rgb", required=False, action='store_true',
                        help="segmentation masks store in rgb file")
    parser.add_argument("--post_process", required=False, action='store_true',
                        help="Add post processing after segmentation prediction (opening -> closing).")

    def list_of_str(arg):
        return list(map(str, arg.split(',')))

    parser.add_argument("--class_seg", type=list_of_str, required=False,
                         help="Classes to segments (default: %(default)s)",
                         default=["nuc", "cyto"])

    return parser.parse_args()


def sort_files(files: list) -> dict:
    """
    Sorts a list of image files based on their IDs and time points.

    This function takes a list of image file names, extracts their IDs and time points,
    and returns a dictionary where the keys are the IDs and the values are lists of
    file names sorted by their time points.

    Parameters
    ----------
    files : list
        A list of image file names as strings.

    Returns
    -------
    dict
        A dictionary where the keys are image IDs (str) and the values are lists of
        file names (str) sorted by their time points.
    """
    # Function to get the id of image file.
    def get_id(file: str) -> str:
        """
        Extracts a specific ID pattern from a given filename.
        Parameters
        ----------
        file : str
            The filename from which to extract the ID.
        Returns
        -------
        str
            The extracted ID if the pattern matches, otherwise an empty string.
        """
        
        reg = re.search(r"^\d+_([A-Z]\d+_\d_\d)_t\d+\.[a-z]+$", file)
        return reg.group(1) if reg is not None else ""


    # Initialize dictionary wuth keys is id of files and value is empty list.
    tmp = {name: [] for name in set([get_id(file) for file in files])}
    for file in files:
        tmp[get_id(file)].append(file)


    # Function to extract the number after 't' in the file name.
    def get_time(file: str) -> int:
        """
        Det time in image name.

        Parameters
        ----------
        file : str
            image name.

        Returns
        -------
        int
            time point of image.

        """
        match = re.search(r't(\d+)', file)
        return int(match.group(1)) if match is not None else -1


    # Sort files by time.
    for i in tmp:
        tmp[i].sort(key=get_time)

    return tmp


### Plot masks functions.
def show_mask(mask, ax, random_color=False, borders = True) -> None:
    """
    Displays a mask on a given matplotlib axis with optional random color and borders.

        Parameters
        ----------
        mask : numpy.ndarray
            The mask to be displayed. Should be a 2D array.
        ax : matplotlib.axes.Axes
            The matplotlib axis on which to display the mask.
        random_color : bool, optional
            If True, the mask will be displayed with a random color. Default is False.
        borders : bool, optional
            If True, the borders of the mask will be highlighted. Default is True.

        Returns
        -------
        None
        """
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image =  mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        import cv2
        contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        # Try to smooth contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2)
    ax.imshow(mask_image)


def show_points(coords, labels, ax, marker_size=150) -> None:
    """
    Add markers on image (green: in mask, red: out mask).

    Parameters
    ----------
    coords : numpy.array
        List of points coords.
    labels : numpy.array
        List of labels of all coords pints (1: in mask, 0: out mask).
    ax : subplot
        Subplot to plot points.
    marker_size : int, optional
        size of marker points. The default is 150.

    Returns
    -------
    None

    """
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=0.5)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=0.5)



def show_masks(image, masks, scores, point_coords=None, input_labels=None,
              name="", borders=True) -> int:
    """
    Plot masks and get mask choice of user.

    Parameters
    ----------
    image : numpy.array
        Image.
    masks : numpy.array
        Predicted masks.
    scores : numpy.array
        Scores of predicted mask.
    point_coords : numpy.array, optional
        List of points coords. The default is None.
    input_labels : numpy.array, optional
        List of labels of all coords pints (1: in mask, 0: out mask). The default is None.
    name : str, optional
        Mask name. The default is "".
    borders : bool, optional
        Add borders of mask. The default is True.

    Returns
    -------
    int
        Index mask of user choice.

    """
    ax_id = [[0,0], [0,1], [1,0], [1,1]]
    fig, axs = plt.subplots(2, 2, constrained_layout=True)
    fig.suptitle(f"Choose {name}mask (click on image).\nif you want to retry the SAM2 segmentation quit plot without click", fontsize=10)
    for i, (mask, score) in enumerate(zip(masks, scores)):
        ax = axs[ax_id[i][0]][ax_id[i][1]]
        ax.imshow(image)
        show_mask(mask, ax, borders=borders)
        if point_coords is not None:
            assert input_labels is not None
            show_points(point_coords, input_labels, ax)
        if len(scores) > 1:
            ax.set_title(f"Mask {i+1}, Score: {score:.3f}")
        ax.axis('off')

    ax = axs[ax_id[3][0]][ax_id[3][1]]
    ax.imshow(image)
    ax.set_title("No Mask")
    ax.axis('off')

    # variable to get user choice.
    selected_image = None

    # Callback function to get the user choice.
    def on_click(event):
        nonlocal selected_image
        if event.inaxes is not None:  # Check if the click is on an image.
            for i, _ in enumerate(ax_id):
                if event.inaxes == axs[ax_id[i][0]][ax_id[i][1]]:
                    selected_image = i  # save useer choice.
                    plt.close(fig)  # Close plot after user choice.

    # Connect envent click to the callback function.
    fig.canvas.mpl_connect('button_press_event', on_click)

    # Shows masks for user choice.
    plt.show()
    plt.close('all')

    # Return selected user choice.
    return selected_image if selected_image is not None else -1


def create_classes_and_marks(classes: list) -> tuple:
    """
    Create classes and marks.

    Parameters
    ----------
    classes : list
        classes to segment.

    Returns
    -------
    tuple
        list of classes and list of markers.

    """
    new_class = []
    marks = []
    for cl in classes:
        new_class.append(cl)
        marks.append("o")
        new_class.append("no " + cl)
        marks.append("x")

    return new_class, marks


def get_positions_for_sam2(image, classes: list) -> dict:
    """
    Get positions for segmentation with SAM2.

    Parameters
    ----------
    image : numpy.array
        Image.
    classes : list
        classes to segment.

    Returns
    -------
    dict
        Positions of all classes user markers to segment with SAM2.

    """
    # Set classes and markers.
    cl, marks = create_classes_and_marks(classes)

    fig, ax = plt.subplots(constrained_layout=True)
    ax.imshow(image, cmap="grey")
    fig.suptitle("Put markers to segment image with SAM2", fontsize=10)
    # Add zooming and middle click to pan
    zoom_factory(ax)
    panhandler(fig, button=2)

    klicker = clicker(ax, cl, markers=marks)

    plt.show()
    plt.close('all')

    return klicker.get_positions()


def Get_points_and_labels(is_seg, is_not_seg) -> tuple:
    """
    Get points and labels of one classes.

    Parameters
    ----------
    is_seg : numpy.array
        coordinates to be segmented.
    is_not_seg : numpy.array
        coordinates not to be segmented.

    Returns
    -------
    tuple
        coords points and labels of each points.

    """
    # If user don't get negative position of class.
    if len(is_not_seg) == 0:
        return(np.uint((is_seg)),
                np.array([1] * len(is_seg)))

    return (np.uint(np.concatenate((is_seg, is_not_seg))),
            np.array([1] * len(is_seg) + [0] * len(is_not_seg)))


def post_process_masks(masks):
    """
    Apply some post precessing after predicted mask with SAM2.

    Parameters
    ----------
    masks : numpy.array
        Predicted masks with SAM2.

    Returns
    -------
    masks : numpy.array
        Post processed masks.

    """
    for i in range(len(masks)):
        # Make geodesic opening, to remove small object.
        masks[i] = sk.morphology.reconstruction(
            sk.morphology.opening(masks[i], footprint=sk.morphology.disk(5)),
            masks[i])
        # Make closing, to fill holes and connect objects.
        masks[i] = sk.morphology.closing(masks[i], footprint=sk.morphology.disk(5))

    return masks


def predict_sam2_mask(image, is_seg, is_not_seg, name="", polish=False):
    """
    Predict segmentation with SAM2 and get user mask choice.

    Parameters
    ----------
    image : numpy.array
        Image.
    is_seg : numpy.array
        coordinates to be segmented.
    is_not_seg : numpy.array
        coordinates not to be segmented.
    name : str, optional
        numpy.array. The default is "".
    polish : bool, optional
        Add some post predcited processing. The default is True.

    Returns
    -------
    numpy.array
        User mask choice.

    """
    # Select ROI's if user get positions.
    if is_seg is not None and is_not_seg is not None:
        input_point, input_label = Get_points_and_labels(is_seg, is_not_seg)

        # predict mask with SAM2.
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            PREDICTOR.set_image(image)
            masks, scores, logits = PREDICTOR.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=True)

            # sorted masks,
            sorted_ind = np.argsort(scores)[::-1]
            masks = masks[sorted_ind]
            scores = scores[sorted_ind]
            logits = logits[sorted_ind]

            # Make some post processing on SAM2 predicted masks if 'polish' is True.
            if polish:
                masks = post_process_masks(masks)

        which_mask = show_masks(image, masks, scores,
                                point_coords=input_point,
                                input_labels=input_label,
                                name=name,
                                borders=True)
    else:
        # predict mask with SAM2.
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            PREDICTOR.set_image(image)
            masks, scores, logits = PREDICTOR.predict(multimask_output=True)

            # sorted masks,
            sorted_ind = np.argsort(scores)[::-1]
            masks = masks[sorted_ind]
            scores = scores[sorted_ind]
            logits = logits[sorted_ind]

            # Make some post processing on SAM2 predicted masks if 'polish' is True.
            if polish:
                masks = post_process_masks(masks)

        which_mask = show_masks(image, masks, scores, name=name, borders=True)

    print(which_mask)
    if which_mask == -1:
        return None
    elif which_mask == 3:
        return np.zeros(image.shape[0:2])
    else:
        return masks[which_mask]


def get_masks(image, classes: list, polish: bool=False) -> dict:
    """
    Predict and get masks of classes.

    Parameters
    ----------
    image : numpy.array
        Image.
    classes : list
        classes to segment.
    polish : bool, optional
        Add some post predcited processing. The default is True.

    Returns
    -------
    dict
        Masks of all classes (keys: class, value: mask).

    """
    # Get user positions of classes.
    positions = get_positions_for_sam2(image, classes=classes)

    ret = {}
    # predict masks.
    for cl in classes:
        # Skip if user don't get positions for this class.
        if len(positions[cl]) == 0:
            ret[cl] = predict_sam2_mask(image,
                                        None,
                                        None,
                                        name=cl + " ",
                                        polish=polish)
            continue

        ret[cl] = predict_sam2_mask(image,
                                    positions[cl],
                                    positions["no " + cl],
                                    name=cl + " ",
                                    polish=polish)

    if len(ret) == 0 or type(None) in [type(val) for val in ret.values()]:
        ret = get_masks(image, classes, polish=polish)

    return ret


def merge_masks_in_rgb(masks: dict, classes: list):
    """
    Concatenate masks in one rgb image.

    Parameters
    ----------
    masks : dict
        Masks of all classes (keys: class, value: mask).
    classes : list
        classes to segment.

    Returns
    -------
    numpy.array
        Masks in RGB array.

    """
    match len(classes):
        case 1: # One mask.
            mask_to_red = masks[classes[0]]
            mask_to_green = np.zeros_like(masks[classes[0]])
            mask_to_blue = np.zeros_like(masks[classes[0]])

        case 2: # Two masks.
            mask_to_red = masks[classes[0]]
            mask_to_green = masks[classes[1]]
            # Remove intersection between 'mask_to_green' and 'mask_to_red'.
            mask_to_green = mask_to_green - np.logical_and(mask_to_red, mask_to_green)
            mask_to_blue = np.zeros_like(masks[classes[0]])

        case 3: # Three masks.
            mask_to_red = masks[classes[0]]
            mask_to_green = masks[classes[1]]
            # Remove intersection between 'mask_to_green' and 'mask_to_red'.
            mask_to_green = mask_to_green - np.logical_and(mask_to_red, mask_to_green)
            mask_to_blue = masks[classes[2]]
            # Remove intersection between 'mask_to_bleu', 'mask_to_red' and 'mask_to_green'.
            mask_to_blue = mask_to_blue - np.logical_and(mask_to_red, mask_to_blue)
            mask_to_blue = mask_to_blue - np.logical_and(mask_to_green, mask_to_blue)

        case _: # More than three mask or nothing mask.
            sys.exit("ERROR: 3 masks maximum for masks in rgb image" +
                     f", you got {len(classes)} !")

    rgb_masks = np.dstack((mask_to_red, mask_to_green, mask_to_blue))
    rgb_masks *= (2**8)-1
    return np.uint(rgb_masks)


def merge_masks_in_multi_channels(masks: dict, classes: list):
    """
    Concatenate masks in single array.

    Parameters
    ----------
    masks : dict
        Masks of all classes (keys: class, value: mask).
    classes : list
        classes to segment.

    Returns
    -------
    numpy.array
        Masks in single array.

    """
    merged_mask = np.zeros((masks[classes[0]].shape[0],
                            masks[classes[0]].shape[1],
                            len(classes)))

    for i in range(len(classes)):
        merged_mask[:,:,i] = masks[classes[i]]

    merged_mask *= (2**8)-1
    return np.uint(merged_mask)


if __name__ == "__main__":
    # Get arguments and options.
    args_and_opts = get_args_and_opts()

    # List images in 'grey_dir', sort them by name and time.
    # images = sort_files(os.listdir(grey_dir))
    images = os.listdir(args_and_opts.input_dir)

    # No randomly choice of images becauses dictionary is not ordered.
    for i in range(len(images)):
        img_name = images.pop(random.randint(0,len(images)-1))
        # Set image path.
        img_path = args_and_opts.input_dir + img_name
        out_path = args_and_opts.output_dir + img_name

        # Check if segmentation of this image exist.
        if os.path.exists(out_path):
            print(f"segmentation of {img_name} already exist.")
            continue

        print(f"segmentation of {img_name}")
        # Load and convert image in grey.
        image = Image.open(img_path)
        image = np.array(image.convert("RGB"))

        # Create and get masks of 'classes'.
        masks = get_masks(image, classes=args_and_opts.class_seg,
                          polish=args_and_opts.post_process)

        # Merge mask in one image, rgb if number of masks <= 3
        # or in multi-channels image.
        if len(args_and_opts.class_seg) <= 3 and args_and_opts.mask_in_rgb:
            merged_masks = merge_masks_in_rgb(masks, args_and_opts.class_seg)
        else:
            merged_masks = merge_masks_in_multi_channels(masks, args_and_opts.class_seg)

        # Save masks.
        print(type(merged_masks.astype(np.uint8)))
        img_masks = Image.fromarray(merged_masks.astype(np.uint8))
        img_masks.save(out_path)

        del masks, img_masks, image, img_name, img_path, out_path, merged_masks
        gc.collect()

    print("All image are segmented !!!")
