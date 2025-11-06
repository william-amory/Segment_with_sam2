import marimo

__generated_with = "0.17.6"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # **Segment with SAM2**
    """)
    return


@app.cell(hide_code=True)
def _():
    import os
    import sys
    from pathlib import Path
    import marimo as mo
    import SegmentWithSAM2
    from PIL import Image
    import numpy as np
    import matplotlib.pyplot as plt
    import skimage as sk

    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    from mpl_point_clicker import clicker
    from mpl_interactions import zoom_factory, panhandler


    PREDICTOR = SAM2ImagePredictor(build_sam2(SegmentWithSAM2.MODEL_CFG, SegmentWithSAM2.CHECKPOINT))
    return (
        Image,
        PREDICTOR,
        Path,
        SegmentWithSAM2,
        clicker,
        mo,
        np,
        os,
        panhandler,
        plt,
        sk,
        torch,
        zoom_factory,
    )


@app.cell(hide_code=True)
def _(PREDICTOR, SegmentWithSAM2, np, plt, sk, torch):
    def plot_raw_image_and_mask_for_marimo(img, out_img_path):
        fig1, axs1 = plt.subplots(ncols=2, figsize=(10,5))
        axs1[0].imshow(img, cmap="grey")
        axs1[0].set_title("RAW Image to segment", size=15)
        axs1[1].set_title("SAM2 Mask", size=15)
        if out_img_path.exists:
            mask = sk.io.imread(out_img_path)
            axs1[1].imshow(mask, cmap="grey")
        else:
            axs1[1].imshow(np.ones_like(img), cmap="gray")
            axs1[1].text(img.shape[0]/2, img.shape[1]/2, "No mask",horizontalalignment='center',
                         verticalalignment='center', fontsize=30, color="white")

        return(plt.gcf())


    def show_maks_with_marimo(img, masks, scores, is_seg, is_not_seg, name="", borders=True):
        # Select ROI's if user get positions.
        if is_seg is not None and is_not_seg is not None:
            input_point, input_label = SegmentWithSAM2.Get_points_and_labels(is_seg, is_not_seg)
        
        fig, axs = plt.subplots(1, 3, figsize=(10,5))
        fig.suptitle(f"SAM prediction for {name}mask", fontsize=15)
        for i, (mask, score) in enumerate(zip(masks, scores)):
            axs[i].imshow(img)
            SegmentWithSAM2.show_mask(mask, axs[i], borders=borders)
            if input_point is not None:
                assert input_label is not None
                SegmentWithSAM2.show_points(input_point, input_label, axs[i])
            if len(scores) > 1:
                axs[i].set_title(f"Mask {i+1}, Score: {score:.3f}")
            axs[i].axis('off')


        return(plt.gcf())


    def predict_with_sam_for_marimo(img, is_seg, is_not_seg, name="", polish=False):
         # Select ROI's if user get positions.
        if is_seg is not None and is_not_seg is not None:
            input_point, input_label = SegmentWithSAM2.Get_points_and_labels(is_seg, is_not_seg)
            # predict mask with SAM2.
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                PREDICTOR.set_image(img)
                masks, scores, logits = PREDICTOR.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    multimask_output=True)
        else:
            # predict mask with SAM2.
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                PREDICTOR.set_image(img)
                masks, scores, logits = PREDICTOR.predict(multimask_output=True)

        # sorted masks,
        sorted_ind = np.argsort(scores)[::-1]
        masks = masks[sorted_ind]
        scores = scores[sorted_ind]
        logits = logits[sorted_ind]

        # Make some post processing on SAM2 predicted masks if 'polish' is True.
        if polish:
            masks = SegmentWithSAM2.post_process_masks(masks)

        return(masks, scores, logits)


    def save_mask_for_marimo(mask, out_mask_path):
        img_masks = plt.imsave(out_mask_path, mask.astype(np.uint8))
    return (
        plot_raw_image_and_mask_for_marimo,
        predict_with_sam_for_marimo,
        save_mask_for_marimo,
        show_maks_with_marimo,
    )


@app.cell(hide_code=True)
def _(mo):
    input_dir = mo.ui.file_browser(initial_path="/home", multiple=False, selection_mode="directory", ignore_empty_dirs=True)
    output_dir = mo.ui.file_browser(initial_path="/home", multiple=False, selection_mode="directory", ignore_empty_dirs=False)
    class_seg = mo.ui.text(value="cell")
    return class_seg, input_dir, output_dir


@app.cell(hide_code=True)
def _(class_seg, input_dir, mo, output_dir):
    #tabs = mo.ui.tabs({
    #    "Input directory": input_dir,
    #    "Output directory": output_dir,
    #    "How to segment ? ": class_seg
    #})
    #tabs
    tabs = mo.vstack([
        mo.hstack([mo.md("### **How to segment ?**"), class_seg], justify="start", align="center"),
        mo.hstack([
            mo.vstack([mo.md("**Input directory**"),input_dir]),
            mo.vstack([mo.md("**Output directory**"), output_dir])
        ])
    ])
    tabs
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. Show raw image and sam segmentation

    Select image to segment with SAM or to check the segmentation.
    """)
    return


@app.cell(hide_code=True)
def _(input_dir, mo, os):
    images = os.listdir(input_dir.path(0))
    slider_image = mo.ui.slider(label="image",start=0,stop=len(images), include_input=True)
    slider_image
    return images, slider_image


@app.cell(hide_code=True)
def _(
    Image,
    Path,
    images,
    input_dir,
    mo,
    np,
    output_dir,
    plot_raw_image_and_mask_for_marimo,
    slider_image,
):
    input_img_path = Path(input_dir.path(0), images[slider_image.value])
    output_img_path = Path(output_dir.path(0), images[slider_image.value])

    image = Image.open(input_img_path)
    image = np.array(image.convert("RGB"))

    mo.mpl.interactive(plot_raw_image_and_mask_for_marimo(image, output_img_path))
    return (image,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Add points to help SAM
    """)
    return


@app.cell(hide_code=True)
def _(
    SegmentWithSAM2,
    class_seg,
    clicker,
    image,
    mo,
    panhandler,
    plt,
    zoom_factory,
):
    # Set classes and markers.
    cl, marks = SegmentWithSAM2.create_classes_and_marks([class_seg.value])

    fig, ax = plt.subplots(constrained_layout=True)
    ax.imshow(image, cmap="grey")
    fig.suptitle("Put markers to segment image with SAM2", fontsize=10)
    # Add zooming and middle click to pan
    zoom_factory(ax)
    panhandler(fig, button=2)
    klicker = clicker(ax, cl, markers=marks)

    mo.mpl.interactive(plt.gcf())
    return (klicker,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Re-run the cell below to run SAM segmentation with your points.
    """)
    return


@app.cell
def _(klicker):
    pos = klicker.get_positions()
    return (pos,)


@app.cell(hide_code=True)
def _(
    class_seg,
    image,
    mo,
    pos,
    predict_with_sam_for_marimo,
    show_maks_with_marimo,
):
    masks, scores, _ = predict_with_sam_for_marimo(image, pos[class_seg.value], pos["no " + class_seg.value], name=class_seg.value + " ", polish=False)

    mo.mpl.interactive(show_maks_with_marimo(image, masks, scores, pos[class_seg.value], pos["no " + class_seg.value], name=class_seg.value + " "))
    return (masks,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Save the SAM mask you want
    """)
    return


@app.cell
def _(mo):
    which_mask = mo.ui.radio(options={"no save": 0, "mask 1": 1, "mask 2": 2, "mask 3": 3, "no mask": 4},
                             label="Choose one mask")
    which_mask
    return (which_mask,)


@app.cell
def _(Path, masks, np, save_mask_for_marimo, which_mask):
    match which_mask.value :
        case 1:
            save_mask_for_marimo(masks[0,:,:], Path("/home/william/Downloads/test.png"))
        case 2:
            save_mask_for_marimo(masks[1,:,:], Path("/home/william/Downloads/test.png"))
        case 3:
            save_mask_for_marimo(masks[2,:,:], Path("/home/william/Downloads/test.png"))
        case 4:
            save_mask_for_marimo(np.zeros_like(masks[0,:,:]), Path("/home/william/Downloads/test.png"))

    return


@app.cell
def _(Path, mo, np, save_mask1_for_marimo, save_mask_for_marimo):
    mo.hstack([
        mo.ui.button(label="Mask 1", on_click=lambda x: save_mask1_for_marimo()),
    mo.ui.button(label="Mask 2", on_click=lambda masks: save_mask_for_marimo(masks[1,:,:], Path("/home/william/Downloads/test.png"))),
    mo.ui.button(label="Mask 3", on_click=lambda masks: save_mask_for_marimo(masks[2,:,:], Path("/home/william/Downloads/test.png"))),
    mo.ui.button(label="No mask", on_click=lambda masks: save_mask_for_marimo(np.zeros_like(masks[0,:,:]), Path("/home/william/Downloads/test.png")))
    ])

    return


if __name__ == "__main__":
    app.run()
