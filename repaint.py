# Copyright (c) 2022 Huawei Technologies Co., Ltd.
# Licensed under CC BY-NC-SA 4.0 (Attribution-NonCommercial-ShareAlike 4.0 International) (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode
#
# The code is released for academic research use only. For commercial use, please contact Huawei Technologies Co., Ltd.
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This repository was forked from https://github.com/openai/guided-diffusion, which is under the MIT license

"""
Like image_sample.py, but use a noisy image classifier to guide the sampling
process towards more realistic images.
"""

import os
import sys 
import argparse
import torch as th
import torch.nn.functional as F
import time
import numpy as np
import conf_mgt
from utils import yamlread
from guided_diffusion import dist_util_repaint
from guided_diffusion.image_datasets import load_data
from PIL import Image
import blobfile as bf
import matplotlib.pyplot as plt
# from sklearn.metrics import mean_squared_error
from copy import deepcopy
import json
from time import time
from tqdm import tqdm

import asyncio

from types import SimpleNamespace
print("imported most...")
# Workaround
try:
    import ctypes
    libgcc_s = ctypes.CDLL('libgcc_s.so.1')
except:
    pass

conf_arg = None

from guided_diffusion.script_util_repaint import (
    NUM_CLASSES,
    model_and_diffusion_defaults,
    classifier_defaults,
    create_model_and_diffusion,
    create_classifier,
    select_args,
)  # noqa: E402

print("Imports Complete...")

if not os.path.isdir("repaint_data"):
    os.mkdir("repaint_data")
subdirs = ["masks","images"]
for s in subdirs:
    if not os.path.isdir(f"repaint_data/{s}"):
        os.mkdir(f"repaint_data/{s}")

def toU8(sample):
    if sample is None:
        return sample

    sample = ((sample + 1) * 127.5).clamp(0, 255).to(th.uint8)
    sample = sample.permute(0, 2, 3, 1)
    sample = sample.contiguous()
    sample = sample.detach().cpu().numpy()
    return sample

def imread(path):
    with bf.BlobFile(path, "rb") as f:
        pil_image = Image.open(f)
        pil_image.load()
    return pil_image

def create_annular_mask(img_size, center_y, center_x, inner_radius, outer_radius):
    """
    Create an annular (ring-shaped) mask.
    
    Args:
        img_size: Size of the square image (assumes square image)
        center_y, center_x: Center coordinates of the annulus
        inner_radius: Inner radius of the annulus
        outer_radius: Outer radius of the annulus
        
    Returns:
        numpy array: Mask where 0=inpaint region (ring), 255=keep region
    """
    mask = np.ones((img_size, img_size, 3), dtype=np.uint8) * 255
    
    y, x = np.ogrid[:img_size, :img_size]
    
    # Calculate distance from center
    dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
    
    # Create annular region (ring)
    annular_region = (dist_from_center >= inner_radius) & (dist_from_center <= outer_radius)
    
    # Set annular region to 0 (inpaint region)
    mask[annular_region] = 0
    
    return mask

def main(conf: conf_mgt.Default_Conf_Repaint, progress = None, batch_size = None, file_index=None, data_dir=None):
    try:
        print("Start", conf.name)
    except AttributeError:
        print("Start - no name attribute")
    except Exception as e:
        print(f"Start - error accessing name: {e}")

    try:
        device = "cuda" if th.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
    except Exception as e:
        print(f"Error setting up device: {e}")
        # If we can't set up properly, at least yield an empty result
        yield {"error": f"Setup failed: {e}"}
        return

    try:
        model, diffusion = create_model_and_diffusion(
            **select_args(conf, model_and_diffusion_defaults().keys()), conf=conf
        )
    except Exception as e:
        print(f"Error creating model and diffusion: {e}")
        yield {"error": f"Model creation failed: {e}"}
        return
    try:
        model.load_state_dict(
            dist_util_repaint.load_state_dict(os.path.expanduser(
                conf.model_path), map_location="cpu")
        )
    except Exception as e:
        print(f"Error loading model state dict: {e}")
        yield {"error": f"Model loading failed: {e}"}
        return
    # model= th.nn.DataParallel(model)

    try:
        print(f"test device:'{device.upper()}'")
        test_tensor1 = th.ones((5,5),device=device)
        print(test_tensor1)
        print("test tensor .to(device)")
        test_tensor2 = th.ones((5,5)).to(device)
        print(test_tensor2)
        print("to device")
        model.to(device)
        print("model on device")
    except Exception as e:
        print(f"Error setting up device and moving model: {e}")
        yield {"error": f"Device setup failed: {e}"}
        return
    
    if conf.use_fp16:
        model.convert_to_fp16()

    model.eval()

    print("Model setup complete - starting main processing...")
    
    print("Starting main processing logic...")
    
    show_progress = conf.show_progress

    if conf.classifier_scale > 0 and conf.classifier_path:
        print("loading classifier...")
        classifier = create_classifier(
            **select_args(conf, classifier_defaults().keys()))
        classifier.load_state_dict(
            dist_util_repaint.load_state_dict(os.path.expanduser(
                conf.classifier_path), map_location="cpu")
        )

        classifier.to(device)
        if conf.classifier_use_fp16:
            classifier.convert_to_fp16()
        classifier.eval()

        def cond_fn(x, t, y=None, gt=None, **kwargs):
            assert y is not None
            with th.enable_grad():
                x_in = x.detach().requires_grad_(True)
                logits = classifier(x_in, t)
                log_probs = F.log_softmax(logits, dim=-1)
                selected = log_probs[range(len(logits)), y.view(-1)]
                return th.autograd.grad(selected.sum(), x_in)[0] * conf.classifier_scale
    else:
        cond_fn = None

    def model_fn(x, t, y=None, gt=None, **kwargs):
        assert y is not None
        return model(x, t, y if conf.class_cond else None, gt=gt)

    print("Starting mask generation...")
    
    print("making masks...")
    os.makedirs("repaint_data/masks/", exist_ok=True)
    
    # Define mask positioning parameters
    r_start = 27
    r_end = 36
    c_start = 28
    c_end = 37
    
    print("sampling...")
    all_images = []

    try:
        eval_name = conf.get_default_eval_name()
        print(f"eval_name: {eval_name}")
    except AttributeError as e:
        print(f"ERROR: conf.get_default_eval_name() not found: {e}")
        eval_name = "paper_face_mask"  # Use default
        print(f"Using default eval_name: {eval_name}")
    except Exception as e:
        print(f"ERROR: Failed to get eval_name: {e}")
        eval_name = "paper_face_mask"
        print(f"Using default eval_name: {eval_name}")

    # dl = conf.get_dataloader(dset=dset, dsName=eval_name)

    if data_dir == None:
        data_dir = "data"
    else:
        if data_dir[-1] == '/':
            data_dir = data_dir[:-1]

    print(f"About to create data loader with:")
    print(f"  data_dir: {data_dir}")
    print(f"  ids_file: batch_source_full.json") 
    print(f"  batch_size: {conf.data['eval']['paper_face_mask']['npy_files_at_once']}")
    print(f"  image_size: 64")
    print(f"  set: {conf.data['eval']['paper_face_mask']['dset']}")
    print(f"  file_index: {file_index}")
    
    try:
        dl = load_data(
            data_dir=data_dir,
            ids_file="batch_source_full.json",
            batch_size=conf.data['eval']['paper_face_mask']['npy_files_at_once'],
            image_size=64,
            deterministic=True,
            set=conf.data['eval']['paper_face_mask']['dset'],
            file_index=file_index)
        
        print("data_loader created successfully: ", dl)
        print(f"data_loader type: {type(dl)}")
    except Exception as e:
        print(f"ERROR: Failed to create data loader: {e}")
        import traceback
        traceback.print_exc()
        yield {"error": f"Data loader creation failed: {e}"}
        return

    try:
        with open(f"{data_dir}/batch_source_full.json",'r') as fp:
            batch_ids = json.load(fp)
        print("batch_id keys: ",list(batch_ids.keys()))
    except FileNotFoundError:
        print(f"ERROR: Could not find {data_dir}/batch_source_full.json")
        yield {"error": f"Missing batch_source_full.json in {data_dir}"}
        return
    except Exception as e:
        print(f"ERROR: Failed to load batch_source_full.json: {e}")
        yield {"error": f"Failed to load batch_source_full.json: {e}"}
        return

    if batch_size is None:
        use_b = 1024
    else:
        use_b = batch_size

    o_pixels = []
    c_pixels = []
    c_pixels_norm = []
    mask_centres = []
    
    all_ids = []

    if os.path.isfile(f"repaint_data/res_diffusion_{conf_arg.data['eval']['paper_face_mask']['inpaint_size']}_{conf_arg.schedule_jump_params['t_T']}_{conf_arg.schedule_jump_params['jump_length']}_{conf_arg.schedule_jump_params['jump_n_sample']}_{conf.data['eval']['paper_face_mask']['dset']}.json"):
        with open(f"repaint_data/res_diffusion_{conf_arg.data['eval']['paper_face_mask']['inpaint_size']}_{conf_arg.schedule_jump_params['t_T']}_{conf_arg.schedule_jump_params['jump_length']}_{conf_arg.schedule_jump_params['jump_n_sample']}_{conf.data['eval']['paper_face_mask']['dset']}.json",'r') as fp:
            res = json.load(fp)

        all_ids = res["ids"]
        o_pixels = res["o_pixels"]
        c_pixels = res["c_pixels"]
        c_pixels_norm = res["c_pixels_norm"]
        mask_centres = res["centre_pixels"]


    if progress is not None:
        progress.value = 0
        progress.active = True
    
    print("use_b: ", use_b)
    print("Starting main processing loop...")
    
    batch_count = 0
    for b_idx, batch_ in enumerate(iter(dl)):
        batch_count += 1
        print(f"Processing batch {b_idx + 1} (total batches so far: {batch_count})")

        mask_paths = []
        centre_pixels = []

        batch, ids = batch_

        ids_ = [x[0] for x in ids]

        
        remaining_indexs = [index_x for index_x, x in enumerate(ids_) if x not in all_ids][:use_b]
        if progress is not None:
            rm = [index_x for index_x, x in enumerate(ids_) if x not in all_ids]

            progress.value = int(((len(ids_)-len(rm))/(len(ids_)))*100)

        batch = batch[:,remaining_indexs,:,:,:]
        ids = [x for index_x, x in enumerate(ids) if index_x in remaining_indexs]

        print("ids: ", ids)
        print(f"remaining_indexs count: {len(remaining_indexs)}")
        print(f"ids count: {len(ids)}")

        if not len(remaining_indexs):
            print("No remaining indexes - breaking from loop")
            break

        if len(ids) == 0:
            print("No IDs to process - breaking from loop") 
            break

        batch = batch.view(batch.shape[0]*batch.shape[1],batch.shape[-3],batch.shape[-2], batch.shape[-1])
        max_values = batch.view(batch.shape[0], -1).max(dim=1, keepdim=True)[0]
        min_values = batch.view(batch.shape[0], -1).min(dim=1, keepdim=True)[0]

        # Reshape max_values to make it compatible for division
        max_values = max_values.view(batch.shape[0], 1, 1, 1)
        # print("max_values: ", max_values.shape)
        min_values = min_values.view(batch.shape[0], 1, 1, 1)
        # print("min_values: ", min_values.shape)

        max_values += abs(min_values)+1e-8

        ids_temp = []
        for i in range(len(ids[0])):
            ids_temp += [x[i] for x in ids]

        ids = ids_temp 

        a = 0

        for i in batch:

            cutout = i[0]

            cutout = cutout[r_start:r_end,c_start:c_end]

            max_val = np.unravel_index(np.argmax(cutout), cutout.shape)

            if conf.data['eval']['paper_face_mask']['diffusion_test']:
                mask_paths.append(f"repaint_data/masks/alt_cols.png")
            elif conf.data['eval']['paper_face_mask'].get('use_annular_mask', False):
                inner_r = conf.data['eval']['paper_face_mask'].get('annular_inner_radius', 4)
                outer_r = conf.data['eval']['paper_face_mask'].get('annular_outer_radius', 10)
                mask_paths.append(f"repaint_data/masks/annular_{r_start+max_val[0]}-{c_start+max_val[1]}-{inner_r}-{outer_r}.png")
            else:
                mask_paths.append(f"repaint_data/masks/{r_start+max_val[0]}-{c_start+max_val[1]}-{conf.data['eval']['paper_face_mask']['inpaint_size']}.png")
            
            centre_pixels.append([r_start+max_val[0],c_start+max_val[1]])

        print(mask_paths[:5])

        model_kwargs = {}

        model_kwargs["gt"] = batch.to(device)

        masks = np.zeros((1,1,64,64))
        for m_idx,m in enumerate(mask_paths):
            a = np.array(imread(m))
            a = a.astype(np.float16) / 255.0
            if m_idx == 0:
                masks = a[None,None,:,:,0]
            else:
                masks = np.vstack((masks,a[None,None,:,:,0]))

        gt_keep_mask = th.tensor(masks,dtype=th.int8).to(device)

        if gt_keep_mask is not None:
            model_kwargs['gt_keep_mask'] = gt_keep_mask

        batch_size = model_kwargs["gt"].shape[0]

        if conf.cond_y is not None:
            classes = th.ones(batch_size, dtype=th.long, device=device)
            model_kwargs["y"] = classes * conf.cond_y
        else:
            classes = th.randint(
                low=0, high=NUM_CLASSES, size=(batch_size,), device=device
            )
            model_kwargs["y"] = ids

        sample_fn = (
            diffusion.p_sample_loop if not conf.use_ddim else diffusion.ddim_sample_loop
        )

        start = time()

        result = sample_fn(
            model_fn,
            (batch_size, 1, conf.image_size, conf.image_size),
            clip_denoised=conf.clip_denoised,
            model_kwargs=model_kwargs,
            cond_fn=cond_fn,
            device=device,
            progress=show_progress,
            return_all=True,
            conf=conf
        )
        end = time()

        srs = result['sample'].cpu().numpy()
        gts = model_kwargs["gt"].cpu().numpy()

        masks_ = model_kwargs.get('gt_keep_mask').cpu().numpy()

        lrs = (gts * masks_) + (srs * (1 - masks_))

        s = conf.data['eval']['paper_face_mask']['inpaint_size']
        to_show = [x for x in range(0,1024,32)]

        for i in tqdm(range(len(batch))):

            c_offset = int(np.ceil(s/2)-1)

            if not conf.data['eval']['paper_face_mask']['diffusion_test']:
                c_srs = srs[i,0, centre_pixels[i][0]-(c_offset):centre_pixels[i][0]-(c_offset)+s,centre_pixels[i][1]-(c_offset):centre_pixels[i][1]-(c_offset)+s]
                c_gts = gts[i,0, centre_pixels[i][0]-(c_offset):centre_pixels[i][0]-(c_offset)+s,centre_pixels[i][1]-(c_offset):centre_pixels[i][1]-(c_offset)+s]
            else:
                c_srs = srs[i,0, :, ::2]
                c_gts = gts[i,0, :, ::2]

            mask_full = np.zeros_like(srs[i,0])
            mask_full[centre_pixels[i][0]-(c_offset):centre_pixels[i][0]-(c_offset)+s,centre_pixels[i][1]-(c_offset):centre_pixels[i][1]-(c_offset)+s] = 1

            if not conf.data['eval']['paper_face_mask']['diffusion_test']:
                output_save_dir = f"repaint_data/outputs_{conf.data['eval']['paper_face_mask']['dset']}/{conf.schedule_jump_params['t_T']}_{conf.schedule_jump_params['jump_length']}_{conf.schedule_jump_params['jump_n_sample']}"
            else:
                # output_save_dir = f"repaint_data/outputs/Tests"
                output_save_dir = f"repaint_data/outputs/{conf.data['eval']['paper_face_mask']['dset']}"


            os.makedirs(output_save_dir, exist_ok=True)

            orig_without_centre = gts[i][0].copy()
            output_without_centre = srs[i][0].copy()

            orig_without_centre[centre_pixels[i][0]-(c_offset):centre_pixels[i][0]-(c_offset)+s,centre_pixels[i][1]-(c_offset):centre_pixels[i][1]-(c_offset)+s] = np.nan
            output_without_centre[centre_pixels[i][0]-(c_offset):centre_pixels[i][0]-(c_offset)+s,centre_pixels[i][1]-(c_offset):centre_pixels[i][1]-(c_offset)+s] = np.nan

            scale = (np.nanmax(orig_without_centre)-np.nanmin(orig_without_centre))/(np.nanmax(output_without_centre)-np.nanmin(output_without_centre))
            offset = np.nanmin(orig_without_centre) - (scale*np.nanmin(output_without_centre))


            new_output = (srs[i][0]*scale) + offset
            c_output = new_output[centre_pixels[i][0]-(c_offset):centre_pixels[i][0]-(c_offset)+s,centre_pixels[i][1]-(c_offset):centre_pixels[i][1]-(c_offset)+s]
            if i in to_show:
                mosaic = [["A","AM","CN","DN","E","GN"]]  # Restored "E","GN"
                
                plt.close()

                fig, axes = plt.subplot_mosaic(mosaic,figsize=(24,4), gridspec_kw={'wspace':0.05, 'hspace':0.02})
                axes["A"].imshow(gts[i][0],cmap="Greys_r")
                axes["A"].text(1 ,gts[i][0].shape[1]-1, str(ids[i]), color='white', ha='left', va='bottom',fontsize=20)
                axes["A"].axis('off')
                axes["A"].set_title("Original", fontsize=14)
                
                # Create original image with mask overlay
                orig_with_mask = gts[i][0].copy()
                mask_overlay = masks_[i][0].copy()
                
                # Normalize the original image to [0,1] range for proper RGB visualization
                orig_min, orig_max = orig_with_mask.min(), orig_with_mask.max()
                orig_normalized = (orig_with_mask - orig_min) / (orig_max - orig_min) if orig_max > orig_min else orig_with_mask
                
                # Create a semi-transparent red overlay for the mask region
                masked_region = (mask_overlay == 0)  # mask_overlay is 0 where inpainting happens
                orig_with_mask_rgb = np.stack([orig_normalized, orig_normalized, orig_normalized], axis=-1)
                orig_with_mask_rgb[masked_region, 0] = np.clip(orig_with_mask_rgb[masked_region, 0] + 0.3, 0, 1)  # Add red tint
                
                axes["AM"].imshow(orig_with_mask_rgb)
                axes["AM"].axis('off')
                axes["AM"].set_title("Original + Mask", fontsize=14)
  
                # Debug the scaling and output values
                print(f"Original gts[{i}] range: [{gts[i][0].min():.6f}, {gts[i][0].max():.6f}]")
                print(f"Raw srs[{i}] range: [{srs[i][0].min():.6f}, {srs[i][0].max():.6f}]")
                print(f"Scale factor: {scale:.6f}, Offset: {offset:.6f}")
                print(f"new_output range: [{new_output.min():.6f}, {new_output.max():.6f}]")
                
                # Try using the combined image (lrs) which should have proper scaling
                combined_image = lrs[i][0]  # This combines gt (masked) + inpainted (unmasked)
                print(f"Combined image range: [{combined_image.min():.6f}, {combined_image.max():.6f}]")
                
                axes["CN"].imshow(combined_image,cmap="Greys_r")
                axes["CN"].axis('off')
                axes["CN"].set_title("Inpainted", fontsize=14)

                # Calculate difference only in the masked (inpainted) zone
                diff_image = np.zeros_like(gts[i][0])
                inpaint_mask = (masks_[i][0] == 0)  # mask is 0 where inpainting happens
                diff_image[inpaint_mask] = gts[i][0][inpaint_mask] - new_output[inpaint_mask]
                diff_max = np.max(np.abs(diff_image[inpaint_mask])) if np.any(inpaint_mask) else 1.0
                axes["DN"].imshow(diff_image,cmap="seismic",clim=(-diff_max,diff_max))
                axes["DN"].axis('off')
                axes["DN"].set_title("Difference", fontsize=14)

                # Restored Original Cutout and Generated Cutout panels
                a_max = np.max(np.array([c_gts.max(), c_output.max()]))
                a_min = np.min(np.array([c_gts.min(), c_output.min()]))

                axes["E"].imshow(c_gts,cmap="Greys_r",clim=(a_min,a_max))
                axes["E"].axis('off')
                axes["E"].set_title("Original Cutout", fontsize=14)

                axes["GN"].imshow(c_output,cmap="Greys_r",clim=(a_min,a_max))
                axes["GN"].axis('off')
                axes["GN"].set_title("Generated Cutout", fontsize=14)

                # Adjust layout for better centering
                plt.tight_layout(pad=1.0)
                
                if conf.data['eval']['paper_face_mask']['diffusion_test']:
                    fig.suptitle(f"Timesteps:{conf.schedule_jump_params['t_T']} | jump len:{conf.schedule_jump_params['jump_length']} | samples:{conf.schedule_jump_params['jump_n_sample']} | {(end-start)/60:.2f} mins")
                    plt.savefig(f"{output_save_dir}/{i}_{conf.schedule_jump_params['t_T']}_{conf.schedule_jump_params['jump_length']}_{conf.schedule_jump_params['jump_n_sample']}.png", bbox_inches="tight", pad_inches=0.1)

                else:
                    plt.savefig(f"{output_save_dir}/{ids[i]}_{s}.pdf", bbox_inches="tight", pad_inches=0.1)

            plt.close()

            all_ids.append(f"{ids[i]}")
            o_pixels.append([str(x) for x in c_gts.flatten().tolist()])
            c_pixels.append([str(x) for x in c_srs.flatten().tolist()])
            c_pixels_norm.append([str(x) for x in c_output.flatten().tolist()])
            mask_centres.append([centre_pixels[i][0]-(c_offset),centre_pixels[i][0]-(c_offset)+s,centre_pixels[i][1]-(c_offset),centre_pixels[i][1]-(c_offset)+s])

        res = {}
        res["ids"] = all_ids
        res["o_pixels"] = o_pixels
        res["c_pixels"] = c_pixels
        res["c_pixels_norm"] = c_pixels_norm

        res["centre_pixels"] = np.array(mask_centres).tolist()

        with open(f"repaint_data/res_diffusion_{s}_{conf.schedule_jump_params['t_T']}_{conf.schedule_jump_params['jump_length']}_{conf.schedule_jump_params['jump_n_sample']}_{conf.data['eval']['paper_face_mask']['dset']}.json",'w') as fp:
            json.dump(res,fp,indent=2)

        print("saved")

        yield res

    print("sampling complete")
    
    if batch_count == 0:
        print("WARNING: No batches were processed!")
        print(f"Data directory: {data_dir}")
        print("Possible issues:")
        print("1. No .npy files in data directory")
        print("2. batch_source_full.json missing or empty") 
        print("3. All data already processed (check repaint_data/ for existing results)")
        yield {"error": "No batches processed", "batch_count": 0}
    else:
        print(f"Processed {batch_count} batches successfully")
        yield res
    
    return res

def setup(t_T = None, js = None, jl = None, inpaint_size = None, use_annular = None, inner_radius = None, outer_radius = None):

    print("Initialising Argparse...")

    parser = argparse.ArgumentParser()
    parser.add_argument('--conf_path', type=str, required=False, default='confs/galaxy.yml', help="Path to configuration file.")
    parser.add_argument('--inpaint_size','-is', type=int, required=False, default=5, help="The size of the square mask used for inpainting.")
    parser.add_argument('--t_T','-t', type=int, required=False, default=60, help="The number of inference timesteps. Larger numbers will produce more resiliant outputs but will take longer per batch.")
    parser.add_argument('--jump_n_sample','-js', type=int, required=False, default=3, help="The number of resamples made in the repaint process (see repaint paper for details). Larger numbers will produce more resiliant outputs but will take longer per batch.")
    parser.add_argument('--jump_length','-jl', type=int, required=False, default=1, help="The number of steps jumped before resampling. Smaller numbers will produce more resiliant outputs but will take longer per batch.")
    parser.add_argument('--diffusion_test','-dt', type=bool, required=False, default=False, help="A flag for testing the diffusion model on more extreme masks. This is only recommended for testing.")
    parser.add_argument('--batch_size','-bs', type=int, required=False, default=1024, help="The number of images to inpaint at once in an iteration. Memory is main bottleneck for inference and so only increase if you have sufficient GPU Memory.")
    parser.add_argument('--use_annular','-ua', action='store_true', help="Use annular (ring-shaped) masks instead of square masks.")
    parser.add_argument('--inner_radius','-ir', type=int, required=False, default=4, help="Inner radius of the annular mask.")
    parser.add_argument('--outer_radius','-or', type=int, required=False, default=10, help="Outer radius of the annular mask.")

    args, _ = parser.parse_known_args()


    args = vars(args)

    if t_T is not None:
        args['t_T'] = t_T

    if js is not None:
        args['jump_n_sample'] = js

    if jl is not None:
        args['jump_length'] = jl

    if inpaint_size is not None:
        args['inpaint_size'] = inpaint_size

    if use_annular is not None:
        args['use_annular'] = use_annular

    if inner_radius is not None:
        args['inner_radius'] = inner_radius

    if outer_radius is not None:
        args['outer_radius'] = outer_radius

    global conf_arg

    conf_arg = conf_mgt.conf_base.Default_Conf_Repaint()
    conf_path = args.get('conf_path', 'confs/galaxy.yml')
    print(f"Loading configuration from: {conf_path}")
    try:
        conf_arg.update(yamlread(conf_path))
        print("Configuration loaded successfully")
    except FileNotFoundError:
        print(f"ERROR: Configuration file not found: {conf_path}")
        print("Make sure the confs/galaxy.yml file exists or specify --conf_path")
        return None
    except Exception as e:
        print(f"ERROR: Failed to load configuration: {e}")
        return None
    print(f"Args: {args}")
    print(f"Config object type: {type(conf_arg)}")
    
    # Ensure data structure exists
    if not hasattr(conf_arg, 'data'):
        print("Warning: conf_arg missing 'data' attribute")
    if not hasattr(conf_arg.data, 'eval'):
        print("Warning: conf_arg.data missing 'eval' attribute")
    
    print()


    conf_arg.data['eval']['paper_face_mask']['diffusion_test'] = args['diffusion_test']
    if conf_arg.data['eval']['paper_face_mask']['diffusion_test']:
        print("\n\n==========\nRUNNING DIFFUSION TEST\n==========\n")

    if args['t_T'] is not None:
        o_ = conf_arg['schedule_jump_params']['t_T'] 
        # print(args['t_T'])
        conf_arg['schedule_jump_params']['t_T'] = args['t_T']
        print(f"Updated t_T: {o_} -> {conf_arg['schedule_jump_params']['t_T']}")

    if args['jump_n_sample'] is not None:
        o_ = conf_arg['schedule_jump_params']['jump_n_sample'] 

        conf_arg['schedule_jump_params']['jump_n_sample'] = args['jump_n_sample']
        print(f"Updated jump_n_sample: {o_} -> {conf_arg['schedule_jump_params']['jump_n_sample']}")
    
    if args['inpaint_size'] is not None:
        o_ = conf_arg.data['eval']['paper_face_mask']['inpaint_size'] 

        conf_arg.data['eval']['paper_face_mask']['inpaint_size'] = args['inpaint_size']
        print(f"Updated inpaint_size: {o_} -> {conf_arg.data['eval']['paper_face_mask']['inpaint_size']}")
    
    if args['jump_length'] is not None:
        o_ = conf_arg['schedule_jump_params']['jump_length'] 

        conf_arg['schedule_jump_params']['jump_length'] = args['jump_length']
        print(f"Updated jump_length: {o_} -> {conf_arg['schedule_jump_params']['jump_length']}")
    
    # Store batch_size for later use - don't add to config object
    batch_size_val = args.get('batch_size', 1024)
    if args['batch_size'] is not None:
        print(f"Updated batch_size: 1024 -> {args['batch_size']}")
    
    if args.get('use_annular', False):
        # Ensure the configuration structure exists
        if 'use_annular_mask' not in conf_arg.data['eval']['paper_face_mask']:
            conf_arg.data['eval']['paper_face_mask']['use_annular_mask'] = True
        else:
            conf_arg.data['eval']['paper_face_mask']['use_annular_mask'] = True
        print("Enabled annular mask mode")
        
        if args.get('inner_radius') is not None:
            conf_arg.data['eval']['paper_face_mask']['annular_inner_radius'] = args['inner_radius']
            print(f"Set inner radius: {args['inner_radius']}")
            
        if args.get('outer_radius') is not None:
            conf_arg.data['eval']['paper_face_mask']['annular_outer_radius'] = args['outer_radius']
            print(f"Set outer radius: {args['outer_radius']}")
    else:
        # Set default values to ensure they exist in config
        conf_arg.data['eval']['paper_face_mask']['use_annular_mask'] = False
        conf_arg.data['eval']['paper_face_mask']['annular_inner_radius'] = 4
        conf_arg.data['eval']['paper_face_mask']['annular_outer_radius'] = 10

    print()
    
    print("GPU Tests:")
    print(th.cuda.device_count())

    print("Done...")
    
    # Final safety check
    if conf_arg is None:
        raise ValueError("Configuration failed to initialize properly")
    
    print("Returning configuration object...")
    return conf_arg

if __name__ == "__main__":

    print("==================")
    print("RUNNING FROM CLI")
    print("==================")

    conf_arg = setup()
    print("Conf Arg Loaded")
    print(f"Config type: {type(conf_arg)}")
    
    if conf_arg is None:
        print("ERROR: Configuration failed to load. Exiting.")
        exit(1)
    
    # Get batch_size from command line arguments  
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size','-bs', type=int, required=False, default=1024)
    args, _ = parser.parse_known_args()
    batch_size = args.batch_size if args.batch_size is not None else 1024
    
    print(f"Using batch_size: {batch_size}")
    
    if conf_arg is not None:
        try:
            print("Calling main function...")
            result_generator = main(conf_arg, batch_size=batch_size)
            print(f"Main function returned: {type(result_generator)}")
            
            if result_generator is not None:
                for r in result_generator:
                    print(f"Received result: {type(r)}")
                print("After Main")
            else:
                print("Error: main() returned None instead of generator")
        except Exception as e:
            print(f"Error calling main(): {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Error: Configuration is None!")