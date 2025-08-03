import argparse
from tqdm import tqdm
from pathlib import Path
from einops import rearrange
from functools import partial

import torch
from torch.utils.data import DataLoader

from emdiff.datasets import create_dataset
from emdiff.data.dataset import SplitTrafficDataset
from emdiff.utils.common import valid_update
from emdiff.utils.helper import (
    get_subset_indices,
    remove_overlap_steps,
    get_mask,
    get_device,
    load_yaml,
    seed_everything,
)
from emdiff.utils.metrics import calc_mae, calc_rmse, calc_mre, calc_mape, calc_quantile_crps
from emdiff.network import create_network

from emdiff.guided_diffusion.gaussian_diffusion import create_sampler
from emdiff.guided_diffusion.measurements import get_operator, get_noise
from emdiff.guided_diffusion.condition_methods import get_conditioning_method


def get_args():
    parser = argparse.ArgumentParser()
    # Experiment
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--em-iter", type=int, default=0)
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--eval-train", action="store_true")
    parser.add_argument("--eval-val", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default="./models",
    )
    # Configs
    parser.add_argument(
        "--model-config",
        type=str,
        default="./configs/model/embedformer.yaml",
    )
    parser.add_argument(
        "--diffusion-config",
        type=str,
        default="./configs/diffusion/default.yaml",
    )
    parser.add_argument(
        "--task-config",
        type=str,
        default="./configs/task/madv-3.yaml",
    )
    parser.add_argument(
        "--training-config",
        type=str,
        default="./configs/training/default.yaml",
    )
    # EM framework
    parser.add_argument("--em-iterations", type=int, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    # Training
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    # Others
    parser.add_argument("--fast-dev-run-respacing", type=str, default="ddim2")
    args = parser.parse_args()
    
    # Load configs
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)
    training_config = load_yaml(args.training_config)
    
    # Update configs
    valid_update(training_config, "em_iterations", args.em_iterations)
    valid_update(training_config, "num_epochs", args.num_epochs)
    valid_update(training_config, "window", args.window)
    valid_update(training_config, "batch_size", args.batch_size)
    
    # Remove 'training' key from task_config if it exists
    if "training" in task_config:
        del task_config["training"]
    
    return args, model_config, diffusion_config, task_config, training_config


def em_loop(
    args,
    model_config,
    diffusion_config,
    task_config,
    training_config,
    trainset,
    valset,
    testset,
    em_iteration=0,
    device="cpu",
):
    seed_everything(args.seed + em_iteration * 100)
    fast_dev_run = args.fast_dev_run
    batch_size = training_config.batch_size
    sampling_config = diffusion_config.sampling
    
    # Evaluation mask
    eval_train_mask = (~trainset.artificial_mask.bool()) & trainset.original_mask.bool()
    eval_val_mask = (~valset.artificial_mask.bool()) & valset.original_mask.bool()
    eval_test_mask = (~testset.artificial_mask.bool()) & testset.original_mask.bool()

    # Dataloader
    eval_trainset_indices, eval_train_remainder = get_subset_indices(trainset)
    eval_valset_indices, eval_val_remainder = get_subset_indices(valset)
    eval_testset_indices, eval_test_remainder = get_subset_indices(testset)
    
    eval_trainset = torch.utils.data.Subset(trainset, eval_trainset_indices)
    eval_train_loader = DataLoader(
        eval_trainset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    eval_valset = torch.utils.data.Subset(valset, eval_valset_indices)
    eval_val_loader = DataLoader(
        eval_valset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    eval_testset = torch.utils.data.Subset(testset, eval_testset_indices)
    eval_test_loader = DataLoader(
        eval_testset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Diffusion
    train_timesteps = diffusion_config.steps
    
    if fast_dev_run:
        timestep_respacing = args.fast_dev_run_respacing
    else:
        timestep_respacing = diffusion_config.timestep_respacing
    sampler = create_sampler(
        sampler=diffusion_config.sampler,
        steps=train_timesteps,
        noise_schedule=diffusion_config.noise_schedule,
        model_mean_type=diffusion_config.model_mean_type,
        model_var_type=diffusion_config.model_var_type,
        dynamic_threshold=diffusion_config.dynamic_threshold,
        clip_denoised=diffusion_config.clip_denoised,
        rescale_timesteps=diffusion_config.rescale_timesteps,
        timestep_respacing=timestep_respacing,
        immiscible=diffusion_config.immiscible,
        eta=diffusion_config.eta,
    )

    # Denoising network
    model = create_network(
        name=model_config.denoiser.name,
        in_size=trainset.n_channels,
        n_nodes=trainset.n_nodes,
        window=trainset.window,
        exog_size=trainset.exog_size,
        **model_config.denoiser.params,
    )
    model = model.to(device)
    
    # Posterior sampling method
    operator = get_operator("missing", device=device)
    noiser_config = task_config.measurement.noiser
    noiser = get_noise(noiser_config.name, sigma=noiser_config.sigma)

    conditioning_config = diffusion_config.conditioning
    cond_method = get_conditioning_method(
        name=conditioning_config.name,
        operator=operator,
        noiser=noiser,
        **conditioning_config.params
    )

    model.eval()

    # Load model of last EM iteration
    ckpt_dir = Path(args.ckpt_dir)
    cur_ckpt = ckpt_dir / (f"model_{str(em_iteration).zfill(3)}.pt")
    model.load_state_dict(torch.load(cur_ckpt, map_location=device))
    print(f"Checkpoint {str(em_iteration).zfill(3)} loaded")


    """ ====== """
    """  Eval  """
    """ ====== """
    
    eval_func = partial(
        eval,
        model=model,
        sampler=sampler,
        cond_method=cond_method,
        sampling_config=sampling_config,
        device=device,
        fast_dev_run=fast_dev_run,
        n_samples=args.n_samples,
        ckpt_dir=ckpt_dir
    )
    
    if args.eval_train:
        seed_everything(args.seed + em_iteration * 100 + 3)
        eval_func(
            dataset=trainset,
            eval_loader=eval_train_loader,
            eval_mask=eval_train_mask,
            eval_remainder=eval_train_remainder,
            prefix="train"
        )
    if args.eval_val:
        seed_everything(args.seed + em_iteration * 100 + 4)
        eval_func(
            dataset=valset,
            eval_loader=eval_val_loader,
            eval_mask=eval_val_mask,
            eval_remainder=eval_val_remainder,
            prefix="val"
        )
    if args.eval_test:
        seed_everything(args.seed + em_iteration * 100 + 5)
        eval_func(
            dataset=testset,
            eval_loader=eval_test_loader,
            eval_mask=eval_test_mask,
            eval_remainder=eval_test_remainder,
            prefix="test"
        )


def eval(
    model,
    sampler,
    cond_method,
    dataset,
    eval_loader,
    eval_mask,
    eval_remainder,
    sampling_config,
    device,
    prefix="val",
    n_samples=10,
    fast_dev_run=False,
    ckpt_dir=""
):
    model.eval()

    rescaled_original = dataset.original_target
    all_generated_samples = []
    
    for _ in range(n_samples):
    
        generated_samples = []

        iteration_pbar = tqdm(
            enumerate(iterable=eval_loader),
            total=len(eval_loader),
            mininterval=5,
            maxinterval=60
        )
        for i, (x, u, mask) in iteration_pbar:
            x = x.to(device)
            u = u.to(device)
            mask = mask.to(device)
            model_kwargs = {"u": u, "mask": mask}

            measurement = x * mask

            measurement_cond_fn = partial(cond_method.conditioning, mask=mask)

            x_start = torch.randn_like(x)
            
            x_sample = sampler.p_sample_loop(
                model=model,
                disable_tqdm=True,
                measurement_cond_fn=measurement_cond_fn,
                x_start=x_start,
                measurement=measurement,
                model_kwargs=model_kwargs,
                record=False,
                save_root="",
                mask=mask,
                hard_constraint=sampling_config.hard_constraint,
                fixed_noise=sampling_config.fixed_noise
            )

            if torch.isnan(x_sample).any():
                print(f"NaN in batch {i}")
            
            if fast_dev_run:
                return

            generated_samples.append(x_sample.detach().cpu())

        generated_x = torch.cat(generated_samples)
        generated_x = rearrange(generated_x, "b t n f -> (b t) n f")
        rescaled_imputation = dataset.scaler.inverse_transform(generated_x)
        rescaled_imputation = remove_overlap_steps(
            rescaled_imputation,
            eval_remainder,
            dataset.window
        )
        
        all_generated_samples.append(rescaled_imputation)
    
    all_generated_samples = torch.stack(all_generated_samples)
    # all_generated_samples: k T n f
    
    torch.save(
        all_generated_samples,
        ckpt_dir / f"{prefix}_generated_samples.pt"
    )
    
    crps = calc_quantile_crps(
        all_generated_samples,
        rescaled_original,
        eval_mask
    )
    
    imputation_median = all_generated_samples.median(dim=0).values
    
    mae = calc_mae(imputation_median, rescaled_original, eval_mask).item()
    rmse = calc_rmse(imputation_median, rescaled_original, eval_mask).item()
    mre = calc_mre(imputation_median, rescaled_original, eval_mask).item()
    mape = calc_mape(imputation_median, rescaled_original, eval_mask).item()
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "mre": mre,
        "mape": mape,
        "crps": crps
    }
    
    print(f"Evaluation {prefix} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MRE: {mre:.4f}, MAPE: {mape:.4f}%, CRPS: {crps:.4f}")
    # Markdown table
    print(f"| {prefix} | {mae:.4f} | {rmse:.4f} | {mre:.5f} | {mape:.4f}% | {crps:.5f} |")

    return metrics, imputation_median, rescaled_original


def main():
    # Basic setup
    args, model_config, diffusion_config, task_config, training_config = get_args()
    seed_everything(args.seed)
    
    window = training_config.window
    device = get_device(args.device)
    data_config = task_config.data
    scaler_config = data_config.scaler
    
    # Load data
    raw_dataset = create_dataset(
        name=task_config.data.name,
        root=task_config.data.root
    )

    # Load mask
    mask_config = task_config.measurement
    train_mask = get_mask(mask_config, raw_dataset, split="train")
    val_mask = get_mask(mask_config, raw_dataset, split="val")
    test_mask = get_mask(mask_config, raw_dataset, split="test")

    # Datasets
    trainset = SplitTrafficDataset(
        loaded_dataset=raw_dataset,
        split_mask=train_mask,
        window=window,
        split="train",
        scaler=scaler_config.name,
        scaler_kwargs=scaler_config.hparams,
        scaler_mask=scaler_config.mask,
        **data_config.exog
    )
    scaler = trainset.scaler
    valset = SplitTrafficDataset(
        loaded_dataset=raw_dataset,
        split_mask=val_mask,
        window=window,
        split="val",
        scaler=scaler,
        **data_config.exog
    )
    testset = SplitTrafficDataset(
        loaded_dataset=raw_dataset,
        split_mask=test_mask,
        window=window,
        split="test",
        scaler=scaler,
        **data_config.exog
    )

    em_loop(
        args=args,
        model_config=model_config,
        diffusion_config=diffusion_config,
        task_config=task_config,
        training_config=training_config,
        trainset=trainset,
        valset=valset,
        testset=testset,
        em_iteration=args.em_iter,
        device=device
    )


if __name__ == "__main__":
    main()
