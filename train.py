import argparse
import yaml
from tqdm import tqdm
from pathlib import Path
from einops import rearrange
from functools import partial
from addict import Dict

import torch
from torch.utils.data import DataLoader
import neptune
from neptune.utils import stringify_unsupported

from emdiff.datasets import create_dataset
from emdiff.data.dataset import SplitTrafficDataset, InitialGuessTrafficDataset
from emdiff.tensor.completion import tensor_completion
from emdiff.utils.common import exists, valid_update
from emdiff.utils.helper import (
    get_subset_indices,
    remove_overlap_steps,
    get_mask,
    get_device,
    load_yaml,
    seed_everything,
)
from emdiff.utils.metrics import calc_mae, calc_rmse, calc_mre, calc_mape
from emdiff.utils.pytorch import parameter_summary

from emdiff.network import create_network
from emdiff.guided_diffusion.gaussian_diffusion import create_sampler
from emdiff.guided_diffusion.optimizer import create_optimizer
from emdiff.guided_diffusion.scheduler import *
from emdiff.guided_diffusion.measurements import get_operator, get_noise
from emdiff.guided_diffusion.condition_methods import get_conditioning_method


def get_args():
    parser = argparse.ArgumentParser()
    # Experiment
    parser.add_argument("--fast-dev-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default="./models",
    )
    parser.add_argument(
        "--neptune-project",
        type=str,
        default="",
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
    parser.add_argument("--resume-em", type=int, default=0)
    parser.add_argument("--resume-neptune-id", type=str, default=None)
    # Training
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    # Others
    parser.add_argument("--fast-dev-run-respacing", type=str, default="ddim2")
    parser.add_argument("--no-neptune", action="store_true")
    args = parser.parse_args()
    
    model_config = load_yaml(args.model_config)
    diffusion_config = load_yaml(args.diffusion_config)
    task_config = load_yaml(args.task_config)
    training_config = load_yaml(args.training_config)
    
    valid_update(training_config, "em_iterations", args.em_iterations)
    valid_update(training_config, "num_epochs", args.num_epochs)
    valid_update(training_config, "window", args.window)
    valid_update(training_config, "batch_size", args.batch_size)
    
    assert args.resume_em < training_config.em_iterations
    
    if "training" in task_config:
        del task_config["training"]
    
    if args.fast_dev_run:
        args.no_neptune = True
    
    return args, model_config, diffusion_config, task_config, training_config


def em_loop(
    args,
    model_config,
    diffusion_config,
    task_config,
    training_config,
    logger,
    trainset,
    valset,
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

    # Dataloader
    main_loader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    eval_trainset_indices, eval_train_remainder = get_subset_indices(trainset)
    eval_valset_indices, eval_val_remainder = get_subset_indices(valset)
    
    eval_trainset = torch.utils.data.Subset(trainset, eval_trainset_indices)
    eval_train_loader = DataLoader(
        eval_trainset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    eval_valset = torch.utils.data.Subset(valset, eval_valset_indices)
    eval_val_loader = DataLoader(
        eval_valset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Diffusion
    train_timesteps = diffusion_config.steps
    diffusion = create_sampler(
        sampler="ddpm",
        steps=train_timesteps,
        noise_schedule=diffusion_config.noise_schedule,
        model_mean_type=diffusion_config.model_mean_type,
        model_var_type=diffusion_config.model_var_type,
        dynamic_threshold=diffusion_config.dynamic_threshold,
        clip_denoised=diffusion_config.clip_denoised,
        rescale_timesteps=diffusion_config.rescale_timesteps,
        immiscible=diffusion_config.immiscible,
    )
    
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
    print(parameter_summary(model))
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

    # Load model of last EM iteration
    ckpt_dir = Path(args.ckpt_dir)
    last_ckpt = ckpt_dir / f"model_{str(em_iteration - 1).zfill(3)}.pt"
    if last_ckpt.exists():
        model.load_state_dict(torch.load(last_ckpt))

    logger["train/em_iteration"].append(em_iteration)


    # E step
    model.eval()
    seed_everything(args.seed + em_iteration * 100 + 1)
    
    if em_iteration == 0:
        # Tensor Completion as initialization
        tensor_config = model_config.tensor
        train_mask = trainset.mask.bool()
        
        if fast_dev_run:
            tensor_config.params.max_iter = 2
        
        tensor_guess_target = tensor_completion(
            dataset=trainset,
            algorithm=tensor_config.name,
            algorithm_kwargs=tensor_config.params,
            clip=task_config.data.range,
            train_mask=train_mask,
            eval_mask=eval_train_mask,
            exact_output=tensor_config.exact_output,
            device=device
        )

        guess_dataset = InitialGuessTrafficDataset(
            traffic_dataset=trainset, 
            initial_guess=tensor_guess_target,
            scale_guess=True
        )

        loader = DataLoader(
            guess_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )

    else:

        # Diffusion posterior sampling
        # to generate denoised samples
        
        loader = []
        
        iteration_pbar = tqdm(
            enumerate(main_loader),
            total=len(main_loader),
            desc="E step",
            mininterval=5,
            maxinterval=50
        )
        for i, (x, u, mask) in iteration_pbar:
            x = x.to(device)
            u = u.to(device)
            mask = mask.to(device)
            model_kwargs = {"u": u, "mask": mask}

            measurement = x * mask

            measurement_cond_fn = partial(cond_method.conditioning, mask=mask)

            x_start = torch.randn_like(x).requires_grad_()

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
            
            loader.append([
                x_sample.detach().cpu(),
                u.detach().cpu(),
                mask.detach().cpu(),
            ])
            
            if fast_dev_run:
                break

    # M step
    # Train denoising network based on generated samples

    model.train()
    seed_everything(args.seed + em_iteration * 100 + 2)

    # Optimizer
    optimizer = create_optimizer(
        name=training_config.optimizer.name,
        params=model.parameters(),
        **training_config.optimizer.params
    )
    lr_scheduler = get_scheduler(
        name=training_config.scheduler.name,
        optimizer=optimizer,
        num_warmup_steps=training_config.scheduler.get("num_warmup_steps", None),
        num_training_steps=len(loader) * training_config.num_epochs,
        scheduler_specific_kwargs=training_config.scheduler.get("params", None)
    )
    
    if fast_dev_run:
        num_epochs = 2
    else:
        num_epochs = training_config.num_epochs
    for epoch in range(num_epochs):
        running_loss = 0
        iteration_pbar = tqdm(
            enumerate(iterable=loader),
            desc=f"Epoch {epoch + 1}/{training_config.num_epochs}",
            total=len(loader),
            mininterval=5,
            maxinterval=50
        )
        for i, (x, u, mask) in iteration_pbar:
            x = x.to(device)
            u = u.to(device)
            mask = mask.to(device)
            model_kwargs = {"u": u, "mask": mask}

            t = torch.randint(0, train_timesteps, (x.size(0),), device=device)

            loss_dict = diffusion.training_losses(
                model=model, 
                x_start=x,
                t=t,
                model_kwargs=model_kwargs,
                mask=None
            )
            loss = loss_dict["loss"].mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            lr_scheduler.step()

            running_loss += loss.item()

            logger["train/batch_loss"].append(loss.item())
            logger["train/running_loss"].append(running_loss / (i + 1))

            iteration_pbar.set_postfix(loss=running_loss / (i + 1), refresh=False)
            
            if fast_dev_run:
                break

        logger["train/inner_epochs"].append(epoch)
        
        if fast_dev_run:
            break

    # save ckpt
    cur_ckpt = ckpt_dir / (f"model_{str(em_iteration).zfill(3)}.pt")
    torch.save(model.state_dict(), cur_ckpt)
    print(f"Checkpoint {str(em_iteration).zfill(3)} saved")

    logger["train/epoch_loss"].append(running_loss / len(loader))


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
        logger=logger,
        fast_dev_run=fast_dev_run
    )
    
    seed_everything(args.seed + em_iteration * 100 + 3)
    eval_func(
        dataset=trainset,
        eval_loader=eval_train_loader,
        eval_mask=eval_train_mask,
        eval_remainder=eval_train_remainder,
        prefix="train"
    )
    seed_everything(args.seed + em_iteration * 100 + 4)
    eval_func(
        dataset=valset,
        eval_loader=eval_val_loader,
        eval_mask=eval_val_mask,
        eval_remainder=eval_val_remainder,
        prefix="val"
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
    logger,
    prefix="val",
    fast_dev_run=False
):
    model.eval()

    rescaled_original = dataset.original_target
    generated_samples = []

    iteration_pbar = tqdm(enumerate(iterable=eval_loader), total=len(eval_loader))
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
    
    mae = calc_mae(rescaled_imputation, rescaled_original, eval_mask).item()
    rmse = calc_rmse(rescaled_imputation, rescaled_original, eval_mask).item()
    mre = calc_mre(rescaled_imputation, rescaled_original, eval_mask).item()
    mape = calc_mape(rescaled_imputation, rescaled_original, eval_mask).item()
    
    print(f"Evaluation {prefix} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, MRE: {mre:.4f}, MAPE: {mape:.4f}%")
    # Markdown table
    print(f"| {prefix} | {mae:.4f} | {rmse:.4f} | {mre:.5f} | {mape:.4f} |")

    logger[f"eval/{prefix}_epoch_rmse"].append(rmse)
    logger[f"eval/{prefix}_epoch_mae"].append(mae)
    logger[f"eval/{prefix}_epoch_mre"].append(mre)
    logger[f"eval/{prefix}_epoch_mape"].append(mape)


def main():
    # Basic setup
    args, model_config, diffusion_config, task_config, training_config = get_args()
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    all_args = {
        "args": args,
        "model_config": model_config,
        "diffusion_config": diffusion_config,
        "task_config": task_config,
        "training_config": training_config
    }
    # save args
    with open(ckpt_dir / "args.yaml", "w") as f:
        yaml.dump(Dict(all_args).to_dict(), f)
    seed_everything(args.seed)
    
    # Neptune logging
    neptune_kwargs = {}
    if args.no_neptune:
        neptune_kwargs.update({"mode": "debug"})
    if exists(args.resume_neptune_id):
        neptune_kwargs.update({"with_id": args.resume_neptune_id})
    logger = neptune.init_run(
        project=args.neptune_project, 
        tags=["em", "unconditional"],
        monitoring_namespace="monitoring",
        source_files=["train.py", "**/*.py"],
        capture_hardware_metrics=True,
        capture_stderr=True,
        capture_stdout=True,
        capture_traceback=True,
        **neptune_kwargs
    )
    if not exists(args.resume_neptune_id):
        logger["param/args"] = stringify_unsupported(args)
        logger["param/model"] = stringify_unsupported(model_config)
        logger["param/diffusion"] = stringify_unsupported(diffusion_config)
        logger["param/task"] = stringify_unsupported(task_config)
        logger["param/training"] = stringify_unsupported(training_config)
    
    window = training_config.window
    em_iterations = training_config.em_iterations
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
    print(f"Missing rates: Train {trainset.missing_rate:.4f}, Val {valset.missing_rate:.4f}")

    if args.fast_dev_run:
        em_iterations = 2
    for em_iter in range(args.resume_em, em_iterations):
        print("=" * 20)
        print(f"EM Iteration {em_iter + 1}/{em_iterations}")

        em_loop(
            args=args,
            model_config=model_config,
            diffusion_config=diffusion_config,
            task_config=task_config,
            training_config=training_config,
            logger=logger,
            trainset=trainset,
            valset=valset,
            em_iteration=em_iter,
            device=device
        )

    logger.stop()


if __name__ == "__main__":
    main()
