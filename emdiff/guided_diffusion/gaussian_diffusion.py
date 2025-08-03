import math
import os
from einops import rearrange
from scipy.optimize import linear_sum_assignment
import numpy as np
import torch
from tqdm import tqdm

from emdiff.guided_diffusion.posterior_mean_variance import (
    get_mean_processor, get_var_processor
)
from emdiff.utils.common import default, exists
from emdiff.utils.pytorch import mean_flat


# =================
# Register function
# =================


__SAMPLER__ = {}


def register_sampler(name: str):
    def wrapper(cls):
        if __SAMPLER__.get(name, None):
            raise NameError(f"Name {name} is already registered!")
        __SAMPLER__[name] = cls
        return cls

    return wrapper


def get_sampler(name: str):
    if __SAMPLER__.get(name, None) is None:
        raise NameError(f"Name {name} is not defined!")
    return __SAMPLER__[name]


def create_sampler(
    sampler,
    steps,
    noise_schedule,
    model_mean_type,
    model_var_type,
    dynamic_threshold,
    clip_denoised,
    rescale_timesteps,
    timestep_respacing="",
    loss_type="mse",
    immiscible=False,
    min_snr_loss_weight=False,
    min_snr_gamma=5,
    eta=1.0,
):
    sampler = get_sampler(name=sampler)

    betas = get_named_beta_schedule(noise_schedule, steps)
    if not timestep_respacing:
        timestep_respacing = [steps]

    use_timesteps = space_timesteps(steps, timestep_respacing)
    print(
        f"Using {len(use_timesteps)} timesteps for {sampler}, "
        f"where timestep respacing is {timestep_respacing}"
    )

    return sampler(
        use_timesteps=use_timesteps,
        betas=betas,
        model_mean_type=model_mean_type,
        model_var_type=model_var_type,
        dynamic_threshold=dynamic_threshold,
        clip_denoised=clip_denoised,
        rescale_timesteps=rescale_timesteps,
        loss_type=loss_type,
        immiscible=immiscible,
        min_snr_loss_weight=min_snr_loss_weight,
        min_snr_gamma=min_snr_gamma,
        eta=eta,
    )


# ===============
# Diffusion core
# ===============


class GaussianDiffusion:
    def __init__(
        self,
        betas,
        model_mean_type,
        model_var_type,
        dynamic_threshold,
        clip_denoised,
        rescale_timesteps,
        loss_type="mse",
        immiscible=False,
        min_snr_loss_weight=False,
        min_snr_gamma=5,
        **kwargs
    ):
        # use float64 for accuracy.
        betas = betas.clone().detach().double()
        self.betas = betas
        assert self.betas.ndim == 1, "betas must be 1-D"
        assert (0 < self.betas).all() and (self.betas <= 1).all(), "betas must be in (0..1]"

        self.num_timesteps = int(self.betas.shape[0])
        self.rescale_timesteps = rescale_timesteps
        self.loss_type = loss_type
        self.immiscible = immiscible

        # 
        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]])
        self.alphas_cumprod_next = torch.cat([self.alphas_cumprod[1:], torch.tensor([0.0])])
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # log calculation clipped because the posterior variance is 0 at the
        # beginning of the diffusion chain.
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1].unsqueeze(0), self.posterior_variance[1:]])
        )
        self.posterior_mean_coef1 = (
            betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * torch.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )

        self.mean_processor = get_mean_processor(
            model_mean_type,
            betas=betas,
            dynamic_threshold=dynamic_threshold,
            clip_denoised=clip_denoised
        )

        self.var_processor = get_var_processor(
            model_var_type, betas=betas
        )
        
        # derive loss weight
        # snr - signal noise ratio

        snr = self.alphas_cumprod / (1 - self.alphas_cumprod)

        # https://arxiv.org/abs/2303.09556

        maybe_clipped_snr = snr.clone()
        if min_snr_loss_weight:
            maybe_clipped_snr.clamp_(max = min_snr_gamma)

        if model_mean_type == 'epsilon':
            self.loss_weight = maybe_clipped_snr / snr
        elif model_mean_type == 'start_x':
            self.loss_weight = maybe_clipped_snr
        else:
            raise NotImplementedError

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).

        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = extract_and_expand(self.sqrt_alphas_cumprod, t, x_start) * x_start
        variance = extract_and_expand(1.0 - self.alphas_cumprod, t, x_start)
        log_variance = extract_and_expand(self.log_one_minus_alphas_cumprod, t, x_start)

        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.

        In other words, sample from q(x_t | x_0).

        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        noise = default(noise, lambda: torch.randn_like(x_start))
        assert noise.shape == x_start.shape
        
        if self.immiscible:
            assign = self.noise_assignment(x_start, noise)
            noise = noise[assign]

        coef1 = extract_and_expand(self.sqrt_alphas_cumprod, t, x_start)
        coef2 = extract_and_expand(self.sqrt_one_minus_alphas_cumprod, t, x_start)

        return coef1 * x_start + coef2 * noise


    def p_sample_loop(
        self,
        model,
        x_start,
        measurement,
        measurement_cond_fn,
        record=False,
        save_root=".",
        model_kwargs=None,
        disable_tqdm=False,
        fixed_noise=False,
        hard_constraint=False,
        **kwargs
    ):
        """
        The function used for sampling from noise.
        """
        model_kwargs = default(model_kwargs, dict)
        mask = kwargs.get("mask", torch.ones_like(x_start))
        
        noise = x_start.clone() if fixed_noise else None

        x = x_start    # x_T itself is noise. Start from x_T
        device = x.device

        pbar = tqdm(list(range(self.num_timesteps))[::-1], disable=disable_tqdm)
        for idx in pbar:
            time = torch.tensor([idx] * x.shape[0], device=device)

            # Forward process to get condition
            noisy_measurement = self.q_sample(measurement, t=time, noise=noise)

            # Substitute measurement into x
            if hard_constraint:
                x = mask * noisy_measurement + (1 - mask) * x

            x = x.requires_grad_()

            # One step of reverse sampling
            out = self.p_sample(model=model, x=x, t=time, model_kwargs=model_kwargs)

            # Posterior sampling
            x, distance = measurement_cond_fn(
                x_t=out['sample'],
                measurement=measurement,
                noisy_measurement=noisy_measurement,
                x_prev=x,
                x_0_hat=out['pred_xstart'],
                **{k: v for k, v in out.items() if k not in ['sample', 'pred_xstart']}
            )
            x = x.detach_()

            pbar.set_postfix({'distance': distance.item()}, refresh=False)
            if record:
                if idx % 10 == 0:
                    file_path = os.path.join(save_root, f"progress/x_{str(idx).zfill(4)}.pt")
                    torch.save(x, file_path)

        return x


    def p_sample_loop_uncond(
        self,
        model,
        x_start,
        model_kwargs=None,
        disable_tqdm=False,
        **kwargs
    ):
        """
        The function used for sampling from noise without posterior sampling.
        """
        model_kwargs = default(model_kwargs, dict)
        
        x = x_start    # x_T itself is noise. Start from x_T
        device = x.device

        pbar = tqdm(list(range(self.num_timesteps))[::-1], disable=disable_tqdm)
        for idx in pbar:
            time = torch.tensor([idx] * x.shape[0], device=device)
            out = self.p_sample(model=model, x=x, t=time, model_kwargs=model_kwargs)
            x = out['sample']

        return x


    def p_sample(self, model, x, t, model_kwargs=None):
        raise NotImplementedError

    def p_mean_variance(self, model, x, t, model_kwargs=None):
        model_output = model(x, self._scale_timesteps(t), **default(model_kwargs, dict))

        # In the case of "learned" variance, model will give twice channels.
        if "learned" in self.var_processor.var_type:
            model_output, model_var_values = torch.split(
                model_output, x.shape[-1], dim=1
            )
        else:
            # The name of variable is wrong. 
            # This will just provide shape information, and 
            # will not be used for calculating something important in variance.
            model_var_values = model_output

        model_mean, pred_xstart, pred_noise = self.mean_processor.get_mean_xstart_noise(
            x, t, model_output
        )
        model_variance, model_log_variance = self.var_processor.get_variance(
            model_var_values, t
        )

        assert (
            model_mean.shape == model_log_variance.shape 
            == pred_xstart.shape == x.shape
        )

        return {
            'mean': model_mean,
            'variance': model_variance,
            'log_variance': model_log_variance,
            'pred_xstart': pred_xstart,
            'pred_noise': pred_noise
        }

    def _scale_timesteps(self, t):
        if self.rescale_timesteps:
            return t.float() * (1000.0 / self.num_timesteps)
        return t
    
    def training_losses(
        self,
        model,
        x_start,
        t,
        model_kwargs=None,
        mask=None,
        noise=None
    ):
        """
        Compute training losses for a single timestep.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param mask: if not None, a mask of the same shape as x_start.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        model_kwargs = default(model_kwargs, dict)
        if noise is None:
            noise = torch.randn_like(x_start)

        # Forward process to get x_t from x_0
        x_t = self.q_sample(x_start, t, noise=noise)

        terms = {}

        mean_type = self.mean_processor.mean_type
        var_type = self.var_processor.var_type
        
        model_output = model(x_t, self._scale_timesteps(t), **model_kwargs)
        
        if "learned" in var_type:
            channel_size = x_start.size(-1)
            model_output, model_var_values = torch.split(model_output, channel_size, dim=-1)

        if mean_type == "start_x":
            target = x_start
        elif mean_type == "epsilon":
            target = noise
        else:
            raise NotImplementedError
        
        assert model_output.shape == target.shape == x_start.shape, f"Shape mismatch, {model_output.shape = }, {target.shape = }, {x_start.shape = }"
            
        if self.loss_type == "mse":
            sqr_err = (target - model_output)**2
            loss_weight = extract_and_expand(self.loss_weight, t, sqr_err)
            sqr_err = loss_weight * sqr_err
            if mask is not None:
                sqr_err = sqr_err * mask
            terms["mse"] = mean_flat(sqr_err)

            terms["loss"] = terms["mse"]
        
        elif self.loss_type == "mae":
            abs_err = (target - model_output).abs()
            loss_weight = extract_and_expand(self.loss_weight, t, abs_err)
            abs_err = loss_weight * abs_err
            if mask is not None:
                abs_err = abs_err * mask
            terms["mae"] = mean_flat(abs_err)
            
            terms["loss"] = terms["mae"]    
        
        else:
            raise NotImplementedError(self.loss_type)

        return terms
    
    def training_losses_conditional(
        self,
        model,
        x_start,
        t,
        model_kwargs=None,
        mask=None,
        x_truth=None,
        noise=None,
        use_reconstruction_loss=True,
        mask_noisy_xt=False,
    ):
        """
        Compute training losses for a single timestep.
        :param model: the model to evaluate loss on.
        :param x_start: the [N x C x ...] tensor of inputs.
        :param t: a batch of timestep indices.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :param mask: the artificial mask that excludes test entries. if not None, a mask of the same shape as x_start.
        :param x_truth: the ground truth data to condition on.
        :param noise: if specified, the specific Gaussian noise to try to remove.
        :param use_reconstruction_loss: if True, the reconstruction loss is included.
        :return: a dict with the key "loss" containing a tensor of shape [N].
                 Some mean or variance settings may also have other keys.
        """
        model_kwargs = default(model_kwargs, dict)
        if noise is None:
            noise = torch.randn_like(x_start)

        # Generate whiten mask
        whiten_ratio = 0.2 + 0.6 * torch.rand(1).item()
        whiten_mask = (torch.rand_like(x_start) < whiten_ratio).float() * mask

        # x_start here is x_0

        # Forward diffusion process to get x_t from x_0
        x_t = self.q_sample(x_start, t, noise=noise)
        if mask_noisy_xt:
            x_t = x_t * (1 - whiten_mask) * mask
        
        # Build additionally corrupted observation
        # whiten_x = x_truth * whiten_mask + x_start * (1 - whiten_mask)
        whiten_x = x_start * whiten_mask
        model_kwargs['cond_x'] = whiten_x
        model_kwargs['cond_mask'] = whiten_mask

        terms = {}

        if self.loss_type == "mse":
            mean_type = self.mean_processor.mean_type
            var_type = self.var_processor.var_type
            
            # Forward pass of the model
            # x_t is the noisy input, and t is the time step
            
            model_output = model(x_t, self._scale_timesteps(t), **model_kwargs)
            
            if "learned" in var_type:
                channel_size = x_start.size(-1)
                model_output, model_var_values = torch.split(model_output, channel_size, dim=-1)

            if mean_type == "start_x":
                target = x_start
            elif mean_type == "epsilon":
                target = noise
            else:
                raise NotImplementedError
            
            assert (
                model_output.shape == target.shape == x_start.shape,
                f"Shape mismatch, {model_output.shape = }, {target.shape = }, {x_start.shape = }"
            )
            
            sqr_err = (target - model_output)**2
            loss_weight = extract_and_expand(self.loss_weight, t, sqr_err)
            sqr_err = loss_weight * sqr_err

            # Masked imputation task
            mit_mask = mask * (1 - whiten_mask)
            mit_loss_sum = (sqr_err * mit_mask).sum()
            terms["mit_loss"] = mit_loss_sum / mit_mask.sum()

            # Observed reconstruction task
            ort_mask = whiten_mask
            ort_loss_sum = (sqr_err * ort_mask).sum()
            terms["ort_loss"] = ort_loss_sum / ort_mask.sum()

            if use_reconstruction_loss:
                terms["loss"] = terms["ort_loss"] + terms["mit_loss"]
            else:
                terms["loss"] = terms["mit_loss"]
            
        else:
            raise NotImplementedError(self.loss_type)

        return terms
    

    def p_sample_loop_conditional(
        self,
        model,
        x_start,
        measurement,
        measurement_cond_fn=None,
        model_kwargs=None,
        disable_tqdm=False,
        fixed_noise=False,
        hard_constraint=False,
        mask_noisy_xt=False,
        **kwargs
    ):
        """
        The function used for sampling from noise.
        """
        model_kwargs = default(model_kwargs, dict)
        mask = kwargs.get("mask", torch.ones_like(x_start))

        model_kwargs["cond_x"] = measurement
        model_kwargs["cond_mask"] = mask
        
        noise = x_start.clone() if fixed_noise else None

        # x_start here is x_T
        x = x_start    # x_T itself is noise. Start from x_T

        device = x.device

        pbar = tqdm(list(range(self.num_timesteps))[::-1], disable=disable_tqdm)
        for idx in pbar:
            time = torch.tensor([idx] * x.shape[0], device=device)

            # Forward process to get condition
            noisy_measurement = self.q_sample(measurement, t=time, noise=noise)

            # Substitute measurement into x
            if hard_constraint:
                x = mask * noisy_measurement + (1 - mask) * x
            
            if mask_noisy_xt:
                x = x * (1 - mask)

            x = x.requires_grad_()

            # One step of reverse sampling
            out = self.p_sample(model=model, x=x, t=time, model_kwargs=model_kwargs)

            if exists(measurement_cond_fn):
                # Posterior sampling
                x, distance = measurement_cond_fn(
                    x_t=out['sample'],
                    measurement=measurement,
                    noisy_measurement=noisy_measurement,
                    x_prev=x,
                    x_0_hat=out['pred_xstart'],
                    **{k: v for k, v in out.items() if k not in ['sample', 'pred_xstart']}
                )
                x = x.detach_()

                pbar.set_postfix({'distance': distance.item()}, refresh=False)

            else:
                x = out['sample']
                x = x.detach_()

        return x
    
    def noise_assignment(self, x_start, noise):
        x_start, noise = tuple(rearrange(t, 'b ... -> b (...)') for t in (x_start, noise))
        dist = torch.cdist(x_start, noise)
        _, assign = linear_sum_assignment(dist.detach().cpu())
        return torch.from_numpy(assign).to(dist.device)


def space_timesteps(num_timesteps, section_counts):
    """
    Create a list of timesteps to use from an original diffusion process,
    given the number of timesteps we want to take from equally-sized portions
    of the original process.
    For example, if there's 300 timesteps and the section counts are [10,15,20]
    then the first 100 timesteps are strided to be 10 timesteps, the second 100
    are strided to be 15 timesteps, and the final 100 are strided to be 20.
    If the stride is a string starting with "ddim", then the fixed striding
    from the DDIM paper is used, and only one section is allowed.
    :param num_timesteps: the number of diffusion steps in the original
                          process to divide up.
    :param section_counts: either a list of numbers, or a string containing
                           comma-separated numbers, indicating the step count
                           per section. As a special case, use "ddimN" where N
                           is a number of steps to use the striding from the
                           DDIM paper.
    :return: a set of diffusion steps from the original process to use.
    """
    if isinstance(section_counts, str):
        if section_counts.startswith("ddim"):
            desired_count = int(section_counts[len("ddim"):])
            for i in range(1, num_timesteps):
                if len(range(0, num_timesteps, i)) == desired_count:
                    return set(range(0, num_timesteps, i))
            raise ValueError(
                f"cannot create exactly {num_timesteps} steps with an integer stride"
            )
        section_counts = [int(x) for x in section_counts.split(",")]
    elif isinstance(section_counts, int):
        section_counts = [section_counts]

    size_per = num_timesteps // len(section_counts)
    extra = num_timesteps % len(section_counts)
    start_idx = 0
    all_steps = []
    for i, section_count in enumerate(section_counts):
        size = size_per + (1 if i < extra else 0)
        if size < section_count:
            raise ValueError(
                f"cannot divide section of {size} steps into {section_count}"
            )
        if section_count <= 1:
            frac_stride = 1
        else:
            frac_stride = (size - 1) / (section_count - 1)
        cur_idx = 0.0
        taken_steps = []
        for _ in range(section_count):
            taken_steps.append(start_idx + round(cur_idx))
            cur_idx += frac_stride
        all_steps += taken_steps
        start_idx += size
    return set(all_steps)


class SpacedDiffusion(GaussianDiffusion):
    """
    A diffusion process which can skip steps in a base diffusion process.
    :param use_timesteps: a collection (sequence or set) of timesteps from the
                          original diffusion process to retain.
    :param kwargs: the kwargs to create the base diffusion process.
    """

    def __init__(self, use_timesteps, **kwargs):
        self.use_timesteps = set(use_timesteps)
        self.timestep_map = []
        self.original_num_steps = len(kwargs["betas"])

        base_diffusion = GaussianDiffusion(**kwargs)  # pylint: disable=missing-kwoa
        last_alpha_cumprod = 1.0
        new_betas = []
        for i, alpha_cumprod in enumerate(base_diffusion.alphas_cumprod):
            if i in self.use_timesteps:
                new_betas.append(1 - alpha_cumprod / last_alpha_cumprod)
                last_alpha_cumprod = alpha_cumprod
                self.timestep_map.append(i)
        kwargs["betas"] = torch.tensor(new_betas)
        super().__init__(**kwargs)

    def p_mean_variance(
        self, model, *args, **kwargs
    ):  # pylint: disable=signature-differs
        return super().p_mean_variance(self._wrap_model(model), *args, **kwargs)

    def training_losses(
        self, model, *args, **kwargs
    ):  # pylint: disable=signature-differs
        return super().training_losses(self._wrap_model(model), *args, **kwargs)

    def condition_mean(self, cond_fn, *args, **kwargs):
        return super().condition_mean(self._wrap_model(cond_fn), *args, **kwargs)

    def condition_score(self, cond_fn, *args, **kwargs):
        return super().condition_score(self._wrap_model(cond_fn), *args, **kwargs)

    def _wrap_model(self, model):
        if isinstance(model, _WrappedModel):
            return model
        return _WrappedModel(
            model, self.timestep_map, self.rescale_timesteps, self.original_num_steps
        )

    def _scale_timesteps(self, t):
        # Scaling is done by the wrapped model.
        return t


class _WrappedModel:
    def __init__(self, model, timestep_map, rescale_timesteps, original_num_steps):
        self.model = model
        self.timestep_map = timestep_map
        self.rescale_timesteps = rescale_timesteps
        self.original_num_steps = original_num_steps

    def __call__(self, x, ts, **kwargs):
        map_tensor = torch.tensor(self.timestep_map, device=ts.device, dtype=ts.dtype)
        new_ts = map_tensor[ts]
        if self.rescale_timesteps:
            new_ts = new_ts.float() * (1000.0 / self.original_num_steps)
        return self.model(x, new_ts, **kwargs)


@register_sampler(name='ddpm')
class DDPM(SpacedDiffusion):
    def __repr__(self) -> str:
        return "DDPM sampler"
    
    def p_sample(self, model, x, t, model_kwargs=None):
        out = self.p_mean_variance(
            model, x, t,
            model_kwargs=default(model_kwargs, dict)
        )
        sample = out['mean']

        noise = torch.randn_like(x)
        if (isinstance(t, torch.Tensor) and (t != 0).any()) or (
            not isinstance(t, torch.Tensor) and t != 0
        ):  # no noise when t == 0
            sample += torch.exp(0.5 * out['log_variance']) * noise

        return {
            'sample': sample,
            'pred_xstart': out['pred_xstart'],
            'pred_noise': out['pred_noise']
        }


@register_sampler(name="ddim")
class DDIM(SpacedDiffusion):
    def __init__(self, eta=1.0, **kwargs):
        super().__init__(**kwargs)
        self.eta = eta

    def __repr__(self) -> str:
        return f"DDIM sampler with eta={self.eta}"

    def p_sample(self, model, x, t, model_kwargs=None):
        out = self.p_mean_variance(
            model, x, t,
            model_kwargs=default(model_kwargs, dict)
        )

        alpha_bar = extract_and_expand(self.alphas_cumprod, t, x)
        alpha_bar_prev = extract_and_expand(self.alphas_cumprod_prev, t, x)

        # Equation 16 in DDIM paper
        if (isinstance(t, torch.Tensor) and (t == 0).all()) or (
            not isinstance(t, torch.Tensor) and t == 0
        ):
            sigma = 0
        else:
            sigma = (
                self.eta
                * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
                * torch.sqrt(1 - alpha_bar / alpha_bar_prev)
            )

        x_0 = out["pred_xstart"]
        eps = out["pred_noise"]
        
        # Equation 12 in DDIM paper
        sample = (
            torch.sqrt(alpha_bar_prev) * x_0
            + torch.sqrt(1 - alpha_bar_prev - sigma**2) * eps
            + sigma * torch.randn_like(x_0)
        )

        # Adapt score prediction into DDIM sampler
        scale = (
            torch.sqrt(alpha_bar_prev) - 
            torch.sqrt(1 - alpha_bar_prev - sigma**2) *
            torch.sqrt(alpha_bar) / torch.sqrt(1 - alpha_bar)
        )

        return {
            "sample": sample,
            "pred_xstart": x_0,
            "pred_noise": eps,
            "alpha": alpha_bar_prev,
            "alpha_prev": alpha_bar,
            "scale": scale,
        }



# =================
# Helper functions
# =================

def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    """
    Get a pre-defined beta schedule for the given name.

    The beta schedule library consists of beta schedules which remain similar
    in the limit of num_diffusion_timesteps.
    Beta schedules may be added, but should not be removed or changed once
    they are committed to maintain backwards compatibility.
    """
    if schedule_name == "linear":
        # Linear schedule from Ho et al, extended to work for any number of
        # diffusion steps.
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return torch.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=torch.float64
        )
    elif schedule_name == "cosine":
        return betas_for_alpha_bar(
            num_diffusion_timesteps,
            lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2,
        )
    elif schedule_name == "quadratic":
        scale = 1000 / num_diffusion_timesteps
        beta_start = scale * 0.0001
        beta_end = scale * 0.02
        return torch.linspace(
            beta_start ** 0.5,
            beta_end ** 0.5,
            num_diffusion_timesteps,
            dtype=torch.float64,
        ) ** 2
    else:
        raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    """
    Create a beta schedule that discretizes the given alpha_t_bar function,
    which defines the cumulative product of (1-beta) over time from t = [0,1].

    :param num_diffusion_timesteps: the number of betas to produce.
    :param alpha_bar: a lambda that takes an argument t from 0 to 1 and
                      produces the cumulative product of (1-beta) up to that
                      part of the diffusion process.
    :param max_beta: the maximum beta to use; use values lower than 1 to
                     prevent singularities.
    """
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return torch.tensor(betas, dtype=torch.float64)


# ================
# Helper function
# ================


def extract_and_expand(array, time, target):
    try:
        array = array.to(target.device)[time].float()
        while array.ndim < target.ndim:
            array = array.unsqueeze(-1)
        return array.expand_as(target)
    except Exception as e:
        print(f"extract_and_expand: {array.shape = }, {time.shape = }, {target.shape = }")
        print(time)
        raise e


def expand_as(array, target):
    if isinstance(array, np.ndarray):
        array = torch.from_numpy(array)
    elif isinstance(array, float):
        array = torch.tensor([array])

    while array.ndim < target.ndim:
        array = array.unsqueeze(-1)

    return array.expand_as(target).to(target.device)
