# Copyright (c) OpenMMLab. All rights reserved.
import os
from typing import Optional

import torch
from mmengine.hooks import Hook


def _is_rank0():
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
    except Exception:
        pass
    return int(os.getenv('RANK', '0')) == 0


class TqdmProgressHook(Hook):
    """A lightweight rank-0 tqdm progress bar for long HistoSelect runs."""

    priority = 45

    def __init__(self,
                 enabled: bool = True,
                 interval: int = 1,
                 mininterval: float = 1.0,
                 desc: str = 'train'):
        self.enabled = enabled
        self.interval = max(1, int(interval))
        self.mininterval = float(mininterval)
        self.desc = desc
        self._bar = None

    def before_train(self, runner) -> None:
        if not self.enabled or not _is_rank0():
            return
        try:
            from tqdm.auto import tqdm
        except Exception:
            return

        train_loop = getattr(runner, 'train_loop', None)
        total = getattr(train_loop, 'max_iters', None)
        if total is None:
            total = getattr(runner, 'max_iters', None)
        initial = int(getattr(runner, 'iter', 0))
        self._bar = tqdm(
            total=total,
            initial=initial,
            desc=self.desc,
            unit='iter',
            dynamic_ncols=True,
            mininterval=self.mininterval,
            leave=True)

    def after_train_iter(self,
                         runner,
                         batch_idx: int,
                         data_batch=None,
                         outputs: Optional[dict] = None) -> None:
        if self._bar is None:
            return
        self._bar.update(1)
        if self._bar.n % self.interval != 0:
            return

        postfix = {}
        for key in ('loss', 'vqa_nll', 'selector_pg'):
            value = outputs.get(key) if isinstance(outputs, dict) else None
            if torch.is_tensor(value):
                postfix[key] = f'{value.detach().float().mean().item():.4f}'
            elif isinstance(value, (int, float)):
                postfix[key] = f'{float(value):.4f}'

        try:
            lr = runner.message_hub.get_scalar('train/lr').current()
            postfix['lr'] = f'{float(lr):.2e}'
        except Exception:
            pass

        if postfix:
            self._bar.set_postfix(postfix, refresh=False)

    def after_train(self, runner) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None
