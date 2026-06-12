"""Dual-domain training: alternate batches from two DataLoaders (e.g. nuScenes + Cosmos)."""
import random


class _InfiniteCycle:
    """Like itertools.cycle but does NOT cache yielded elements.

    itertools.cycle stores every element it has seen in an internal list so it
    can replay them.  When the elements are large batch dicts (later mutated
    in-place to hold CUDA tensors), this silently pins gigabytes of VRAM that
    can never be freed → linear memory growth / OOM.

    This wrapper simply re-creates the underlying iterator when exhausted.
    """

    def __init__(self, iterable):
        self._iterable = iterable
        self._iterator = iter(iterable)

    def __next__(self):
        try:
            return next(self._iterator)
        except StopIteration:
            self._iterator = iter(self._iterable)
            return next(self._iterator)


class _MixedEpochIterator:
    """PyTorch DataLoader iterators expose ``_dataset`` for hooks; keep that for mixed training."""

    def __init__(self, wrapper):
        self._wrapper = wrapper
        self._dataset = getattr(wrapper.loader_nusc, 'dataset', None)
        ep = wrapper._cur_epoch
        props = wrapper.proportions
        if ep < len(props):
            self._p = props[ep]
        else:
            self._p = props[-1]
        self._it_n = _InfiniteCycle(wrapper.loader_nusc)
        self._it_c = _InfiniteCycle(wrapper.loader_cosmos)
        self._remaining = len(wrapper)
        # Same draw sequence on every rank each epoch (DDP-friendly); samples still differ per rank via samplers.
        self._rng = random.Random(9029 + int(ep))
        if wrapper.logger is not None:
            wrapper.logger.info(
                'MIXED_DOMAIN_TRAINING: epoch=%d cosmos_batch_prob=%.4f iters_per_epoch=%d'
                % (ep, self._p, len(wrapper))
            )

    def __iter__(self):
        return self

    def __next__(self):
        if self._remaining <= 0:
            raise StopIteration
        self._remaining -= 1
        p = self._p
        if p <= 0.0:
            batch = next(self._it_n)
            if isinstance(batch, dict):
                batch['domain'] = 'nuscenes'
            return batch
        if p >= 1.0:
            batch = next(self._it_c)
            if isinstance(batch, dict):
                batch['domain'] = 'cosmos'
            return batch
        if self._rng.random() < p:
            batch = next(self._it_c)
            if isinstance(batch, dict):
                batch['domain'] = 'cosmos'
            return batch
        batch = next(self._it_n)
        if isinstance(batch, dict):
            batch['domain'] = 'nuscenes'
        return batch


class MixedDualDomainTrainingWrapper:
    """Each epoch draws a fraction ``p`` of batches from ``loader_cosmos``, else ``loader_nusc``.

    ``len`` matches ``loader_nusc`` so LR schedules tied to nuScenes epoch length stay consistent.
    Call ``set_epoch`` each epoch so both DistributedSamplers stay in sync.
    """

    def __init__(self, loader_nusc, loader_cosmos, proportions, logger=None):
        self.loader_nusc = loader_nusc
        self.loader_cosmos = loader_cosmos
        self.proportions = [float(max(0.0, min(1.0, p))) for p in proportions]
        self.logger = logger
        self._cur_epoch = 0
        # Set by train.py for imgaug tier updates on nuScenes stream only
        self.nuscenes_dataset = getattr(loader_nusc, 'dataset', None)

    def set_epoch(self, epoch):
        self._cur_epoch = int(epoch)
        for ld in (self.loader_nusc, self.loader_cosmos):
            if getattr(ld, 'sampler', None) is not None and hasattr(ld.sampler, 'set_epoch'):
                ld.sampler.set_epoch(epoch)

    def __len__(self):
        return len(self.loader_nusc)

    def __iter__(self):
        return _MixedEpochIterator(self)
