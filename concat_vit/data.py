import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


def transforms_for(dataset):
    from torchvision import transforms as T
    if dataset == "mnist":
        return T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])
    return T.Compose([T.ToTensor(), T.Normalize((0.5,) * 3, (0.5,) * 3)])


def loaders(dataset, root, batch_size, seed, workers=0, download=False, pin=False):
    if dataset == "synthetic":
        g = torch.Generator().manual_seed(seed)
        x = torch.randn(256, 1, 28, 28, generator=g)
        y = (x[:, 0, :8, :8].mean((1, 2)) > 0).long()
        train, val, test = (TensorDataset(x[a:b], y[a:b]) for a, b in [(0,192),(192,224),(224,256)])
    else:
        from torchvision import datasets, transforms as T
        cls = datasets.MNIST if dataset == "mnist" else datasets.CIFAR10
        eval_tf = transforms_for(dataset)
        train_tf = eval_tf if dataset == "mnist" else T.Compose([
            T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), eval_tf])
        train_full = cls(root, train=True, transform=train_tf, download=download)
        val_full = cls(root, train=True, transform=eval_tf, download=download)
        test = cls(root, train=False, transform=eval_tf, download=download)
        idx = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(seed)).tolist()
        nval = len(idx) // 10
        train, val = Subset(train_full, idx[nval:]), Subset(val_full, idx[:nval])
    kwargs = dict(batch_size=batch_size, num_workers=workers, pin_memory=pin)
    return (DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(seed), **kwargs),
            DataLoader(val, shuffle=False, **kwargs), DataLoader(test, shuffle=False, **kwargs))
