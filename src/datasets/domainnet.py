import csv
import os
import pathlib

import pandas as pd

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader


class DomainNetDataset(Dataset):
    def __init__(self, args, transform=None, subset='real', split='train'):
        df = pd.read_csv(args.ft_data, sep='\t')

        self.location = args.data_location
        self.transform = transform
        self.data_list = df[(df['subset'] == subset) & (df['split'] == split)].drop(
            columns=['subset', 'split'])[['filepath', 'label']].values.tolist()

        del df

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]

        image_path = os.path.join(self.location, item[0])
        image = Image.open(image_path)
        label = int(item[1])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


class DomainNet:
    def __init__(self,
                 args,
                 preprocess=None,
                 num_workers=16,
                 subset='real',
                 split='train'):
        self.dataset = DomainNetDataset(args, transform=preprocess, subset=subset, split=split)
        self.data_loader = DataLoader(self.dataset, args.batch_size, True, num_workers=num_workers)

        labels_csv = pathlib.Path(__file__).parent / 'domainnet_metadata' / 'labels.csv'
        df = pd.read_csv(labels_csv, sep='\t')

        df = df.sort_values('label')
        if df['label'].tolist() != list(range(len(df))):
            raise ValueError('DomainNet label IDs must be unique and contiguous from zero')
        self.classnames = [s.lower() for s in list(df['name'])]


class DomainNetRealTrain(DomainNet):
    def __init__(self, *args, **kwargs):
        kwargs['subset'] = 'real'
        kwargs['split'] = 'train'
        super().__init__(*args, **kwargs)


class DomainNetRealTest(DomainNet):
    def __init__(self, *args, **kwargs):
        kwargs['subset'] = 'real'
        kwargs['split'] = 'test'
        super().__init__(*args, **kwargs)


class DomainNetSketch(DomainNet):
    def __init__(self, *args, **kwargs):
        kwargs['subset'] = 'sketch'
        kwargs['split'] = 'test'
        super().__init__(*args, **kwargs)


class DomainNetPainting(DomainNet):
    def __init__(self, *args, **kwargs):
        kwargs['subset'] = 'painting'
        kwargs['split'] = 'test'
        super().__init__(*args, **kwargs)


class DomainNetInfograph(DomainNet):
    def __init__(self, *args, **kwargs):
        kwargs['subset'] = 'infograph'
        kwargs['split'] = 'test'
        super().__init__(*args, **kwargs)


class DomainNetClipart(DomainNet):
    def __init__(self, *args, **kwargs):
        kwargs['subset'] = 'clipart'
        kwargs['split'] = 'test'
        super().__init__(*args, **kwargs)
