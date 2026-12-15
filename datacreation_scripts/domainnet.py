import argparse
import os
import re
import pandas as pd


def main(args):
    domainnet_templete = [
        lambda c: f"a photo of {c}."
    ]

    file_list = os.listdir(args.root_path)
    txt_list = [name for name in file_list if '.txt' in name]

    # save data items
    data_list = []
    label_list = []

    for txt_name in txt_list:
        txt_name_split = re.split(r'[_.]', txt_name)
        filepath = os.path.join(args.root_path, txt_name)
        with open(filepath, 'r') as f:
            for line in f:
                line_attr = line.strip().split(' ')
                if len(line_attr) > 1:
                    class_name = line_attr[0].split('/')[1]
                    label_item = [line_attr[1], class_name]
                    if label_item not in label_list:
                        label_list.append(label_item)
                    title = domainnet_templete[0](class_name.replace('_', ' '))
                    data_list.append([title, line_attr[0], line_attr[1], txt_name_split[0],
                                      txt_name_split[1]])

    # create dataframe in one time
    df_data = pd.DataFrame(data_list, columns=['title', 'filepath', 'label', 'subset', 'split'])
    df_label = pd.DataFrame(label_list, columns=['label', 'name'])

    os.makedirs(os.path.dirname(args.save_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.save_labels), exist_ok=True)

    df_data.to_csv(args.save_csv, sep='\t', index=False, header=True)
    df_label.to_csv(args.save_labels, sep='\t', index=False, header=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PyTorch DomainNet Data Creation")

    parser.add_argument('--root-path', default='../datasets/domainnet')
    parser.add_argument('--save-csv', default='../datasets/domainnet/csv/data.csv')
    parser.add_argument('--save-labels', default='../src/datasets/domainnet_metadata/labels.csv')

    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.save_csv), exist_ok=True)
    os.makedirs(os.path.dirname(args.save_labels), exist_ok=True)

    main(args)
