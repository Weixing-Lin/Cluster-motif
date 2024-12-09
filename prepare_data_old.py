import torch
import networkx as nx
import numpy as np
from rdkit import Chem

from loader import allowable_features, mol_to_graph_data_obj_simple

import os
import os.path as osp
import shutil
import gzip
import pandas as pd
import torch
from torch_geometric.data import InMemoryDataset
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx
from networkx import weisfeiler_lehman_graph_hash
from tqdm import tqdm
from mol_bpe import Tokenizer

organic_major_ish = {'[C]', '[O]', '[N]', '[F]', '[Cl]', '[Br]', '[I]', '[S]', '[P]', '[B]', '[H]'}

from loader import MoleculeDataset as MoleculeDownstreamDataset


class FragmentDataset(InMemoryDataset):
    def __init__(self, root, data_file_path=None, vocab_file_path=None):

        self.data_file_path = data_file_path
        self.vocab_file_path = vocab_file_path
        if self.vocab_file_path:
            self.tokenizer = Tokenizer(vocab_file_path)
            self.vocab_dict = {smiles: i for i, smiles in enumerate(self.tokenizer.vocab_dict.keys())}
        self.folder = root

        super(FragmentDataset, self).__init__(self.folder, transform=None, pre_transform=None)

        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return 'data.csv.gz'

    @property
    def processed_file_names(self):
        return 'geometric_data_processed.pt'

    def process(self):
        data_df = pd.read_csv(self.data_file_path, names=['smiles'])

        if data_df.isnull().values.any():
            raise ValueError("Missing values found in the data file.")

        smiles_list = data_df['smiles']

        data_list = []
        for i in tqdm(range(len(smiles_list))):

            data = Data()

            smiles = smiles_list[i]
            try:
                tree = self.tokenizer(smiles)
            except:
                print("Unable to process SMILES:", smiles)
                continue

            # Manually consructing the fragment graph
            frag = [[0] for _ in range(len(tree.nodes))]
            frag_edge_index = [[], []]

            try:
                for node_i in tree.nodes:
                    node = tree.get_node(node_i)
                    for atom_i in node.atom_mapping.keys():
                        # extend frag
                        node_smile = node.smiles
                        if node_smile in organic_major_ish:
                            node_smile = node_smile[1:-1]
                        frag[node_i][0] = self.vocab_dict[node_smile]
                for src, dst in tree.edges:
                    # extend edge index
                    frag_edge_index[0].extend([src, dst])
                    frag_edge_index[1].extend([dst, src])
            except KeyError as e:
                print("Error in matching subgraphs", e, smiles)
                continue

            data.frag = torch.LongTensor(frag)
            data.frag_edge_index = torch.LongTensor(frag_edge_index)

            data_list.append(data)

        data, slices = self.collate(data_list)

        torch.save((data, slices), self.processed_paths[0])


class MoleculePretrainDataset(InMemoryDataset):
    def __init__(self, root, smiles_column=None, data_file_path=None, vocab_file_path=None,
                 dataset=None, model_path = None,device = 0):
        self.device = torch.device("cuda:" + str(device)) if torch.cuda.is_available() else torch.device("cpu")

        self.root = root
        if dataset is not None:
            self.root = root + "/" + dataset
            data_file_path = data_file_path + '/' + dataset + '/raw/{}.csv'.format(dataset)
            if not os.path.exists(self.root):
                os.makedirs(self.root)
        else:
            data_file_path = 'chembl_pretraining_data.csv'
        self.smiles_column = smiles_column
        self.data_file_path = data_file_path
        self.vocab_file_path = vocab_file_path
        self.dataset = dataset
        if self.vocab_file_path:
            self.tokenizer = Tokenizer(vocab_file_path)
            self.vocab_dict = {smiles: i for i, smiles in enumerate(self.tokenizer.vocab_dict.keys())}
        self.folder = self.root

        self.model = None
        # if model_path:
        #     self.model = MolEmbedding(emb_dim=300,num_gnn_layers=5)
        #     check_points = torch.load(model_path,map_location=self.device)
        #     self.model.gnn.load_state_dict(check_points['mol_gnn'])
        #     self.model.to(device)

        super(MoleculePretrainDataset, self).__init__(self.folder, transform=None, pre_transform=None)

        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return 'data.csv.gz'

    @property
    def processed_file_names(self):
        return 'geometric_data_processed.pt'

    def process(self):
        data_df = pd.read_csv(self.data_file_path)  # 读取原始文件

        if not (self.smiles_column in data_df.columns):
            raise ValueError("The specified SMILES column name is not found in the data file.")

        # if data_df.isnull().values.any():
        #     raise ValueError("Missing values found in the data file.")

        # 对数据进行处理，判断是否有任务
        if self.dataset == 'bbbp':
            tasks = ['p_np']
        elif self.dataset == 'tox21' or self.dataset == 'muv':
            tasks = [column for column in data_df.columns if column != self.smiles_column and column != 'mol_id']
        elif self.dataset == 'hiv':
            tasks = [column for column in data_df.columns if column != self.smiles_column and column != 'activity']
        elif self.dataset == 'bace':
            tasks = ['Class']
        else:
            tasks = [column for column in data_df.columns if column != self.smiles_column]
        smiles_list = data_df[self.smiles_column]  # 得到smiles数据
        task_list = data_df[tasks]  # 如果是微调阶段则得出任务数据

        data_list = []
        right_smiles = []

        # frag_frenq = {smiles: 0 for smiles in self.tokenizer.vocab_dict.keys()}

        for i in tqdm(range(len(smiles_list))):

            data = Data()

            smiles = smiles_list[i]
            task_labels = task_list.iloc[i].values
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                print(f"Unable to process SMILES:{smiles}  is None")
                continue
            data = mol_to_graph_data_obj_simple(mol)  # 将rdkit的mol数据转化为图数据

            task_labels[task_labels == 0] = -1
            task_labels[np.isnan(task_labels)] = 0
            data.y = torch.Tensor(task_labels)
            try:
                tree = self.tokenizer(smiles)  # 得到分子的motif树
            except:
                print("Unable to process SMILES:", smiles)
                continue

            # Manually consructing the fragment graph
            map = [0] * data.num_nodes
            frag = [[0] for _ in range(len(tree.nodes))]
            frag_edge_index = [[], []]

            try:
                for node_i in tree.nodes:
                    node = tree.get_node(node_i)  # 得到对应节点的子图结构
                    # frag_frenq[node.smiles] += 1
                    # for atom in node, set map
                    for atom_i in node.atom_mapping.keys():
                        map[atom_i] = node_i  # 为每个节点构建一个映射关系，从分子节点到motif节点
                        # extend frag
                        frag[node_i][0] = self.vocab_dict[node.smiles]  # smiles对应的序号
                for src, dst in tree.edges:
                    # extend edge index
                    frag_edge_index[0].extend([src, dst])
                    frag_edge_index[1].extend([dst, src])
            except KeyError as e:
                print("Error in matching subgraphs", e)
                continue

            unique_frag = torch.LongTensor(list(set([frag[i][0] for i in range(len(frag))])))
            frag_unique = torch.zeros(3200).index_fill_(0, unique_frag, 1).type(torch.LongTensor)

            data.map = torch.LongTensor(map)
            data.frag = torch.LongTensor(frag)
            data.frag_edge_index = torch.LongTensor(frag_edge_index)
            data.frag_unique = frag_unique

            right_smiles.append(smiles)
            data_list.append(data)

        print(len(data_list))
        smiles_pd = pd.DataFrame(right_smiles)
        smiles_pd.to_csv(os.path.join(self.root, "processed", "smiles.csv"), index=False, header=False)

        tree_dict = {}
        hash_str_list = []
        for data in data_list:
            tree = Data()
            tree.x = data.frag
            tree.edge_index = data.frag_edge_index
            nx_graph = to_networkx(tree, to_undirected=True)
            hash_str = weisfeiler_lehman_graph_hash(nx_graph)  # 生成hash字符串作为唯一标识
            if hash_str not in tree_dict:
                tree_dict[hash_str] = len(tree_dict)  # 保留每一种hash字符串
            hash_str_list.append(hash_str)  # 将所有样本的hash字符串保存起来

        tree = []
        for hash_str in hash_str_list:
            tree.append(tree_dict[hash_str])  # 为每个样本得到一个结构的序号

        for i, data in enumerate(data_list):
            data.tree = tree[i]

        # 进行数据预处理和批处理
        if self.pre_transform is not None:
            data_list = [self.pre_transform(data) for data in data_list]
        # data: 合并后的数据对象，适合批处理格式，通常包含所有数据的特征矩阵、标签等信息；
        # slices: 用于记录如何从 data 中分割出原始的单个数据对象，通常用于在批数据中定位每个数据对象的开始和结束位置。
        data, slices = self.collate(data_list)

        torch.save((data, slices), self.processed_paths[0])


def cat_dim(self, key):
    return -1 if key == "edge_index" else 0


def cumsum(self, key, item):
    r"""If :obj:`True`, the attribute :obj:`key` with content :obj:`item`
    should be added up cumulatively before concatenated together.
    .. note::
        This method is for internal use only, and should only be overridden
        if the batch concatenation process is corrupted for a specific data
        attribute.
    """
    return key == "edge_index"


def mol_frag_collate(data_list):
    r"""Constructs a batch object from a python list holding
    :class:`torch_geometric.data.Data` objects.
    The assignment vector :obj:`batch` is created on the fly."""

    batch = Data()
    # keys follow node
    node_sum_keys = ["edge_index"]
    # keys follow frag
    frag_sum_keys = ["frag_edge_index", "map"]
    # no sum keys
    no_sum_keys = ["edge_attr",
                   "x",
                   "frag",
                   "frag_unique"]

    for key in node_sum_keys + frag_sum_keys + no_sum_keys:
        batch[key] = []

    batch.y = []

    batch.node_batch_size = []
    batch.node_batch = []

    batch.frag_batch_size = []
    batch.frag_batch = []

    batch.edge_batch = []

    batch.my_map = []

    cumsum_node = 0
    i_node = 0

    cumsum_frag = 0
    i_frag = 0
    batch.cumsum_node = []

    for data in data_list:
        num_nodes = data.x.shape[0]

        num_frags = data.frag.shape[0]

        num_edge = data.edge_index.shape[1]

        batch.node_batch_size.append(num_nodes)

        batch.frag_batch_size.append(num_frags)

        batch.node_batch.append(torch.full((num_nodes,), i_node, dtype=torch.long))

        batch.frag_batch.append(torch.full((num_frags,), i_frag, dtype=torch.long))

        batch.edge_batch.append(torch.full((num_edge,), i_node, dtype=torch.long))

        batch.y.append(data.y)

        batch.cumsum_node.append(cumsum_node)

        for key in node_sum_keys:
            item = data[key]
            item = item + cumsum_node
            batch[key].append(item)

        for key in frag_sum_keys:
            item = data[key]
            item = item + cumsum_frag
            batch[key].append(item)

        batch.my_map.append(data['map'])

        for key in no_sum_keys:
            item = data[key]
            batch[key].append(item)

        cumsum_node += num_nodes
        i_node += 1

        cumsum_frag += num_frags
        i_frag += 1

    batch.x = torch.cat(batch.x, dim=0)
    batch.edge_index = torch.cat(batch.edge_index, dim=-1)
    batch.edge_attr = torch.cat(batch.edge_attr, dim=0)
    batch.frag = torch.cat(batch.frag, dim=0)
    batch.frag_edge_index = torch.cat(batch.frag_edge_index, dim=-1)
    batch.frag_unique = torch.cat(batch.frag_unique, dim=0)
    batch.map = torch.cat(batch.map, dim=-1)
    batch.edge_batch = torch.cat(batch.edge_batch, dim=-1)
    batch.node_batch = torch.cat(batch.node_batch, dim=-1)
    batch.node_batch_size = torch.tensor(batch.node_batch_size)
    batch.frag_batch = torch.cat(batch.frag_batch, dim=-1)
    batch.frag_batch_size = torch.tensor(batch.frag_batch_size)

    batch.y = torch.stack(batch.y)

    batch.tree = torch.LongTensor([data.tree for data in data_list])

    return batch.contiguous()


def cat_dim(self, key):
    return -1 if key == "edge_index" else 0


def cumsum(self, key, item):
    r"""If :obj:`True`, the attribute :obj:`key` with content :obj:`item`
    should be added up cumulatively before concatenated together.
    .. note::
        This method is for internal use only, and should only be overridden
        if the batch concatenation process is corrupted for a specific data
        attribute.
    """
    return key in "edge_index"


from torch.utils.data import Dataset
from torch_geometric.data import Data


class CombinedDataset(Dataset):
    def __init__(self, mol_dataset, frag_dataset):
        assert len(mol_dataset) == len(frag_dataset)
        self.mol_dataset = mol_dataset
        self.frag_dataset = frag_dataset

    def __len__(self):
        return len(self.mol_dataset)

    def __getitem__(self, idx):
        mol_data = self.mol_dataset[idx]
        frag_data = self.frag_dataset[idx]
        data = Data()
        data.y = mol_data.y
        data.x = mol_data.x
        data.edge_index = mol_data.edge_index
        data.edge_attr = mol_data.edge_attr
        data.frag = frag_data.frag
        data.frag_edge_index = frag_data.frag_edge_index
        return data


def combine_mol_frag_collate(data_list):
    r"""Constructs a batch object from a python list holding
    :class:`torch_geometric.data.Data` objects.
    The assignment vector :obj:`batch` is created on the fly."""

    batch = Data()
    # keys follow node
    node_sum_keys = ["edge_index"]
    # keys follow frag
    frag_sum_keys = ["frag_edge_index"]
    # no sum keys
    no_sum_keys = ["edge_attr",
                   "x",
                   "frag"]

    for key in node_sum_keys + frag_sum_keys + no_sum_keys:
        batch[key] = []

    batch.y = []

    batch.node_batch_size = []
    batch.node_batch = []

    batch.frag_batch_size = []
    batch.frag_batch = []

    cumsum_node = 0
    i_node = 0

    cumsum_frag = 0
    i_frag = 0

    for data in data_list:
        num_nodes = data.x.shape[0]

        num_frags = data.frag.shape[0]

        batch.node_batch_size.append(num_nodes)

        batch.frag_batch_size.append(num_frags)

        batch.node_batch.append(torch.full((num_nodes,), i_node, dtype=torch.long))

        batch.frag_batch.append(torch.full((num_frags,), i_frag, dtype=torch.long))

        batch.y.append(data.y)

        for key in node_sum_keys:
            item = data[key]
            item = item + cumsum_node
            batch[key].append(item)

        for key in frag_sum_keys:
            item = data[key]
            item = item + cumsum_frag
            batch[key].append(item)

        for key in no_sum_keys:
            item = data[key]
            batch[key].append(item)

        cumsum_node += num_nodes
        i_node += 1

        cumsum_frag += num_frags
        i_frag += 1

    batch.x = torch.cat(batch.x, dim=0)
    batch.edge_index = torch.cat(batch.edge_index, dim=-1)
    batch.edge_attr = torch.cat(batch.edge_attr, dim=0)
    batch.frag = torch.cat(batch.frag, dim=0)
    batch.frag_edge_index = torch.cat(batch.frag_edge_index, dim=-1)
    # for key in keys:
    #     batch[key] = torch.cat(
    #         batch[key], dim=batch.cat_dim(key))
    batch.node_batch = torch.cat(batch.node_batch, dim=-1)
    batch.node_batch_size = torch.tensor(batch.node_batch_size)
    batch.frag_batch = torch.cat(batch.frag_batch, dim=-1)
    batch.frag_batch_size = torch.tensor(batch.frag_batch_size)

    batch.y = torch.stack(batch.y)

    return batch.contiguous()


import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prepare molecular data')
    parser.add_argument('--root', type=str, default='./our_dataset3', help='Path to the data folder')
    parser.add_argument('--data_file_path', type=str, default='chem_dataset',
                        help='If creation, path to raw data')
    parser.add_argument('--smiles_column', type=str, default='smiles',
                        help='Name of the colum containing smiles in the raw data table')
    parser.add_argument('--vocab_file_path', type=str, default='vocab3_final.txt', help='If creation, path to vocab file')
    args = parser.parse_args()

    dataset = MoleculePretrainDataset(root=args.root,
                                      smiles_column=args.smiles_column,
                                      data_file_path=args.data_file_path,
                                      vocab_file_path=args.vocab_file_path,
                                      dataset=None
                                      )