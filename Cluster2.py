import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import networkx as nx
from rdkit import Chem

class GINConv(MessagePassing):
    """
    Extension of GIN aggregation to incorporate edge information by concatenation.
    Args:
        emb_dim (int): dimensionality of embeddings for nodes and edges.
        embed_input (bool): whether to embed input or not.

    See https://arxiv.org/abs/1810.00826
    """

    def __init__(self, emb_dim, aggr="add"):
        super(GINConv, self).__init__()
        # multi-layer perceptron
        self.mlp = torch.nn.Sequential(torch.nn.Linear(emb_dim, 2 * emb_dim), torch.nn.ReLU(),
                                       torch.nn.Linear(2 * emb_dim, emb_dim))
        self.edge_embedding1 = torch.nn.Embedding(5, emb_dim)
        self.edge_embedding2 = torch.nn.Embedding(3, emb_dim)

        torch.nn.init.xavier_uniform_(self.edge_embedding1.weight.data)
        torch.nn.init.xavier_uniform_(self.edge_embedding2.weight.data)

        self.aggr = aggr

    def forward(self, x, edge_index, edge_attr):
        # add self loops in the edge space
        edge_index = add_self_loops(edge_index, num_nodes=x.size(0))

        if edge_attr != None:
            # add features corresponding to self-loop edges.
            self_loop_attr = torch.zeros(x.size(0), 2)
            self_loop_attr[:, 0] = 4  # bond type for self-loop edge
            self_loop_attr = self_loop_attr.to(edge_attr.device).to(edge_attr.dtype)
            edge_attr = torch.cat((edge_attr, self_loop_attr), dim=0)

            edge_embeddings = self.edge_embedding1(edge_attr[:, 0]) + self.edge_embedding2(edge_attr[:, 1])
        else:
            edge_embeddings = torch.zeros((edge_index[0].shape[1], x.shape[-1])).to(x.device)

        return self.propagate(edge_index[0], x=x, edge_attr=edge_embeddings)

    def message(self, x_j, edge_attr):
        return x_j + edge_attr

    def update(self, aggr_out):
        return self.mlp(aggr_out)


class GIN(torch.nn.Module):
    """

    Args:
        num_layer (int): the number of GNN layers
        emb_dim (int): dimensionality of embeddings
        JK (str): last, concat, max or sum.
        max_pool_layer (int): the layer from which we use max pool rather than add pool for neighbor aggregation
        drop_ratio (float): dropout rate
        gnn_type: gin, gcn, graphsage, gat
    Output:
        node representations
    """

    def __init__(self, num_layer, emb_dim, drop_ratio=0, atom=True):
        super(GIN, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        if atom:
            self.x_embedding1 = torch.nn.Embedding(120, emb_dim)
            self.x_embedding2 = torch.nn.Embedding(3, emb_dim)

            torch.nn.init.xavier_uniform_(self.x_embedding1.weight.data)
            torch.nn.init.xavier_uniform_(self.x_embedding2.weight.data)
        else:
            self.embedding = nn.Embedding(908, emb_dim)

        self.atom = atom

        ###List of MLPs
        self.gnns = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.gnns.append(GINConv(emb_dim))

        ###List of batchnorms
        self.batch_norms = torch.nn.ModuleList()
        for layer in range(num_layer):
            self.batch_norms.append(torch.nn.BatchNorm1d(emb_dim))

    # def forward(self, x, edge_index, edge_attr):
    def forward(self, *argv):
        if len(argv) == 3:
            x, edge_index, edge_attr = argv[0], argv[1], argv[2]
        elif len(argv) == 1:
            data = argv[0]
            x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr
        else:
            raise ValueError("unmatched number of arguments.")

        if self.atom:
            x = self.x_embedding1(x[:, 0]) + self.x_embedding2(x[:, 1])
        else:
            x = self.embedding(x)

        h_list = [x]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            # h = F.dropout(F.relu(h), self.drop_ratio, training = self.training)
            if layer == self.num_layer - 1:
                # remove relu for the last layer
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)

        ### Different implementations of Jk-concat
        node_representation = h_list[-1]

        return node_representation


class MolEmbedding(torch.nn.Module):
    def __init__(self,
                 emb_dim=300,
                 num_gnn_layers=5,
                 dropout=0.0):
        super(MolEmbedding, self).__init__()

        self.gnn = GIN(num_layer=num_gnn_layers,
                       emb_dim=emb_dim,
                       drop_ratio=dropout,
                       atom=True)

        self.pool = global_mean_pool

    def forward(self, x, edge_index,  edge_attr=None):
        x = self.gnn(x, edge_index, edge_attr)
        return x


def triples_to_adjacency_matrix(triples, num_nodes, directed=False):
    adj_matrix = np.zeros((num_nodes, num_nodes))

    for i in range(triples.shape[1]):
        node1 = triples[0, i].item()  # 获取节点1
        node2 = triples[1, i].item()  # 获取节点2

        adj_matrix[node1][node2] = 1

    I_matrix = np.eye(num_nodes)  # 生成单位矩阵
    adj_matrix += I_matrix
    return torch.tensor(adj_matrix)


def extract_connected_subgraphs(mol_new_adj):
    # 初始化返回的子图索引列表
    subgraph_indices = []
    num_nodes = mol_new_adj.shape[0]
    G = nx.Graph()

    # 添加节点和带标签的边
    for i in range(num_nodes):
        for j in range(i, num_nodes):
            if mol_new_adj[i, j] != 0:  # 有边
                G.add_edge(i, j)

    # 获取所有连接的子图
    for subgraph in nx.connected_components(G):
        # 将每个子图的节点索引保存为列表
        sub_nodes = list(subgraph)
        sub_nodes.sort()  # 可选：对节点索引排序
        subgraph_indices.append(sub_nodes)

    return subgraph_indices


def k_means(X, k, num_iterations=100):
    num_nodes, num_features = X.shape
    X = torch.tensor(X, dtype=torch.float) if isinstance(X, np.ndarray) else X
    centroids = X[torch.randperm(num_nodes)[:k]]

    for _ in range(num_iterations):
        # 计算每个节点到质心的距离
        distances = torch.cdist(X, centroids)
        # 分配每个节点到最近的质心
        cluster_assignments = torch.argmin(distances, dim=1)

        # 更新质心
        new_centroids = torch.stack([
            X[cluster_assignments == i].mean(dim=0) if (cluster_assignments == i).any() else centroids[i]
            for i in range(k)
        ])

        # 如果质心不再更新则停止
        if torch.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    cluster_assignments = F.one_hot(cluster_assignments, k).float()
    return cluster_assignments, centroids

class TensorFrequencyTracker:
    def __init__(self):
        self.smiles_dict = {}
    def add_smiles(self, smiles, smiles_length):
        if smiles in self.smiles_dict:
            frequency, length = self.smiles_dict[smiles]
            # indices.append(idx)
            self.smiles_dict[smiles] = (frequency + 1, length)
        else:
            self.smiles_dict[smiles] = (1, smiles_length)

    def get_frequencies_and_lengths(self):
        sorted_by_freq = sorted(
            self.smiles_dict.items(),
            key=lambda x: x[1][0],  # 按频率排序
            reverse=True
        )
        top_1000 = sorted_by_freq[:1000]

        final_sorted = sorted(
            top_1000,
            key=lambda x: (x[1][1], x[1][0]),  # (长度, 频率)
            reverse=True
        )
        sorted_result = [(smiles, freq, length) for smiles, (freq, length) in final_sorted]
        return sorted_result

def adjacency_matrix_to_edges(adj_matrix):
    edges = []
    # 获取邻接矩阵的形状
    num_nodes = adj_matrix.shape[0]

    # 遍历邻接矩阵
    for i in range(num_nodes):
        for j in range(num_nodes):
            if adj_matrix[i, j] == 1:  # 检查是否有边
                edges.append((i, j))  # 添加边的二元组

    return torch.tensor(edges)

def smi2mol(smiles: str, kekulize=False, sanitize=True):
    '''turn smiles to molecule'''
    mol = Chem.MolFromSmiles(smiles, sanitize=sanitize)
    if kekulize:
        Chem.Kekulize(mol, True)
    return mol

def mol2smi(mol, canonical=True):
    return Chem.MolToSmiles(mol, canonical=canonical)

def get_submol(mol, atom_indices, kekulize=False):
    if len(atom_indices) == 1:
        atom_symbol = mol.GetAtomWithIdx(atom_indices[0]).GetSymbol()
        if atom_symbol == 'Si':
            atom_symbol = '[Si]'
        elif atom_symbol == 'Na':
            atom_symbol = '[Na+]'
        return smi2mol(atom_symbol, kekulize)
    aid_dict = { i: True for i in atom_indices }
    edge_indices = []
    for i in range(mol.GetNumBonds()):
        bond = mol.GetBondWithIdx(i)
        begin_aid = bond.GetBeginAtomIdx()
        end_aid = bond.GetEndAtomIdx()
        if begin_aid in aid_dict and end_aid in aid_dict:
            edge_indices.append(i)
    mol = Chem.PathToSubmol(mol, edge_indices)
    return mol

from prepare_data_old import MoleculePretrainDataset, mol_frag_collate
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm

import argparse

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predictive pretraining')
    parser.add_argument('--root', type=str, default='frag_dataset/',
                        help='root for preparing and loading pretraining data.')
    parser.add_argument('--device', type=int, default=0, help='gpu id.')
    parser.add_argument('--epoch', type=int, default=100, help='number of training epochs.')
    parser.add_argument('--batchsize', type=int, default=256, help='batch size.')
    parser.add_argument('--dim', type=int, default=300, help='number of hidden dimensions.')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate.')
    parser.add_argument('--mol_layers', type=int, default=3, help='number of mol gnn layers.')
    parser.add_argument('--frag_layers', type=int, default=2, help='number of frag gnn layers.')
    parser.add_argument('--alpha', type=float, default=0.4, help='weight hyperparameter.')
    parser.add_argument('--save_path', type=str, default='Model/Two3_L210.pth', help='path to save pretrained models.')
    args = parser.parse_args()

    dataset = MoleculePretrainDataset(root=args.root)

    loader = DataLoader(dataset, batch_size=args.batchsize, collate_fn=mol_frag_collate, shuffle=True)

    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")

    soure_model = MolEmbedding(emb_dim=args.dim, num_gnn_layers=args.mol_layers)
    target_model = MolEmbedding(emb_dim=args.dim, num_gnn_layers=args.mol_layers)

    check_points = torch.load(args.save_path, map_location=device)

    soure_model.gnn.load_state_dict(check_points['soure_gnn'])
    target_model.gnn.load_state_dict(check_points['target_gnn'])

    soure_model.to(device)
    target_model.to(device)

    tracker = TensorFrequencyTracker()
    mol_num = 0
    motif_num = 0
    mol_motifs = []
    for mol_idx in range(len(dataset)):
        data = dataset.get(mol_idx)
        data.to(device)
        mol = smi2mol(data.smiles)
        mol_num+=1
        soure_mol_x = soure_model(data.x,data.edge_index,data.edge_attr)
        target_mol_x = target_model(data.x,data.edge_index,data.edge_attr)
        soure_mol_embedding = F.normalize(soure_mol_x, p=2, dim=1)
        target_mol_embedding = F.normalize(target_mol_x, p=2, dim=1)
        # cluster_num = mol_embedding.shape[0]//10
        # if cluster_num < 2:
        #     cluster_num = 2
        # cluster_matrix, cluster_cen = k_means(mol_embedding,cluster_num,num_iterations=100)
        # mol_smi = cluster_matrix @ cluster_matrix.T
        mol_smi = F.sigmoid(soure_mol_embedding @ target_mol_embedding.T)
        I_matrix = torch.eye(mol_smi.shape[0]).to(device)
        mol_smi += I_matrix
        # mol_smi.to(device)
        mol_adj = triples_to_adjacency_matrix(data.edge_index,data.x.shape[0]).to(device)

        mol_new_adj = torch.where((mol_adj * mol_smi) >= 0.5, torch.tensor(1.0, device=device),
                              torch.tensor(0.0, device=device))
        motifs = extract_connected_subgraphs(mol_new_adj)
        mol_motifs.append(motifs)
        for idx in range(len(motifs)):
            submol = get_submol(mol,list(motifs[idx]))
            if submol is None:
                continue
            motif_num += 1
            smi = mol2smi(submol)
            mol_atom_num = submol.GetNumAtoms()
            tracker.add_smiles(smi,mol_atom_num)
        if mol_num%10000 == 0:
            frequencies1 = tracker.get_frequencies_and_lengths()
    frequencies = tracker.get_frequencies_and_lengths()

    with open("vocab4.txt","w") as file:
        file.write(str(frequencies))

    all_elements = [
        'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
        'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
        'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
        'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
        'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
        'Sb', 'I', 'Te', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
        'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
        'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
        'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th',
        'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm',
        'Md', 'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds',
        'Rg', 'Cn', 'Uut', 'Fl', 'Uup', 'Lv', 'Uus', 'Uuo'
    ]

    input_file = "vocab24.txt"  # 输入文件路径
    output_file = "vocab24_final.txt"  # 输出文件路径

    # 读取数据并转换格式
    with open(input_file, "r", encoding="utf-8") as file:
        data = eval(file.read())  # 读取并解析数据（假设是合法的 Python 格式）

    # 提取已存在的化学元素
    existing_smiles = {item[0] for item in data}

    # 找出不包含在文件内部的化学元素
    missing_elements = set(all_elements) - existing_smiles

    # 转换格式并写入新文件
    with open(output_file, "w", encoding="utf-8") as file:
        # 在文件的第一行添加 {"kekulize": false}
        file.write('{"kekulize": false}\n')

        # 写入数据
        for item in data:
            smile, frequency, length = item
            file.write(f"{smile}\t{length}\t{frequency}\n")

        # 添加不包含的化学元素，长度为1，频率为10，且加上[]
        for element in missing_elements:
            if element == 'B':
                file.write(f"{element}\t1\t10\n")
            else:
                file.write(f"[{element}]\t1\t10\n")

    # sum2 = 0
    # for mo in frequencies:
    #     nnn = mo[1]
    #     sum2 += mo[1]
    # aaa = 0
    # bbb = 0
    # while frequencies[-1][1]<200 and len(frequencies)>500:
    #     motif = frequencies[-1][0]
    #     mol_indices = frequencies[-1][3]
    #     frequencies = frequencies[:-1]
    #     if len(motif)<2:
    #         continue
    #     for idx in set(mol_indices):
    #         data = dataset.get(idx)
    #         data.to(device)
    #         mol = smi2mol(data.smiles)
    #         mol_num += 1
    #         mol_x = mol_model(data.x, data.edge_index, data.edge_attr)
    #         mol_embedding = F.normalize(mol_x, p=2, dim=1)
    #         cluster_num = mol_embedding.shape[0] // 8
    #         if cluster_num < 2:
    #             cluster_num = 2
    #         cluster_matrix, cluster_cen = k_means(mol_embedding, cluster_num, num_iterations=100)
    #
    #         mol_smi = cluster_matrix @ cluster_matrix.T
    #         mol_smi.to(device)
    #         mol_adj = triples_to_adjacency_matrix(data.edge_index, data.x.shape[0]).to(device)
    #         motifs = mol_motifs[idx]
    #         for motif_idx in range(len(motifs)):
    #             submol = get_submol(mol, list(motifs[motif_idx]))
    #             if submol is None:
    #                 continue
    #             smi = mol2smi(submol)
    #
    #             if smi == motif:
    #                 bbb += 1
    #
    #                 motifs_idx = list(motifs[motif_idx])
    #                 if len(motifs_idx)<2:
    #                     continue
    #                 motif_x = mol_x[motifs_idx]
    #                 motif_embedding = F.normalize(motif_x, p = 2,dim=1)
    #                 cluster_num = 2
    #                 motif_cluster, _ = k_means(motif_embedding, cluster_num, num_iterations=100)
    #                 motif_smi = motif_cluster @ motif_cluster.T
    #                 motif_smi.to(device)
    #                 motif_adj = mol_adj[motifs_idx,:][:,motifs_idx]
    #                 sub_motifs = extract_connected_subgraphs(motif_smi * motif_adj)
    #                 for sub_idx in range(len(sub_motifs)):
    #                     sub_motif = get_submol(submol, list(sub_motifs[sub_idx]))
    #                     if sub_motif is None:
    #                         continue
    #                     sub_smi = mol2smi(sub_motif)
    #                     if sub_smi=='':
    #                         continue
    #                     aaa+=1
    #                     try:
    #                         motif_index = sorted_smi.index(sub_smi)
    #                         smile, frequency,length,indices = frequencies[motif_index]
    #                         indices.append(idx)
    #                         frequencies[motif_index] = (smile, frequency+1,length,indices)
    #                     except:
    #                         frequencies.append((sub_smi,1,len(sub_smi),[idx]))
    #     if frequencies[-1][1]>200:
    #         frequencies = sorted(frequencies, key=lambda x:x[1], reverse=True)
    # sum1 = 0
    # for mo in frequencies:
    #     sum1+=mo[1]
    # frequencies = sorted(frequencies, key=lambda x: x[1], reverse=True)
    # print(frequencies)
    #
    # print()





